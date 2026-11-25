// Package xgoboost loads trained XGBoost models (.json and .ubj) and evaluates
// tree ensembles (gbtree, dart) with SIMD-accelerated QuickScorer kernels as
// well as linear boosters (gblinear).
package xgoboost

import (
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/Fabianexe/xgoboost/internal/engine"
	"github.com/Fabianexe/xgoboost/internal/xgbmodel"
)

// Model is a compiled, goroutine-safe XGBoost tree or linear ensemble.
type Model struct {
	ens           *engine.Ensemble
	objective     string
	booster       string
	featureNames  []string
	featureTypes  []string
	attributes    map[string]string
	boostedRounds int

	rowPool   sync.Pool
	batchPool sync.Pool
}

// PredictOptions configures optional inference behavior compatible with
// XGBoost's predict / inplace_predict parameters.
type PredictOptions struct {
	// IterationRange evaluates only boosting rounds [IterationRange[0], IterationRange[1]).
	// If both entries are zero, all rounds are evaluated. If IterationRange[1] == 0
	// and IterationRange[0] > 0, it evaluates until NumBoostedRounds().
	IterationRange [2]int

	// Missing specifies a custom sentinel value to treat identically to NaN
	// when UseMissing is true. When UseMissing is false, only IEEE-754 NaN is
	// treated as missing.
	Missing    float32
	UseMissing bool

	// BaseMargin optionally overrides the model's global base_score per sample
	// and group (length NumGroups() for single-row methods, or nRows*NumGroups()
	// for batch methods).
	BaseMargin []float32

	// Threads sets the maximum number of parallel worker goroutines for batch
	// predictions (values <= 1 run synchronously on the calling goroutine).
	Threads int
}

type rowScratch struct {
	x2      []float32
	acc     []uint32
	margins []float32
}

// Load parses and compiles an XGBoost model from raw bytes (JSON or UBJSON).
func Load(data []byte) (*Model, error) {
	raw, err := xgbmodel.Parse(data)
	if err != nil {
		return nil, err
	}
	return compileRaw(raw)
}

// LoadFile loads and compiles an XGBoost model from a file path (.json or .ubj).
func LoadFile(path string) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Load(data)
}

// LoadReader reads and compiles an XGBoost model from r.
func LoadReader(r io.Reader) (*Model, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	return Load(data)
}

// LoadJSON parses and compiles an XGBoost JSON model.
func LoadJSON(data []byte) (*Model, error) {
	raw, err := xgbmodel.ParseJSON(data)
	if err != nil {
		return nil, err
	}
	return compileRaw(raw)
}

// LoadUBJSON parses and compiles an XGBoost UBJSON (.ubj) model.
func LoadUBJSON(data []byte) (*Model, error) {
	raw, err := xgbmodel.ParseUBJSON(data)
	if err != nil {
		return nil, err
	}
	return compileRaw(raw)
}

func compileRaw(raw *xgbmodel.Model) (*Model, error) {
	numGroup := max(raw.NumClass, raw.NumTarget, 1)
	base, err := baseMargins(raw.Objective, raw.BaseScores, numGroup)
	if err != nil {
		return nil, err
	}

	var ens *engine.Ensemble
	if raw.Booster == "gblinear" {
		ens, err = engine.CompileLinear(raw.NumFeature, numGroup, raw.LinearWeights, base)
		if err != nil {
			return nil, err
		}
	} else {
		trees := make([]engine.RawTree, len(raw.Trees))
		for i := range raw.Trees {
			rt := &raw.Trees[i]
			var catSets [][]int64
			if len(rt.CategoriesNodes) > 0 {
				catSets = make([][]int64, len(rt.LeftChildren))
				for k, node := range rt.CategoriesNodes {
					if node < 0 || int(node) >= len(rt.LeftChildren) {
						return nil, fmt.Errorf("xgoboost: tree %d: category node %d out of range", i, node)
					}
					seg := rt.CategoriesSegments[k]
					sz := rt.CategoriesSizes[k]
					if seg < 0 || sz < 0 || int(seg+sz) > len(rt.Categories) {
						return nil, fmt.Errorf("xgoboost: tree %d: category segment [%d:%d] out of range", i, seg, seg+sz)
					}
					cats := rt.Categories[seg : seg+sz]
					if cats == nil {
						cats = []int64{}
					}
					catSets[node] = cats
				}
			}
			for u, st := range rt.SplitType {
				if st == 1 && (catSets == nil || catSets[u] == nil) {
					if catSets == nil {
						catSets = make([][]int64, len(rt.LeftChildren))
					}
					catSets[u] = []int64{}
				}
			}
			trees[i] = engine.RawTree{
				Left:        rt.LeftChildren,
				Right:       rt.RightChildren,
				Feature:     rt.SplitIndices,
				Cond:        rt.SplitConditions,
				DefaultLeft: rt.DefaultLeft,
				CatSets:     catSets,
			}
		}

		ens, err = engine.Compile(raw.NumFeature, numGroup, trees, raw.TreeInfo, raw.TreeWeights, base)
		if err != nil {
			return nil, err
		}
		ens.TreeIterIndptr = raw.IterationIndptr
		ens.RawIterIndptr = raw.RawIterationIndptr
		ens.PrimaryTrees = make([]int32, len(raw.PrimaryTrees))
		for i, idx := range raw.PrimaryTrees {
			ens.PrimaryTrees[i] = int32(idx)
		}
	}

	var attrs map[string]string
	if len(raw.Attributes) > 0 {
		attrs = make(map[string]string, len(raw.Attributes))
		for k, v := range raw.Attributes {
			attrs[k] = v
		}
	}

	m := &Model{
		ens:           ens,
		objective:     raw.Objective,
		booster:       raw.Booster,
		featureNames:  raw.FeatureNames,
		featureTypes:  raw.FeatureTypes,
		attributes:    attrs,
		boostedRounds: raw.BoostedRounds,
	}
	m.rowPool.New = func() any {
		return &rowScratch{
			x2:      make([]float32, 2*len(ens.Used)),
			acc:     make([]uint32, max(ens.AccLen(), 1)),
			margins: make([]float32, ens.NumGroup),
		}
	}
	m.batchPool.New = func() any {
		return ens.NewBatchScratch()
	}
	return m, nil
}

func baseMargins(objective string, baseScores []float32, numGroup int) ([]float32, error) {
	if len(baseScores) == 0 {
		return []float32{baseMargin(objective, 0.5)}, nil
	}
	if len(baseScores) != 1 && len(baseScores) != numGroup {
		return nil, fmt.Errorf("xgoboost: base_score vector length %d does not match NumGroups()=%d", len(baseScores), numGroup)
	}
	out := make([]float32, len(baseScores))
	for i, bs := range baseScores {
		out[i] = baseMargin(objective, bs)
	}
	return out, nil
}

// baseMargin converts learner_model_param.base_score (stored in response space
// by XGBoost) into margin (link) space according to the model objective.
func baseMargin(objective string, baseScore float32) float32 {
	switch objective {
	case "binary:logistic", "reg:logistic":
		if baseScore > 0 && baseScore < 1 {
			return float32(-math.Log(1.0/float64(baseScore) - 1.0))
		}
	case "count:poisson", "reg:gamma", "reg:tweedie", "survival:cox", "survival:aft":
		if baseScore > 0 {
			return float32(math.Log(float64(baseScore)))
		}
	}
	return baseScore
}

// NumFeatures returns the number of input features expected by the model.
func (m *Model) NumFeatures() int { return m.ens.NumFeature }

// NumGroups returns the number of raw margin groups (1 for scalar regression
// or binary classification, num_class / num_target for multi-class,
// multi-target, or multi-quantile models).
func (m *Model) NumGroups() int { return m.ens.NumGroup }

// OutputWidth returns the number of output values produced per row by
// PredictRow / PredictBatch (1 for multi:softmax, NumGroups() otherwise).
func (m *Model) OutputWidth() int {
	if m.objective == "multi:softmax" {
		return 1
	}
	return m.ens.NumGroup
}

// NumTrees returns the number of compiled trees in the ensemble.
func (m *Model) NumTrees() int { return len(m.ens.Trees) }

// NumLeafTrees returns the number of physical trees returned per row by PredictLeaf.
func (m *Model) NumLeafTrees() int { return len(m.ens.PrimaryTrees) }

// NumBoostedRounds returns the number of boosting rounds stored in the model.
func (m *Model) NumBoostedRounds() int { return m.boostedRounds }

// Objective returns the XGBoost objective name (e.g. "binary:logistic").
func (m *Model) Objective() string { return m.objective }

// Booster returns the XGBoost booster type ("gbtree", "dart", or "gblinear").
func (m *Model) Booster() string { return m.booster }

// FeatureNames returns the feature names stored in the model, if any.
func (m *Model) FeatureNames() []string { return m.featureNames }

// FeatureTypes returns the feature types stored in the model, if any.
func (m *Model) FeatureTypes() []string { return m.featureTypes }

// Attributes returns a copy of the learner attributes stored in the model.
func (m *Model) Attributes() map[string]string {
	if len(m.attributes) == 0 {
		return nil
	}
	cp := make(map[string]string, len(m.attributes))
	for k, v := range m.attributes {
		cp[k] = v
	}
	return cp
}

// Attribute returns the value of a learner attribute stored in the model.
func (m *Model) Attribute(key string) (string, bool) {
	if m.attributes == nil {
		return "", false
	}
	v, ok := m.attributes[key]
	return v, ok
}

// BestIteration returns the best_iteration attribute stored during early stopping, if present.
func (m *Model) BestIteration() (int, bool) {
	s, ok := m.Attribute("best_iteration")
	if !ok {
		return 0, false
	}
	v, err := strconv.Atoi(s)
	if err != nil {
		return 0, false
	}
	return v, true
}

// BestScore returns the best_score attribute stored during early stopping, if present.
func (m *Model) BestScore() (float64, bool) {
	s, ok := m.Attribute("best_score")
	if !ok {
		return 0, false
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

// SIMDLanes returns the number of float32 SIMD lanes used by the batch engine.
func (m *Model) SIMDLanes() int { return m.ens.Lanes }

// PredictSingle evaluates a single sample for models with OutputWidth() == 1.
func (m *Model) PredictSingle(features []float32) (float32, error) {
	if m.OutputWidth() != 1 {
		return 0, fmt.Errorf("xgoboost: PredictSingle requires OutputWidth()==1, got %d", m.OutputWidth())
	}
	var out [1]float32
	if err := m.PredictRow(features, out[:]); err != nil {
		return 0, err
	}
	return out[0], nil
}

// PredictRowMargin writes the raw (untransformed) margins for a single row into
// out (must have length >= NumGroups()), using Top-2 SIMD tree-striping.
func (m *Model) PredictRowMargin(features, out []float32) error {
	return m.PredictRowStripeMargin(features, out)
}

// PredictRowTraverseMargin writes the raw margins for a single row using
// branchless breadth-first traversal.
func (m *Model) PredictRowTraverseMargin(features, out []float32) error {
	if len(features) < m.ens.NumFeature {
		return fmt.Errorf("xgoboost: expected at least %d features, got %d", m.ens.NumFeature, len(features))
	}
	if len(out) < m.ens.NumGroup {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", m.ens.NumGroup, len(out))
	}
	rs := m.rowPool.Get().(*rowScratch)
	m.ens.PredictRowTraverse(features, out[:m.ens.NumGroup], rs.x2)
	m.rowPool.Put(rs)
	return nil
}

// PredictRowQSMargin evaluates the raw margins of a single row using the
// feature-major QuickScorer index.
func (m *Model) PredictRowQSMargin(features, out []float32) error {
	if len(features) < m.ens.NumFeature {
		return fmt.Errorf("xgoboost: expected at least %d features, got %d", m.ens.NumFeature, len(features))
	}
	if len(out) < m.ens.NumGroup {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", m.ens.NumGroup, len(out))
	}
	rs := m.rowPool.Get().(*rowScratch)
	m.ens.PredictRowQS(features, out[:m.ens.NumGroup], rs.acc)
	m.rowPool.Put(rs)
	return nil
}

// PredictRowStripeMargin evaluates the raw margins of a single row using SIMD
// tree-striping across V trees simultaneously.
func (m *Model) PredictRowStripeMargin(features, out []float32) error {
	if len(features) < m.ens.NumFeature {
		return fmt.Errorf("xgoboost: expected at least %d features, got %d", m.ens.NumFeature, len(features))
	}
	if len(out) < m.ens.NumGroup {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", m.ens.NumGroup, len(out))
	}
	rs := m.rowPool.Get().(*rowScratch)
	m.ens.PredictRowStripe(features, out[:m.ens.NumGroup], rs.x2)
	m.rowPool.Put(rs)
	return nil
}

// PredictRow evaluates a single row and applies the objective's output
// transformation into out (must have length >= OutputWidth()).
func (m *Model) PredictRow(features, out []float32) error {
	if len(features) < m.ens.NumFeature {
		return fmt.Errorf("xgoboost: expected at least %d features, got %d", m.ens.NumFeature, len(features))
	}
	w := m.OutputWidth()
	if len(out) < w {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", w, len(out))
	}
	rs := m.rowPool.Get().(*rowScratch)
	if m.objective == "multi:softmax" {
		m.ens.PredictRowStripe(features, rs.margins, rs.x2)
		out[0] = float32(argmax(rs.margins))
	} else {
		m.ens.PredictRowStripe(features, out[:w], rs.x2)
		m.applyTransform(out[:w])
	}
	m.rowPool.Put(rs)
	return nil
}

// Predict evaluates one or more feature rows and returns the predictions as a
// slice. For a single row (len(rows) == 1) it delegates to PredictSingle (or
// PredictRow for multi-output models); for multiple rows (len(rows) > 1) it
// delegates to PredictBatchRows using the Batch-Tile SIMD QuickScorer engine.
func (m *Model) Predict(rows ...[]float32) ([]float32, error) {
	if len(rows) == 0 {
		return nil, nil
	}
	w := m.OutputWidth()
	if len(rows) == 1 {
		if w == 1 {
			val, err := m.PredictSingle(rows[0])
			if err != nil {
				return nil, err
			}
			return []float32{val}, nil
		}
		out := make([]float32, w)
		if err := m.PredictRow(rows[0], out); err != nil {
			return nil, err
		}
		return out, nil
	}
	out := make([]float32, len(rows)*w)
	if err := m.PredictBatchRows(rows, out); err != nil {
		return nil, err
	}
	return out, nil
}

// PredictBatchMargin computes raw margins for a flat row-major feature slice
// (stride NumFeatures()) using the Batch-Tile SIMD QuickScorer engine.
// out must have length >= (len(features)/NumFeatures()) * NumGroups().
func (m *Model) PredictBatchMargin(features []float32, out []float32) error {
	if len(features) == 0 {
		return nil
	}
	f := m.ens.NumFeature
	if f <= 0 || len(features)%f != 0 {
		return fmt.Errorf("xgoboost: features length %d is not a multiple of NumFeatures()=%d", len(features), f)
	}
	nRows := len(features) / f
	need := nRows * m.ens.NumGroup
	if len(out) < need {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", need, len(out))
	}
	bs := m.batchPool.Get().(*engine.BatchScratch)
	m.ens.PredictBatch(features, nRows, out[:need], bs)
	m.batchPool.Put(bs)
	return nil
}

// PredictBatch computes transformed predictions for a flat row-major feature
// slice (stride NumFeatures()) using the Batch-Tile SIMD QuickScorer engine.
// out must have length >= (len(features)/NumFeatures()) * OutputWidth().
func (m *Model) PredictBatch(features []float32, out []float32) error {
	if len(features) == 0 {
		return nil
	}
	f := m.ens.NumFeature
	if f <= 0 || len(features)%f != 0 {
		return fmt.Errorf("xgoboost: features length %d is not a multiple of NumFeatures()=%d", len(features), f)
	}
	nRows := len(features) / f
	w := m.OutputWidth()
	if len(out) < nRows*w {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", nRows*w, len(out))
	}
	bs := m.batchPool.Get().(*engine.BatchScratch)
	if m.objective == "multi:softmax" {
		s := m.ens.BlockSize
		for start := 0; start < nRows; start += s {
			m.ens.EvalBatchBlock(features, start, min(s, nRows-start), 0, len(m.ens.Trees), nil, 0, false, true, out[:nRows], bs)
		}
		m.batchPool.Put(bs)
		return nil
	}
	m.ens.PredictBatch(features, nRows, out[:nRows*w], bs)
	m.batchPool.Put(bs)
	m.applyTransform(out[:nRows*w])
	return nil
}

// PredictBatchRowsMargin computes raw margins for a slice of feature rows
// (rows[r] of length >= NumFeatures()) using the Batch-Tile SIMD QuickScorer
// engine. out must have length >= len(rows) * NumGroups().
func (m *Model) PredictBatchRowsMargin(rows [][]float32, out []float32) error {
	nRows := len(rows)
	if nRows == 0 {
		return nil
	}
	f := m.ens.NumFeature
	for r, row := range rows {
		if len(row) < f {
			return fmt.Errorf("xgoboost: row %d has length %d, need at least %d", r, len(row), f)
		}
	}
	need := nRows * m.ens.NumGroup
	if len(out) < need {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", need, len(out))
	}
	bs := m.batchPool.Get().(*engine.BatchScratch)
	m.ens.PredictBatchRows(rows, out[:need], bs)
	m.batchPool.Put(bs)
	return nil
}

// PredictBatchRows computes transformed predictions for a slice of feature rows
// (rows[r] of length >= NumFeatures()) using the Batch-Tile SIMD QuickScorer
// engine. out must have length >= len(rows) * OutputWidth().
func (m *Model) PredictBatchRows(rows [][]float32, out []float32) error {
	nRows := len(rows)
	if nRows == 0 {
		return nil
	}
	f := m.ens.NumFeature
	for r, row := range rows {
		if len(row) < f {
			return fmt.Errorf("xgoboost: row %d has length %d, need at least %d", r, len(row), f)
		}
	}
	w := m.OutputWidth()
	if len(out) < nRows*w {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", nRows*w, len(out))
	}
	bs := m.batchPool.Get().(*engine.BatchScratch)
	if m.objective == "multi:softmax" {
		s := m.ens.BlockSize
		for start := 0; start < nRows; start += s {
			m.ens.EvalBatchRowsBlock(rows, start, min(s, nRows-start), 0, len(m.ens.Trees), nil, 0, false, true, out[:nRows], bs)
		}
		m.batchPool.Put(bs)
		return nil
	}
	m.ens.PredictBatchRows(rows, out[:nRows*w], bs)
	m.batchPool.Put(bs)
	m.applyTransform(out[:nRows*w])
	return nil
}

func (m *Model) resolveTreeRange(iterRange [2]int) (int, int, error) {
	if m.ens.IsLinear {
		if iterRange[0] != 0 || iterRange[1] != 0 {
			return 0, 0, fmt.Errorf("xgoboost: IterationRange is not supported for %s", m.booster)
		}
		return 0, 0, nil
	}
	if iterRange[0] == 0 && iterRange[1] == 0 {
		return 0, len(m.ens.Trees), nil
	}
	begin, end := iterRange[0], iterRange[1]
	if end == 0 {
		end = m.boostedRounds
	}
	if begin < 0 || begin > end || end > m.boostedRounds {
		return 0, 0, fmt.Errorf("xgoboost: IterationRange [%d, %d) out of bounds [0, %d]", iterRange[0], iterRange[1], m.boostedRounds)
	}
	return m.ens.TreeIterIndptr[begin], m.ens.TreeIterIndptr[end], nil
}

func (m *Model) resolveRawTreeRange(iterRange [2]int) (int, int, error) {
	if m.ens.IsLinear {
		return 0, 0, fmt.Errorf("xgoboost: leaf prediction is not supported for %s", m.booster)
	}
	if iterRange[0] == 0 && iterRange[1] == 0 {
		return 0, len(m.ens.PrimaryTrees), nil
	}
	begin, end := iterRange[0], iterRange[1]
	if end == 0 {
		end = m.boostedRounds
	}
	if begin < 0 || begin > end || end > m.boostedRounds {
		return 0, 0, fmt.Errorf("xgoboost: IterationRange [%d, %d) out of bounds [0, %d]", iterRange[0], iterRange[1], m.boostedRounds)
	}
	return m.ens.RawIterIndptr[begin], m.ens.RawIterIndptr[end], nil
}

func (m *Model) runBlocks(nRows, threads int, fn func(start, ns int, bs *engine.BatchScratch)) {
	s := m.ens.BlockSize
	numBlocks := (nRows + s - 1) / s
	if threads <= 1 || numBlocks <= 1 {
		bs := m.batchPool.Get().(*engine.BatchScratch)
		for start := 0; start < nRows; start += s {
			fn(start, min(s, nRows-start), bs)
		}
		m.batchPool.Put(bs)
		return
	}
	workers := min(threads, numBlocks)
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			bs := m.batchPool.Get().(*engine.BatchScratch)
			defer m.batchPool.Put(bs)
			for {
				b := int(next.Add(1) - 1)
				if b >= numBlocks {
					return
				}
				start := b * s
				fn(start, min(s, nRows-start), bs)
			}
		}()
	}
	wg.Wait()
}

// PredictRowMarginWithOptions evaluates raw margins for a single row with options.
func (m *Model) PredictRowMarginWithOptions(features, out []float32, opts PredictOptions) error {
	if len(features) < m.ens.NumFeature {
		return fmt.Errorf("xgoboost: expected at least %d features, got %d", m.ens.NumFeature, len(features))
	}
	k := m.ens.NumGroup
	if len(out) < k {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", k, len(out))
	}
	treeStart, treeEnd, err := m.resolveTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	var bm []float32
	if opts.BaseMargin != nil {
		if len(opts.BaseMargin) < k {
			return fmt.Errorf("xgoboost: BaseMargin too short: need %d, got %d", k, len(opts.BaseMargin))
		}
		bm = opts.BaseMargin[:k]
	}
	rs := m.rowPool.Get().(*rowScratch)
	m.ens.PredictRowRange(features, out[:k], rs.x2, treeStart, treeEnd, bm, opts.Missing, opts.UseMissing)
	m.rowPool.Put(rs)
	return nil
}

// PredictRowWithOptions evaluates transformed predictions for a single row with options.
func (m *Model) PredictRowWithOptions(features, out []float32, opts PredictOptions) error {
	if len(features) < m.ens.NumFeature {
		return fmt.Errorf("xgoboost: expected at least %d features, got %d", m.ens.NumFeature, len(features))
	}
	w := m.OutputWidth()
	if len(out) < w {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", w, len(out))
	}
	treeStart, treeEnd, err := m.resolveTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	k := m.ens.NumGroup
	var bm []float32
	if opts.BaseMargin != nil {
		if len(opts.BaseMargin) < k {
			return fmt.Errorf("xgoboost: BaseMargin too short: need %d, got %d", k, len(opts.BaseMargin))
		}
		bm = opts.BaseMargin[:k]
	}
	rs := m.rowPool.Get().(*rowScratch)
	if m.objective == "multi:softmax" {
		m.ens.PredictRowRange(features, rs.margins, rs.x2, treeStart, treeEnd, bm, opts.Missing, opts.UseMissing)
		out[0] = float32(argmax(rs.margins))
	} else {
		m.ens.PredictRowRange(features, out[:w], rs.x2, treeStart, treeEnd, bm, opts.Missing, opts.UseMissing)
		m.applyTransform(out[:w])
	}
	m.rowPool.Put(rs)
	return nil
}

// PredictBatchMarginWithOptions computes raw margins for a flat row-major feature
// slice with custom prediction options (iteration range, missing sentinel,
// per-row base margin, parallel worker threads).
func (m *Model) PredictBatchMarginWithOptions(features []float32, out []float32, opts PredictOptions) error {
	treeStart, treeEnd, err := m.resolveTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	if len(features) == 0 {
		return nil
	}
	f := m.ens.NumFeature
	if f <= 0 || len(features)%f != 0 {
		return fmt.Errorf("xgoboost: features length %d is not a multiple of NumFeatures()=%d", len(features), f)
	}
	nRows := len(features) / f
	k := m.ens.NumGroup
	need := nRows * k
	if len(out) < need {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", need, len(out))
	}
	var bm []float32
	if opts.BaseMargin != nil {
		if len(opts.BaseMargin) < need {
			return fmt.Errorf("xgoboost: BaseMargin too short: need %d, got %d", need, len(opts.BaseMargin))
		}
		bm = opts.BaseMargin[:need]
	}
	m.runBlocks(nRows, opts.Threads, func(start, ns int, bs *engine.BatchScratch) {
		m.ens.EvalBatchBlock(features, start, ns, treeStart, treeEnd, bm, opts.Missing, opts.UseMissing, false, out[:need], bs)
	})
	return nil
}

// PredictBatchWithOptions computes transformed predictions for a flat row-major
// feature slice with custom prediction options.
func (m *Model) PredictBatchWithOptions(features []float32, out []float32, opts PredictOptions) error {
	treeStart, treeEnd, err := m.resolveTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	if len(features) == 0 {
		return nil
	}
	f := m.ens.NumFeature
	if f <= 0 || len(features)%f != 0 {
		return fmt.Errorf("xgoboost: features length %d is not a multiple of NumFeatures()=%d", len(features), f)
	}
	nRows := len(features) / f
	k := m.ens.NumGroup
	w := m.OutputWidth()
	if len(out) < nRows*w {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", nRows*w, len(out))
	}
	var bm []float32
	if opts.BaseMargin != nil {
		if len(opts.BaseMargin) < nRows*k {
			return fmt.Errorf("xgoboost: BaseMargin too short: need %d, got %d", nRows*k, len(opts.BaseMargin))
		}
		bm = opts.BaseMargin[:nRows*k]
	}
	softmaxArgmax := m.objective == "multi:softmax"
	m.runBlocks(nRows, opts.Threads, func(start, ns int, bs *engine.BatchScratch) {
		m.ens.EvalBatchBlock(features, start, ns, treeStart, treeEnd, bm, opts.Missing, opts.UseMissing, softmaxArgmax, out[:nRows*w], bs)
		if !softmaxArgmax {
			m.applyTransform(out[start*w : (start+ns)*w])
		}
	})
	return nil
}

// PredictBatchRowsMarginWithOptions computes raw margins for row slices with
// custom prediction options.
func (m *Model) PredictBatchRowsMarginWithOptions(rows [][]float32, out []float32, opts PredictOptions) error {
	treeStart, treeEnd, err := m.resolveTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	nRows := len(rows)
	if nRows == 0 {
		return nil
	}
	f := m.ens.NumFeature
	for r, row := range rows {
		if len(row) < f {
			return fmt.Errorf("xgoboost: row %d has length %d, need at least %d", r, len(row), f)
		}
	}
	k := m.ens.NumGroup
	need := nRows * k
	if len(out) < need {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", need, len(out))
	}
	var bm []float32
	if opts.BaseMargin != nil {
		if len(opts.BaseMargin) < need {
			return fmt.Errorf("xgoboost: BaseMargin too short: need %d, got %d", need, len(opts.BaseMargin))
		}
		bm = opts.BaseMargin[:need]
	}
	m.runBlocks(nRows, opts.Threads, func(start, ns int, bs *engine.BatchScratch) {
		m.ens.EvalBatchRowsBlock(rows, start, ns, treeStart, treeEnd, bm, opts.Missing, opts.UseMissing, false, out[:need], bs)
	})
	return nil
}

// PredictBatchRowsWithOptions computes transformed predictions for row slices
// with custom prediction options.
func (m *Model) PredictBatchRowsWithOptions(rows [][]float32, out []float32, opts PredictOptions) error {
	treeStart, treeEnd, err := m.resolveTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	nRows := len(rows)
	if nRows == 0 {
		return nil
	}
	f := m.ens.NumFeature
	for r, row := range rows {
		if len(row) < f {
			return fmt.Errorf("xgoboost: row %d has length %d, need at least %d", r, len(row), f)
		}
	}
	k := m.ens.NumGroup
	w := m.OutputWidth()
	if len(out) < nRows*w {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", nRows*w, len(out))
	}
	var bm []float32
	if opts.BaseMargin != nil {
		if len(opts.BaseMargin) < nRows*k {
			return fmt.Errorf("xgoboost: BaseMargin too short: need %d, got %d", nRows*k, len(opts.BaseMargin))
		}
		bm = opts.BaseMargin[:nRows*k]
	}
	softmaxArgmax := m.objective == "multi:softmax"
	m.runBlocks(nRows, opts.Threads, func(start, ns int, bs *engine.BatchScratch) {
		m.ens.EvalBatchRowsBlock(rows, start, ns, treeStart, treeEnd, bm, opts.Missing, opts.UseMissing, softmaxArgmax, out[:nRows*w], bs)
		if !softmaxArgmax {
			m.applyTransform(out[start*w : (start+ns)*w])
		}
	})
	return nil
}

// PredictLeafRow evaluates a single row and writes the reached XGBoost leaf
// node ID per physical tree into out (must have length >= NumLeafTrees()).
func (m *Model) PredictLeafRow(features []float32, out []int32) error {
	return m.PredictLeafRowWithOptions(features, out, PredictOptions{})
}

// PredictLeafRowWithOptions evaluates leaf node IDs for a single row with options.
func (m *Model) PredictLeafRowWithOptions(features []float32, out []int32, opts PredictOptions) error {
	if len(features) < m.ens.NumFeature {
		return fmt.Errorf("xgoboost: expected at least %d features, got %d", m.ens.NumFeature, len(features))
	}
	rawStart, rawEnd, err := m.resolveRawTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	nTrees := rawEnd - rawStart
	if len(out) < nTrees {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", nTrees, len(out))
	}
	if nTrees == 0 {
		return nil
	}
	rs := m.rowPool.Get().(*rowScratch)
	m.ens.PredictLeafRow(features, out[:nTrees], rs.x2, rawStart, rawEnd, opts.Missing, opts.UseMissing)
	m.rowPool.Put(rs)
	return nil
}

// PredictLeafBatch writes reached XGBoost leaf node IDs into out (row-major,
// stride NumLeafTrees()) for a flat feature matrix.
func (m *Model) PredictLeafBatch(features []float32, out []int32) error {
	return m.PredictLeafBatchWithOptions(features, out, PredictOptions{})
}

// PredictLeafBatchWithOptions writes reached XGBoost leaf node IDs for a flat
// feature matrix with custom options (IterationRange, Missing, Threads).
func (m *Model) PredictLeafBatchWithOptions(features []float32, out []int32, opts PredictOptions) error {
	rawStart, rawEnd, err := m.resolveRawTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	if len(features) == 0 {
		return nil
	}
	f := m.ens.NumFeature
	if f <= 0 || len(features)%f != 0 {
		return fmt.Errorf("xgoboost: features length %d is not a multiple of NumFeatures()=%d", len(features), f)
	}
	nRows := len(features) / f
	nTrees := rawEnd - rawStart
	need := nRows * nTrees
	if len(out) < need {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", need, len(out))
	}
	if nTrees == 0 {
		return nil
	}
	m.runBlocks(nRows, opts.Threads, func(start, ns int, bs *engine.BatchScratch) {
		m.ens.EvalLeafBatchBlock(features, start, ns, rawStart, rawEnd, opts.Missing, opts.UseMissing, out[:need], bs)
	})
	return nil
}

// PredictLeafBatchRows writes reached XGBoost leaf node IDs into out (row-major,
// stride NumLeafTrees()) for a slice of feature rows.
func (m *Model) PredictLeafBatchRows(rows [][]float32, out []int32) error {
	return m.PredictLeafBatchRowsWithOptions(rows, out, PredictOptions{})
}

// PredictLeafBatchRowsWithOptions writes reached XGBoost leaf node IDs for a
// slice of feature rows with custom options.
func (m *Model) PredictLeafBatchRowsWithOptions(rows [][]float32, out []int32, opts PredictOptions) error {
	rawStart, rawEnd, err := m.resolveRawTreeRange(opts.IterationRange)
	if err != nil {
		return err
	}
	nRows := len(rows)
	if nRows == 0 {
		return nil
	}
	f := m.ens.NumFeature
	for r, row := range rows {
		if len(row) < f {
			return fmt.Errorf("xgoboost: row %d has length %d, need at least %d", r, len(row), f)
		}
	}
	nTrees := rawEnd - rawStart
	need := nRows * nTrees
	if len(out) < need {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", need, len(out))
	}
	if nTrees == 0 {
		return nil
	}
	m.runBlocks(nRows, opts.Threads, func(start, ns int, bs *engine.BatchScratch) {
		m.ens.EvalLeafBatchRowsBlock(rows, start, ns, rawStart, rawEnd, opts.Missing, opts.UseMissing, out[:need], bs)
	})
	return nil
}

// PredictLeaf returns the reached leaf node IDs for one or more feature rows
// as a newly allocated flat row-major slice of length len(rows)*NumLeafTrees().
func (m *Model) PredictLeaf(rows ...[]float32) ([]int32, error) {
	if len(rows) == 0 {
		return nil, nil
	}
	rawStart, rawEnd, err := m.resolveRawTreeRange([2]int{})
	if err != nil {
		return nil, err
	}
	nTrees := rawEnd - rawStart
	if nTrees == 0 {
		return []int32{}, nil
	}
	if len(rows) == 1 {
		out := make([]int32, nTrees)
		if err := m.PredictLeafRow(rows[0], out); err != nil {
			return nil, err
		}
		return out, nil
	}
	out := make([]int32, len(rows)*nTrees)
	if err := m.PredictLeafBatchRows(rows, out); err != nil {
		return nil, err
	}
	return out, nil
}

func (m *Model) applyTransform(out []float32) {
	switch m.objective {
	case "binary:logistic", "reg:logistic":
		engine.SigmoidSlice(out)
	case "binary:hinge":
		for i, v := range out {
			if v > 0 {
				out[i] = 1
			} else {
				out[i] = 0
			}
		}
	case "count:poisson", "reg:gamma", "reg:tweedie", "survival:cox", "survival:aft":
		engine.ExpSlice(out)
	case "multi:softprob":
		engine.SoftmaxRows(out, m.ens.NumGroup)
	}
}

func argmax(s []float32) int {
	bestIdx := 0
	bestVal := s[0]
	for i := 1; i < len(s); i++ {
		if s[i] > bestVal {
			bestVal = s[i]
			bestIdx = i
		}
	}
	return bestIdx
}
