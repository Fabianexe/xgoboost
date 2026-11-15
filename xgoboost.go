// Package xgoboost loads trained XGBoost models (.json and .ubj) and evaluates
// them with SIMD-accelerated QuickScorer kernels.
package xgoboost

import (
	"fmt"
	"io"
	"math"
	"os"
	"sync"

	"github.com/Fabianexe/xgoboost/internal/engine"
	"github.com/Fabianexe/xgoboost/internal/xgbmodel"
)

// Model is a compiled, goroutine-safe XGBoost tree ensemble.
type Model struct {
	ens          *engine.Ensemble
	objective    string
	booster      string
	featureNames []string
	featureTypes []string

	rowPool   sync.Pool
	batchPool sync.Pool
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

	base := baseMargin(raw.Objective, raw.BaseScore)
	ens, err := engine.Compile(raw.NumFeature, numGroup, trees, raw.TreeInfo, raw.TreeWeights, base)
	if err != nil {
		return nil, err
	}

	m := &Model{
		ens:          ens,
		objective:    raw.Objective,
		booster:      raw.Booster,
		featureNames: raw.FeatureNames,
		featureTypes: raw.FeatureTypes,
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

// NumGroups returns the number of raw margin groups (1 for regression/binary,
// num_class for multi-class models).
func (m *Model) NumGroups() int { return m.ens.NumGroup }

// OutputWidth returns the number of output values produced per row by
// PredictRow / PredictBatch (1 for multi:softmax, NumGroups() otherwise).
func (m *Model) OutputWidth() int {
	if m.objective == "multi:softmax" {
		return 1
	}
	return m.ens.NumGroup
}

// NumTrees returns the number of non-constant trees in the compiled ensemble.
func (m *Model) NumTrees() int { return len(m.ens.Trees) }

// Objective returns the XGBoost objective name (e.g. "binary:logistic").
func (m *Model) Objective() string { return m.objective }

// Booster returns the XGBoost booster type ("gbtree" or "dart").
func (m *Model) Booster() string { return m.booster }

// FeatureNames returns the feature names stored in the model, if any.
func (m *Model) FeatureNames() []string { return m.featureNames }

// FeatureTypes returns the feature types stored in the model, if any.
func (m *Model) FeatureTypes() []string { return m.featureTypes }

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
	if m.objective == "multi:softmax" {
		k := m.ens.NumGroup
		margins := make([]float32, nRows*k)
		if err := m.PredictBatchMargin(features, margins); err != nil {
			return err
		}
		for r := 0; r < nRows; r++ {
			out[r] = float32(argmax(margins[r*k : (r+1)*k]))
		}
		return nil
	}
	if err := m.PredictBatchMargin(features, out[:nRows*w]); err != nil {
		return err
	}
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
	w := m.OutputWidth()
	if len(out) < nRows*w {
		return fmt.Errorf("xgoboost: output slice too short: need %d, got %d", nRows*w, len(out))
	}
	if m.objective == "multi:softmax" {
		k := m.ens.NumGroup
		margins := make([]float32, nRows*k)
		if err := m.PredictBatchRowsMargin(rows, margins); err != nil {
			return err
		}
		for r := 0; r < nRows; r++ {
			out[r] = float32(argmax(margins[r*k : (r+1)*k]))
		}
		return nil
	}
	if err := m.PredictBatchRowsMargin(rows, out[:nRows*w]); err != nil {
		return err
	}
	m.applyTransform(out[:nRows*w])
	return nil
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
