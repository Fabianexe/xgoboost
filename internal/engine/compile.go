// Package engine contains the compiled, inference-optimised representation of
// an XGBoost tree ensemble and the (SIMD) evaluation kernels.
//
// # Representation
//
// Every tree is compiled into a QuickScorer representation:
//
//   - leaves are numbered 0..L-1 in left-to-right (in-order) order,
//   - every internal node u stores a bit mask that clears exactly the leaves of
//     its left subtree. Bit vectors consist of W = ceil(L/32) 32-bit words; a
//     node only stores the words its left subtree overlaps.
//
// Evaluating a tree means AND-ing the masks of all nodes whose test is false
// (the sample goes right). The exit leaf is the lowest set bit of the result.
//
// # Missing values
//
// Inputs are expanded into a "doubled" feature vector of length 2*Fu (Fu =
// number of features used by the model): position c holds the raw value of
// feature c, position Fu+c holds the same value with NaN replaced by -Inf.
// A numerical node with default_left=true reads from the second half, so that
// NaN < threshold becomes -Inf < threshold = true (left). A node with
// default_left=false reads the raw value, where NaN < threshold is false
// (right). Missing values therefore cost no extra instruction in the kernels.
package engine

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

// WordBits is the number of leaves covered by one bit-vector word.
const WordBits = 32

// RawTree is the input format of the compiler (XGBoost node numbering).
type RawTree struct {
	Left, Right []int32
	Feature     []int32
	Cond        []float32 // threshold or leaf value
	DefaultLeft []bool
	// CatSets[node] != nil marks a categorical split; it lists the categories
	// that go to the right child.
	CatSets [][]int64
}

// Tree is a compiled tree.
type Tree struct {
	Group       int
	NumLeaves   int
	Words       int       // number of 32-bit words of the leaf bit vector
	Leaves      []float32 // leaf values in in-order (bit) order
	LeafNodeIDs []int32   // original XGBoost node ID for each leaf in Leaves

	// Internal nodes in pre-order.
	Off2 []int32   // index into the doubled feature vector
	Thr  []float32 // thresholds
	Cat  []int32   // -1 for numerical nodes, otherwise index into CatBits/CatDL
	// TileOff[i] = Off2[i] * blockSize (row offset inside a batch tile).
	TileOff []int32

	// Dense masks for trees with Words == 1: Dense[i].
	Dense []uint32

	// Top-4 subtree QuickScorer for deep numerical trees (Words >= 2):
	// resolves the top <= 4 levels (<= 16 exit edges) via single-word SIMD
	// QuickScorer and then continues from TopExit[edge] in Nodes.
	TopTileOff []int32
	TopThr     []float32
	TopMask    []uint32
	TopExit    []int32 // node index in Nodes (>= 0)
	topOff2    []int32

	// Ranged masks (all trees): node i touches words MaskLo[i] ..
	// MaskLo[i]+MaskCnt[i]-1 whose masks are Masks[MaskOff[i]:].
	MaskLo  []uint16
	MaskCnt []uint16
	MaskOff []int32
	Masks   []uint32

	// Categorical split data.
	CatBits [][]uint32 // bitset of categories going right
	CatDL   []bool     // default_left of categorical nodes
	CatRaw  []int32    // raw feature index (into doubled vector, first half)

	// Breadth-first traversal layout (right child = left child + 1).
	Nodes []TNode
}

// TNode is a node of the breadth-first traversal layout.
type TNode struct {
	Left int32   // index of the left child (right = Left+1); <0: leaf ^Left
	Off2 int32   // index into the doubled feature vector
	Thr  float32 // threshold
	Cat  int32   // -1 or categorical split id
}

// Ensemble is a compiled XGBoost model.
type Ensemble struct {
	NumFeature int       // stride of an input row
	NumGroup   int       // number of output groups (classes or targets)
	Base       []float32 // base margin per group
	Used       []int32   // compact feature index -> input feature index
	Trees      []Tree
	MaxWords   int

	IsLinear       bool
	LinearWeights  []float32 // length (NumFeature + 1) * NumGroup
	TreeIterIndptr []int     // boosting round -> index in Trees
	RawIterIndptr  []int     // boosting round -> index in PrimaryTrees
	PrimaryTrees   []int32   // physical tree index -> index in Trees

	// Batch configuration.
	Lanes     int // SIMD lanes (float32)
	Chunk     int // samples evaluated together by a kernel call (4*Lanes)
	BlockSize int // samples per batch tile (multiple of Chunk)

	qs             qsIndex
	stripes        []treeStripeW1
	stripeFallback []int32
}

// Compile compiles trees into an Ensemble. groups[i] is the output group of
// tree i, weights (may be nil) are per-tree multipliers (DART), base is the
// base margin per group (length 1 or numGroup).
func Compile(numFeature, numGroup int, trees []RawTree, groups []int, weights []float32, base []float32) (*Ensemble, error) {
	if numGroup < 1 {
		return nil, errors.New("engine: numGroup must be >= 1")
	}
	if len(groups) != len(trees) || (weights != nil && len(weights) != len(trees)) {
		return nil, errors.New("engine: groups/weights length mismatch")
	}
	if len(base) != 1 && len(base) != numGroup {
		return nil, fmt.Errorf("engine: base length %d does not match numGroup=%d", len(base), numGroup)
	}
	e := &Ensemble{NumFeature: numFeature, NumGroup: numGroup, Base: make([]float32, numGroup)}
	if len(base) == 1 {
		for g := range e.Base {
			e.Base[g] = base[0]
		}
	} else {
		copy(e.Base, base)
	}

	// Pass 1: validate trees and collect used features.
	compact := map[int32]int32{}
	var order []int32
	for ti := range trees {
		t := &trees[ti]
		if err := validate(t, numFeature); err != nil {
			return nil, fmt.Errorf("engine: tree %d: %w", ti, err)
		}
		if groups[ti] < 0 || groups[ti] >= numGroup {
			return nil, fmt.Errorf("engine: tree %d: group %d out of range", ti, groups[ti])
		}
		for n := range t.Left {
			if t.Left[n] >= 0 {
				if _, ok := compact[t.Feature[n]]; !ok {
					compact[t.Feature[n]] = 0
					order = append(order, t.Feature[n])
				}
			}
		}
	}
	sort.Slice(order, func(i, j int) bool { return order[i] < order[j] })
	for i, f := range order {
		compact[f] = int32(i)
	}
	e.Used = order
	fu := int32(len(order))

	// Pass 2: compile all trees (preserving 1:1 indices for iteration_range and pred_leaf).
	for ti := range trees {
		w := float32(1)
		if weights != nil {
			w = weights[ti]
		}
		t := &trees[ti]
		ct := compileTree(t, w, compact, fu)
		ct.Group = groups[ti]
		e.MaxWords = max(e.MaxWords, ct.Words)
		e.Trees = append(e.Trees, ct)
	}
	e.configure(simdLanes())
	e.buildQS()
	e.buildStripes()
	return e, nil
}

// CompileLinear compiles a gblinear model into an Ensemble.
func CompileLinear(numFeature, numGroup int, weights []float32, base []float32) (*Ensemble, error) {
	if numGroup < 1 {
		return nil, errors.New("engine: numGroup must be >= 1")
	}
	if len(base) != 1 && len(base) != numGroup {
		return nil, fmt.Errorf("engine: base length %d does not match numGroup=%d", len(base), numGroup)
	}
	wantW := (numFeature + 1) * numGroup
	if len(weights) != wantW {
		return nil, fmt.Errorf("engine: linear weights length %d != %d", len(weights), wantW)
	}
	e := &Ensemble{
		NumFeature:    numFeature,
		NumGroup:      numGroup,
		Base:          make([]float32, numGroup),
		IsLinear:      true,
		LinearWeights: make([]float32, len(weights)),
	}
	if len(base) == 1 {
		for g := range e.Base {
			e.Base[g] = base[0]
		}
	} else {
		copy(e.Base, base)
	}
	copy(e.LinearWeights, weights)
	e.configure(simdLanes())
	return e, nil
}

// configure chooses the batch block size and precomputes tile offsets.
func (e *Ensemble) configure(lanes int) {
	e.Lanes = lanes
	e.Chunk = 4 * lanes
	// Keep the doubled tile around 64 KiB: 2*Fu rows of BlockSize float32.
	fu := max(len(e.Used), 1)
	chunks := (64 << 10) / (2 * fu * 4 * e.Chunk)
	chunks = min(max(chunks, 1), 16)
	e.BlockSize = chunks * e.Chunk
	for i := range e.Trees {
		t := &e.Trees[i]
		bs := int32(e.BlockSize)
		t.TileOff = scaleOffsets(t.Off2, bs)
		t.TopTileOff = scaleOffsets(t.topOff2, bs)
	}
}

func scaleOffsets(off2 []int32, bs int32) []int32 {
	if len(off2) == 0 {
		return nil
	}
	out := make([]int32, len(off2))
	for i, o := range off2 {
		out[i] = o * bs
	}
	return out
}

func validate(t *RawTree, numFeature int) error {
	n := len(t.Left)
	if n == 0 {
		return errors.New("empty tree")
	}
	if len(t.Right) != n || len(t.Feature) != n || len(t.Cond) != n || len(t.DefaultLeft) != n {
		return errors.New("inconsistent node arrays")
	}
	if t.CatSets != nil && len(t.CatSets) != n {
		return errors.New("inconsistent categorical arrays")
	}
	seen := make([]bool, n)
	stack := []int32{0}
	for len(stack) > 0 {
		u := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[u] {
			return fmt.Errorf("node %d reachable twice (not a tree)", u)
		}
		seen[u] = true
		l, r := t.Left[u], t.Right[u]
		if l < 0 || r < 0 {
			if l != -1 || r != -1 {
				return fmt.Errorf("node %d has exactly one child", u)
			}
			if math.IsNaN(float64(t.Cond[u])) {
				return fmt.Errorf("leaf %d has NaN value", u)
			}
			continue
		}
		if int(l) >= n || int(r) >= n {
			return fmt.Errorf("node %d: child index out of range", u)
		}
		if t.Feature[u] < 0 || (numFeature > 0 && int(t.Feature[u]) >= numFeature) {
			return fmt.Errorf("node %d: feature index %d out of range (num_feature=%d)", u, t.Feature[u], numFeature)
		}
		if t.CatSets == nil || t.CatSets[u] == nil {
			if math.IsNaN(float64(t.Cond[u])) {
				return fmt.Errorf("node %d has NaN threshold", u)
			}
		} else {
			for _, c := range t.CatSets[u] {
				if c < 0 || c > 1<<24 {
					return fmt.Errorf("node %d: category %d out of range", u, c)
				}
			}
		}
		stack = append(stack, r, l)
	}
	return nil
}

func isCat(t *RawTree, u int32) bool { return t.CatSets != nil && t.CatSets[u] != nil }

func compileTree(t *RawTree, weight float32, compact map[int32]int32, fu int32) Tree {
	n := len(t.Left)
	// In-order leaf numbering and left-subtree leaf ranges via iterative DFS.
	leafIdx := make([]int32, n)
	leftLo := make([]int32, n)
	leftHi := make([]int32, n)
	var preorder []int32
	var leaves []float32
	var leafNodeIDs []int32
	type frame struct {
		u     int32
		state uint8
	}
	stack := []frame{{0, 0}}
	for len(stack) > 0 {
		f := &stack[len(stack)-1]
		u := f.u
		if t.Left[u] < 0 {
			leafIdx[u] = int32(len(leaves))
			leaves = append(leaves, t.Cond[u]*weight)
			leafNodeIDs = append(leafNodeIDs, u)
			stack = stack[:len(stack)-1]
			continue
		}
		switch f.state {
		case 0:
			preorder = append(preorder, u)
			leftLo[u] = int32(len(leaves))
			f.state = 1
			stack = append(stack, frame{t.Left[u], 0})
		case 1:
			leftHi[u] = int32(len(leaves))
			f.state = 2
			stack = append(stack, frame{t.Right[u], 0})
		default:
			stack = stack[:len(stack)-1]
		}
	}

	ct := Tree{NumLeaves: len(leaves), Leaves: leaves, LeafNodeIDs: leafNodeIDs}
	ct.Words = (len(leaves) + WordBits - 1) / WordBits

	catID := make(map[int32]int32)
	addCat := func(u int32) int32 {
		if id, ok := catID[u]; ok {
			return id
		}
		var maxc int64 = -1
		for _, c := range t.CatSets[u] {
			maxc = max(maxc, c)
		}
		bits := make([]uint32, maxc/32+1)
		for _, c := range t.CatSets[u] {
			bits[c/32] |= 1 << (uint(c) % 32)
		}
		id := int32(len(ct.CatBits))
		ct.CatBits = append(ct.CatBits, bits)
		ct.CatDL = append(ct.CatDL, t.DefaultLeft[u])
		ct.CatRaw = append(ct.CatRaw, compact[t.Feature[u]])
		catID[u] = id
		return id
	}
	off2 := func(u int32) int32 {
		c := compact[t.Feature[u]]
		if !isCat(t, u) && t.DefaultLeft[u] {
			return c + fu
		}
		return c
	}

	for _, u := range preorder {
		ct.Off2 = append(ct.Off2, off2(u))
		ct.Thr = append(ct.Thr, t.Cond[u])
		if isCat(t, u) {
			ct.Cat = append(ct.Cat, addCat(u))
		} else {
			ct.Cat = append(ct.Cat, -1)
		}
		lo, hi := int(leftLo[u]), int(leftHi[u])
		wlo, whi := lo/WordBits, (hi-1)/WordBits
		ct.MaskLo = append(ct.MaskLo, uint16(wlo))
		ct.MaskCnt = append(ct.MaskCnt, uint16(whi-wlo+1))
		ct.MaskOff = append(ct.MaskOff, int32(len(ct.Masks)))
		for w := wlo; w <= whi; w++ {
			ct.Masks = append(ct.Masks, wordMask(lo, hi, w))
		}
		if ct.Words == 1 {
			ct.Dense = append(ct.Dense, wordMask(lo, hi, 0))
		}
	}

	// Breadth-first layout for traversal.
	pos := make([]int32, n) // raw node -> BFS position
	queue := []int32{0}
	next := int32(1)
	var bfs []int32
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		bfs = append(bfs, u)
		if t.Left[u] >= 0 {
			pos[t.Left[u]] = next
			pos[t.Right[u]] = next + 1
			next += 2
			queue = append(queue, t.Left[u], t.Right[u])
		}
	}
	ct.Nodes = make([]TNode, len(bfs))
	for i, u := range bfs {
		nd := &ct.Nodes[i]
		nd.Cat = -1
		if t.Left[u] < 0 {
			nd.Left = ^leafIdx[u]
			continue
		}
		nd.Left = pos[t.Left[u]]
		nd.Off2 = off2(u)
		nd.Thr = t.Cond[u]
		if isCat(t, u) {
			nd.Cat = addCat(u)
		}
	}

	if ct.Words >= 2 && len(ct.CatBits) == 0 {
		buildTopSubtree(&ct, t, pos, off2)
	}
	return ct
}

// buildTopSubtree compiles the top <= 4 levels of a deep tree into a 32-bit
// QuickScorer problem whose <= 16 exits point into ct.Nodes.
func buildTopSubtree(ct *Tree, t *RawTree, bfsPos []int32, off2 func(int32) int32) {
	const maxTopDepth = 4 // at most 2^4 = 16 exit edges (<= 15 internal nodes)
	var walk func(u int32, depth int)
	walk = func(u int32, depth int) {
		if t.Left[u] < 0 || depth == maxTopDepth {
			ct.TopExit = append(ct.TopExit, bfsPos[u])
			return
		}
		idx := len(ct.topOff2)
		ct.topOff2 = append(ct.topOff2, off2(u))
		ct.TopThr = append(ct.TopThr, t.Cond[u])
		ct.TopMask = append(ct.TopMask, 0)
		lo := len(ct.TopExit)
		walk(t.Left[u], depth+1)
		hi := len(ct.TopExit)
		ct.TopMask[idx] = wordMask(lo, hi, 0)
		walk(t.Right[u], depth+1)
	}
	walk(0, 0)
}

// wordMask returns word w of the mask that clears leaves [lo, hi).
func wordMask(lo, hi, w int) uint32 {
	a := max(lo, w*WordBits) - w*WordBits
	b := min(hi, (w+1)*WordBits) - w*WordBits
	if b <= a {
		return ^uint32(0)
	}
	r := ((uint64(1) << uint(b-a)) - 1) << uint(a)
	return ^uint32(r)
}

// catGoesLeft implements XGBoost's categorical decision for a non-missing
// value: categories contained in the set go right, everything else
// (including negative or out-of-range values) goes left.
func catGoesLeft(bits []uint32, x float32) bool {
	if !(x >= 0) || x >= float32(len(bits)*WordBits) {
		return true
	}
	p := uint32(x)
	return bits[p/WordBits]&(1<<(p%WordBits)) == 0
}

// expand writes the doubled feature vector of one row into x2 (len 2*Fu).
func (e *Ensemble) expand(row []float32, x2 []float32) {
	fu := len(e.Used)
	negInf := float32(math.Inf(-1))
	for c, f := range e.Used {
		v := row[f]
		x2[c] = v
		if v != v {
			v = negInf
		}
		x2[fu+c] = v
	}
}

// expandWithMissing writes the doubled feature vector of one row into x2,
// treating values equal to missing (when useMissing is true) identically to NaN.
func (e *Ensemble) expandWithMissing(row []float32, x2 []float32, missing float32, useMissing bool) {
	if !useMissing || math.IsNaN(float64(missing)) {
		e.expand(row, x2)
		return
	}
	fu := len(e.Used)
	negInf := float32(math.Inf(-1))
	nan := float32(math.NaN())
	for c, f := range e.Used {
		v := row[f]
		if v == missing {
			v = nan
		}
		x2[c] = v
		if v != v {
			v = negInf
		}
		x2[fu+c] = v
	}
}
