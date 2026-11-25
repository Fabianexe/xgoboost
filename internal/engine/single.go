package engine

import (
	"math/bits"
	"sort"
)

// ---------------------------------------------------------------------------
// Single-row evaluation.
//
// Strategies implemented:
//
//  1. Stripe (default): Top-2 SIMD tree-striping evaluates the top 2 levels of
//     V trees simultaneously in one SIMD register, then walks any remaining
//     levels branchlessly in Nodes.
//
//  2. Traverse: branch-free root-to-leaf walk on the breadth-first layout.
//     The child selection `next = left + !(x < thr)` compiles to a
//     conditional-set instead of a branch, so there are no mispredictions.
//
//  3. QuickScorer (feature-major): all numerical nodes of the ensemble are
//     grouped by feature and sorted by threshold. For a value x, exactly the
//     nodes with threshold <= x evaluate to "false" (go right); they form a
//     prefix of the sorted list, found by binary search. Only those nodes
//     apply their masks.
//
//  4. Linear: dot-product evaluation for gblinear boosters.
// ---------------------------------------------------------------------------

type qsEntry struct {
	acc  int32  // word index in the accumulator
	mask uint32 // mask to AND
}

type qsCat struct {
	raw  int32 // compact feature index
	bits []uint32
	dl   bool
	s, e int32 // entries in catEnt
}

type qsIndex struct {
	start   []int32 // per compact feature: entries [start[c], start[c+1])
	thr     []float32
	ent     []qsEntry
	dl      []bool
	cats    []qsCat
	catEnt  []qsEntry
	accBase []int32 // per tree
	accLen  int
}

func (e *Ensemble) buildQS() {
	fu := len(e.Used)
	q := &e.qs
	type rec struct {
		feat int32
		thr  float32
		dl   bool
		ent  qsEntry
	}
	var recs []rec
	q.accBase = make([]int32, len(e.Trees))
	acc := int32(0)
	for ti := range e.Trees {
		t := &e.Trees[ti]
		q.accBase[ti] = acc
		for i := range t.Off2 {
			lo, cnt, off := int32(t.MaskLo[i]), int(t.MaskCnt[i]), t.MaskOff[i]
			if c := t.Cat[i]; c >= 0 {
				qc := qsCat{raw: t.CatRaw[c], bits: t.CatBits[c], dl: t.CatDL[c], s: int32(len(q.catEnt))}
				for k := 0; k < cnt; k++ {
					q.catEnt = append(q.catEnt, qsEntry{acc + lo + int32(k), t.Masks[off+int32(k)]})
				}
				qc.e = int32(len(q.catEnt))
				q.cats = append(q.cats, qc)
				continue
			}
			feat, dl := t.Off2[i], false
			if int(feat) >= fu {
				feat, dl = feat-int32(fu), true
			}
			for k := 0; k < cnt; k++ {
				recs = append(recs, rec{feat, t.Thr[i], dl, qsEntry{acc + lo + int32(k), t.Masks[off+int32(k)]}})
			}
		}
		acc += int32(t.Words)
	}
	q.accLen = int(acc)
	sort.SliceStable(recs, func(i, j int) bool {
		if recs[i].feat != recs[j].feat {
			return recs[i].feat < recs[j].feat
		}
		return recs[i].thr < recs[j].thr
	})
	q.start = make([]int32, fu+1)
	q.thr = make([]float32, len(recs))
	q.ent = make([]qsEntry, len(recs))
	q.dl = make([]bool, len(recs))
	for i, r := range recs {
		q.thr[i], q.ent[i], q.dl[i] = r.thr, r.ent, r.dl
		q.start[r.feat+1]++
	}
	for c := 0; c < fu; c++ {
		q.start[c+1] += q.start[c]
	}
}

// AccLen is the accumulator size needed by PredictRowQS.
func (e *Ensemble) AccLen() int { return e.qs.accLen }

// PredictRowTraverse adds the raw margins of one row to out (len NumGroup),
// which is initialised with the base margins. x2 is scratch of len 2*Fu.
func (e *Ensemble) PredictRowTraverse(row, out, x2 []float32) {
	if e.IsLinear {
		e.PredictRowLinear(row, out, nil, 0, false)
		return
	}
	e.expand(row, x2)
	copy(out, e.Base)
	for i := range e.Trees {
		t := &e.Trees[i]
		out[t.Group] += t.Leaves[t.traverse(x2)]
	}
}

type treeStripeW1 struct {
	steps int
	off2  []int32   // len = steps * Lanes
	thr   []float32 // len = steps * Lanes
	mask  []uint32  // len = steps * Lanes
	exits []int32   // len = Lanes * 4 (BFS node index in tree.Nodes)
	trees []int32   // tree indices in e.Trees (len <= Lanes)
}

func (e *Ensemble) buildStripes() {
	v := e.Lanes
	type top2 struct {
		treeIdx int32
		off2    []int32
		thr     []float32
		mask    []uint32
		exits   [4]int32
	}
	var cands []top2
	for i := range e.Trees {
		t := &e.Trees[i]
		if len(t.CatBits) != 0 || len(e.Used) == 0 {
			e.stripeFallback = append(e.stripeFallback, int32(i))
			continue
		}
		var tp top2
		tp.treeIdx = int32(i)
		exits := tp.exits[:0]
		var walk func(n int32, depth int)
		walk = func(n int32, depth int) {
			nd := &t.Nodes[n]
			if nd.Left < 0 || depth == 2 {
				exits = append(exits, n)
				return
			}
			idx := len(tp.off2)
			tp.off2 = append(tp.off2, nd.Off2)
			tp.thr = append(tp.thr, nd.Thr)
			tp.mask = append(tp.mask, 0)
			lo := len(exits)
			walk(nd.Left, depth+1)
			hi := len(exits)
			tp.mask[idx] = wordMask(lo, hi, 0)
			walk(nd.Left+1, depth+1)
		}
		walk(0, 0)
		cands = append(cands, tp)
	}
	for s := 0; s < len(cands); s += v {
		grp := cands[s:min(s+v, len(cands))]
		steps := 0
		for _, c := range grp {
			steps = max(steps, len(c.off2))
		}
		st := treeStripeW1{
			steps: steps,
			off2:  make([]int32, steps*v),
			thr:   make([]float32, steps*v),
			mask:  make([]uint32, steps*v),
			exits: make([]int32, v*4),
			trees: make([]int32, len(grp)),
		}
		for i := range st.mask {
			st.mask[i] = ^uint32(0)
		}
		for lane, c := range grp {
			st.trees[lane] = c.treeIdx
			copy(st.exits[lane*4:lane*4+4], c.exits[:])
			for step := 0; step < len(c.off2); step++ {
				idx := step*v + lane
				st.off2[idx] = c.off2[step]
				st.thr[idx] = c.thr[step]
				st.mask[idx] = c.mask[step]
			}
		}
		e.stripes = append(e.stripes, st)
	}
}

// PredictRowStripe evaluates a single row using Top-2 SIMD tree-striping across
// V trees in parallel (resolving the top 2 levels of V trees branchlessly via
// SIMD QuickScorer, then walking any remaining levels in Nodes).
func (e *Ensemble) PredictRowStripe(row, out, x2 []float32) {
	if e.IsLinear {
		e.PredictRowLinear(row, out, nil, 0, false)
		return
	}
	e.expand(row, x2)
	copy(out, e.Base)
	e.evalStripesAndFallback(x2, out)
}

func (e *Ensemble) evalStripesAndFallback(x2, out []float32) {
	var stackAcc [16]uint32
	var accBuf []uint32
	if e.Lanes <= len(stackAcc) {
		accBuf = stackAcc[:e.Lanes]
	} else {
		accBuf = make([]uint32, e.Lanes)
	}
	for si := range e.stripes {
		st := &e.stripes[si]
		evalStripeW1(st.off2, st.thr, st.mask, x2, st.steps, accBuf)
		for lane, ti := range st.trees {
			t := &e.Trees[ti]
			nodes := t.Nodes
			n := st.exits[lane*4+bits.TrailingZeros32(accBuf[lane])&3]
			for {
				nd := &nodes[n]
				if nd.Left < 0 {
					out[t.Group] += t.Leaves[^nd.Left]
					break
				}
				var r int32
				if !(x2[nd.Off2] < nd.Thr) {
					r = 1
				}
				n = nd.Left + r
			}
		}
	}
	for _, ti := range e.stripeFallback {
		t := &e.Trees[ti]
		out[t.Group] += t.Leaves[t.traverse(x2)]
	}
}

// PredictRowLinear evaluates a gblinear model for one row into out.
func (e *Ensemble) PredictRowLinear(row, out, baseMargin []float32, missing float32, useMissing bool) {
	k := e.NumGroup
	fCount := e.NumFeature
	if len(baseMargin) == k {
		copy(out, baseMargin)
	} else {
		copy(out, e.Base)
	}
	biasOff := fCount * k
	for g := 0; g < k; g++ {
		out[g] += e.LinearWeights[biasOff+g]
	}
	for f := 0; f < fCount; f++ {
		v := row[f]
		if v != v || (useMissing && v == missing) {
			continue
		}
		wOff := f * k
		for g := 0; g < k; g++ {
			out[g] += v * e.LinearWeights[wOff+g]
		}
	}
}

// PredictRowRange evaluates trees [treeStart, treeEnd) for one row with optional
// per-row baseMargin and custom missing sentinel.
func (e *Ensemble) PredictRowRange(row, out, x2 []float32, treeStart, treeEnd int, baseMargin []float32, missing float32, useMissing bool) {
	if e.IsLinear {
		e.PredictRowLinear(row, out, baseMargin, missing, useMissing)
		return
	}
	e.expandWithMissing(row, x2, missing, useMissing)
	if len(baseMargin) == e.NumGroup {
		copy(out, baseMargin)
	} else {
		copy(out, e.Base)
	}
	if treeStart == 0 && treeEnd == len(e.Trees) && len(e.stripes) > 0 {
		e.evalStripesAndFallback(x2, out)
		return
	}
	for ti := treeStart; ti < treeEnd; ti++ {
		t := &e.Trees[ti]
		out[t.Group] += t.Leaves[t.traverse(x2)]
	}
}

// PredictLeafRow evaluates trees PrimaryTrees[rawTreeStart:rawTreeEnd] for one row
// and writes the reached XGBoost leaf node IDs into out.
func (e *Ensemble) PredictLeafRow(row []float32, out []int32, x2 []float32, rawTreeStart, rawTreeEnd int, missing float32, useMissing bool) {
	e.expandWithMissing(row, x2, missing, useMissing)
	for i := rawTreeStart; i < rawTreeEnd; i++ {
		ti := e.PrimaryTrees[i]
		t := &e.Trees[ti]
		out[i-rawTreeStart] = t.LeafNodeIDs[t.traverse(x2)]
	}
}

func (t *Tree) traverse(x2 []float32) int32 {
	nodes := t.Nodes
	n := int32(0)
	for {
		nd := &nodes[n]
		if nd.Left < 0 {
			return ^nd.Left
		}
		var r int32
		if nd.Cat >= 0 {
			r = t.catRight(nd.Cat, x2)
		} else if !(x2[nd.Off2] < nd.Thr) {
			r = 1
		}
		n = nd.Left + r
	}
}

func (t *Tree) catRight(c int32, x2 []float32) int32 {
	x := x2[t.CatRaw[c]]
	if x != x {
		if t.CatDL[c] {
			return 0
		}
		return 1
	}
	if catGoesLeft(t.CatBits[c], x) {
		return 0
	}
	return 1
}

// PredictRowQS computes the raw margins of one row with the feature-major
// QuickScorer. acc is scratch of len AccLen().
func (e *Ensemble) PredictRowQS(row, out []float32, acc []uint32) {
	if e.IsLinear {
		e.PredictRowLinear(row, out, nil, 0, false)
		return
	}
	q := &e.qs
	acc = acc[:q.accLen]
	for i := range acc {
		acc[i] = ^uint32(0)
	}
	thr, ent := q.thr, q.ent
	for c, f := range e.Used {
		x := row[f]
		s, en := int(q.start[c]), int(q.start[c+1])
		if x != x {
			for i := s; i < en; i++ {
				if !q.dl[i] {
					acc[ent[i].acc] &= ent[i].mask
				}
			}
			continue
		}
		// Number of thresholds <= x (all of them send x to the right).
		lo, hi := s, en
		for lo < hi {
			m := int(uint(lo+hi) >> 1)
			if thr[m] <= x {
				lo = m + 1
			} else {
				hi = m
			}
		}
		for _, en := range ent[s:lo] {
			acc[en.acc] &= en.mask
		}
	}
	for i := range q.cats {
		qc := &q.cats[i]
		x := row[e.Used[qc.raw]]
		var left bool
		if x != x {
			left = qc.dl
		} else {
			left = catGoesLeft(qc.bits, x)
		}
		if !left {
			for _, en := range q.catEnt[qc.s:qc.e] {
				acc[en.acc] &= en.mask
			}
		}
	}
	copy(out, e.Base)
	for ti := range e.Trees {
		t := &e.Trees[ti]
		b := int(q.accBase[ti])
		w := 0
		for acc[b+w] == 0 {
			w++
		}
		out[t.Group] += t.Leaves[w*WordBits+bits.TrailingZeros32(acc[b+w])]
	}
}
