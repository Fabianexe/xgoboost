package engine

import (
	"math"
	"math/bits"
)

// ---------------------------------------------------------------------------
// Batch evaluation (Batch-Tile SIMD QuickScorer).
//
// Rows are processed in blocks of BlockSize samples. Each block is transposed
// into a feature-major tile of 2*Fu rows (raw values and NaN->-Inf values):
//
//	tile[off2*BlockSize + sample]
//
// For one tree, all SIMD lanes evaluate the same node at the same time, each
// lane for a different sample. The feature values of a node are therefore a
// contiguous vector load, the threshold and mask are broadcasts:
//
//	gl  = tile[off2][s : s+V] < thr        (Float32s.Less -> Mask32s)
//	acc = acc AND (mask OR gl)             (Uint32s.Or / And)
//
// After all nodes, the exit leaf of sample s is TrailingZeros(acc[s]).
// ---------------------------------------------------------------------------

// BatchScratch holds the per-goroutine buffers for batch prediction.
type BatchScratch struct {
	tile   []float32
	scores []float32
	acc    []uint32
	gl     []uint32
}

// NewBatchScratch allocates scratch buffers for PredictBatch.
func (e *Ensemble) NewBatchScratch() *BatchScratch {
	s := e.BlockSize
	maxCat := 0
	for i := range e.Trees {
		maxCat = max(maxCat, len(e.Trees[i].CatBits))
	}
	return &BatchScratch{
		tile:   make([]float32, max(2*len(e.Used), 1)*s),
		scores: make([]float32, e.NumGroup*s),
		acc:    make([]uint32, max(e.MaxWords, 1)*e.Chunk),
		gl:     make([]uint32, max(maxCat, 1)*e.Chunk),
	}
}

// PredictBatch computes raw margins for n rows (row-major, stride NumFeature)
// and writes them to out[row*NumGroup + group].
func (e *Ensemble) PredictBatch(rows []float32, n int, out []float32, s *BatchScratch) {
	if e.IsLinear {
		e.EvalBatchBlock(rows, 0, n, 0, 0, nil, 0, false, false, out, s)
		return
	}
	F, K, S := e.NumFeature, e.NumGroup, e.BlockSize
	V := e.Lanes
	for start := 0; start < n; start += S {
		ns := min(S, n-start)
		nvec := (ns + V - 1) / V
		npad := nvec * V
		e.fillTile(rows[start*F:], ns, npad, s.tile)
		e.evalBlock(ns, npad, nvec, 0, len(e.Trees), nil, out[start*K:(start+ns)*K], false, s)
	}
}

// PredictBatchRows computes raw margins for a slice of row slices (rows[r][f])
// and writes them to out[row*NumGroup + group].
func (e *Ensemble) PredictBatchRows(rows [][]float32, out []float32, s *BatchScratch) {
	n := len(rows)
	if e.IsLinear {
		e.EvalBatchRowsBlock(rows, 0, n, 0, 0, nil, 0, false, false, out, s)
		return
	}
	K, S := e.NumGroup, e.BlockSize
	V := e.Lanes
	for start := 0; start < n; start += S {
		ns := min(S, n-start)
		nvec := (ns + V - 1) / V
		npad := nvec * V
		e.fillTileRows(rows[start:start+ns], ns, npad, s.tile)
		e.evalBlock(ns, npad, nvec, 0, len(e.Trees), nil, out[start*K:(start+ns)*K], false, s)
	}
}

// EvalBatchBlock evaluates rows[start : start+ns] across trees [treeStart, treeEnd)
// with optional per-row baseMargin and custom missing sentinel.
// When argmaxOnly is true, writes the argmax group index per row to out[start:start+ns]
// without allocating an intermediate margin buffer.
func (e *Ensemble) EvalBatchBlock(rows []float32, start, ns, treeStart, treeEnd int, baseMargin []float32, missing float32, useMissing, argmaxOnly bool, out []float32, s *BatchScratch) {
	F, K := e.NumFeature, e.NumGroup
	if e.IsLinear {
		for j := 0; j < ns; j++ {
			r := start + j
			var bm []float32
			if baseMargin != nil {
				bm = baseMargin[r*K : (r+1)*K]
			}
			if argmaxOnly {
				e.PredictRowLinear(rows[r*F:(r+1)*F], s.scores[:K], bm, missing, useMissing)
				out[r] = float32(argmaxSlice(s.scores[:K]))
			} else {
				e.PredictRowLinear(rows[r*F:(r+1)*F], out[r*K:(r+1)*K], bm, missing, useMissing)
			}
		}
		return
	}
	V := e.Lanes
	nvec := (ns + V - 1) / V
	npad := nvec * V
	e.fillTileWithMissing(rows[start*F:], ns, npad, missing, useMissing, s.tile)
	var bmBlock []float32
	if baseMargin != nil {
		bmBlock = baseMargin[start*K : (start+ns)*K]
	}
	if argmaxOnly {
		e.evalBlock(ns, npad, nvec, treeStart, treeEnd, bmBlock, out[start:start+ns], true, s)
	} else {
		e.evalBlock(ns, npad, nvec, treeStart, treeEnd, bmBlock, out[start*K:(start+ns)*K], false, s)
	}
}

// EvalBatchRowsBlock evaluates row slices rows[start : start+ns] across trees
// [treeStart, treeEnd) with optional per-row baseMargin and custom missing sentinel.
// When argmaxOnly is true, writes the argmax group index per row to out[start:start+ns].
func (e *Ensemble) EvalBatchRowsBlock(rows [][]float32, start, ns, treeStart, treeEnd int, baseMargin []float32, missing float32, useMissing, argmaxOnly bool, out []float32, s *BatchScratch) {
	K := e.NumGroup
	if e.IsLinear {
		for j := 0; j < ns; j++ {
			r := start + j
			var bm []float32
			if baseMargin != nil {
				bm = baseMargin[r*K : (r+1)*K]
			}
			if argmaxOnly {
				e.PredictRowLinear(rows[r], s.scores[:K], bm, missing, useMissing)
				out[r] = float32(argmaxSlice(s.scores[:K]))
			} else {
				e.PredictRowLinear(rows[r], out[r*K:(r+1)*K], bm, missing, useMissing)
			}
		}
		return
	}
	V := e.Lanes
	nvec := (ns + V - 1) / V
	npad := nvec * V
	e.fillTileRowsWithMissing(rows[start:start+ns], ns, npad, missing, useMissing, s.tile)
	var bmBlock []float32
	if baseMargin != nil {
		bmBlock = baseMargin[start*K : (start+ns)*K]
	}
	if argmaxOnly {
		e.evalBlock(ns, npad, nvec, treeStart, treeEnd, bmBlock, out[start:start+ns], true, s)
	} else {
		e.evalBlock(ns, npad, nvec, treeStart, treeEnd, bmBlock, out[start*K:(start+ns)*K], false, s)
	}
}

func argmaxSlice(s []float32) int {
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

func (e *Ensemble) evalBlock(ns, npad, nvec, treeStart, treeEnd int, baseMargin, o []float32, argmaxOnly bool, s *BatchScratch) {
	K, S := e.NumGroup, e.BlockSize
	V := e.Lanes
	if baseMargin != nil {
		for g := 0; g < K; g++ {
			sc := s.scores[g*S : g*S+npad]
			for j := 0; j < ns; j++ {
				sc[j] = baseMargin[j*K+g]
			}
			for j := ns; j < npad; j++ {
				sc[j] = 0
			}
		}
	} else {
		for g := 0; g < K; g++ {
			sc := s.scores[g*S : g*S+npad]
			base := e.Base[g]
			for j := range sc {
				sc[j] = base
			}
		}
	}
	for ti := treeStart; ti < treeEnd; ti++ {
		t := &e.Trees[ti]
		sc := s.scores[t.Group*S : t.Group*S+S]
		for v := 0; v < nvec; {
			nv := 1
			if nvec-v >= 4 {
				nv = 4
			}
			e.evalChunk(t, s, v*V, nv, sc)
			v += nv
		}
	}
	if argmaxOnly {
		for j := 0; j < ns; j++ {
			bestIdx := 0
			bestVal := s.scores[j]
			for g := 1; g < K; g++ {
				if v := s.scores[g*S+j]; v > bestVal {
					bestVal = v
					bestIdx = g
				}
			}
			o[j] = float32(bestIdx)
		}
		return
	}
	for g := 0; g < K; g++ {
		sc := s.scores[g*S : g*S+ns]
		for j, x := range sc {
			o[j*K+g] = x
		}
	}
}

// EvalLeafBatchBlock evaluates PrimaryTrees[rawStart:rawEnd] for rows[start:start+ns]
// and writes the reached XGBoost leaf node IDs into out[(start+j)*stride + (i-rawStart)].
func (e *Ensemble) EvalLeafBatchBlock(rows []float32, start, ns, rawStart, rawEnd int, missing float32, useMissing bool, out []int32, s *BatchScratch) {
	F := e.NumFeature
	V := e.Lanes
	nvec := (ns + V - 1) / V
	npad := nvec * V
	e.fillTileWithMissing(rows[start*F:], ns, npad, missing, useMissing, s.tile)
	stride := rawEnd - rawStart
	outBlock := out[start*stride : (start+ns)*stride]
	e.evalLeafBlock(ns, nvec, rawStart, rawEnd, outBlock, s)
}

// EvalLeafBatchRowsBlock evaluates PrimaryTrees[rawStart:rawEnd] for row slices
// rows[start:start+ns] and writes leaf node IDs into out[(start+j)*stride + (i-rawStart)].
func (e *Ensemble) EvalLeafBatchRowsBlock(rows [][]float32, start, ns, rawStart, rawEnd int, missing float32, useMissing bool, out []int32, s *BatchScratch) {
	V := e.Lanes
	nvec := (ns + V - 1) / V
	npad := nvec * V
	e.fillTileRowsWithMissing(rows[start:start+ns], ns, npad, missing, useMissing, s.tile)
	stride := rawEnd - rawStart
	outBlock := out[start*stride : (start+ns)*stride]
	e.evalLeafBlock(ns, nvec, rawStart, rawEnd, outBlock, s)
}

func (e *Ensemble) evalLeafBlock(ns, nvec, rawStart, rawEnd int, outBlock []int32, s *BatchScratch) {
	V := e.Lanes
	stride := rawEnd - rawStart
	for i := rawStart; i < rawEnd; i++ {
		t := &e.Trees[e.PrimaryTrees[i]]
		treeCol := i - rawStart
		for v := 0; v < nvec; {
			nv := 1
			if nvec-v >= 4 {
				nv = 4
			}
			c := v * V
			valid := min(nv*V, ns-c)
			e.evalLeafChunk(t, s, c, nv, valid, outBlock[c*stride+treeCol:], stride)
			v += nv
		}
	}
}

// fillTile transposes ns rows into the doubled, feature-major tile.
func (e *Ensemble) fillTile(rows []float32, ns, npad int, tile []float32) {
	F, S, fu := e.NumFeature, e.BlockSize, len(e.Used)
	rows = rows[:ns*F]
	for c, f := range e.Used {
		raw := tile[c*S : c*S+npad]
		col := int(f)
		for j := 0; j < ns; j++ {
			raw[j] = rows[j*F+col]
		}
		for j := ns; j < npad; j++ {
			raw[j] = 0
		}
		nanToNegInf(tile[(fu+c)*S:(fu+c)*S+npad], raw)
	}
}

func (e *Ensemble) fillTileWithMissing(rows []float32, ns, npad int, missing float32, useMissing bool, tile []float32) {
	if !useMissing || math.IsNaN(float64(missing)) {
		e.fillTile(rows, ns, npad, tile)
		return
	}
	F, S, fu := e.NumFeature, e.BlockSize, len(e.Used)
	rows = rows[:ns*F]
	nan := float32(math.NaN())
	for c, f := range e.Used {
		raw := tile[c*S : c*S+npad]
		col := int(f)
		for j := 0; j < ns; j++ {
			v := rows[j*F+col]
			if v == missing {
				v = nan
			}
			raw[j] = v
		}
		for j := ns; j < npad; j++ {
			raw[j] = 0
		}
		nanToNegInf(tile[(fu+c)*S:(fu+c)*S+npad], raw)
	}
}

// fillTileRows transposes ns row slices into the doubled, feature-major tile.
func (e *Ensemble) fillTileRows(rows [][]float32, ns, npad int, tile []float32) {
	S, fu := e.BlockSize, len(e.Used)
	for c, f := range e.Used {
		raw := tile[c*S : c*S+npad]
		col := int(f)
		for j, row := range rows {
			raw[j] = row[col]
		}
		for j := ns; j < npad; j++ {
			raw[j] = 0
		}
		nanToNegInf(tile[(fu+c)*S:(fu+c)*S+npad], raw)
	}
}

func (e *Ensemble) fillTileRowsWithMissing(rows [][]float32, ns, npad int, missing float32, useMissing bool, tile []float32) {
	if !useMissing || math.IsNaN(float64(missing)) {
		e.fillTileRows(rows, ns, npad, tile)
		return
	}
	S, fu := e.BlockSize, len(e.Used)
	nan := float32(math.NaN())
	for c, f := range e.Used {
		raw := tile[c*S : c*S+npad]
		col := int(f)
		for j, row := range rows {
			v := row[col]
			if v == missing {
				v = nan
			}
			raw[j] = v
		}
		for j := ns; j < npad; j++ {
			raw[j] = 0
		}
		nanToNegInf(tile[(fu+c)*S:(fu+c)*S+npad], raw)
	}
}

// evalChunk evaluates tree t for the samples [c, c+nv*Lanes) of the current
// tile and adds the leaf values to sc.
func (e *Ensemble) evalChunk(t *Tree, s *BatchScratch, c, nv int, sc []float32) {
	cnt := nv * e.Lanes
	acc := s.acc
	switch {
	case len(t.CatBits) == 0 && t.Words == 1:
		kernelW1(t.TileOff, t.Thr, t.Dense, s.tile, c, nv, acc)
		lv := t.Leaves
		sc = sc[c : c+cnt]
		for j := range sc {
			sc[j] += lv[bits.TrailingZeros32(acc[j])&31]
		}
	case len(t.CatBits) == 0 && len(t.TopExit) > 0:
		// Hybrid Top-4 SIMD QuickScorer + Subtree Walk for trees with > 32 leaves.
		kernelW1(t.TopTileOff, t.TopThr, t.TopMask, s.tile, c, nv, acc)
		lv := t.Leaves
		exits := t.TopExit
		nodes := t.Nodes
		bs := int32(e.BlockSize)
		tile := s.tile
		sc = sc[c : c+cnt]
		for j := range sc {
			n := exits[bits.TrailingZeros32(acc[j])&31]
			col := int32(c + j)
			for {
				nd := &nodes[n]
				if nd.Left < 0 {
					sc[j] += lv[^nd.Left]
					break
				}
				var r int32
				if !(tile[nd.Off2*bs+col] < nd.Thr) {
					r = 1
				}
				n = nd.Left + r
			}
		}
	default:
		if len(t.CatBits) > 0 {
			e.catGL(t, s, c, cnt)
		}
		for v := 0; v < nv; v++ {
			kernelWN(t, s.tile, c+v*e.Lanes, acc[v*e.Lanes:], s.gl[v*e.Lanes:], e.Chunk)
		}
		ch := e.Chunk
		for j := 0; j < cnt; j++ {
			w := 0
			for w < t.Words-1 && acc[w*ch+j] == 0 {
				w++
			}
			sc[c+j] += t.Leaves[min(w*WordBits+bits.TrailingZeros32(acc[w*ch+j]), t.NumLeaves-1)]
		}
	}
}

func (e *Ensemble) evalLeafChunk(t *Tree, s *BatchScratch, c, nv, valid int, out []int32, stride int) {
	cnt := nv * e.Lanes
	acc := s.acc
	nodeIDs := t.LeafNodeIDs
	switch {
	case len(t.CatBits) == 0 && t.Words == 1:
		kernelW1(t.TileOff, t.Thr, t.Dense, s.tile, c, nv, acc)
		for j := 0; j < valid; j++ {
			out[j*stride] = nodeIDs[bits.TrailingZeros32(acc[j])&31]
		}
	case len(t.CatBits) == 0 && len(t.TopExit) > 0:
		kernelW1(t.TopTileOff, t.TopThr, t.TopMask, s.tile, c, nv, acc)
		exits := t.TopExit
		nodes := t.Nodes
		bs := int32(e.BlockSize)
		tile := s.tile
		for j := 0; j < valid; j++ {
			n := exits[bits.TrailingZeros32(acc[j])&31]
			col := int32(c + j)
			for {
				nd := &nodes[n]
				if nd.Left < 0 {
					out[j*stride] = nodeIDs[^nd.Left]
					break
				}
				var r int32
				if !(tile[nd.Off2*bs+col] < nd.Thr) {
					r = 1
				}
				n = nd.Left + r
			}
		}
	default:
		if len(t.CatBits) > 0 {
			e.catGL(t, s, c, cnt)
		}
		for v := 0; v < nv; v++ {
			kernelWN(t, s.tile, c+v*e.Lanes, acc[v*e.Lanes:], s.gl[v*e.Lanes:], e.Chunk)
		}
		ch := e.Chunk
		for j := 0; j < valid; j++ {
			w := 0
			for w < t.Words-1 && acc[w*ch+j] == 0 {
				w++
			}
			out[j*stride] = nodeIDs[min(w*WordBits+bits.TrailingZeros32(acc[w*ch+j]), t.NumLeaves-1)]
		}
	}
}

// catGL evaluates the categorical nodes of t for cnt samples starting at c and
// stores all-ones (left) or zero (right) into s.gl[k*Chunk + j].
func (e *Ensemble) catGL(t *Tree, s *BatchScratch, c, cnt int) {
	S := e.BlockSize
	for k := range t.CatBits {
		x := s.tile[int(t.CatRaw[k])*S+c : int(t.CatRaw[k])*S+c+cnt]
		gl := s.gl[k*e.Chunk : k*e.Chunk+cnt]
		bitsK, dl := t.CatBits[k], t.CatDL[k]
		for j, v := range x {
			left := dl
			if v == v {
				left = catGoesLeft(bitsK, v)
			}
			gl[j] = 0
			if left {
				gl[j] = ^uint32(0)
			}
		}
	}
}
