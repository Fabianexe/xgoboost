package engine

import (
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
		acc:    make([]uint32, max(e.MaxWords, 2)*e.Chunk),
		gl:     make([]uint32, max(maxCat, 1)*e.Chunk),
	}
}

// PredictBatch computes raw margins for n rows (row-major, stride NumFeature)
// and writes them to out[row*NumGroup + group].
func (e *Ensemble) PredictBatch(rows []float32, n int, out []float32, s *BatchScratch) {
	F, K, S := e.NumFeature, e.NumGroup, e.BlockSize
	V := e.Lanes
	for start := 0; start < n; start += S {
		ns := min(S, n-start)
		nvec := (ns + V - 1) / V
		npad := nvec * V
		e.fillTile(rows[start*F:], ns, npad, s.tile)
		e.evalBlock(ns, npad, nvec, out[start*K:(start+ns)*K], s)
	}
}

// PredictBatchRows computes raw margins for a slice of row slices (rows[r][f])
// and writes them to out[row*NumGroup + group].
func (e *Ensemble) PredictBatchRows(rows [][]float32, out []float32, s *BatchScratch) {
	n := len(rows)
	K, S := e.NumGroup, e.BlockSize
	V := e.Lanes
	for start := 0; start < n; start += S {
		ns := min(S, n-start)
		nvec := (ns + V - 1) / V
		npad := nvec * V
		e.fillTileRows(rows[start:start+ns], ns, npad, s.tile)
		e.evalBlock(ns, npad, nvec, out[start*K:(start+ns)*K], s)
	}
}

func (e *Ensemble) evalBlock(ns, npad, nvec int, o []float32, s *BatchScratch) {
	K, S := e.NumGroup, e.BlockSize
	V := e.Lanes
	for g := 0; g < K; g++ {
		sc := s.scores[g*S : g*S+npad]
		base := e.Base[g]
		for j := range sc {
			sc[j] = base
		}
	}
	for ti := range e.Trees {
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
	for g := 0; g < K; g++ {
		sc := s.scores[g*S : g*S+ns]
		for j, x := range sc {
			o[j*K+g] = x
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
		// Hybrid Top-5 SIMD QuickScorer + Subtree Walk for trees with > 32 leaves.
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
	case len(t.CatBits) == 0 && t.Words == 2:
		kernelW2(t, s.tile, c, nv, acc, e.Chunk)
		lv := t.Leaves
		sc = sc[c : c+cnt]
		hi := acc[e.Chunk:]
		for j := range sc {
			lo := uint64(acc[j]) | uint64(hi[j])<<32
			sc[j] += lv[bits.TrailingZeros64(lo)&63]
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
