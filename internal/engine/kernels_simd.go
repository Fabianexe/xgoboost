//go:build goexperiment.simd

package engine

import (
	"math"
	"simd"
)

func simdLanes() int {
	return simd.VectorBitSize() / 32
}

// nanToNegInf copies src into dst, replacing NaN lanes with -Inf using a
// branchless SIMD self-equality check (NaN != NaN).
func nanToNegInf(dst, src []float32) {
	v := simd.VectorBitSize() / 32
	negInf := simd.BroadcastFloat32s(float32(math.Inf(-1)))
	for i := 0; i+v <= len(src); i += v {
		x := simd.LoadFloat32s(src[i:])
		x.IfElse(x.Equal(x), negInf).Store(dst[i:])
	}
}

// kernelW1 evaluates a single-word tree (<= 32 leaves) for nv SIMD vectors
// starting at sample offset c in the batch tile.
func kernelW1(tileOff []int32, thr []float32, dense []uint32, tile []float32, c, nv int, acc []uint32) {
	v := simd.VectorBitSize() / 32
	if nv == 4 {
		a0 := simd.BroadcastUint32s(^uint32(0))
		a1, a2, a3 := a0, a0, a0
		for i, off := range tileOff {
			base := int(off) + c
			t := simd.BroadcastFloat32s(thr[i])
			m := simd.BroadcastUint32s(dense[i])
			x0 := simd.LoadFloat32s(tile[base:])
			x1 := simd.LoadFloat32s(tile[base+v:])
			x2 := simd.LoadFloat32s(tile[base+2*v:])
			x3 := simd.LoadFloat32s(tile[base+3*v:])
			a0 = a0.And(m.Or(x0.Less(t).ToInt32s().ToBits()))
			a1 = a1.And(m.Or(x1.Less(t).ToInt32s().ToBits()))
			a2 = a2.And(m.Or(x2.Less(t).ToInt32s().ToBits()))
			a3 = a3.And(m.Or(x3.Less(t).ToInt32s().ToBits()))
		}
		a0.Store(acc[0:])
		a1.Store(acc[v:])
		a2.Store(acc[2*v:])
		a3.Store(acc[3*v:])
		return
	}
	a0 := simd.BroadcastUint32s(^uint32(0))
	for i, off := range tileOff {
		base := int(off) + c
		t := simd.BroadcastFloat32s(thr[i])
		m := simd.BroadcastUint32s(dense[i])
		x0 := simd.LoadFloat32s(tile[base:])
		a0 = a0.And(m.Or(x0.Less(t).ToInt32s().ToBits()))
	}
	a0.Store(acc[0:])
}

// kernelWN evaluates an arbitrary-depth or categorical tree for one SIMD vector.
func kernelWN(t *Tree, tile []float32, c int, acc []uint32, gl []uint32, chunk int) {
	ones := simd.BroadcastUint32s(^uint32(0))
	for w := 0; w < t.Words; w++ {
		ones.Store(acc[w*chunk:])
	}
	for i, off := range t.TileOff {
		var g simd.Uint32s
		if cat := t.Cat[i]; cat >= 0 {
			g = simd.LoadUint32s(gl[int(cat)*chunk:])
		} else {
			x := simd.LoadFloat32s(tile[int(off)+c:])
			g = x.Less(simd.BroadcastFloat32s(t.Thr[i])).ToInt32s().ToBits()
		}
		lo, cnt, moff := int(t.MaskLo[i]), int(t.MaskCnt[i]), int(t.MaskOff[i])
		for k := 0; k < cnt; k++ {
			idx := (lo + k) * chunk
			a := simd.LoadUint32s(acc[idx:])
			m := simd.BroadcastUint32s(t.Masks[moff+k])
			a.And(m.Or(g)).Store(acc[idx:])
		}
	}
}

// evalStripeW1 evaluates a stripe of V single-word trees for one sample using SIMD.
func evalStripeW1(off2 []int32, thr []float32, mask []uint32, x2 []float32, steps int, out []uint32) {
	v := simd.VectorBitSize() / 32
	acc := simd.BroadcastUint32s(^uint32(0))
	var stackBuf [16]float32
	var xbuf []float32
	if v <= len(stackBuf) {
		xbuf = stackBuf[:v]
	} else {
		xbuf = make([]float32, v)
	}
	for s := 0; s < steps; s++ {
		base := s * v
		offs := off2[base : base+v]
		for l, o := range offs {
			xbuf[l] = x2[o]
		}
		x := simd.LoadFloat32s(xbuf)
		t := simd.LoadFloat32s(thr[base:])
		m := simd.LoadUint32s(mask[base:])
		acc = acc.And(m.Or(x.Less(t).ToInt32s().ToBits()))
	}
	acc.Store(out)
}
