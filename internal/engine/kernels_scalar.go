//go:build !goexperiment.simd

package engine

import "math"

const scalarLanes = 4

func simdLanes() int { return scalarLanes }

func nanToNegInf(dst, src []float32) {
	negInf := float32(math.Inf(-1))
	for i, v := range src {
		if v != v {
			v = negInf
		}
		dst[i] = v
	}
}

func mask32(b bool) uint32 {
	if b {
		return ^uint32(0)
	}
	return 0
}

func kernelW1(tileOff []int32, thr []float32, dense []uint32, tile []float32, c, nv int, acc []uint32) {
	cnt := nv * scalarLanes
	for j := 0; j < cnt; j++ {
		acc[j] = ^uint32(0)
	}
	for i, off := range tileOff {
		base := int(off) + c
		t := thr[i]
		m := dense[i]
		for j := 0; j < cnt; j++ {
			acc[j] &= m | mask32(tile[base+j] < t)
		}
	}
}

func kernelW2(t *Tree, tile []float32, c, nv int, acc []uint32, chunk int) {
	cnt := nv * scalarLanes
	hi := acc[chunk:]
	for j := 0; j < cnt; j++ {
		acc[j] = ^uint32(0)
		hi[j] = ^uint32(0)
	}
	for i, off := range t.W0TileOff {
		base := int(off) + c
		th := t.W0Thr[i]
		m := t.W0Mask[i]
		for j := 0; j < cnt; j++ {
			acc[j] &= m | mask32(tile[base+j] < th)
		}
	}
	for i, off := range t.W1TileOff {
		base := int(off) + c
		th := t.W1Thr[i]
		m := t.W1Mask[i]
		for j := 0; j < cnt; j++ {
			hi[j] &= m | mask32(tile[base+j] < th)
		}
	}
	for i, off := range t.W01TileOff {
		base := int(off) + c
		th := t.W01Thr[i]
		m0, m1 := t.W01Mask0[i], t.W01Mask1[i]
		for j := 0; j < cnt; j++ {
			g := mask32(tile[base+j] < th)
			acc[j] &= m0 | g
			hi[j] &= m1 | g
		}
	}
}

func kernelWN(t *Tree, tile []float32, c int, acc []uint32, gl []uint32, chunk int) {
	for w := 0; w < t.Words; w++ {
		row := acc[w*chunk : w*chunk+scalarLanes]
		for j := range row {
			row[j] = ^uint32(0)
		}
	}
	for i, off := range t.TileOff {
		var g [scalarLanes]uint32
		if cat := t.Cat[i]; cat >= 0 {
			copy(g[:], gl[int(cat)*chunk:int(cat)*chunk+scalarLanes])
		} else {
			base := int(off) + c
			th := t.Thr[i]
			for j := 0; j < scalarLanes; j++ {
				g[j] = mask32(tile[base+j] < th)
			}
		}
		lo, cnt, moff := int(t.MaskLo[i]), int(t.MaskCnt[i]), int(t.MaskOff[i])
		for k := 0; k < cnt; k++ {
			idx := (lo + k) * chunk
			m := t.Masks[moff+k]
			for j := 0; j < scalarLanes; j++ {
				acc[idx+j] &= m | g[j]
			}
		}
	}
}

func evalStripeW1(off2 []int32, thr []float32, mask []uint32, x2 []float32, steps int, out []uint32) {
	for l := 0; l < scalarLanes; l++ {
		out[l] = ^uint32(0)
	}
	for s := 0; s < steps; s++ {
		base := s * scalarLanes
		for l := 0; l < scalarLanes; l++ {
			out[l] &= mask[base+l] | mask32(x2[off2[base+l]] < thr[base+l])
		}
	}
}
