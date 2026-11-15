//go:build goexperiment.simd

package engine

import "simd"

const (
	expHi   = 88.3762626647949
	expLo   = -87.336544750402
	log2e   = 1.4426950408889634
	ln2Hi   = 0.693359375
	ln2Lo   = -2.12194440e-4
	roundK  = 12582912.0 // 1.5 * 2^23
	polyC0  = 1.9875691500e-4
	polyC1  = 1.3981999507e-3
	polyC2  = 8.3334519073e-3
	polyC3  = 4.1665795894e-2
	polyC4  = 1.6666665459e-1
	polyC5  = 5.0000001201e-1
	bias127 = 127
)

// expVec computes e^x element-wise using Cody-Waite range reduction and a
// degree-6 minimax polynomial evaluated with fused multiply-add (MulAdd).
func expVec(x simd.Float32s) simd.Float32s {
	hi := simd.BroadcastFloat32s(expHi)
	lo := simd.BroadcastFloat32s(expLo)
	underflow := x.Less(lo)
	x = x.Min(hi).Max(lo)

	magic := simd.BroadcastFloat32s(roundK)
	kf := x.MulAdd(simd.BroadcastFloat32s(log2e), magic).Sub(magic)

	r := x.Sub(kf.Mul(simd.BroadcastFloat32s(ln2Hi))).Sub(kf.Mul(simd.BroadcastFloat32s(ln2Lo)))
	r2 := r.Mul(r)

	p := simd.BroadcastFloat32s(polyC0)
	p = p.MulAdd(r, simd.BroadcastFloat32s(polyC1))
	p = p.MulAdd(r, simd.BroadcastFloat32s(polyC2))
	p = p.MulAdd(r, simd.BroadcastFloat32s(polyC3))
	p = p.MulAdd(r, simd.BroadcastFloat32s(polyC4))
	p = p.MulAdd(r, simd.BroadcastFloat32s(polyC5))
	one := simd.BroadcastFloat32s(1.0)
	p = p.MulAdd(r2, r).Add(one)

	n := kf.ConvertToInt32().Add(simd.BroadcastInt32s(bias127)).ShiftAllLeft(23)
	res := p.Mul(n.ToBits().BitsToFloat32())
	return simd.BroadcastFloat32s(0).IfElse(underflow, res)
}

// SigmoidSlice applies the logistic function 1 / (1 + exp(-x)) in-place using SIMD.
func SigmoidSlice(s []float32) {
	v := simd.VectorBitSize() / 32
	one := simd.BroadcastFloat32s(1.0)
	i := 0
	for ; i+v <= len(s); i += v {
		x := simd.LoadFloat32s(s[i:])
		y := one.Div(one.Add(expVec(x.Neg())))
		y.Store(s[i:])
	}
	for ; i < len(s); i++ {
		s[i] = scalarSigmoid(s[i])
	}
}

// ExpSlice applies exp(x) in-place using SIMD.
func ExpSlice(s []float32) {
	v := simd.VectorBitSize() / 32
	i := 0
	for ; i+v <= len(s); i += v {
		x := simd.LoadFloat32s(s[i:])
		expVec(x).Store(s[i:])
	}
	for ; i < len(s); i++ {
		s[i] = scalarExp(s[i])
	}
}
