//go:build !goexperiment.simd

package engine

func SigmoidSlice(s []float32) {
	for i, x := range s {
		s[i] = scalarSigmoid(x)
	}
}

func ExpSlice(s []float32) {
	for i, x := range s {
		s[i] = scalarExp(x)
	}
}
