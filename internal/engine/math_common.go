package engine

import "math"

func scalarSigmoid(x float32) float32 {
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func scalarExp(x float32) float32 {
	return float32(math.Exp(float64(x)))
}

// SoftmaxRows applies softmax in-place over rows of width k, using SIMD ExpSlice
// across the entire buffer.
func SoftmaxRows(s []float32, k int) {
	if k <= 0 {
		return
	}
	n := (len(s) / k) * k
	s = s[:n]
	for base := 0; base < n; base += k {
		row := s[base : base+k]
		mx := row[0]
		for _, v := range row[1:] {
			if v > mx {
				mx = v
			}
		}
		for i := range row {
			row[i] -= mx
		}
	}
	ExpSlice(s)
	for base := 0; base < n; base += k {
		row := s[base : base+k]
		var sum float32
		for _, v := range row {
			sum += v
		}
		inv := 1.0 / sum
		for i := range row {
			row[i] *= inv
		}
	}
}
