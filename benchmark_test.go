package xgoboost_test

import (
	"math"
	"os"
	"testing"

	"github.com/Fabianexe/xgoboost"
	"github.com/Fabianexe/xgoboost/internal/xgbmodel"
)

// naiveEvalRow evaluates one row using a classic top-down branchy tree walk on
// the raw XGBoost arrays (baseline for speedup comparisons).
func naiveEvalRow(raw *xgbmodel.Model, row, out []float32, base float32) {
	for g := range out {
		out[g] = base
	}
	for ti := range raw.Trees {
		t := &raw.Trees[ti]
		u := int32(0)
		for t.LeftChildren[u] != -1 {
			x := row[t.SplitIndices[u]]
			var goLeft bool
			if x != x {
				goLeft = t.DefaultLeft[u]
			} else {
				goLeft = x < t.SplitConditions[u]
			}
			if goLeft {
				u = t.LeftChildren[u]
			} else {
				u = t.RightChildren[u]
			}
		}
		w := float32(1.0)
		if raw.TreeWeights != nil {
			w = raw.TreeWeights[ti]
		}
		out[raw.TreeInfo[ti]] += t.SplitConditions[u] * w
	}
}

func BenchmarkInference(b *testing.B) {
	for _, modelName := range []string{"reg_d4", "bin_d6", "multi_softprob_d5", "deep_d10"} {
		b.Run(modelName, func(b *testing.B) {
			ubjData, err := os.ReadFile("testdata/models/" + modelName + ".ubj")
			if err != nil {
				b.Fatalf("ReadFile: %v", err)
			}
			raw, err := xgbmodel.ParseUBJSON(ubjData)
			if err != nil {
				b.Fatalf("ParseUBJSON: %v", err)
			}
			m, err := xgoboost.LoadUBJSON(ubjData)
			if err != nil {
				b.Fatalf("LoadUBJSON: %v", err)
			}

			// Build a 1024-row benchmark batch by repeating the fixture test data.
			baseFeat, fc := loadFixtureCases(&testing.T{}, "testdata/models/"+modelName+".cases.json")
			const batchRows = 1024
			F := fc.NumFeature
			G := m.NumGroups()
			W := m.OutputWidth()
			features := make([]float32, batchRows*F)
			for r := 0; r < batchRows; r++ {
				src := baseFeat[(r%fc.NumRows)*F : (r%fc.NumRows+1)*F]
				copy(features[r*F:(r+1)*F], src)
			}
			outMargin := make([]float32, batchRows*G)
			outPred := make([]float32, batchRows*W)

			b.Run("NaiveWalk_Batch1024", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					for r := 0; r < batchRows; r++ {
						naiveEvalRow(raw, features[r*F:(r+1)*F], outMargin[r*G:(r+1)*G], 0)
					}
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchRows), "ns/row")
			})

			b.Run("RowTraverse_Batch1024", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					for r := 0; r < batchRows; r++ {
						_ = m.PredictRowTraverseMargin(features[r*F:(r+1)*F], outMargin[r*G:(r+1)*G])
					}
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchRows), "ns/row")
			})

			b.Run("RowQS_Batch1024", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					for r := 0; r < batchRows; r++ {
						_ = m.PredictRowQSMargin(features[r*F:(r+1)*F], outMargin[r*G:(r+1)*G])
					}
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchRows), "ns/row")
			})

			b.Run("RowStripeSIMD_Batch1024", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					for r := 0; r < batchRows; r++ {
						_ = m.PredictRowStripeMargin(features[r*F:(r+1)*F], outMargin[r*G:(r+1)*G])
					}
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchRows), "ns/row")
			})

			b.Run("BatchTileSIMD_Margin1024", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_ = m.PredictBatchMargin(features, outMargin)
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchRows), "ns/row")
			})

			b.Run("BatchTileSIMD_Pred1024", func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					_ = m.PredictBatch(features, outPred)
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*batchRows), "ns/row")
			})
		})
	}
}

func BenchmarkSigmoidVsStdlib(b *testing.B) {
	const n = 4096
	src := make([]float32, n)
	for i := range src {
		src[i] = float32(i-n/2) * 0.01
	}
	buf := make([]float32, n)

	b.Run("StdlibMathExp", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			copy(buf, src)
			for j, x := range buf {
				buf[j] = float32(1.0 / (1.0 + math.Exp(-float64(x))))
			}
		}
	})

	m, err := xgoboost.LoadFile("testdata/models/bin_d6.ubj")
	if err != nil {
		b.Fatal(err)
	}
	_ = m
}

func BenchmarkVsXGBoost(b *testing.B) {
	models := []string{"reg_d4", "bin_d6", "multi_softprob_d5", "deep_d10", "dart_d4", "poisson_d4"}
	batchSizes := []int{1, 16, 64, 256, 1024, 4096}

	for _, modelName := range models {
		b.Run(modelName, func(b *testing.B) {
			m, err := xgoboost.LoadFile("testdata/models/" + modelName + ".ubj")
			if err != nil {
				b.Fatalf("LoadFile: %v", err)
			}
			baseFeat, fc := loadFixtureCases(&testing.T{}, "testdata/models/"+modelName+".cases.json")
			F := fc.NumFeature
			W := m.OutputWidth()

			maxB := batchSizes[len(batchSizes)-1]
			features := make([]float32, maxB*F)
			for r := 0; r < maxB; r++ {
				src := baseFeat[(r%fc.NumRows)*F : (r%fc.NumRows+1)*F]
				copy(features[r*F:(r+1)*F], src)
			}
			out := make([]float32, maxB*W)

			for _, bs := range batchSizes {
				b.Run(fmtBatchSize(bs), func(b *testing.B) {
					b.ReportAllocs()
					inSlice := features[:bs*F]
					outSlice := out[:bs*W]
					if bs == 1 {
						for i := 0; i < b.N; i++ {
							_ = m.PredictRow(inSlice, outSlice)
						}
					} else {
						for i := 0; i < b.N; i++ {
							_ = m.PredictBatch(inSlice, outSlice)
						}
					}
					b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*bs), "ns/row")
				})
			}
		})
	}
}

func fmtBatchSize(bs int) string {
	switch bs {
	case 1:
		return "B1"
	case 16:
		return "B16"
	case 64:
		return "B64"
	case 256:
		return "B256"
	case 1024:
		return "B1024"
	case 4096:
		return "B4096"
	default:
		return "B"
	}
}

// BenchmarkPredictMethods compares Predict, PredictBatch, and PredictBatchRows
// under two input layouts:
//  1. FlatInput: caller holds a flat []float32 (PredictBatchRows & Predict must slice it into [][]float32)
//  2. NonFlatInput: caller holds [][]float32 with separately allocated row slices (PredictBatch must flatten it into []float32)
func BenchmarkPredictMethods(b *testing.B) {
	models := []string{"reg_d4", "bin_d6"}
	batchSizes := []int{1, 16, 64, 256, 1024, 4096}

	for _, modelName := range models {
		b.Run(modelName, func(b *testing.B) {
			m, err := xgoboost.LoadFile("testdata/models/" + modelName + ".ubj")
			if err != nil {
				b.Fatalf("LoadFile: %v", err)
			}
			baseFeat, fc := loadFixtureCases(&testing.T{}, "testdata/models/"+modelName+".cases.json")
			F := fc.NumFeature
			W := m.OutputWidth()

			maxB := batchSizes[len(batchSizes)-1]
			flatFeatures := make([]float32, maxB*F)
			nonFlatFeatures := make([][]float32, maxB)
			for r := 0; r < maxB; r++ {
				src := baseFeat[(r%fc.NumRows)*F : (r%fc.NumRows+1)*F]
				copy(flatFeatures[r*F:(r+1)*F], src)
				// Separate heap allocation per row to model real-world [][]float32 inputs.
				rowCopy := make([]float32, F)
				copy(rowCopy, src)
				nonFlatFeatures[r] = rowCopy
			}
			out := make([]float32, maxB*W)

			// Part 1: Input is already flat ([]float32).
			// PredictBatch runs directly; PredictBatchRows and Predict must build [][]float32 first.
			b.Run("FlatInput", func(b *testing.B) {
				for _, bs := range batchSizes {
					b.Run(fmtBatchSize(bs), func(b *testing.B) {
						inFlat := flatFeatures[:bs*F]
						outSlice := out[:bs*W]

						b.Run("PredictBatch", func(b *testing.B) {
							b.ReportAllocs()
							for i := 0; i < b.N; i++ {
								_ = m.PredictBatch(inFlat, outSlice)
							}
							b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*bs), "ns/row")
						})

						b.Run("PredictBatchRows", func(b *testing.B) {
							b.ReportAllocs()
							for i := 0; i < b.N; i++ {
								rows := make([][]float32, bs)
								for r := 0; r < bs; r++ {
									rows[r] = inFlat[r*F : (r+1)*F]
								}
								_ = m.PredictBatchRows(rows, outSlice)
							}
							b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*bs), "ns/row")
						})

						b.Run("Predict", func(b *testing.B) {
							b.ReportAllocs()
							for i := 0; i < b.N; i++ {
								if bs == 1 {
									_, _ = m.Predict(inFlat[:F])
								} else {
									rows := make([][]float32, bs)
									for r := 0; r < bs; r++ {
										rows[r] = inFlat[r*F : (r+1)*F]
									}
									_, _ = m.Predict(rows...)
								}
							}
							b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*bs), "ns/row")
						})
					})
				}
			})

			// Part 2: Input is non-flat ([][]float32).
			// PredictBatchRows and Predict run directly; PredictBatch must flatten [][]float32 into []float32 first.
			b.Run("NonFlatInput", func(b *testing.B) {
				for _, bs := range batchSizes {
					b.Run(fmtBatchSize(bs), func(b *testing.B) {
						inRows := nonFlatFeatures[:bs]
						outSlice := out[:bs*W]

						b.Run("PredictBatch", func(b *testing.B) {
							b.ReportAllocs()
							for i := 0; i < b.N; i++ {
								flat := make([]float32, bs*F)
								for r, row := range inRows {
									copy(flat[r*F:(r+1)*F], row)
								}
								_ = m.PredictBatch(flat, outSlice)
							}
							b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*bs), "ns/row")
						})

						b.Run("PredictBatchRows", func(b *testing.B) {
							b.ReportAllocs()
							for i := 0; i < b.N; i++ {
								_ = m.PredictBatchRows(inRows, outSlice)
							}
							b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*bs), "ns/row")
						})

						b.Run("Predict", func(b *testing.B) {
							b.ReportAllocs()
							for i := 0; i < b.N; i++ {
								_, _ = m.Predict(inRows...)
							}
							b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*bs), "ns/row")
						})
					})
				}
			})
		})
	}
}
