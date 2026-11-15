package xgoboost_test

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/Fabianexe/xgoboost"
)

type fixtureCases struct {
	NumFeature int       `json:"num_feature"`
	NumRows    int       `json:"num_rows"`
	X          []any     `json:"X"`
	Margin     []float32 `json:"margin"`
	Pred       []float32 `json:"pred"`
}

func loadFixtureCases(t *testing.T, path string) (features []float32, fc fixtureCases) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read cases %s: %v", path, err)
	}
	if err := json.Unmarshal(data, &fc); err != nil {
		t.Fatalf("unmarshal cases %s: %v", path, err)
	}
	features = make([]float32, len(fc.X))
	nan := float32(math.NaN())
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	for i, v := range fc.X {
		switch x := v.(type) {
		case nil:
			features[i] = nan
		case float64:
			features[i] = float32(x)
		case string:
			switch x {
			case "Inf", "+Inf":
				features[i] = posInf
			case "-Inf":
				features[i] = negInf
			default:
				features[i] = nan
			}
		default:
			t.Fatalf("unexpected X[%d] type %T in %s", i, v, path)
		}
	}
	return features, fc
}

func assertCloseSlice(t *testing.T, label string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: length mismatch: got %d, want %d", label, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		scale := math.Max(1.0, math.Abs(float64(want[i])))
		if math.IsNaN(float64(got[i])) || diff > tol*scale {
			t.Fatalf("%s[%d]: got %.8f, want %.8f (diff=%g, tol=%g)", label, i, got[i], want[i], diff, tol*scale)
		}
	}
}

func verifyModelCasesDir(t *testing.T, dir string) {
	t.Helper()
	matches, err := filepath.Glob(filepath.Join(dir, "*.cases.json"))
	if err != nil || len(matches) == 0 {
		t.Fatalf("no fixture cases found in %s: %v", dir, err)
	}

	for _, casePath := range matches {
		base := strings.TrimSuffix(filepath.Base(casePath), ".cases.json")
		t.Run(base, func(t *testing.T) {
			features, fc := loadFixtureCases(t, casePath)
			for _, ext := range []string{".json", ".ubj"} {
				modelPath := filepath.Join(dir, base+ext)
				t.Run(strings.TrimPrefix(ext, "."), func(t *testing.T) {
					m, err := xgoboost.LoadFile(modelPath)
					if err != nil {
						t.Fatalf("LoadFile(%s): %v", modelPath, err)
					}
					if m.NumFeatures() != fc.NumFeature {
						t.Fatalf("NumFeatures=%d, want %d", m.NumFeatures(), fc.NumFeature)
					}

					F := fc.NumFeature
					N := fc.NumRows
					G := m.NumGroups()
					W := m.OutputWidth()

					// 1. Batch Margin (Batch-Tile SIMD QuickScorer)
					batchMargin := make([]float32, N*G)
					if err := m.PredictBatchMargin(features, batchMargin); err != nil {
						t.Fatalf("PredictBatchMargin: %v", err)
					}
					assertCloseSlice(t, "PredictBatchMargin", batchMargin, fc.Margin, 1e-5)

					// 2. Batch Prediction (with SIMD Sigmoid / Exp / Softmax)
					batchPred := make([]float32, N*W)
					if err := m.PredictBatch(features, batchPred); err != nil {
						t.Fatalf("PredictBatch: %v", err)
					}
					assertCloseSlice(t, "PredictBatch", batchPred, fc.Pred, 1e-5)

					// 2b. Slice-of-slices Batch & Variadic Predict
					rows2D := make([][]float32, N)
					for r := 0; r < N; r++ {
						rows2D[r] = features[r*F : (r+1)*F]
					}
					batchRowsPred := make([]float32, N*W)
					if err := m.PredictBatchRows(rows2D, batchRowsPred); err != nil {
						t.Fatalf("PredictBatchRows: %v", err)
					}
					assertCloseSlice(t, "PredictBatchRows", batchRowsPred, fc.Pred, 1e-5)

					variadicBatchPred, err := m.Predict(rows2D...)
					if err != nil {
						t.Fatalf("Predict(rows2D...): %v", err)
					}
					assertCloseSlice(t, "Predict(rows2D...)", variadicBatchPred, fc.Pred, 1e-5)

					variadicSinglePred, err := m.Predict(rows2D[0])
					if err != nil {
						t.Fatalf("Predict(rows2D[0]): %v", err)
					}
					assertCloseSlice(t, "Predict(rows2D[0])", variadicSinglePred, fc.Pred[:W], 1e-5)

					// 3. Single-Row Traverse Margin, QS Margin, Stripe Margin, and Transformed Row
					rowMargin := make([]float32, N*G)
					qsMargin := make([]float32, N*G)
					stripeMargin := make([]float32, N*G)
					rowPred := make([]float32, N*W)

					for r := 0; r < N; r++ {
						row := features[r*F : (r+1)*F]
						if err := m.PredictRowTraverseMargin(row, rowMargin[r*G:(r+1)*G]); err != nil {
							t.Fatalf("PredictRowTraverseMargin row %d: %v", r, err)
						}
						if err := m.PredictRowQSMargin(row, qsMargin[r*G:(r+1)*G]); err != nil {
							t.Fatalf("PredictRowQSMargin row %d: %v", r, err)
						}
						if err := m.PredictRowStripeMargin(row, stripeMargin[r*G:(r+1)*G]); err != nil {
							t.Fatalf("PredictRowStripeMargin row %d: %v", r, err)
						}
						if err := m.PredictRow(row, rowPred[r*W:(r+1)*W]); err != nil {
							t.Fatalf("PredictRow row %d: %v", r, err)
						}
						if W == 1 {
							val, err := m.PredictSingle(row)
							if err != nil {
								t.Fatalf("PredictSingle row %d: %v", r, err)
							}
							if val != rowPred[r] {
								t.Fatalf("PredictSingle row %d: got %v, want %v", r, val, rowPred[r])
							}
						}
					}

					assertCloseSlice(t, "PredictRowMargin", rowMargin, fc.Margin, 1e-5)
					assertCloseSlice(t, "PredictRowQSMargin", qsMargin, fc.Margin, 1e-5)
					assertCloseSlice(t, "PredictRowStripeMargin", stripeMargin, fc.Margin, 1e-5)
					assertCloseSlice(t, "PredictRow", rowPred, fc.Pred, 1e-5)
				})
			}
		})
	}
}

func TestAllXGBoostFixtures(t *testing.T) {
	verifyModelCasesDir(t, "testdata/models")
}

func TestXGBoostOfficialSuite(t *testing.T) {
	suiteDir := os.Getenv("XGB_SUITE_DIR")
	if suiteDir == "" {
		t.Skip("XGB_SUITE_DIR not set; run via python3 testdata/run_xgb_testsuite.py")
	}
	verifyModelCasesDir(t, suiteDir)
}

func TestConcurrentPredictions(t *testing.T) {
	m, err := xgoboost.LoadFile("testdata/models/bin_d6.ubj")
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	features, fc := loadFixtureCases(t, "testdata/models/bin_d6.cases.json")

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out := make([]float32, fc.NumRows)
			for iter := 0; iter < 10; iter++ {
				if err := m.PredictBatch(features, out); err != nil {
					t.Errorf("PredictBatch: %v", err)
					return
				}
				assertCloseSlice(t, "concurrent PredictBatch", out, fc.Pred, 1e-5)
			}
		}()
	}
	wg.Wait()
}
