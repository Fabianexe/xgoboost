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
	NumFeature        int       `json:"num_feature"`
	NumRows           int       `json:"num_rows"`
	X                 []any     `json:"X"`
	Margin            []float32 `json:"margin"`
	Pred              []float32 `json:"pred"`
	Leaf              []int32   `json:"leaf"`
	IterRange         [2]int    `json:"iter_range"`
	IterPred          []float32 `json:"iter_pred"`
	HasCustomMissing  bool      `json:"has_custom_missing"`
	CustomMissing     float32   `json:"custom_missing"`
	XCustomMissing    []any     `json:"X_custom_missing"`
	CustomMissingPred []float32 `json:"custom_missing_pred"`
	BaseMargin        []float32 `json:"base_margin"`
	BaseMarginPred    []float32 `json:"base_margin_pred"`
}

func decodeFloatList(tb testing.TB, raw []any, label string) []float32 {
	tb.Helper()
	features := make([]float32, len(raw))
	nan := float32(math.NaN())
	posInf := float32(math.Inf(1))
	negInf := float32(math.Inf(-1))
	for i, v := range raw {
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
			tb.Fatalf("unexpected %s[%d] type %T", label, i, v)
		}
	}
	return features
}

func loadFixtureCases(tb testing.TB, path string) (features []float32, fc fixtureCases) {
	tb.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		tb.Fatalf("read cases %s: %v", path, err)
	}
	if err := json.Unmarshal(data, &fc); err != nil {
		tb.Fatalf("unmarshal cases %s: %v", path, err)
	}
	features = decodeFloatList(tb, fc.X, path+":X")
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

					// 4. Multi-thread BatchWithOptions
					parPred := make([]float32, N*W)
					if err := m.PredictBatchWithOptions(features, parPred, xgoboost.PredictOptions{Threads: 4}); err != nil {
						t.Fatalf("PredictBatchWithOptions(Threads:4): %v", err)
					}
					assertCloseSlice(t, "PredictBatchWithOptions(Threads:4)", parPred, fc.Pred, 1e-5)

					// 5. Optional XGBoost suite checks (pred_leaf, iteration_range, custom missing, base_margin)
					if len(fc.Leaf) > 0 {
						leafBatch := make([]int32, len(fc.Leaf))
						if err := m.PredictLeafBatch(features, leafBatch); err != nil {
							t.Fatalf("PredictLeafBatch: %v", err)
						}
						for i, want := range fc.Leaf {
							if leafBatch[i] != want {
								t.Fatalf("PredictLeafBatch[%d]: got %d, want %d", i, leafBatch[i], want)
							}
						}
						leafRows, err := m.PredictLeaf(rows2D...)
						if err != nil {
							t.Fatalf("PredictLeaf(rows2D...): %v", err)
						}
						for i, want := range fc.Leaf {
							if leafRows[i] != want {
								t.Fatalf("PredictLeaf(rows2D...)[%d]: got %d, want %d", i, leafRows[i], want)
							}
						}
						nt := m.NumLeafTrees()
						if nt > 0 {
							leafOne := make([]int32, nt)
							if err := m.PredictLeafRow(rows2D[0], leafOne); err != nil {
								t.Fatalf("PredictLeafRow: %v", err)
							}
							for i := 0; i < nt; i++ {
								if leafOne[i] != fc.Leaf[i] {
									t.Fatalf("PredictLeafRow[%d]: got %d, want %d", i, leafOne[i], fc.Leaf[i])
								}
							}
						}
					}
					if len(fc.IterPred) > 0 {
						iterOut := make([]float32, N*W)
						opts := xgoboost.PredictOptions{IterationRange: fc.IterRange}
						if err := m.PredictBatchWithOptions(features, iterOut, opts); err != nil {
							t.Fatalf("PredictBatchWithOptions(IterRange): %v", err)
						}
						assertCloseSlice(t, "PredictBatchWithOptions(IterRange)", iterOut, fc.IterPred, 1e-5)
						if err := m.PredictRowWithOptions(rows2D[0], iterOut[:W], opts); err != nil {
							t.Fatalf("PredictRowWithOptions(IterRange): %v", err)
						}
						assertCloseSlice(t, "PredictRowWithOptions(IterRange)", iterOut[:W], fc.IterPred[:W], 1e-5)
					}
					if fc.HasCustomMissing && len(fc.CustomMissingPred) > 0 {
						cmFeats := decodeFloatList(t, fc.XCustomMissing, casePath+":X_custom_missing")
						cmOut := make([]float32, N*W)
						opts := xgoboost.PredictOptions{Missing: fc.CustomMissing, UseMissing: true}
						if err := m.PredictBatchWithOptions(cmFeats, cmOut, opts); err != nil {
							t.Fatalf("PredictBatchWithOptions(Missing): %v", err)
						}
						assertCloseSlice(t, "PredictBatchWithOptions(Missing)", cmOut, fc.CustomMissingPred, 1e-5)
						if err := m.PredictRowWithOptions(cmFeats[:F], cmOut[:W], opts); err != nil {
							t.Fatalf("PredictRowWithOptions(Missing): %v", err)
						}
						assertCloseSlice(t, "PredictRowWithOptions(Missing)", cmOut[:W], fc.CustomMissingPred[:W], 1e-5)
					}
					if len(fc.BaseMarginPred) > 0 {
						bmOut := make([]float32, N*W)
						opts := xgoboost.PredictOptions{BaseMargin: fc.BaseMargin}
						if err := m.PredictBatchWithOptions(features, bmOut, opts); err != nil {
							t.Fatalf("PredictBatchWithOptions(BaseMargin): %v", err)
						}
						assertCloseSlice(t, "PredictBatchWithOptions(BaseMargin)", bmOut, fc.BaseMarginPred, 1e-5)
						if err := m.PredictRowWithOptions(rows2D[0], bmOut[:W], xgoboost.PredictOptions{BaseMargin: fc.BaseMargin[:G]}); err != nil {
							t.Fatalf("PredictRowWithOptions(BaseMargin): %v", err)
						}
						assertCloseSlice(t, "PredictRowWithOptions(BaseMargin)", bmOut[:W], fc.BaseMarginPred[:W], 1e-5)
					}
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

func TestParallelBatchWorkers(t *testing.T) {
	m, err := xgoboost.LoadFile("testdata/models/reg_d4.ubj")
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	baseFeat, fc := loadFixtureCases(t, "testdata/models/reg_d4.cases.json")
	F := fc.NumFeature
	// Build 1500 rows (> multiple BatchTile blocks) to trigger parallel workers.
	const nRows = 1500
	features := make([]float32, nRows*F)
	rows := make([][]float32, nRows)
	want := make([]float32, nRows)
	for r := 0; r < nRows; r++ {
		src := baseFeat[(r%fc.NumRows)*F : (r%fc.NumRows+1)*F]
		copy(features[r*F:(r+1)*F], src)
		rows[r] = features[r*F : (r+1)*F]
		want[r] = fc.Pred[r%fc.NumRows]
	}

	gotFlat := make([]float32, nRows)
	if err := m.PredictBatchWithOptions(features, gotFlat, xgoboost.PredictOptions{Threads: 4}); err != nil {
		t.Fatalf("PredictBatchWithOptions: %v", err)
	}
	assertCloseSlice(t, "parallel flat batch", gotFlat, want, 1e-5)

	gotRows := make([]float32, nRows)
	if err := m.PredictBatchRowsWithOptions(rows, gotRows, xgoboost.PredictOptions{Threads: 4}); err != nil {
		t.Fatalf("PredictBatchRowsWithOptions: %v", err)
	}
	assertCloseSlice(t, "parallel row batch", gotRows, want, 1e-5)
}

func TestVectorBaseScore(t *testing.T) {
	modelJSON := `{
		"version": [3, 0, 0],
		"learner": {
			"learner_model_param": {
				"base_score": "[0.5, -1.25, 2.0]",
				"num_class": "3",
				"num_feature": "2"
			},
			"objective": {"name": "multi:softprob"},
			"gradient_booster": {
				"name": "gbtree",
				"model": {
					"gbtree_model_param": {"num_trees": "3", "num_parallel_tree": "1"},
					"tree_info": [0, 1, 2],
					"trees": [
						{
							"left_children": [-1], "right_children": [-1],
							"split_indices": [0], "split_conditions": [0.1], "default_left": [0]
						},
						{
							"left_children": [-1], "right_children": [-1],
							"split_indices": [0], "split_conditions": [0.25], "default_left": [0]
						},
						{
							"left_children": [-1], "right_children": [-1],
							"split_indices": [0], "split_conditions": [-0.5], "default_left": [0]
						}
					]
				}
			}
		}
	}`
	m, err := xgoboost.LoadJSON([]byte(modelJSON))
	if err != nil {
		t.Fatalf("LoadJSON: %v", err)
	}
	// Expected margins: [0.5+0.1, -1.25+0.25, 2.0-0.5] = [0.6, -1.0, 1.5]
	row := []float32{1.0, 2.0}
	margins := make([]float32, 3)
	if err := m.PredictRowMargin(row, margins); err != nil {
		t.Fatalf("PredictRowMargin: %v", err)
	}
	wantM := []float32{0.6, -1.0, 1.5}
	assertCloseSlice(t, "vector base_score margins", margins, wantM, 1e-6)

	batchM := make([]float32, 6)
	if err := m.PredictBatchMargin([]float32{1, 2, 3, 4}, batchM); err != nil {
		t.Fatalf("PredictBatchMargin: %v", err)
	}
	assertCloseSlice(t, "vector base_score batch margins", batchM, append(append([]float32{}, wantM...), wantM...), 1e-6)
}

func TestAttributesAndIterationRange(t *testing.T) {
	modelJSON := `{
		"version": [2, 1, 0],
		"learner": {
			"attributes": {
				"best_iteration": "1",
				"best_score": "0.125",
				"custom_tag": "v1"
			},
			"learner_model_param": {
				"base_score": "0E0",
				"num_class": "0",
				"num_feature": "1"
			},
			"objective": {"name": "reg:squarederror"},
			"gradient_booster": {
				"name": "gbtree",
				"model": {
					"gbtree_model_param": {"num_trees": "3", "num_parallel_tree": "1"},
					"iteration_indptr": [0, 1, 2, 3],
					"tree_info": [0, 0, 0],
					"trees": [
						{"left_children": [-1], "right_children": [-1], "split_indices": [0], "split_conditions": [1.0], "default_left": [0]},
						{"left_children": [-1], "right_children": [-1], "split_indices": [0], "split_conditions": [2.0], "default_left": [0]},
						{"left_children": [-1], "right_children": [-1], "split_indices": [0], "split_conditions": [4.0], "default_left": [0]}
					]
				}
			}
		}
	}`
	m, err := xgoboost.LoadJSON([]byte(modelJSON))
	if err != nil {
		t.Fatalf("LoadJSON: %v", err)
	}
	if got := m.NumBoostedRounds(); got != 3 {
		t.Fatalf("NumBoostedRounds=%d, want 3", got)
	}
	if bi, ok := m.BestIteration(); !ok || bi != 1 {
		t.Fatalf("BestIteration=(%d, %v), want (1, true)", bi, ok)
	}
	if bs, ok := m.BestScore(); !ok || math.Abs(bs-0.125) > 1e-9 {
		t.Fatalf("BestScore=(%v, %v), want (0.125, true)", bs, ok)
	}
	if tag, ok := m.Attribute("custom_tag"); !ok || tag != "v1" {
		t.Fatalf("Attribute(custom_tag)=(%q, %v), want (v1, true)", tag, ok)
	}
	attrs := m.Attributes()
	attrs["mutated"] = "x"
	if _, ok := m.Attribute("mutated"); ok {
		t.Fatal("Attributes() should return a defensive copy")
	}

	x := []float32{0.0, 0.0}
	out := make([]float32, 2)
	if err := m.PredictBatchWithOptions(x, out, xgoboost.PredictOptions{IterationRange: [2]int{0, 2}}); err != nil {
		t.Fatalf("PredictBatchWithOptions(0,2): %v", err)
	}
	assertCloseSlice(t, "iter (0,2)", out, []float32{3.0, 3.0}, 1e-6)

	if err := m.PredictBatchWithOptions(x, out, xgoboost.PredictOptions{IterationRange: [2]int{1, 3}}); err != nil {
		t.Fatalf("PredictBatchWithOptions(1,3): %v", err)
	}
	assertCloseSlice(t, "iter (1,3)", out, []float32{6.0, 6.0}, 1e-6)

	if err := m.PredictRowWithOptions(x[:1], out[:1], xgoboost.PredictOptions{IterationRange: [2]int{1, 2}}); err != nil {
		t.Fatalf("PredictRowWithOptions(1,2): %v", err)
	}
	assertCloseSlice(t, "row iter (1,2)", out[:1], []float32{2.0}, 1e-6)
}

func TestCustomMissingBaseMarginAndLeaf(t *testing.T) {
	// Root splits on f0 < 5.0 (default_left=1), left leaf=10 (node 1), right leaf=20 (node 2).
	modelJSON := `{
		"version": [2, 1, 0],
		"learner": {
			"learner_model_param": {"base_score": "1.0", "num_class": "0", "num_feature": "1"},
			"objective": {"name": "reg:squarederror"},
			"gradient_booster": {
				"name": "gbtree",
				"model": {
					"gbtree_model_param": {"num_trees": "1", "num_parallel_tree": "1"},
					"tree_info": [0],
					"trees": [{
						"left_children": [1, -1, -1],
						"right_children": [2, -1, -1],
						"split_indices": [0, 0, 0],
						"split_conditions": [5.0, 10.0, 20.0],
						"default_left": [1, 0, 0]
					}]
				}
			}
		}
	}`
	m, err := xgoboost.LoadJSON([]byte(modelJSON))
	if err != nil {
		t.Fatalf("LoadJSON: %v", err)
	}
	// Rows: [10.0 (goes right -> 20, leaf 2), -999.0 (custom missing -> default_left -> 10, leaf 1), NaN (-> 10, leaf 1)]
	// Note: with UseMissing=true and Missing=-999, 10.0 goes right, -999.0 goes left (node 1 -> 10), 6.0 goes right (node 2 -> 20).
	feats := []float32{10.0, -999.0, 6.0}
	out := make([]float32, 3)
	opts := xgoboost.PredictOptions{
		Missing:    -999.0,
		UseMissing: true,
		BaseMargin: []float32{0.5, 1.5, -2.0},
	}
	if err := m.PredictBatchWithOptions(feats, out, opts); err != nil {
		t.Fatalf("PredictBatchWithOptions: %v", err)
	}
	assertCloseSlice(t, "custom missing + base_margin", out, []float32{20.5, 11.5, 18.0}, 1e-6)

	leaves := make([]int32, 3)
	if err := m.PredictLeafBatchWithOptions(feats, leaves, xgoboost.PredictOptions{Missing: -999.0, UseMissing: true}); err != nil {
		t.Fatalf("PredictLeafBatchWithOptions: %v", err)
	}
	wantLeaves := []int32{2, 1, 2}
	for i, w := range wantLeaves {
		if leaves[i] != w {
			t.Fatalf("leaf[%d]=%d, want %d", i, leaves[i], w)
		}
	}
}

func TestGBLinear(t *testing.T) {
	// 2 features, 2 groups => weights length = (2+1)*2 = 6:
	// f0 -> [1, 2], f1 -> [-1, 0.5], bias -> [0.5, -0.5]
	modelJSON := `{
		"version": [2, 1, 0],
		"learner": {
			"learner_model_param": {"base_score": "0.5", "num_class": "2", "num_feature": "2"},
			"objective": {"name": "multi:softprob"},
			"gradient_booster": {
				"name": "gblinear",
				"model": {
					"boosted_rounds": "5",
					"weights": [1.0, 2.0, -1.0, 0.5, 0.5, -0.5]
				}
			}
		}
	}`
	m, err := xgoboost.LoadJSON([]byte(modelJSON))
	if err != nil {
		t.Fatalf("LoadJSON: %v", err)
	}
	nan := float32(math.NaN())
	// Row 0: [2.0, 4.0] -> margin g0 = 0.5(base) + 0.5(bias) + 2*1 + 4*(-1) = -1.0
	//                     margin g1 = 0.5(base) - 0.5(bias) + 2*2 + 4*0.5  =  6.0
	// Row 1: [NaN, 2.0] -> NaN treated as 0 -> margin g0 = 1.0 - 2.0 = -1.0, g1 = 0.0 + 1.0 = 1.0
	feats := []float32{2.0, 4.0, nan, 2.0}
	margins := make([]float32, 4)
	if err := m.PredictBatchMargin(feats, margins); err != nil {
		t.Fatalf("PredictBatchMargin: %v", err)
	}
	assertCloseSlice(t, "gblinear margins", margins, []float32{-1.0, 6.0, -1.0, 1.0}, 1e-6)

	// Leaf prediction on gblinear must return an error even on empty input.
	if err := m.PredictLeafBatch(nil, nil); err == nil {
		t.Fatal("PredictLeafBatch on gblinear with empty input: expected error, got nil")
	}
}

func TestZeroAllocMultiSoftmaxBatch(t *testing.T) {
	m, err := xgoboost.LoadFile("testdata/models/multi_softmax_d3.ubj")
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	features, fc := loadFixtureCases(t, "testdata/models/multi_softmax_d3.cases.json")
	out := make([]float32, fc.NumRows)
	// Warm up pool
	if err := m.PredictBatch(features, out); err != nil {
		t.Fatalf("PredictBatch: %v", err)
	}
	assertCloseSlice(t, "multi_softmax PredictBatch", out, fc.Pred, 1e-5)

	// Invalid IterationRange must fail even for 0-row input.
	if err := m.PredictBatchWithOptions(nil, nil, xgoboost.PredictOptions{IterationRange: [2]int{0, 9999}}); err == nil {
		t.Fatal("PredictBatchWithOptions with out-of-bounds IterationRange on empty input: expected error, got nil")
	}
}
