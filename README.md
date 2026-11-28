# xgoboost

High-speed XGBoost inference library in pure Go (no Cgo), accelerated with Go 1.27's experimental `simd` package (`GOEXPERIMENT=simd`).

## Status & Contributing

Even though `xgoboost` is feature-complete for most inference workloads and validated against the official XGBoost test suite, **it will remain in beta (`v0.x`) for as long as Go's `simd` package stays behind `GOEXPERIMENT=simd`**. Once Go's SIMD support graduates from experimental status, we plan to cut `v1.0.0`.

Issues, bug reports, benchmark feedback, and pull requests are very welcome! Feel free to open an issue or submit a contribution if you encounter a missing feature, edge case, or optimization opportunity.

## Features

- **Native Formats:** Reads both **JSON (`.json`)** and **Universal Binary JSON (`.ubj`)** models directly from XGBoost ($\ge 2.x$).
- **Boosters & Splits:**
  - `gbtree`, `dart` (including `weight_drop`, `normalize_type = "tree"` & `"forest"`, `num_parallel_tree > 1`), and `gblinear` (single- and multi-group linear models)
  - Numerical splits ($x_f < \theta$) with branchless IEEE-754 `NaN` handling (`default_left`) and custom `Missing` sentinel support
  - Native categorical splits (`split_type = 1`, One-Hot & Partition, including $>64$ categories)
  - Vector `base_score` (XGBoost $\ge 2.1$ / $3.x$ multi-class / multi-target base scores) & per-row `BaseMargin` overrides
  - Multi-target & multi-label models (`num_target > 1`) as well as vector-leaf trees (`multi_strategy = "multi_output_tree"`)
- **Inference Controls & Metadata:**
  - `PredictOptions` across all single and batch methods: `IterationRange` (e.g. `[0, best_iteration+1)`), custom `Missing` sentinel, per-row `BaseMargin`, and multi-core `Threads`
  - Leaf index prediction (`PredictLeaf`, `PredictLeafRow`, `PredictLeafBatch`, `PredictLeafBatchRows`)
  - Model attributes & early-stopping metadata (`Attributes()`, `Attribute()`, `BestIteration()`, `BestScore()`, `NumBoostedRounds()`)
- **Objectives & Link Functions:**
  - `reg:squarederror`, `reg:absoluteerror`, `reg:pseudohubererror`, `reg:quantileerror`, `binary:logitraw`, `rank:pairwise`, `rank:ndcg`, `rank:map`
  - `binary:logistic`, `reg:logistic` (SIMD-vectorized sigmoid via `MulAdd`)
  - `binary:hinge`
  - `multi:softprob`, `multi:softmax`
  - `count:poisson`, `reg:gamma`, `reg:tweedie`, `survival:cox`, `survival:aft` (SIMD-vectorized `exp`)
- **Verified against the official XGBoost prediction test suite:** Passes all 46 reference scenarios (92 models in `.json` and `.ubj`) from `xgboost.testing` & `tests/python/test_predict.py`.
- **Zero-Allocation in steady state:** Goroutine-safe `Model` with pooled scratch buffers (`0 allocs/op`).
- **Portable Fallback:** Compiles and runs without `GOEXPERIMENT=simd` using a branchless scalar fallback.

## Installation

Requires **Go 1.27** or newer (pure Go, no Cgo, zero external dependencies).

```bash
go get github.com/Fabianexe/xgoboost@latest
```

To pin a specific tagged beta release:

```bash
go get github.com/Fabianexe/xgoboost@v0.1.0
```

Build or run your application with `GOEXPERIMENT=simd` to enable hardware SIMD acceleration (omitting it automatically uses the portable scalar fallback):

```bash
GOEXPERIMENT=simd go build ./...
```

## Quickstart

```go
package main

import (
	"fmt"
	"log"

	"github.com/Fabianexe/xgoboost"
)

func main() {
	model, err := xgoboost.LoadFile("testdata/models/bin_d6.ubj")
	if err != nil {
		log.Fatal(err)
	}

	// Single-row inference using the simple Predict method
	row := make([]float32, model.NumFeatures())
	singleOut, err := model.Predict(row)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Single Prediction: %.6f\n", singleOut[0])

	// Batch inference using the same Predict method (multiple rows / [][]float32)
	rows := make([][]float32, 1024)
	for i := range rows {
		rows[i] = make([]float32, model.NumFeatures())
	}
	batchOut, err := model.Predict(rows...)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Batch Predictions: %d values\n", len(batchOut))
}
```

Build and test with hardware SIMD enabled:

```bash
GOEXPERIMENT=simd go test -v ./...
GOEXPERIMENT=simd go test -bench=BenchmarkInference -benchmem
```

## Validation against the Official XGBoost Test Suite

`xgoboost` is tested directly against the reference implementation (`libxgboost`) and the test scenarios from `xgboost.testing` (`test_predict.py`, `test_categorical.py`, `test_dart.py`, `test_objectives.py`; requires Python with `xgboost`, `numpy`, and `scikit-learn`):

```bash
python3 testdata/run_xgb_testsuite.py
```

All **46 test scenarios (92 models in `.json` and `.ubj`)** pass with both `GOEXPERIMENT=simd` and the scalar fallback across all `Predict` and `PredictLeaf` methods (`< 1e-5` relative tolerance against `libxgboost`):
- **Official `xgboost.testing` datasets:** `cancer` (`binary:logistic`, `hist` & `exact`), `digits` (10 classes, `multi:softmax`, `multi:softprob`, `multi_output_tree`, `num_parallel_tree = 2`), `sparse` (75% & 95% `NaN` sparsity), `mtreg` (multi-target regression with `one_output_per_tree` & `multi_output_tree`), `multilabel` (4 classes), and `quantile_multi_alpha` (`[0.1, 0.5, 0.9]`).
- **All 17 XGBoost objectives:** `reg:squarederror`, `reg:absoluteerror`, `reg:pseudohubererror`, `reg:quantileerror`, `reg:logistic`, `reg:gamma`, `reg:tweedie`, `binary:logistic`, `binary:logitraw`, `binary:hinge`, `count:poisson`, `survival:cox`, `survival:aft` (`normal` & `logistic`), `multi:softprob`, `multi:softmax`, `rank:pairwise`, `rank:ndcg`, `rank:map`.
- **Tree structures & boosters:** `exact`, `approx`, `hist`, `depthwise`, `lossguide` ($>32$ and $>64$ leaves), Boosted Random Forests (`num_parallel_tree = 4`), `boost_from_average = 0/1`, custom scalar & vector `base_score`, empty ensembles (`num_boost_round = 0`), `dart` (`tree` and `forest` normalization), and `gblinear` (`reg:squarederror`, `binary:logistic`, `multi:softprob`).
- **Inference options & edge cases:** `IterationRange`, custom `Missing` sentinels (`-999.0`), per-row `BaseMargin`, multi-core `Threads: 4`, `PredictLeaf*`, exact split thresholds (`x == split_condition`), `nextafter(thr, ±inf)`, `NaN`, `+Inf`, `-Inf`, `-0.0`, `float32.max/min`, and categorical One-Hot and Partition splits with $>64$ categories (multi-word bitsets), unseen categories, `-1`, and `NaN`.

## Advanced Inference Options & Leaf Prediction

`PredictRow*`, `PredictBatch*`, `PredictBatchRows*`, and `PredictLeaf{Row,Batch,BatchRows}` provide `*WithOptions` variants accepting `xgoboost.PredictOptions`:

```go
// Early stopping: inspect learner attributes and evaluate up to best_iteration
bestIter, hasBest := model.BestIteration()
var iterRange [2]int
if hasBest {
	iterRange = [2]int{0, bestIter + 1}
}

err := model.PredictBatchWithOptions(flatFeatures, out, xgoboost.PredictOptions{
	IterationRange: iterRange,
	Missing:        -999.0,
	UseMissing:     true,
	BaseMargin:     perRowOffsets, // optional, length nRows * model.NumGroups()
	Threads:        4,             // parallel block workers for large batches
})

// Predict reached XGBoost leaf node IDs: shape [nRows * model.NumLeafTrees()]
leaves, err := model.PredictLeaf(rows...)
```

## Which `Predict` Method Should You Use?

### Simple Entry Point: `Predict(rows ...[]float32)`
For getting started quickly, **`Predict(rows ...[]float32)`** is the easiest method to use: it accepts both a single row (`model.Predict(row)`) and multiple rows (`model.Predict(row1, row2)` or `model.Predict(rows...)`), automatically dispatches between single-row and batch inference, and returns a newly allocated `[]float32` result slice. Because it allocates the return slice on the heap on every call (and takes `[][]float32` inputs), it is less optimal than the specialized zero-allocation methods below.

---

### Maximum Performance (`0 allocs/op`): Specialized Methods by Scenario

For production high-throughput and low-latency paths, the specialized methods (with a caller-reused `out` slice) deliver maximum performance with zero garbage-collector allocations:

| Scenario | Recommended Method | Reason |
| :--- | :--- | :--- |
| **1. Single row ($B = 1$)** | `PredictSingle(row)` / `PredictRow(row, out)` | Uses **Top-2 SIMD Tree-Striping** (~3.7× faster than a 1-row batch tile) and runs with **0 allocations**. |
| **2. Batch is already flat (`[]float32`)** | `PredictBatch(flat, out)` | **Fastest option with `0 allocs/op`**. Do not slice it into `[][]float32` first — building slice headers (`24 bytes × B`) adds unnecessary allocations and overhead. |
| **3. Batch is already row-wise (`[][]float32`)** | `PredictBatchRows(rows, out)` | Transposes the rows directly into the SIMD tile (**`0 allocs/op`**). Do not manually copy it into a flat `[]float32` first! |
| **4. Input must be constructed (free choice)** | **Build flat `[]float32`** + `PredictBatch(flat, out)` | A single flat buffer (`make([]float32, B*F)`) needs only **1 allocation** instead of $B+1$, contains no pointers (`noscan` for Go GC), and maximizes CPU cache & prefetcher efficiency. |

### Scenario Details

#### 1. Single row ($B = 1$)
- Use **`PredictSingle(row)`** (for scalar output) or **`PredictRow(row, out)`** (for multi-output/multi-class). Batch methods pad the SIMD tile to $V$ lanes even for a single sample (~1500 ns vs. ~400 ns).

#### 2. Batch is already flat (`[]float32`)
*(e.g., from Arrow/Parquet, binary protocols, shared memory, or pooled buffers)*
- Always use **`PredictBatch(flat, out)`** (or `PredictBatchMargin`). It avoids intermediate allocations (`0 allocs/op`) and reads with a constant stride directly into the SIMD tile.

#### 3. Batch is already row-wise (`[][]float32`)
*(e.g., from JSON/CSV requests, database rows, or per-object feature extractors)*
- **For maximum performance with zero allocations:** Call **`PredictBatchRows(rows, out)`** with a reused `out` slice (`0 allocs/op`).
- **What to avoid:** Manually copying an existing `[][]float32` into a flat `[]float32` just to call `PredictBatch` — `PredictBatchRows` reads directly from the row slices while building the internal SIMD tile in a single pass.

#### 4. Input still needs to be built (choice between flat `[]float32` vs. row-wise `[][]float32`)
When you can choose how to lay out the batch in memory during feature engineering:
- **Always build a flat `[]float32` of length `nRows * model.NumFeatures()`** (ideally from a `sync.Pool` or reused buffer) and call **`PredictBatch(flat, out)`**:
  1. **1 allocation instead of $B+1$:** A `[][]float32` with 1024 rows requires 1024 individual row slices plus the outer slice.
  2. **No Garbage Collector overhead (`noscan`):** A `[]float32` contains no pointers, so Go's GC skips scanning it completely. A `[][]float32` contains $B$ pointers that the GC must scan.
  3. **Best cache locality:** All features sit contiguously in memory (`flat[r*F + f]`).

## SIMD Methodology

1. **Branchless `NaN` Routing via Doubled Feature Vector:**
   Each feature $c$ used by the model is stored once as its raw value (`x[c]`) and once with `NaN -> -Inf` (`x[Fu+c]`, via SIMD `x.IfElse(x.Equal(x), -Inf)`).
   - Nodes with `default_left = false` read `x[c]`: for `NaN`, `NaN < thr` in IEEE-754 automatically evaluates to `false` (Right).
   - Nodes with `default_left = true` read `x[Fu+c]`: for `NaN`, `-Inf < thr` automatically evaluates to `true` (Left).
   Missing-value handling therefore costs **zero extra instructions** in the hot SIMD kernel.
2. **Batch-Tile SIMD QuickScorer (`PredictBatch` / `PredictBatchRows` / `PredictLeafBatch`):**
   - Input batches are transposed block-by-block into an L1-cache-friendly feature-major tile `tile[off2 * BlockSize + sample]`.
   - All SIMD lanes evaluate the same tree node simultaneously across $4 \times V$ samples (100% contiguous vector loads via `simd.LoadFloat32s`, no gather, no path divergence):
     ```go
     goesLeft := xVec.Less(threshVec).ToInt32s().ToBits()
     acc       = acc.And(nodeMaskVec.Or(goesLeft))
     ```
   - The exit leaf is computed after the tree finishes via `bits.TrailingZeros32(acc[sample])`.
3. **Hybrid Top-4 SIMD QuickScorer + Subtree Walk for Deep Trees ($L > 32$):**
   For deep trees (`max_depth >= 6`), the top 4 levels ($\le 15$ internal nodes, $\le 16$ exits) are evaluated branchlessly with the 32-bit SIMD QuickScorer (`kernelW1`), and only the entered subtree is then traversed in breadth-first layout.
4. **Top-2 SIMD Tree-Striping for Single-Row Inference (`PredictSingle` / `PredictRow`):**
   For single samples ($B = 1$), the top 2 levels ($\le 3$ nodes, 4 exits) of $V$ trees are evaluated simultaneously in a single SIMD register, eliminating the most expensive 50/50 branch mispredictions near the tree roots.

## Benchmarks (Apple M1 Max, `darwin/arm64`, 128-bit NEON)

### Internal Method Comparison (`xgoboost`)

| Model | Naive Tree Walk (Margin) | `PredictRowStripeMargin` (Top-2 SIMD Stripe, $B=1$) | `PredictBatch` (Batch-Tile SIMD, $B=1024$) | Speedup (Batch vs. Naive) |
| :--- | ---: | ---: | ---: | ---: |
| `reg_d4` (40 trees, depth 4) | 761.6 ns/row | 402.4 ns/row | **185.7 ns/row** | **4.1×** |
| `bin_d6` (40 trees, depth 6 + Sigmoid) | 1150.0 ns/row | 646.8 ns/row | **417.5 ns/row** | **2.8×** |
| `multi_softprob_d5` (60 trees, 4 classes + Softmax) | 1565.0 ns/row | 720.3 ns/row | **461.4 ns/row** | **3.4×** |
| `deep_d10` (8 trees, depth 10, ~500 leaves) | 322.0 ns/row | 241.1 ns/row | **184.8 ns/row** | **1.7×** |

### Comparison of `Predict`, `PredictBatch`, and `PredictBatchRows` (`BenchmarkPredictMethods`)

Reproducible via `GOEXPERIMENT=simd go test -bench=BenchmarkPredictMethods` (model `reg_d4`, 40 trees, depth 4):

| Input Layout | Batch $B$ | `PredictBatch` | `PredictBatchRows` | `Predict` | Allocations (`Batch` / `BatchRows` / `Predict`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`FlatInput` (`[]float32`)** | 1 | 1507.0 ns/row | 1458.0 ns/row | **402.2 ns/row** | `0` / `0` / `1 alloc (4 B)` |
| *(Conversion needed for `PredictBatchRows` & `Predict`)* | 16 | **193.7 ns/row** | 202.5 ns/row | 202.4 ns/row | `0` / `1 alloc (384 B)` / `2 allocs (448 B)` |
| | 64 | **192.5 ns/row** | 197.8 ns/row | 199.5 ns/row | `0` / `1 alloc (1.8 KB)` / `2 allocs (2.0 KB)` |
| | 256 | **185.5 ns/row** | 188.5 ns/row | 195.0 ns/row | `0` / `1 alloc (6.5 KB)` / `2 allocs (7.6 KB)` |
| | 1024 | **183.8 ns/row** | 189.0 ns/row | 189.8 ns/row | `0` / `1 alloc (27 KB)` / `2 allocs (31 KB)` |
| | 4096 | **184.5 ns/row** | 187.3 ns/row | 187.8 ns/row | `0` / `1 alloc (98 KB)` / `2 allocs (115 KB)` |
| **`NonFlatInput` (`[][]float32`)** | 1 | 1498.0 ns/row | 1464.0 ns/row | **401.3 ns/row** | `1 alloc (48 B)` / `0` / `1 alloc (4 B)` |
| *(Conversion needed for `PredictBatch`)* | 16 | 205.6 ns/row | 198.1 ns/row | **196.4 ns/row** | `1 alloc (641 B)` / `0` / `1 alloc (64 B)` |
| | 64 | 198.9 ns/row | 192.0 ns/row | **191.0 ns/row** | `1 alloc (2.7 KB)` / `0` / `1 alloc (256 B)` |
| | 256 | 190.4 ns/row | 187.3 ns/row | **186.3 ns/row** | `1 alloc (10 KB)` / `0` / `1 alloc (1.0 KB)` |
| | 1024 | 189.3 ns/row | **183.6 ns/row** | 184.6 ns/row | `1 alloc (41 KB)` / `0` / `1 alloc (4.1 KB)` |
| | 4096 | 189.6 ns/row | **184.2 ns/row** | 185.1 ns/row | `1 alloc (164 KB)` / `0` / `1 alloc (16 KB)` |

### Comparison against Original XGBoost (XGBoost 2.1.4, `nthread=1`)

Reproducible via `python3 testdata/bench_vs_xgboost.py` (requires Python with `xgboost` and `numpy`) or `GOEXPERIMENT=simd go test -bench=BenchmarkVsXGBoost`. Measures both the Python API (`booster.inplace_predict`) and the native C++ library directly (`libxgboost.dylib` via `XGBoosterPredictFromDense` without Python wrapper overhead):

| Model | Batch $B$ | Original XGBoost (Python `inplace_predict`) | Original XGBoost (C++ `libxgboost` C-API) | `xgoboost` (Go SIMD) | Speedup vs. C++ `libxgboost` | Speedup vs. Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reg_d4` | 1 | 134280.0 ns/row | 10422.8 ns/row | **388.8 ns/row** | **26.81×** | **345.37×** |
| `reg_d4` | 16 | 8288.9 ns/row | 878.5 ns/row | **192.7 ns/row** | **4.56×** | **43.01×** |
| `reg_d4` | 64 | 2346.3 ns/row | 549.8 ns/row | **189.9 ns/row** | **2.89×** | **12.36×** |
| `reg_d4` | 256 | 920.8 ns/row | 430.4 ns/row | **183.6 ns/row** | **2.34×** | **5.02×** |
| `reg_d4` | 1024 | 556.2 ns/row | 423.2 ns/row | **184.3 ns/row** | **2.30×** | **3.02×** |
| `reg_d4` | 4096 | 456.4 ns/row | 424.9 ns/row | **185.2 ns/row** | **2.29×** | **2.46×** |
| `bin_d6` | 1 | 132359.3 ns/row | 9838.3 ns/row | **607.0 ns/row** | **16.21×** | **218.05×** |
| `bin_d6` | 16 | 8625.1 ns/row | 1193.0 ns/row | **356.5 ns/row** | **3.35×** | **24.19×** |
| `bin_d6` | 64 | 2657.8 ns/row | 768.7 ns/row | **354.9 ns/row** | **2.17×** | **7.49×** |
| `bin_d6` | 256 | 1353.1 ns/row | 872.3 ns/row | **366.5 ns/row** | **2.38×** | **3.69×** |
| `bin_d6` | 1024 | 1009.4 ns/row | 859.5 ns/row | **387.8 ns/row** | **2.22×** | **2.60×** |
| `bin_d6` | 4096 | 889.9 ns/row | 855.3 ns/row | **405.6 ns/row** | **2.11×** | **2.19×** |
| `multi_softprob_d5` | 1 | 129639.5 ns/row | 9948.4 ns/row | **700.2 ns/row** | **14.21×** | **185.15×** |
| `multi_softprob_d5` | 16 | 8617.4 ns/row | 1241.0 ns/row | **475.3 ns/row** | **2.61×** | **18.13×** |
| `multi_softprob_d5` | 64 | 2806.4 ns/row | 972.7 ns/row | **470.0 ns/row** | **2.07×** | **5.97×** |
| `multi_softprob_d5` | 256 | 1393.9 ns/row | 870.9 ns/row | **461.1 ns/row** | **1.89×** | **3.02×** |
| `multi_softprob_d5` | 1024 | 1065.9 ns/row | 917.6 ns/row | **461.3 ns/row** | **1.99×** | **2.31×** |
| `multi_softprob_d5` | 4096 | 959.0 ns/row | 931.7 ns/row | **462.9 ns/row** | **2.01×** | **2.07×** |
| `deep_d10` | 1 | 131641.3 ns/row | 9438.9 ns/row | **238.1 ns/row** | **39.64×** | **552.88×** |
| `deep_d10` | 16 | 8285.5 ns/row | 839.0 ns/row | **188.1 ns/row** | **4.46×** | **44.05×** |
| `deep_d10` | 64 | 2414.7 ns/row | 440.0 ns/row | **187.5 ns/row** | **2.35×** | **12.88×** |
| `deep_d10` | 256 | 851.5 ns/row | 343.0 ns/row | **186.3 ns/row** | **1.84×** | **4.57×** |
| `deep_d10` | 1024 | 460.8 ns/row | 386.5 ns/row | **187.8 ns/row** | **2.06×** | **2.45×** |
| `deep_d10` | 4096 | 340.7 ns/row | 295.8 ns/row | **188.0 ns/row** | **1.57×** | **1.81×** |
| `dart_d4` | 1 | 142366.8 ns/row | 18586.2 ns/row | **253.8 ns/row** | **73.23×** | **560.94×** |
| `dart_d4` | 16 | 10873.6 ns/row | 2347.7 ns/row | **105.6 ns/row** | **22.23×** | **102.97×** |
| `dart_d4` | 64 | 3556.0 ns/row | 1634.6 ns/row | **102.9 ns/row** | **15.89×** | **34.56×** |
| `dart_d4` | 256 | 1571.9 ns/row | 1069.9 ns/row | **100.0 ns/row** | **10.70×** | **15.73×** |
| `dart_d4` | 1024 | 1095.4 ns/row | 936.5 ns/row | **100.0 ns/row** | **9.36×** | **10.95×** |
| `dart_d4` | 4096 | 962.1 ns/row | 922.8 ns/row | **99.7 ns/row** | **9.25×** | **9.65×** |
| `poisson_d4` | 1 | 135042.0 ns/row | 9052.4 ns/row | **239.1 ns/row** | **37.86×** | **564.79×** |
| `poisson_d4` | 16 | 8383.3 ns/row | 725.5 ns/row | **102.8 ns/row** | **7.06×** | **81.55×** |
| `poisson_d4` | 64 | 2194.5 ns/row | 323.8 ns/row | **101.3 ns/row** | **3.20×** | **21.66×** |
| `poisson_d4` | 256 | 672.3 ns/row | 209.2 ns/row | **98.3 ns/row** | **2.13×** | **6.84×** |
| `poisson_d4` | 1024 | 296.7 ns/row | 182.6 ns/row | **98.6 ns/row** | **1.85×** | **3.01×** |
| `poisson_d4` | 4096 | 228.6 ns/row | 183.1 ns/row | **98.3 ns/row** | **1.86×** | **2.33×** |
