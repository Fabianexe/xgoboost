# XGoBoost

High-speed XGBoost inference library in pure Go (no Cgo), accelerated with Go 1.27's experimental `simd` package (`GOEXPERIMENT=simd`).

## Features

- **Native Formats:** Reads both **JSON (`.json`)** and **Universal Binary JSON (`.ubj`)** models directly from XGBoost ($\ge 2.x$).
- **Boosters & Splits:**
  - `gbtree` and `dart` (including `weight_drop`, `normalize_type = "tree"` & `"forest"`, `num_parallel_tree > 1`)
  - Numerical splits ($x_f < \theta$) with branchless IEEE-754 `NaN` handling (`default_left`)
  - Native categorical splits (`split_type = 1`, One-Hot & Partition, including $>64$ categories)
  - Multi-target & multi-label models (`num_target > 1`) as well as vector-leaf trees (`multi_strategy = "multi_output_tree"`)
- **Objectives & Link Functions:**
  - `reg:squarederror`, `reg:absoluteerror`, `reg:pseudohubererror`, `reg:quantileerror`, `binary:logitraw`, `rank:pairwise`, `rank:ndcg`, `rank:map`
  - `binary:logistic`, `reg:logistic` (SIMD-vectorized sigmoid via `MulAdd`)
  - `binary:hinge`
  - `multi:softprob`, `multi:softmax`
  - `count:poisson`, `reg:gamma`, `reg:tweedie`, `survival:cox`, `survival:aft` (SIMD-vectorized `exp`)
- **Verified against the official XGBoost prediction test suite:** Passes all 41 reference scenarios (82 models in `.json` and `.ubj`) from `xgboost.testing` & `tests/python/test_predict.py`.
- **Zero-Allocation in steady state:** Goroutine-safe `Model` with pooled scratch buffers (`0 allocs/op`).
- **Portable Fallback:** Compiles and runs without `GOEXPERIMENT=simd` using a branchless scalar fallback.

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

`XGoBoost` is tested directly against the reference implementation (`libxgboost`) and the test scenarios from `xgboost.testing` (`test_predict.py`, `test_categorical.py`, `test_dart.py`, `test_objectives.py`):

```bash
python3 testdata/run_xgb_testsuite.py
```

All **41 test scenarios (82 models in `.json` and `.ubj`)** pass with both `GOEXPERIMENT=simd` and the scalar fallback across all `Predict` methods (`< 1e-5` relative tolerance against `libxgboost`):
- **Official `xgboost.testing` datasets:** `cancer` (`binary:logistic`, `hist` & `exact`), `digits` (10 classes, `multi:softmax`, `multi:softprob` & `multi_output_tree`), `sparse` (75% & 95% `NaN` sparsity), `mtreg` (multi-target regression with `one_output_per_tree` & `multi_output_tree`), `multilabel` (4 classes), and `quantile_multi_alpha` (`[0.1, 0.5, 0.9]`).
- **All 17 XGBoost objectives:** `reg:squarederror`, `reg:absoluteerror`, `reg:pseudohubererror`, `reg:quantileerror`, `reg:logistic`, `reg:gamma`, `reg:tweedie`, `binary:logistic`, `binary:logitraw`, `binary:hinge`, `count:poisson`, `survival:cox`, `survival:aft` (`normal` & `logistic`), `multi:softprob`, `multi:softmax`, `rank:pairwise`, `rank:ndcg`, `rank:map`.
- **Tree structures & boosters:** `exact`, `approx`, `hist`, `depthwise`, `lossguide` ($>32$ and $>64$ leaves), Boosted Random Forests (`num_parallel_tree = 4`), `boost_from_average = 0/1`, custom `base_score`, empty ensembles (`num_boost_round = 0`), and `dart` (`tree` and `forest` normalization).
- **Numerical & categorical edge cases:** Exact split thresholds (`x == split_condition`), `nextafter(thr, ±inf)`, `NaN`, `+Inf`, `-Inf`, `-0.0`, `float32.max/min`, and categorical One-Hot and Partition splits with $>64$ categories (multi-word bitsets), unseen categories, `-1`, and `NaN`.

## Which `Predict` Method Should You Use?

### Simple Entry Point: `Predict(rows ...[]float32)`
For getting started quickly, **`Predict(rows ...[]float32)`** is the easiest method to use: it accepts both a single row (`model.Predict(row)`) and multiple rows (`model.Predict(row1, row2)` or `model.Predict(rows...)`), automatically dispatches between single-row and batch inference, and returns a newly allocated `[]float32` result slice. Because it allocates the return slice on the heap on every call (and takes `[][]float32` inputs), it is less optimal than the specialized zero-allocation methods below.

---

### Maximum Performance (`0 allocs/op`): Specialized Methods by Scenario

For production high-throughput and low-latency paths, the specialized methods (with a caller-reused `out` slice) deliver maximum performance with zero garbage-collector allocations:

| Scenario | Recommended Method | Reason |
| :--- | :--- | :--- |
| **1. Single row ($B = 1$)** | `PredictSingle(row)` / `PredictRow(row, out)` | Uses **Top-2 SIMD Tree-Striping** (~3.6× faster than a 1-row batch tile) and runs with **0 allocations**. |
| **2. Batch is already flat (`[]float32`)** | `PredictBatch(flat, out)` | **Fastest option with `0 allocs/op`**. Do not slice it into `[][]float32` first — building slice headers (`24 bytes × B`) adds unnecessary allocations and overhead. |
| **3. Batch is already row-wise (`[][]float32`)** | `PredictBatchRows(rows, out)` | Transposes the rows directly into the SIMD tile (**`0 allocs/op`**). Do not manually copy it into a flat `[]float32` first! |
| **4. Input must be constructed (free choice)** | **Build flat `[]float32`** + `PredictBatch(flat, out)` | A single flat buffer (`make([]float32, B*F)`) needs only **1 allocation** instead of $B+1$, contains no pointers (`noscan` for Go GC), and maximizes CPU cache & prefetcher efficiency. |

### Scenario Details

#### 1. Input is already flat (`[]float32`)
*(e.g., from Arrow/Parquet, binary protocols, shared memory, or pooled buffers)*
- **For $B \ge 2$:** Always use **`PredictBatch(flat, out)`** (or `PredictBatchMargin`). It avoids intermediate allocations (`0 allocs/op`) and reads with a constant stride directly into the SIMD tile.
- **For $B = 1$:** Use **`PredictSingle(flat)`** (for scalar output) or **`PredictRow(flat, out)`** (for multi-output/multi-class), because batch methods must pad the SIMD tile to $V$ lanes for a single row (~1450 ns vs. ~398 ns).

#### 2. Input is already row-wise (`[][]float32`)
*(e.g., from JSON/CSV requests, database rows, or per-object feature extractors)*
- **For maximum performance with zero allocations:** Call **`PredictBatchRows(rows, out)`** with a reused `out` slice (`0 allocs/op`).
- **What to avoid:** Manually copying an existing `[][]float32` into a flat `[]float32` just to call `PredictBatch` — `PredictBatchRows` reads directly from the row slices while building the internal SIMD tile in a single pass.

#### 3. Input still needs to be built (choice between flat `[]float32` vs. row-wise `[][]float32`)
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
2. **Batch-Tile SIMD QuickScorer (`PredictBatch` / `PredictBatchMargin`):**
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

### Internal Method Comparison (`XGoBoost`)

| Model | Naive Tree Walk | `PredictRow` (Top-2 SIMD Stripe, $B=1$) | `PredictBatch` (Batch-Tile SIMD, $B=1024$) | Speedup (Batch vs. Naive) |
| :--- | ---: | ---: | ---: | ---: |
| `reg_d4` (40 trees, depth 4) | 754.8 ns/row | 396.3 ns/row | **182.5 ns/row** | **4.1×** |
| `bin_d6` (40 trees, depth 6 + Sigmoid) | 1121.0 ns/row | 621.6 ns/row | **389.6 ns/row** | **2.9×** |
| `multi_softprob_d5` (60 trees, 4 classes) | 1494.0 ns/row | 713.0 ns/row | **434.3 ns/row** | **3.4×** |
| `deep_d10` (8 trees, depth 10, ~500 leaves) | 345.7 ns/row | 237.8 ns/row | **182.8 ns/row** | **1.9×** |

### Comparison of `Predict`, `PredictBatch`, and `PredictBatchRows` (`BenchmarkPredictMethods`)

Reproducible via `GOEXPERIMENT=simd go test -bench=BenchmarkPredictMethods` (model `reg_d4`, 40 trees, depth 4):

| Input Layout | Batch $B$ | `PredictBatch` | `PredictBatchRows` | `Predict` | Allocations (`Batch` / `BatchRows` / `Predict`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`FlatInput` (`[]float32`)** | 1 | 1453.0 ns/row | 1459.0 ns/row | **398.8 ns/row** | `0` / `0` / `1 alloc (4 B)` |
| *(Conversion needed for `PredictBatchRows` & `Predict`)* | 16 | **192.7 ns/row** | 199.9 ns/row | 202.4 ns/row | `0` / `1 alloc (384 B)` / `2 allocs (448 B)` |
| | 64 | **190.5 ns/row** | 194.4 ns/row | 206.9 ns/row | `0` / `1 alloc (1.8 KB)` / `2 allocs (2.0 KB)` |
| | 256 | **184.4 ns/row** | 188.8 ns/row | 190.0 ns/row | `0` / `1 alloc (6.5 KB)` / `2 allocs (7.6 KB)` |
| | 1024 | **184.7 ns/row** | 187.2 ns/row | 187.1 ns/row | `0` / `1 alloc (27 KB)` / `2 allocs (31 KB)` |
| | 4096 | **184.6 ns/row** | 188.5 ns/row | 188.7 ns/row | `0` / `1 alloc (98 KB)` / `2 allocs (115 KB)` |
| **`NonFlatInput` (`[][]float32`)** | 1 | 1467.0 ns/row | 1447.0 ns/row | **398.4 ns/row** | `1 alloc (48 B)` / `0` / `1 alloc (4 B)` |
| *(Conversion needed for `PredictBatch`)* | 16 | 202.2 ns/row | 209.6 ns/row | **195.9 ns/row** | `1 alloc (641 B)` / `0` / `1 alloc (64 B)` |
| | 64 | 196.7 ns/row | **191.0 ns/row** | 192.3 ns/row | `1 alloc (2.7 KB)` / `0` / `1 alloc (257 B)` |
| | 256 | 191.4 ns/row | 185.8 ns/row | **184.4 ns/row** | `1 alloc (10 KB)` / `0` / `1 alloc (1.0 KB)` |
| | 1024 | 189.3 ns/row | **184.8 ns/row** | 185.7 ns/row | `1 alloc (41 KB)` / `0` / `1 alloc (4.1 KB)` |
| | 4096 | 203.1 ns/row | 185.2 ns/row | **184.5 ns/row** | `1 alloc (164 KB)` / `0` / `1 alloc (16 KB)` |

### Comparison against Original XGBoost (XGBoost 2.1.4, `nthread=1`)

Reproducible via `python3 testdata/bench_vs_xgboost.py` or `GOEXPERIMENT=simd go test -bench=BenchmarkVsXGBoost`. Measures both the Python API (`booster.inplace_predict`) and the native C++ library directly (`libxgboost.dylib` via `XGBoosterPredictFromDense` without Python wrapper overhead):

| Model | Batch $B$ | Original XGBoost (Python `inplace_predict`) | Original XGBoost (C++ `libxgboost` C-API) | `XGoBoost` (Go SIMD) | Speedup vs. C++ `libxgboost` | Speedup vs. Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `reg_d4` | 1 | 128538.7 ns/row | 10729.8 ns/row | **388.4 ns/row** | **27.63×** | **330.94×** |
| `reg_d4` | 16 | 7864.1 ns/row | 886.3 ns/row | **192.9 ns/row** | **4.59×** | **40.77×** |
| `reg_d4` | 64 | 2351.6 ns/row | 477.9 ns/row | **189.6 ns/row** | **2.52×** | **12.40×** |
| `reg_d4` | 256 | 914.7 ns/row | 447.2 ns/row | **193.8 ns/row** | **2.31×** | **4.72×** |
| `reg_d4` | 1024 | 551.4 ns/row | 437.0 ns/row | **183.5 ns/row** | **2.38×** | **3.00×** |
| `reg_d4` | 4096 | 526.6 ns/row | 430.3 ns/row | **183.8 ns/row** | **2.34×** | **2.87×** |
| `bin_d6` | 1 | 121558.8 ns/row | 10019.0 ns/row | **596.7 ns/row** | **16.79×** | **203.72×** |
| `bin_d6` | 16 | 8015.1 ns/row | 1182.6 ns/row | **357.7 ns/row** | **3.31×** | **22.41×** |
| `bin_d6` | 64 | 2560.8 ns/row | 772.5 ns/row | **356.0 ns/row** | **2.17×** | **7.19×** |
| `bin_d6` | 256 | 1344.1 ns/row | 879.1 ns/row | **368.2 ns/row** | **2.39×** | **3.65×** |
| `bin_d6` | 1024 | 1016.7 ns/row | 843.5 ns/row | **394.8 ns/row** | **2.14×** | **2.58×** |
| `bin_d6` | 4096 | 922.1 ns/row | 876.0 ns/row | **404.5 ns/row** | **2.17×** | **2.28×** |
| `multi_softprob_d5` | 1 | 124382.8 ns/row | 10171.3 ns/row | **699.6 ns/row** | **14.54×** | **177.79×** |
| `multi_softprob_d5` | 16 | 8725.6 ns/row | 1253.5 ns/row | **472.5 ns/row** | **2.65×** | **18.47×** |
| `multi_softprob_d5` | 64 | 2548.8 ns/row | 814.2 ns/row | **469.8 ns/row** | **1.73×** | **5.43×** |
| `multi_softprob_d5` | 256 | 1383.4 ns/row | 883.3 ns/row | **462.0 ns/row** | **1.91×** | **2.99×** |
| `multi_softprob_d5` | 1024 | 1045.6 ns/row | 910.2 ns/row | **462.0 ns/row** | **1.97×** | **2.26×** |
| `multi_softprob_d5` | 4096 | 964.8 ns/row | 909.9 ns/row | **458.6 ns/row** | **1.98×** | **2.10×** |
| `deep_d10` | 1 | 120534.7 ns/row | 9488.4 ns/row | **235.8 ns/row** | **40.24×** | **511.17×** |
| `deep_d10` | 16 | 7786.4 ns/row | 855.8 ns/row | **190.4 ns/row** | **4.49×** | **40.90×** |
| `deep_d10` | 64 | 2152.3 ns/row | 439.9 ns/row | **194.4 ns/row** | **2.26×** | **11.07×** |
| `deep_d10` | 256 | 768.9 ns/row | 329.7 ns/row | **182.8 ns/row** | **1.80×** | **4.21×** |
| `deep_d10` | 1024 | 426.9 ns/row | 305.9 ns/row | **186.8 ns/row** | **1.64×** | **2.29×** |
| `deep_d10` | 4096 | 330.4 ns/row | 295.6 ns/row | **183.8 ns/row** | **1.61×** | **1.80×** |
| `dart_d4` | 1 | 130510.3 ns/row | 19445.2 ns/row | **250.3 ns/row** | **77.69×** | **521.42×** |
| `dart_d4` | 16 | 9249.1 ns/row | 2354.0 ns/row | **105.9 ns/row** | **22.23×** | **87.34×** |
| `dart_d4` | 64 | 3360.7 ns/row | 1568.6 ns/row | **102.7 ns/row** | **15.27×** | **32.72×** |
| `dart_d4` | 256 | 1527.1 ns/row | 1074.2 ns/row | **100.1 ns/row** | **10.73×** | **15.26×** |
| `dart_d4` | 1024 | 1057.1 ns/row | 943.1 ns/row | **98.7 ns/row** | **9.56×** | **10.71×** |
| `dart_d4` | 4096 | 968.2 ns/row | 924.8 ns/row | **99.2 ns/row** | **9.32×** | **9.76×** |
| `poisson_d4` | 1 | 121506.6 ns/row | 9204.2 ns/row | **235.0 ns/row** | **39.17×** | **517.05×** |
| `poisson_d4` | 16 | 7440.4 ns/row | 712.1 ns/row | **102.2 ns/row** | **6.97×** | **72.80×** |
| `poisson_d4` | 64 | 1994.7 ns/row | 315.5 ns/row | **101.8 ns/row** | **3.10×** | **19.59×** |
| `poisson_d4` | 256 | 654.2 ns/row | 215.3 ns/row | **99.5 ns/row** | **2.16×** | **6.57×** |
| `poisson_d4` | 1024 | 299.4 ns/row | 183.9 ns/row | **99.2 ns/row** | **1.85×** | **3.02×** |
| `poisson_d4` | 4096 | 218.8 ns/row | 182.7 ns/row | **117.7 ns/row** | **1.55×** | **1.86×** |
