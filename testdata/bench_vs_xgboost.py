"""Side-by-side benchmark: Go xgoboost (GOEXPERIMENT=simd) vs Original XGBoost (C++ libxgboost & Python).

Runs both implementations on the exact same models and test inputs (nthread=1 / single-core)
across batch sizes B in {1, 16, 64, 256, 1024, 4096} and prints a comparison table.
"""

import ctypes
import json
import os
import re
import subprocess
import time

import numpy as np
import xgboost as xgb
from xgboost.core import _LIB, c_bst_ulong, make_jcargs
from xgboost.data import _array_interface

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "testdata", "models")
MODELS = ["reg_d4", "bin_d6", "multi_softprob_d5", "deep_d10", "dart_d4", "poisson_d4"]
BATCH_SIZES = [1, 16, 64, 256, 1024, 4096]


def load_test_matrix(model_name, max_rows):
    with open(os.path.join(MODELS_DIR, f"{model_name}.cases.json")) as fh:
        fc = json.load(fh)
    F = fc["num_feature"]
    N = fc["num_rows"]
    raw = np.array([np.nan if v is None else v for v in fc["X"]], dtype=np.float32).reshape(N, F)
    repeats = (max_rows + N - 1) // N
    full = np.tile(raw, (repeats, 1))[:max_rows].copy()
    return full


def bench_xgboost(model_name, X_full):
    booster = xgb.Booster({"nthread": 1})
    booster.load_model(os.path.join(MODELS_DIR, f"{model_name}.ubj"))
    fn_dense = _LIB.XGBoosterPredictFromDense

    res_py = {}
    res_capi = {}

    for bs in BATCH_SIZES:
        X = np.ascontiguousarray(X_full[:bs])
        arr_if = _array_interface(X)
        args = make_jcargs(
            type=0,
            training=False,
            iteration_begin=0,
            iteration_end=0,
            missing=np.nan,
            strict_shape=False,
            cache_id=0,
        )
        shape = ctypes.POINTER(c_bst_ulong)()
        dims = c_bst_ulong()
        preds = ctypes.POINTER(ctypes.c_float)()
        p_handle = ctypes.c_void_p()
        byref_shape = ctypes.byref(shape)
        byref_dims = ctypes.byref(dims)
        byref_preds = ctypes.byref(preds)

        # Warmup
        for _ in range(15):
            fn_dense(booster.handle, arr_if, args, p_handle, byref_shape, byref_dims, byref_preds)
            booster.inplace_predict(X, validate_features=False)

        # 1. Raw C-API XGBoosterPredictFromDense
        iters_c = max(50, min(5000, int(300_000 // max(bs, 8))))
        t0 = time.perf_counter_ns()
        for _ in range(iters_c):
            fn_dense(booster.handle, arr_if, args, p_handle, byref_shape, byref_dims, byref_preds)
        t1 = time.perf_counter_ns()
        res_capi[bs] = (t1 - t0) / iters_c / bs

        # 2. Python booster.inplace_predict
        iters_py = max(30, min(3000, int(200_000 // max(bs, 8))))
        t0 = time.perf_counter_ns()
        for _ in range(iters_py):
            booster.inplace_predict(X, validate_features=False)
        t1 = time.perf_counter_ns()
        res_py[bs] = (t1 - t0) / iters_py / bs

    return res_capi, res_py


def bench_go():
    env = os.environ.copy()
    env["GOEXPERIMENT"] = "simd"
    proc = subprocess.run(
        ["go", "test", "-bench=^BenchmarkVsXGBoost$", "-benchtime=250ms", "-run=^$"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    res_go = {m: {} for m in MODELS}
    pattern = re.compile(r"BenchmarkVsXGBoost/([^/]+)/B(\d+)-\d+\s+\d+\s+[\d.]+\s+ns/op\s+([\d.]+)\s+ns/row")
    for line in proc.stdout.splitlines():
        m = pattern.search(line)
        if m:
            model_name, bs_str, ns_row = m.group(1), int(m.group(2)), float(m.group(3))
            if model_name in res_go:
                res_go[model_name][bs_str] = ns_row
    return res_go


def main():
    print("Running Go xgoboost (GOEXPERIMENT=simd) benchmarks...")
    go_results = bench_go()

    print("Running Original XGBoost (C++ libxgboost C-API & Python inplace_predict, nthread=1) benchmarks...\n")
    max_b = max(BATCH_SIZES)

    print("| Model | Batch B | Original XGBoost (Python `inplace_predict`) | Original XGBoost (C++ `libxgboost` C-API) | `xgoboost` (Go SIMD) | Speedup vs. C++ `libxgboost` | Speedup vs. Python |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for model_name in MODELS:
        X_full = load_test_matrix(model_name, max_b)
        capi, py = bench_xgboost(model_name, X_full)
        for bs in BATCH_SIZES:
            go_ns = go_results[model_name][bs]
            c_ns = capi[bs]
            py_ns = py[bs]
            sp_c = c_ns / go_ns
            sp_py = py_ns / go_ns
            print(
                f"| `{model_name}` | {bs:4d} | {py_ns:9.1f} ns/row | {c_ns:9.1f} ns/row | **{go_ns:7.1f} ns/row** | **{sp_c:5.2f}x** | **{sp_py:5.2f}x** |"
            )


if __name__ == "__main__":
    main()
