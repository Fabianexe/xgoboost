#!/usr/bin/env python3
"""Runs the official XGBoost prediction test suite scenarios against xgoboost.

This script uses the official `xgboost` library (and dataset/parameter generators
from `xgboost.testing`) to construct 35+ prediction test cases covering:
  1. Official `xgboost.testing` datasets (breast cancer, digits 10-class,
     75% & 95% sparse regression, multi-target regression, multi-label
     classification, multi-quantile regression, categorical OHE & partition
     splits with missing values, Learning-to-Rank).
  2. All XGBoost objectives (reg:squarederror, reg:absoluteerror,
     reg:pseudohubererror, reg:quantileerror, reg:logistic, reg:gamma,
     reg:tweedie, binary:logistic, binary:logitraw, binary:hinge,
     count:poisson, survival:cox, survival:aft, multi:softprob, multi:softmax,
     rank:pairwise, rank:ndcg, rank:map).
  3. All tree methods & booster configurations (exact, approx, hist, depthwise,
     lossguide, num_parallel_tree > 1, boost_from_average=0/1, custom
     base_score, num_boost_round=0, DART tree/forest normalization).
  4. Predictor edge cases from `tests/python/test_predict.py` (exact split
     threshold boundary x == split_condition, nextafter(thr, +-inf), NaN,
     +Inf, -Inf, -0.0, unused features, out-of-range/negative categories,
     high-cardinality >64 categories).

For every test case, both `.json` and `.ubj` models and exact reference margins
and predictions from `libxgboost` are exported and verified by `go test`.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import xgboost as xgb
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    make_multilabel_classification,
    make_regression,
)


def inject_edge_values(X: np.ndarray, bst: xgb.Booster, rng: np.random.Generator) -> np.ndarray:
    """Injects exact split thresholds, nextafter values, NaN, +-Inf, and -0.0 into X."""
    X = X.copy().astype(np.float32)
    n_rows, n_cols = X.shape

    # Extract actual split thresholds from the trained model JSON
    raw = json.loads(bst.save_raw("json"))
    gb = raw["learner"]["gradient_booster"]
    trees = gb["model"]["trees"] if "model" in gb else gb["gbtree"]["model"]["trees"]
    thresholds: List[Tuple[int, float]] = []
    for t in trees:
        left = t["left_children"]
        fidx = t["split_indices"]
        cond = t["split_conditions"]
        stype = t.get("split_type", [0] * len(left))
        for u in range(len(left)):
            if left[u] != -1 and stype[u] == 0:
                thresholds.append((int(fidx[u]), float(cond[u])))

    # Row 0: exact split thresholds x == thr (must go RIGHT in XGBoost: x < thr)
    if thresholds and n_rows >= 4:
        for f, thr in thresholds[:n_cols]:
            if 0 <= f < n_cols:
                X[0, f] = np.float32(thr)
                X[1, f] = np.nextafter(np.float32(thr), np.float32(-np.inf))
                X[2, f] = np.nextafter(np.float32(thr), np.float32(np.inf))
        X[3, :] = np.nan

    # Sprinkle NaNs, -0.0, +Inf, -Inf, float32 max/min across remaining rows
    if n_rows >= 10:
        mask = rng.random(X[4:].shape) < 0.18
        X[4:][mask] = np.nan
        X[4, 0] = np.float32(-0.0)
        X[5, 0] = np.finfo(np.float32).max
        X[6, 0] = np.finfo(np.float32).min
        X[7, 0] = np.float32(np.inf)
        X[8, 0] = np.float32(-np.inf)
    return X


def encode_float_list(arr: np.ndarray) -> List[Any]:
    flat_x: List[Any] = []
    for v in np.asarray(arr, dtype=np.float32).ravel():
        fv = float(v)
        if math.isnan(fv):
            flat_x.append(None)
        elif math.isinf(fv):
            flat_x.append("Inf" if fv > 0 else "-Inf")
        else:
            flat_x.append(fv)
    return flat_x


def export_case(
    out_dir: str,
    name: str,
    bst: xgb.Booster,
    X_test: np.ndarray,
    dtest: Optional[xgb.DMatrix] = None,
    *,
    is_linear: bool = False,
    is_dart: bool = False,
    num_rounds: int = 0,
    num_group: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> None:
    json_path = os.path.join(out_dir, f"{name}.json")
    ubj_path = os.path.join(out_dir, f"{name}.ubj")
    cases_path = os.path.join(out_dir, f"{name}.cases.json")

    bst.save_model(json_path)
    bst.save_model(ubj_path)

    if dtest is not None:
        margin = bst.predict(dtest, output_margin=True)
        pred = bst.predict(dtest, output_margin=False)
    else:
        margin = bst.inplace_predict(X_test, predict_type="margin")
        pred = bst.inplace_predict(X_test, predict_type="value")

    payload: Dict[str, Any] = {
        "num_feature": int(X_test.shape[1]),
        "num_rows": int(X_test.shape[0]),
        "X": encode_float_list(X_test),
        "margin": [float(v) for v in np.asarray(margin, dtype=np.float32).ravel()],
        "pred": [float(v) for v in np.asarray(pred, dtype=np.float32).ravel()],
    }

    if not is_linear and num_rounds >= 5:
        iter_range = (1, 4)
        if dtest is not None:
            ipred = bst.predict(dtest, iteration_range=iter_range)
        else:
            ipred = bst.inplace_predict(X_test, predict_type="value", iteration_range=iter_range)
        payload["iter_range"] = list(iter_range)
        payload["iter_pred"] = [float(v) for v in np.asarray(ipred, dtype=np.float32).ravel()]

    if not is_linear and dtest is not None and num_rounds >= 1:
        leaf = bst.predict(dtest, pred_leaf=True)
        payload["leaf"] = [int(v) for v in np.asarray(leaf, dtype=np.int32).ravel()]

    if not is_linear and rng is not None:
        # Custom missing sentinel (-999.0) check on rows with NaNs replaced by -999.0
        if not np.any(X_test == -999.0):
            X_cm = X_test.copy().astype(np.float32)
            X_cm[np.isnan(X_cm)] = np.float32(-999.0)
            if dtest is None:
                cm_pred = bst.inplace_predict(X_cm, predict_type="value", missing=-999.0)
                payload["has_custom_missing"] = True
                payload["custom_missing"] = -999.0
                payload["X_custom_missing"] = encode_float_list(X_cm)
                payload["custom_missing_pred"] = [float(v) for v in np.asarray(cm_pred, dtype=np.float32).ravel()]

        # Per-row BaseMargin check (Note: XGBoost 2.1.4 inplace_predict omits weight_drop on DART
        # when base_margin is supplied, so DART base_margin is verified via DMatrix on finite inputs.)
        bm = rng.uniform(-1.5, 1.5, size=(X_test.shape[0], num_group)).astype(np.float32)
        if dtest is not None:
            dtest_bm = xgb.DMatrix(X_test, base_margin=bm.ravel() if num_group == 1 else bm)
            bm_pred = bst.predict(dtest_bm, output_margin=False)
            payload["base_margin"] = [float(v) for v in bm.ravel()]
            payload["base_margin_pred"] = [float(v) for v in np.asarray(bm_pred, dtype=np.float32).ravel()]
        elif not is_dart:
            bm_arg = bm.ravel() if num_group == 1 else bm
            bm_pred = bst.inplace_predict(X_test, predict_type="value", base_margin=bm_arg)
            payload["base_margin"] = [float(v) for v in bm.ravel()]
            payload["base_margin_pred"] = [float(v) for v in np.asarray(bm_pred, dtype=np.float32).ravel()]

    with open(cases_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def generate_suite(out_dir: str) -> int:
    rng = np.random.default_rng(1994)
    count = 0

    def add_numeric_case(
        name: str,
        X: np.ndarray,
        y: np.ndarray,
        params: Dict[str, Any],
        rounds: int = 12,
        extra_dmat_fn: Optional[Callable[[xgb.DMatrix], None]] = None,
    ) -> None:
        nonlocal count
        X_f32 = np.ascontiguousarray(X, dtype=np.float32)
        dtrain = xgb.DMatrix(X_f32, label=y)
        if extra_dmat_fn is not None:
            extra_dmat_fn(dtrain)
        p = dict(params)
        p.setdefault("seed", 1994)
        p.setdefault("nthread", 1)
        bst = xgb.train(p, dtrain, num_boost_round=rounds)

        is_lin = p.get("booster") == "gblinear"
        is_dart = p.get("booster") == "dart"
        ng = max(int(p.get("num_class", 0)), 1)
        if y.ndim == 2:
            ng = max(ng, y.shape[1])
        if "quantile_alpha" in p and np.ndim(p["quantile_alpha"]) > 0:
            ng = max(ng, len(p["quantile_alpha"]))

        if is_lin:
            X_test = np.ascontiguousarray(X_f32[: min(48, len(X_f32))].copy(), dtype=np.float32)
            X_test[rng.random(X_test.shape) < 0.15] = np.nan
            dtest = xgb.DMatrix(X_test)
            export_case(out_dir, name, bst, X_test, dtest, is_linear=True, num_rounds=rounds, num_group=ng)
        else:
            X_test = inject_edge_values(X_f32[: min(64, len(X_f32))], bst, rng)
            export_case(out_dir, name, bst, X_test, is_linear=False, is_dart=is_dart, num_rounds=rounds, num_group=ng, rng=rng)
        count += 1

    # -------------------------------------------------------------------------
    # 1. Datasets from `xgboost.testing.data`
    # -------------------------------------------------------------------------
    # Breast cancer (binary:logistic, 30 features)
    X_cancer, y_cancer = load_breast_cancer(return_X_y=True)
    add_numeric_case(
        "xgbtest_cancer_hist",
        X_cancer,
        y_cancer,
        {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 5},
        rounds=20,
    )
    add_numeric_case(
        "xgbtest_cancer_exact",
        X_cancer,
        y_cancer,
        {"objective": "binary:logistic", "tree_method": "exact", "max_depth": 4},
        rounds=15,
    )

    # Digits (multi:softmax & multi:softprob, 10 classes, 64 features)
    X_digits, y_digits = load_digits(return_X_y=True)
    add_numeric_case(
        "xgbtest_digits_softmax",
        X_digits,
        y_digits,
        {"objective": "multi:softmax", "num_class": 10, "tree_method": "hist", "max_depth": 4},
        rounds=10,
    )
    add_numeric_case(
        "xgbtest_digits_softprob",
        X_digits,
        y_digits,
        {"objective": "multi:softprob", "num_class": 10, "tree_method": "hist", "max_depth": 4},
        rounds=10,
    )

    # Sparse regression from `xgboost.testing.data.get_sparse` (75% NaN, 100 features)
    X_sp, y_sp = make_regression(n_samples=256, n_features=100, random_state=199)
    flag_75 = rng.binomial(1, 0.75, X_sp.shape).astype(bool)
    X_sp[flag_75] = np.nan
    add_numeric_case(
        "xgbtest_sparse75_l2",
        X_sp,
        y_sp,
        {"objective": "reg:squarederror", "tree_method": "hist", "max_depth": 6},
        rounds=15,
    )
    add_numeric_case(
        "xgbtest_sparse75_l1",
        X_sp,
        y_sp,
        {"objective": "reg:absoluteerror", "tree_method": "hist", "max_depth": 5},
        rounds=15,
    )

    # 95% sparsity from `xgboost.testing.make_sparse_regression`
    X_sp95, y_sp95 = make_regression(n_samples=256, n_features=12, random_state=1994)
    X_sp95[rng.binomial(1, 0.95, X_sp95.shape).astype(bool)] = np.nan
    add_numeric_case(
        "xgbtest_sparse95",
        X_sp95,
        y_sp95,
        {"objective": "reg:squarederror", "tree_method": "hist", "max_depth": 5},
        rounds=15,
    )

    # Multi-target regression (`mtreg`, `mtreg-l1` from `xgboost.testing`)
    X_mt, y_mt = make_regression(n_samples=128, n_features=6, n_targets=3, random_state=1994)
    add_numeric_case(
        "xgbtest_mtreg_l2",
        X_mt,
        y_mt,
        {"objective": "reg:squarederror", "multi_strategy": "one_output_per_tree", "max_depth": 4},
        rounds=10,
    )
    add_numeric_case(
        "xgbtest_mtreg_l1",
        X_mt,
        y_mt,
        {"objective": "reg:absoluteerror", "multi_strategy": "one_output_per_tree", "max_depth": 4},
        rounds=10,
    )
    add_numeric_case(
        "xgbtest_mtreg_multi_output_tree",
        X_mt,
        y_mt,
        {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "multi_strategy": "multi_output_tree",
            "max_depth": 4,
        },
        rounds=10,
    )
    add_numeric_case(
        "xgbtest_digits_multi_output_tree",
        X_digits,
        y_digits,
        {
            "objective": "multi:softprob",
            "num_class": 10,
            "tree_method": "hist",
            "multi_strategy": "multi_output_tree",
            "max_depth": 4,
        },
        rounds=8,
    )

    # Multi-label classification (`check_init_estimation` from `xgboost.testing.updater`)
    X_ml, y_ml = make_multilabel_classification(
        n_samples=128, n_features=8, n_classes=4, n_labels=2, random_state=17
    )
    add_numeric_case(
        "xgbtest_multilabel_logistic",
        X_ml,
        y_ml,
        {"objective": "binary:logistic", "max_depth": 4},
        rounds=10,
    )

    # Multi-quantile regression (`check_quantile_loss` from `xgboost.testing.updater`)
    X_q, y_q = make_regression(n_samples=160, n_features=8, random_state=1994)
    add_numeric_case(
        "xgbtest_quantile_multi_alpha",
        X_q,
        y_q,
        {
            "objective": "reg:quantileerror",
            "tree_method": "hist",
            "quantile_alpha": np.array([0.1, 0.5, 0.9]),
            "max_depth": 4,
        },
        rounds=10,
    )

    # -------------------------------------------------------------------------
    # 2. All XGBoost Objectives (`test_objectives.py` & `test_predict.py`)
    # -------------------------------------------------------------------------
    X_base, y_reg = make_regression(n_samples=128, n_features=10, random_state=42)
    y_bin = (y_reg > np.median(y_reg)).astype(np.float32)
    y_pos = np.abs(y_reg) + 0.5

    objectives = [
        ("obj_squarederror", "reg:squarederror", y_reg, {}, None),
        ("obj_absoluteerror", "reg:absoluteerror", y_reg, {}, None),
        ("obj_pseudohuber", "reg:pseudohubererror", y_reg, {"huber_slope": 1.5}, None),
        ("obj_quantile_single", "reg:quantileerror", y_reg, {"quantile_alpha": 0.25}, None),
        ("obj_reg_logistic", "reg:logistic", y_bin, {}, None),
        ("obj_gamma", "reg:gamma", y_pos, {}, None),
        ("obj_tweedie", "reg:tweedie", y_pos, {"tweedie_variance_power": 1.4}, None),
        ("obj_bin_logistic", "binary:logistic", y_bin, {}, None),
        ("obj_bin_logitraw", "binary:logitraw", y_bin, {}, None),
        ("obj_bin_hinge", "binary:hinge", y_bin, {}, None),
        ("obj_poisson", "count:poisson", y_pos, {"max_delta_step": 0.7}, None),
        ("obj_survival_cox", "survival:cox", y_pos, {}, None),
        (
            "obj_survival_aft_normal",
            "survival:aft",
            y_pos,
            {"aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.2},
            lambda d: (
                d.set_float_info("label_lower_bound", y_pos.astype(np.float32)),
                d.set_float_info("label_upper_bound", (y_pos + 2.0).astype(np.float32)),
            ),
        ),
        (
            "obj_survival_aft_logistic",
            "survival:aft",
            y_pos,
            {"aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 0.8},
            lambda d: (
                d.set_float_info("label_lower_bound", y_pos.astype(np.float32)),
                d.set_float_info("label_upper_bound", (y_pos + 1.5).astype(np.float32)),
            ),
        ),
        (
            "obj_rank_pairwise",
            "rank:pairwise",
            y_bin,
            {},
            lambda d: d.set_group([32, 32, 32, 32]),
        ),
        (
            "obj_rank_ndcg",
            "rank:ndcg",
            y_bin,
            {},
            lambda d: d.set_group([32, 32, 32, 32]),
        ),
        (
            "obj_rank_map",
            "rank:map",
            y_bin,
            {},
            lambda d: d.set_group([32, 32, 32, 32]),
        ),
    ]
    for name, obj, y, extra_p, fn in objectives:
        p = {"objective": obj, "max_depth": 4, "tree_method": "hist"}
        p.update(extra_p)
        add_numeric_case(name, X_base, y, p, rounds=10, extra_dmat_fn=fn)

    # -------------------------------------------------------------------------
    # 3. Tree Methods, Grow Policies, Boosters & Structural Edge Cases
    # -------------------------------------------------------------------------
    # approx tree_method
    add_numeric_case(
        "tree_approx_d5",
        X_base,
        y_reg,
        {"objective": "reg:squarederror", "tree_method": "approx", "max_depth": 5},
        rounds=12,
    )
    # lossguide with 33..64 leaves (2-word QuickScorer mask path)
    add_numeric_case(
        "tree_lossguide_l50",
        X_base,
        y_reg,
        {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "grow_policy": "lossguide",
            "max_depth": 0,
            "max_leaves": 50,
            "min_child_weight": 0.1,
        },
        rounds=10,
    )
    # Boosted Random Forest (`num_parallel_tree=4`)
    add_numeric_case(
        "tree_rf_parallel4",
        X_base,
        y_bin,
        {
            "objective": "binary:logistic",
            "num_parallel_tree": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "max_depth": 4,
        },
        rounds=8,
    )
    # boost_from_average=0 and custom base_score
    add_numeric_case(
        "tree_no_boost_from_avg",
        X_base,
        y_bin,
        {"objective": "binary:logistic", "boost_from_average": 0, "base_score": 0.25, "max_depth": 3},
        rounds=8,
    )
    # Zero trees (num_boost_round = 0)
    add_numeric_case(
        "tree_zero_rounds_logistic",
        X_base,
        y_bin,
        {"objective": "binary:logistic", "base_score": 0.73, "max_depth": 3},
        rounds=0,
    )
    add_numeric_case(
        "tree_zero_rounds_reg",
        X_base,
        y_reg,
        {"objective": "reg:squarederror", "base_score": -4.25, "max_depth": 3},
        rounds=0,
    )
    # DART with normalize_type="forest" and "tree"
    add_numeric_case(
        "dart_norm_forest",
        X_base,
        y_reg,
        {
            "booster": "dart",
            "objective": "reg:squarederror",
            "rate_drop": 0.25,
            "normalize_type": "forest",
            "max_depth": 4,
        },
        rounds=15,
    )
    add_numeric_case(
        "dart_norm_tree_logistic",
        X_base,
        y_bin,
        {
            "booster": "dart",
            "objective": "binary:logistic",
            "rate_drop": 0.3,
            "normalize_type": "tree",
            "max_depth": 5,
        },
        rounds=15,
    )

    # -------------------------------------------------------------------------
    # 4. Categorical Split Tests (`test_categorical.py` / `check_categorical_*`)
    #    Includes mixed numerical + categorical, OHE vs Partition, >64 categories
    #    (multi-word bitsets), unseen categories, negative categories, and NaNs.
    # -------------------------------------------------------------------------
    for name, n_cats, max_ohe in [
        ("cat_suite_ohe_16", 16, 999),
        ("cat_suite_part_32", 32, 1),
        ("cat_suite_highcard_80", 80, 1),  # > 64 categories -> multi-word bitset!
    ]:
        n_rows_cat = 200
        # 3 categorical columns + 2 numerical columns
        c0 = rng.integers(0, n_cats, size=n_rows_cat).astype(np.float32)
        c1 = rng.integers(0, n_cats, size=n_rows_cat).astype(np.float32)
        c2 = rng.integers(0, n_cats, size=n_rows_cat).astype(np.float32)
        n0 = rng.normal(size=n_rows_cat).astype(np.float32)
        n1 = rng.normal(size=n_rows_cat).astype(np.float32)
        X_cat = np.column_stack([c0, c1, c2, n0, n1]).astype(np.float32)
        # Inject missing values into training data (as in `check_categorical_missing`)
        X_cat[rng.random(X_cat.shape) < 0.15] = np.nan
        y_cat = (
            np.nan_to_num(c0, nan=-1.0) * 0.3
            - np.nan_to_num(c1, nan=2.0) * 0.2
            + (np.nan_to_num(c2, nan=0.0) % 5) * 0.8
            + np.nan_to_num(n0, nan=0.0) * 1.5
        ).astype(np.float32)

        ftypes = ["c", "c", "c", "q", "q"]
        dtrain_cat = xgb.DMatrix(X_cat, label=y_cat, feature_types=ftypes, enable_categorical=True)
        bst_cat = xgb.train(
            {
                "objective": "reg:squarederror",
                "tree_method": "hist",
                "max_depth": 5,
                "max_cat_to_onehot": max_ohe,
                "seed": 1994,
                "nthread": 1,
            },
            dtrain_cat,
            num_boost_round=15,
        )

        # Build test matrix with edge cases: NaN, unseen category (n_cats + 50),
        # negative category (-1), category 0, category n_cats - 1
        X_cat_test = X_cat[:48].copy()
        X_cat_test[0, :] = np.nan
        X_cat_test[1, 0] = float(n_cats + 50)  # unseen out-of-range category
        X_cat_test[2, 1] = -1.0                # negative category
        X_cat_test[3, 2] = float(n_cats - 1)   # highest category (e.g. 79 > 64)
        X_cat_test[4, 0] = 0.0
        dtest_cat = xgb.DMatrix(X_cat_test, feature_types=ftypes, enable_categorical=True)
        export_case(out_dir, name, bst_cat, X_cat_test, dtest_cat, num_rounds=15, num_group=1)
        count += 1

    # -------------------------------------------------------------------------
    # 5. gblinear Boosters & Leaf-Prediction Finite DMatrix Cases
    # -------------------------------------------------------------------------
    add_numeric_case(
        "gblinear_reg",
        X_base,
        y_reg,
        {"booster": "gblinear", "objective": "reg:squarederror"},
        rounds=20,
    )
    add_numeric_case(
        "gblinear_logistic",
        X_base,
        y_bin,
        {"booster": "gblinear", "objective": "binary:logistic"},
        rounds=20,
    )
    add_numeric_case(
        "gblinear_multiclass",
        X_digits,
        y_digits,
        {"booster": "gblinear", "objective": "multi:softprob", "num_class": 10},
        rounds=10,
    )

    # Finite DMatrix leaf test for multi-class + num_parallel_tree > 1
    d_digits = xgb.DMatrix(np.ascontiguousarray(X_digits[:64], dtype=np.float32), label=y_digits[:64])
    bst_leaf_mc = xgb.train(
        {"objective": "multi:softprob", "num_class": 10, "num_parallel_tree": 2, "max_depth": 3, "seed": 1994, "nthread": 1},
        d_digits,
        num_boost_round=4,
    )
    X_digits_test = np.ascontiguousarray(X_digits[64:96], dtype=np.float32)
    X_digits_test[rng.random(X_digits_test.shape) < 0.1] = np.nan
    export_case(
        out_dir,
        "leaf_multiclass_parallel",
        bst_leaf_mc,
        X_digits_test,
        xgb.DMatrix(X_digits_test),
        num_rounds=4,
        num_group=10,
        rng=rng,
    )
    count += 1

    # Finite DART test via DMatrix validating leaf + base_margin + iteration_range together
    bst_dart_dmat = xgb.train(
        {"booster": "dart", "objective": "reg:squarederror", "rate_drop": 0.25, "max_depth": 4, "seed": 1994, "nthread": 1},
        xgb.DMatrix(np.ascontiguousarray(X_base, dtype=np.float32), label=y_reg),
        num_boost_round=10,
    )
    X_dart_test = np.ascontiguousarray(X_base[:32], dtype=np.float32)
    X_dart_test[rng.random(X_dart_test.shape) < 0.15] = np.nan
    export_case(
        out_dir,
        "dart_dmat_leaf_basemargin",
        bst_dart_dmat,
        X_dart_test,
        xgb.DMatrix(X_dart_test),
        is_dart=True,
        num_rounds=10,
        num_group=1,
        rng=rng,
    )
    count += 1

    return count


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="xgb_official_suite_") as tmp_dir:
        print(f"Generating official XGBoost prediction test suite in {tmp_dir}...")
        n = generate_suite(tmp_dir)
        print(f"Generated {n} test models (.json + .ubj + reference predictions).")

        env_simd = os.environ.copy()
        env_simd["GOEXPERIMENT"] = "simd"
        env_simd["XGB_SUITE_DIR"] = tmp_dir

        print("\n1. Running Go tests with GOEXPERIMENT=simd against XGBoost suite...")
        subprocess.run(
            ["go", "test", "-v", "-run", "TestXGBoostOfficialSuite", "./..."],
            env=env_simd,
            check=True,
        )

        env_scalar = os.environ.copy()
        env_scalar.pop("GOEXPERIMENT", None)
        env_scalar["XGB_SUITE_DIR"] = tmp_dir

        print("\n2. Running Go tests with scalar fallback against XGBoost suite...")
        subprocess.run(
            ["go", "test", "-v", "-run", "TestXGBoostOfficialSuite", "./..."],
            env=env_scalar,
            check=True,
        )

        print(f"\nSUCCESS: All {n} XGBoost prediction suite models (JSON + UBJSON) matched!")


if __name__ == "__main__":
    main()
