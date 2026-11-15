"""Generates XGBoost reference models and expected predictions for xgoboost tests.

Usage (requires xgboost + numpy):
    python testdata/gen_models.py

For every case it writes into testdata/models/:
    <name>.json   model in XGBoost JSON format
    <name>.ubj    model in XGBoost Universal Binary JSON format
    <name>.cases.json  test inputs and the predictions produced by XGBoost itself
"""

import json
import os

import numpy as np
import xgboost as xgb

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(42)


def make_data(n, f, nan_frac=0.1, cat_cols=(), n_cats=12):
    X = rng.normal(size=(n, f)).astype(np.float32)
    for c in cat_cols:
        X[:, c] = rng.integers(0, n_cats, size=n).astype(np.float32)
    mask = rng.random(size=(n, f)) < nan_frac
    X[mask] = np.nan
    return X


def signal(X):
    Z = np.nan_to_num(X, nan=0.0)
    return Z[:, 0] * 1.5 - Z[:, 1] ** 2 + np.sin(Z[:, 2] * 3) + 0.5 * Z[:, 3] * Z[:, 4 % X.shape[1]]


def dump(name, booster, X_test, feature_types=None):
    booster.save_model(os.path.join(OUT, name + ".json"))
    booster.save_model(os.path.join(OUT, name + ".ubj"))
    d = xgb.DMatrix(X_test, feature_types=feature_types, enable_categorical=feature_types is not None)
    margin = booster.predict(d, output_margin=True)
    pred = booster.predict(d)
    cases = {
        "num_feature": int(X_test.shape[1]),
        "num_rows": int(X_test.shape[0]),
        "X": [None if np.isnan(v) else float(v) for v in X_test.ravel()],
        "margin": [float(v) for v in np.asarray(margin, dtype=np.float64).ravel()],
        "pred": [float(v) for v in np.asarray(pred, dtype=np.float64).ravel()],
    }
    with open(os.path.join(OUT, name + ".cases.json"), "w") as fh:
        json.dump(cases, fh)
    print(f"{name}: trees={booster.num_boosted_rounds()} margin_shape={np.shape(margin)} pred_shape={np.shape(pred)}")


def train(params, X, y, rounds, feature_types=None):
    d = xgb.DMatrix(X, label=y, feature_types=feature_types, enable_categorical=feature_types is not None)
    p = {"seed": 1, "nthread": 1, "tree_method": "hist"}
    p.update(params)
    return xgb.train(p, d, rounds)


# Regression, shallow trees (<= 16 leaves, single 32-bit word).
X = make_data(3000, 10)
y = signal(X) + rng.normal(scale=0.1, size=len(X))
dump("reg_d4", train({"objective": "reg:squarederror", "max_depth": 4, "eta": 0.2}, X, y, 40), make_data(301, 10))

# Binary classification, depth 6 (up to 64 leaves, two 32-bit words).
X = make_data(5000, 20)
y = (signal(X) + rng.normal(scale=0.5, size=len(X)) > 0).astype(np.float32)
dump("bin_d6", train({"objective": "binary:logistic", "max_depth": 6, "eta": 0.1}, X, y, 40), make_data(301, 20))

# binary:logitraw (margin output) and reg:logistic
dump("logitraw_d3", train({"objective": "binary:logitraw", "max_depth": 3}, X, y, 15), make_data(101, 20))
dump("reglogistic_d3", train({"objective": "reg:logistic", "max_depth": 3}, X, y, 15), make_data(101, 20))

# Multi-class softprob / softmax.
X = make_data(4000, 8)
s = signal(X)
y = np.digitize(s, np.quantile(s, [0.25, 0.5, 0.75])).astype(np.float32)
dump("multi_softprob_d5", train({"objective": "multi:softprob", "num_class": 4, "max_depth": 5}, X, y, 15), make_data(201, 8))
dump("multi_softmax_d3", train({"objective": "multi:softmax", "num_class": 4, "max_depth": 3}, X, y, 10), make_data(201, 8))

# Deep trees (> 64 leaves -> multi-word bit vectors).
X = make_data(20000, 12, nan_frac=0.05)
y = signal(X) + rng.normal(scale=0.3, size=len(X))
dump("deep_d10", train({"objective": "reg:squarederror", "max_depth": 10, "eta": 0.3}, X, y, 8), make_data(301, 12))
dump(
    "lossguide_l200",
    train({"objective": "reg:squarederror", "grow_policy": "lossguide", "max_leaves": 200, "max_depth": 0}, X, y, 5),
    make_data(301, 12),
)

# Stumps / single-leaf trees (high gamma prunes most splits).
X = make_data(2000, 6)
y = signal(X)
dump("stumpy", train({"objective": "reg:squarederror", "max_depth": 3, "gamma": 40.0, "eta": 0.5}, X, y, 20), make_data(101, 6))

# Poisson (log link) with positive targets.
y = np.exp(np.clip(signal(X), -3, 3) * 0.5)
dump("poisson_d4", train({"objective": "count:poisson", "max_depth": 4}, X, y, 20), make_data(101, 6))

# DART booster.
X = make_data(3000, 10)
y = (signal(X) > 0).astype(np.float32)
dump(
    "dart_d4",
    train({"objective": "binary:logistic", "booster": "dart", "max_depth": 4, "rate_drop": 0.2, "skip_drop": 0.0}, X, y, 20),
    make_data(201, 10),
)

# Categorical splits: partition based and one-hot based.
ft = ["q", "c", "q", "q", "c", "q"]
X = make_data(4000, 6, cat_cols=(1, 4), n_cats=12)
y = signal(X) + (np.nan_to_num(X[:, 1]) % 3) - (np.nan_to_num(X[:, 4]) % 4 == 1) * 2
Xt = make_data(301, 6, cat_cols=(1, 4), n_cats=14)  # includes unseen categories 12, 13
dump("cat_partition", train({"objective": "reg:squarederror", "max_depth": 5, "max_cat_to_onehot": 1}, X, y, 15, ft), Xt, ft)
dump("cat_onehot", train({"objective": "reg:squarederror", "max_depth": 4, "max_cat_to_onehot": 64}, X, y, 15, ft), Xt, ft)
