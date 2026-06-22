"""import json
import numpy as np
import pandas as pd

csv_path = "datasets/synthetic/threshold_rule/regression/synthetic_regression_ds0.csv"
meta_path = csv_path.replace(".csv", "_meta.json")

df = pd.read_csv(csv_path)

with open(meta_path, "r") as f:
    meta = json.load(f)

print("Meta keys:", sorted(meta.keys()))

feature_cols = [c for c in df.columns if c.startswith("x")]
feature_cols = sorted(feature_cols, key=lambda s: int(s[1:]))

X = df[feature_cols].to_numpy(dtype=float)
beta = np.asarray(meta["beta_gt"], dtype=float)
gamma = np.asarray(meta["gamma_gt"], dtype=float)

# Compatibile con metadata vecchi e nuovi
spec = meta.get("spec", meta.get("synthetic_spec", meta))

absence_fn = str(spec.get("absence_fn", meta.get("absence_fn", "indicator"))).lower()
width = float(spec.get("absence_width", meta.get("absence_width", 0.25)))
power = float(spec.get("absence_power", meta.get("absence_power", 2.0)))

def absence_basis(X, kind, width, power):
    ax = np.abs(X) / float(width)

    if kind == "indicator":
        return (np.abs(X) <= float(width)).astype(float)

    if kind == "gaussian":
        return np.exp(-(ax ** float(power)))

    if kind == "laplace":
        return np.exp(-ax)

    if kind == "rational":
        return 1.0 / (1.0 + ax ** float(power))

    if kind == "cosine":
        return np.cos(X)

    raise ValueError(f"Unknown absence_fn: {kind}")

A = absence_basis(X, absence_fn, width, power)

linear_part = (X * beta.reshape(1, -1)).sum(axis=1)
absence_part = (A * gamma.reshape(1, -1)).sum(axis=1)

var_lin = np.var(linear_part)
var_abs = np.var(absence_part)
share = var_abs / (var_lin + var_abs + 1e-12)

print("absence_fn:", absence_fn)
print("absence_width:", width)
print("Var linear:", var_lin)
print("Var absence:", var_abs)
print("Absence share:", share)

import pandas as pd
import numpy as np

clf_csv = "results/synthetic/threshold_rule/synthetic_threshold_folds_classification.csv"
reg_csv = "results/synthetic/threshold_rule/synthetic_threshold_folds_regression.csv"

pairs_clf = [
    ("LR vs vLR", "LogisticRegression", "VLogisticRegression"),
    ("RC vs vRC", "RidgeClassifier", "VRidgeClassifier"),
]

pairs_reg = [
    ("LM vs vLM", "LinearRegression", "VLinearRegression"),
    ("RR vs vRR", "Ridge", "VRidgeRegression"),
    ("EN vs vEN", "ElasticNet", "VElasticNetRegression"),
]

def summarize(csv_path, pairs):
    df = pd.read_csv(csv_path)

    # mean over folds
    m = (
        df.groupby(["dataset", "task", "model", "metric"], as_index=False)["value"]
        .mean()
    )

    idx = m.set_index(["dataset", "model", "metric"])["value"]

    rows = []
    for label, base, vmod in pairs:
        for metric in sorted(m["metric"].unique()):
            deltas = []
            for ds in sorted(m["dataset"].unique()):
                kb = (ds, base, metric)
                kv = (ds, vmod, metric)
                if kb in idx.index and kv in idx.index:
                    deltas.append(float(idx.loc[kv] - idx.loc[kb]))

            if not deltas:
                continue

            arr = np.asarray(deltas)
            rows.append({
                "pair": label,
                "metric": metric,
                "mean_delta_v_minus_base": arr.mean(),
                "median_delta_v_minus_base": np.median(arr),
                "std_delta": arr.std(ddof=1) if len(arr) > 1 else 0.0,
                "wins": int((arr > 0).sum()),
                "losses": int((arr < 0).sum()),
                "n": len(arr),
            })

    return pd.DataFrame(rows)

print("CLASSIFICATION")
print(summarize(clf_csv, pairs_clf).to_string(index=False))

print("\nREGRESSION")
print(summarize(reg_csv, pairs_reg).to_string(index=False))"""

# debug_regression_outliers.py
from pathlib import Path
import pandas as pd

from create_tables.table_performance import (
    read_manifest,
    read_folds,
    mean_over_folds,
    compute_deltas,
)

pairs_reg = [
    ("OLS", "VLinearRegression", "LinearRegression"),
    ("Ridge", "VRidgeRegression", "Ridge"),
    ("EN", "VElasticNetRegression", "ElasticNet"),
]

folds_reg = read_folds(Path("results/openml/performance/openml_folds_reg.csv"))
folds_reg = folds_reg[folds_reg["task"] == "regression"].copy()

manifest_reg = read_manifest(Path("results/openml/manifests/openml_manifest_reg.csv"))

means_reg = mean_over_folds(folds_reg)
deltas_reg = compute_deltas(means_reg, pairs_reg)

out = deltas_reg.merge(
    manifest_reg[["dataset_id", "dataset_name", "feature_category"]],
    on="dataset_id",
    how="left",
)

for family, metric in [
    ("OLS", "r2"),
    ("OLS", "rmse"),
    ("Ridge", "r2"),
    ("Ridge", "rmse"),
    ("EN", "r2"),
    ("EN", "rmse"),
]:
    sub = out[(out["model_family"] == family) & (out["metric"] == metric)].copy()
    sub = sub.sort_values("delta")

    print("\n" + "=" * 80)
    print(f"{family} / {metric}")
    print("mean   =", sub["delta"].mean())
    print("median =", sub["delta"].median())
    print("min    =", sub["delta"].min())
    print("max    =", sub["delta"].max())
    print("\nWorst datasets:")
    print(sub[["dataset_id", "dataset_name", "feature_category", "delta"]].head(10).to_string(index=False))
    print("\nBest datasets:")
    print(sub[["dataset_id", "dataset_name", "feature_category", "delta"]].tail(10).to_string(index=False))