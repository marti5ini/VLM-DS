#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

try:
    from statsmodels.stats.weightstats import ttost_paired
except ImportError as e:
    raise ImportError(
        "statsmodels is required. Install it with: pip install statsmodels"
    ) from e


# -----------------------------
# model pairing
# -----------------------------
PAIRS_CLF = [
    ("Logistic", "VLogisticRegression", "LogisticRegression"),
    ("Ridge", "VRidgeClassifier", "RidgeClassifier"),
]

PAIRS_REG = [
    ("OLS", "VLinearRegression", "LinearRegression"),
    ("Ridge", "VRidgeRegression", "Ridge"),
    ("EN", "VElasticNetRegression", "ElasticNet"),
]


# -----------------------------
# helpers
# -----------------------------
def detect_dataset_col(df: pd.DataFrame) -> str:
    candidates = [
        "openml_dataset_id",
        "dataset_id",
        "did",
        "dataset",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(
        f"Could not find dataset identifier column. Tried: {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def detect_fold_col(df: pd.DataFrame) -> Optional[str]:
    candidates = ["fold", "outer_fold", "split", "repeat"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def load_runtime_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path).copy()

    required = {"model", "phase", "seconds"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} missing required columns: {missing}")

    dataset_col = detect_dataset_col(df)
    fold_col = detect_fold_col(df)

    keep_cols = [dataset_col, "model", "phase", "seconds"]
    if "n_test" in df.columns:
        keep_cols.append("n_test")
    if fold_col is not None:
        keep_cols.append(fold_col)

    out = df[keep_cols].copy()
    out = out[out["phase"].isin(["fit", "predict"])].copy()

    out["seconds"] = pd.to_numeric(out["seconds"], errors="coerce")
    if "n_test" in out.columns:
        out["n_test"] = pd.to_numeric(out["n_test"], errors="coerce")

    out = out.rename(columns={dataset_col: "dataset_id"})
    if fold_col is not None:
        out = out.rename(columns={fold_col: "fold"})

    # same normalization used in your plot:
    # predict -> microseconds per test sample
    out["runtime_value"] = out["seconds"].astype(float)
    if "n_test" in out.columns:
        pred_mask = out["phase"] == "predict"
        out.loc[pred_mask, "runtime_value"] = (
            out.loc[pred_mask, "seconds"] / out.loc[pred_mask, "n_test"] * 1e6
        )

    # positive values only for log-ratio TOST
    out = out[np.isfinite(out["runtime_value"])].copy()
    out = out[out["runtime_value"] > 0].copy()

    return out


def mean_over_folds_runtime(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["dataset_id", "model", "phase"]
    return (
        df.groupby(group_cols, as_index=False)["runtime_value"]
        .mean()
        .rename(columns={"runtime_value": "value"})
    )


def geometric_mean_ratio_ci(v: np.ndarray, b: np.ndarray, alpha: float = 0.05):
    """
    CI on the geometric mean ratio via t-CI on log(v / b).
    """
    lr = np.log(v / b)
    n = len(lr)
    mu = float(np.mean(lr))
    if n < 2:
        ratio = float(np.exp(mu))
        return ratio, ratio, ratio, n

    sd = float(np.std(lr, ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(1 - alpha / 2.0, df=n - 1))
    half = tcrit * se

    ratio = float(np.exp(mu))
    ci_low = float(np.exp(mu - half))
    ci_high = float(np.exp(mu + half))
    return ratio, ci_low, ci_high, n


def holm_correction(pvals: List[float]) -> List[float]:
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]

    adj = np.empty(m, dtype=float)
    prev = 0.0
    for i, p in enumerate(ranked):
        val = (m - i) * p
        val = max(val, prev)
        prev = val
        adj[i] = min(val, 1.0)

    out = np.empty(m, dtype=float)
    out[order] = adj
    return out.tolist()


def run_runtime_tost(
    means: pd.DataFrame,
    pairs: List[tuple[str, str, str]],
    task: str,
    ratio_fit_low: float,
    ratio_fit_high: float,
    ratio_pred_low: float,
    ratio_pred_high: float,
) -> pd.DataFrame:
    idx = means.set_index(["dataset_id", "model", "phase"])["value"]

    rows = []
    phases = ["fit", "predict"]
    for family, v_name, b_name in pairs:
        all_dataset_ids = means["dataset_id"].unique().tolist()

        for phase in phases:
            paired_rows = []
            for did in all_dataset_ids:
                kv = (did, v_name, phase)
                kb = (did, b_name, phase)
                if kv not in idx.index or kb not in idx.index:
                    continue
                v = float(idx.loc[kv])
                b = float(idx.loc[kb])
                if not (np.isfinite(v) and np.isfinite(b) and v > 0 and b > 0):
                    continue
                paired_rows.append((did, v, b))

            if not paired_rows:
                continue

            pair_df = pd.DataFrame(paired_rows, columns=["dataset_id", "v", "b"])
            v = pair_df["v"].to_numpy(dtype=float)
            b = pair_df["b"].to_numpy(dtype=float)

            low, high = (
                (ratio_fit_low, ratio_fit_high)
                if phase == "fit"
                else (ratio_pred_low, ratio_pred_high)
            )

            # official paired TOST in statsmodels; with transform=log,
            # low < v / b < high is tested directly
            pvalue, lower_res, upper_res = ttost_paired(
                v,
                b,
                low=low,
                upp=high,
                transform=np.log,
            )

            ratio, ci_low, ci_high, n = geometric_mean_ratio_ci(v, b)

            rows.append(
                {
                    "task": task,
                    "phase": phase,
                    "model_family": family,
                    "n": n,
                    "equivalence_low_ratio": low,
                    "equivalence_high_ratio": high,
                    "geom_mean_ratio_v_over_b": ratio,
                    "ci95_low_ratio": ci_low,
                    "ci95_high_ratio": ci_high,
                    "p_tost": float(pvalue),
                    "t_low": float(lower_res[0]),
                    "p_low": float(lower_res[1]),
                    "df_low": float(lower_res[2]),
                    "t_high": float(upper_res[0]),
                    "p_high": float(upper_res[1]),
                    "df_high": float(upper_res[2]),
                    "equivalent": bool(pvalue < 0.05),
                }
            )

    out = pd.DataFrame(rows)

    if not out.empty:
        for task_name in out["task"].unique():
            mask = out["task"] == task_name
            p = out.loc[mask, "p_tost"].to_list()
            out.loc[mask, "p_tost_holm"] = holm_correction(p)
            out.loc[mask, "equivalent_holm"] = out.loc[mask, "p_tost_holm"] < 0.05

    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Paired TOST equivalence analysis for runtime using ratio bounds."
    )
    ap.add_argument("--clf-csv", type=Path, required=True)
    ap.add_argument("--reg-csv", type=Path, required=True)
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/tables/equivalence_tost_runtime.csv"),
    )

    # ratio bands: e.g. 0.9..1.1 means 'within ±10%'
    ap.add_argument("--fit-low", type=float, default=0.90)
    ap.add_argument("--fit-high", type=float, default=1.10)
    ap.add_argument("--predict-low", type=float, default=0.90)
    ap.add_argument("--predict-high", type=float, default=1.10)

    args = ap.parse_args()

    clf_df = load_runtime_csv(args.clf_csv)
    reg_df = load_runtime_csv(args.reg_csv)

    clf_means = mean_over_folds_runtime(clf_df)
    reg_means = mean_over_folds_runtime(reg_df)

    res_clf = run_runtime_tost(
        means=clf_means,
        pairs=PAIRS_CLF,
        task="classification",
        ratio_fit_low=args.fit_low,
        ratio_fit_high=args.fit_high,
        ratio_pred_low=args.predict_low,
        ratio_pred_high=args.predict_high,
    )

    res_reg = run_runtime_tost(
        means=reg_means,
        pairs=PAIRS_REG,
        task="regression",
        ratio_fit_low=args.fit_low,
        ratio_fit_high=args.fit_high,
        ratio_pred_low=args.predict_low,
        ratio_pred_high=args.predict_high,
    )

    out = pd.concat([res_clf, res_reg], ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    print(f"[OK] wrote {args.out_csv}")


if __name__ == "__main__":
    main()