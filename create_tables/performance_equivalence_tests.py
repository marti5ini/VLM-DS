#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from create_tables.table_performance import (
    read_manifest,
    read_folds,
    mean_over_folds,
    compute_deltas,
)
from create_tables.latex_utils import metric_schema


def mean_ci_95(x: pd.Series, alpha: float = 0.05) -> tuple[float, float, float, int]:
    arr = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    n = int(arr.size)
    if n == 0:
        return np.nan, np.nan, np.nan, 0

    mu = float(np.mean(arr))
    if n == 1:
        return mu, mu, mu, n

    sd = float(np.std(arr, ddof=1))
    se = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    half = tcrit * se
    return mu, mu - half, mu + half, n


def tost_paired_from_deltas(x: pd.Series, low_eq: float, high_eq: float) -> dict:
    """
    Paired TOST on a vector of paired deltas x = V - baseline.

    H01: mean(x) <= low_eq
    H02: mean(x) >= high_eq

    Reject both => equivalent in [low_eq, high_eq]
    """
    arr = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    n = int(arr.size)

    if n < 2:
        return {
            "n": n,
            "mean_delta": np.nan if n == 0 else float(np.mean(arr)),
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "t_low": np.nan,
            "p_low": np.nan,
            "t_high": np.nan,
            "p_high": np.nan,
            "p_tost": np.nan,
            "equivalent": False,
        }

    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / np.sqrt(n)

    # one-sided test: mean > low_eq
    t_low = (mu - low_eq) / se
    p_low = 1.0 - stats.t.cdf(t_low, df=n - 1)

    # one-sided test: mean < high_eq
    t_high = (mu - high_eq) / se
    p_high = stats.t.cdf(t_high, df=n - 1)

    ci_mu, ci_low, ci_high, _ = mean_ci_95(pd.Series(arr))

    return {
        "n": n,
        "mean_delta": mu,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "t_low": float(t_low),
        "p_low": float(p_low),
        "t_high": float(t_high),
        "p_high": float(p_high),
        "p_tost": float(max(p_low, p_high)),
        "equivalent": bool((p_low < 0.05) and (p_high < 0.05)),
    }


def holm_correction(pvals: list[float]) -> list[float]:
    """
    Holm-adjusted p-values.
    """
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

def build_equivalence_results(
    deltas: pd.DataFrame,
    manifest: pd.DataFrame,
    task: str,
    model_families_in_order: list[str],
    margin_map: dict[str, float],
    aggregation: str = "all",
) -> pd.DataFrame:
    schema = metric_schema(task)

    if aggregation not in {"all", "feature_category", "both"}:
        raise ValueError(
            "aggregation must be one of: 'all', 'feature_category', 'both'"
        )

    manifest_cols = ["dataset_id"]
    if aggregation in {"feature_category", "both"}:
        if "feature_category" not in manifest.columns:
            raise ValueError(
                "manifest must contain 'feature_category' when aggregation is "
                "'feature_category' or 'both'."
            )
        manifest_cols.append("feature_category")

    df = deltas.merge(
        manifest[manifest_cols].drop_duplicates(),
        on="dataset_id",
        how="inner",
    )

    if df.empty:
        raise ValueError("No overlap between manifest datasets and deltas.")

    required_pairs = {
        (fam, met)
        for fam in model_families_in_order
        for met, _, _ in schema
    }

    def build_one_group(df_group: pd.DataFrame, group_name: str) -> list[dict]:
        ok_ds = []

        for did, g in df_group.groupby("dataset_id"):
            present = set(zip(g["model_family"], g["metric"]))
            if required_pairs.issubset(present):
                ok_ds.append(did)

        df_group = df_group[df_group["dataset_id"].isin(ok_ds)]

        if df_group.empty:
            return []

        group_rows = []

        for fam in model_families_in_order:
            sub = df_group[df_group["model_family"] == fam]

            for met, display_name, direction in schema:
                vals = sub[sub["metric"] == met]["delta"]
                margin = float(margin_map[display_name])

                res = tost_paired_from_deltas(
                    vals,
                    low_eq=-margin,
                    high_eq=margin,
                )

                group_rows.append(
                    {
                        "task": task,
                        "feature_category": group_name,
                        "model_family": fam,
                        "metric": met,
                        "metric_label": display_name,
                        "direction": direction,
                        "equivalence_margin": margin,
                        **res,
                    }
                )

        return group_rows

    rows = []

    if aggregation in {"all", "both"}:
        rows.extend(build_one_group(df, "all"))

    if aggregation in {"feature_category", "both"}:
        for cat in ["high", "medium", "small"]:
            df_cat = df[df["feature_category"] == cat]
            if not df_cat.empty:
                rows.extend(build_one_group(df_cat, cat))

    out = pd.DataFrame(rows)

    if out.empty:
        raise ValueError("No complete datasets available for equivalence testing.")

    # Holm separatamente dentro ogni task e ogni gruppo di dataset.
    for (task_name, group_name), idx in out.groupby(
        ["task", "feature_category"]
    ).groups.items():
        p = out.loc[idx, "p_tost"].to_list()
        out.loc[idx, "p_tost_holm"] = holm_correction(p)
        out.loc[idx, "equivalent_holm"] = out.loc[idx, "p_tost_holm"] < 0.05

    return out



def main() -> None:
    ap = argparse.ArgumentParser(description="Paired TOST equivalence tests on per-dataset performance deltas.")
    ap.add_argument("--folds-clf", type=Path, required=True)
    ap.add_argument("--folds-reg", type=Path, required=True)
    ap.add_argument("--manifest-clf", type=Path, required=True)
    ap.add_argument("--manifest-reg", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, default=Path("results/tables/equivalence_tost_performance.csv"))

    # equivalence margins
    ap.add_argument("--delta-accuracy", type=float, default=0.01)
    ap.add_argument("--delta-f1", type=float, default=0.01)
    ap.add_argument("--delta-r2", type=float, default=0.02)
    ap.add_argument("--delta-nrmse", type=float, default=0.01)
    ap.add_argument(
        "--aggregation",
        choices=["all", "feature_category", "both"],
        default="all",
        help=(
            "How to aggregate datasets for TOST: "
            "'all' pools all datasets, "
            "'feature_category' separates high/medium/small, "
            "'both' writes both analyses."
        ),
    )

    args = ap.parse_args()

    pairs_clf = [
        ("Logistic", "VLogisticRegression", "LogisticRegression"),
        ("Ridge", "VRidgeClassifier", "RidgeClassifier"),
    ]
    pairs_reg = [
        ("OLS", "VLinearRegression", "LinearRegression"),
        ("Ridge", "VRidgeRegression", "Ridge"),
        ("EN", "VElasticNetRegression", "ElasticNet"),
    ]

    # classification
    folds_clf = read_folds(args.folds_clf)
    folds_clf = folds_clf[folds_clf["task"] == "classification"].copy()
    manifest_clf = read_manifest(args.manifest_clf)

    means_clf = mean_over_folds(folds_clf)
    deltas_clf = compute_deltas(means_clf, pairs_clf)

    clf_margin_map = {
        "Accuracy": args.delta_accuracy,
        "F1-score": args.delta_f1,
    }
    # se metric_schema("classification") contiene anche altre metriche, aggiungile qui
    for met, display_name, _ in metric_schema("classification"):
        if display_name not in clf_margin_map:
            # fallback prudente
            clf_margin_map[display_name] = args.delta_f1

    res_clf = build_equivalence_results(
        deltas=deltas_clf,
        manifest=manifest_clf,
        task="classification",
        model_families_in_order=[p[0] for p in pairs_clf],
        margin_map=clf_margin_map,
        aggregation=args.aggregation,
    )

    # regression
    folds_reg = read_folds(args.folds_reg)
    folds_reg = folds_reg[folds_reg["task"] == "regression"].copy()
    manifest_reg = read_manifest(args.manifest_reg)

    means_reg = mean_over_folds(folds_reg)
    deltas_reg = compute_deltas(means_reg, pairs_reg)

    reg_margin_map = {
        r"$R^2$": args.delta_r2,
        "nRMSE": args.delta_nrmse,
    }
    for met, display_name, _ in metric_schema("regression"):
        if display_name not in reg_margin_map:
            reg_margin_map[display_name] = args.delta_nrmse

    res_reg = build_equivalence_results(
        deltas=deltas_reg,
        manifest=manifest_reg,
        task="regression",
        model_families_in_order=[p[0] for p in pairs_reg],
        margin_map=reg_margin_map,
        aggregation=args.aggregation,
    )

    out = pd.concat([res_clf, res_reg], ignore_index=True)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    print(f"[OK] wrote {args.out_csv}")


if __name__ == "__main__":
    main()