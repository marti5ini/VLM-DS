from __future__ import annotations

"""
Pairwise statistical testing for faithfulness AUC results.

Reads a CSV produced by the faithfulness experiments (one row per dataset / method)
and computes, for insertion and deletion AUC separately:
- paired difference tests between all method pairs
- paired TOST equivalence tests between all method pairs
- Holm correction for multiple comparisons

Typical usage:
    python faithfulness_auc_significance.py \
        --auc-csv faithfulness_auc.csv \
        --out-dir results/faithfulness_stats \
        --delta 0.02

Notes
-----
- Tests are paired across datasets, matched by the `dataset` column.
- By default, raw AUC columns are used: `insertion_auc_mean` and `deletion_auc_mean`.
- The equivalence margin `delta` is on the AUC scale, so choose it substantively.
"""

import argparse
import itertools
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


RAW_METRICS = {
    "insertion": "insertion_auc_mean",
    "deletion": "deletion_auc_mean",
}

HIGHER_BETTER = {
    "insertion": True,
    "deletion": False,
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.asarray([], dtype=float)

    order = np.argsort(p)
    p_sorted = p[order]
    adj_sorted = np.empty(m, dtype=float)

    running = 0.0
    for i, val in enumerate(p_sorted):
        adj = (m - i) * val
        if i == 0:
            running = adj
        else:
            running = max(running, adj)
        adj_sorted[i] = min(running, 1.0)

    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    return adj


def mean_ci_t(values: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values))
    if n <= 1:
        return mean, mean
    sd = float(np.std(values, ddof=1))
    se = sd / math.sqrt(n)
    tcrit = stats.t.ppf(1.0 - alpha / 2.0, df=n - 1)
    return mean - tcrit * se, mean + tcrit * se


def tost_paired(diffs: np.ndarray, delta: float, alpha: float = 0.05) -> Dict[str, float]:
    """Two One-Sided Tests (TOST) for paired mean equivalence on differences."""
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    mean_diff = float(np.mean(diffs)) if n else float("nan")

    out = {
        "n": int(n),
        "mean_diff": mean_diff,
        "delta": float(delta),
        "p_lower": float("nan"),
        "p_upper": float("nan"),
        "p_tost": float("nan"),
        "ci90_low": float("nan"),
        "ci90_high": float("nan"),
        "equivalent_uncorrected": False,
    }

    if n == 0:
        return out

    ci90_low, ci90_high = mean_ci_t(diffs, alpha=0.10)
    out["ci90_low"] = float(ci90_low)
    out["ci90_high"] = float(ci90_high)

    if n == 1:
        eq = (-delta < mean_diff < delta)
        out["p_lower"] = 0.0 if mean_diff > -delta else 1.0
        out["p_upper"] = 0.0 if mean_diff < delta else 1.0
        out["p_tost"] = max(out["p_lower"], out["p_upper"])
        out["equivalent_uncorrected"] = bool(eq)
        return out

    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(n)

    if se <= 0.0:
        p_lower = 0.0 if mean_diff > -delta else 1.0
        p_upper = 0.0 if mean_diff < delta else 1.0
    else:
        t_lower = (mean_diff + delta) / se
        t_upper = (mean_diff - delta) / se
        p_lower = 1.0 - stats.t.cdf(t_lower, df=n - 1)
        p_upper = stats.t.cdf(t_upper, df=n - 1)

    p_tost = max(float(p_lower), float(p_upper))
    out["p_lower"] = float(p_lower)
    out["p_upper"] = float(p_upper)
    out["p_tost"] = p_tost
    out["equivalent_uncorrected"] = bool(p_tost < alpha)
    return out


def paired_difference_test(diffs: np.ndarray, alpha: float = 0.05, prefer: str = "wilcoxon") -> Dict[str, Any]:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    out: Dict[str, Any] = {
        "n": int(n),
        "mean_diff": float(np.mean(diffs)) if n else float("nan"),
        "median_diff": float(np.median(diffs)) if n else float("nan"),
        "p_diff": float("nan"),
        "statistic": float("nan"),
        "test_name": "",
        "significant_uncorrected": False,
    }

    if n == 0:
        return out

    if np.allclose(diffs, 0.0, atol=1e-15, rtol=0.0):
        out["p_diff"] = 1.0
        out["statistic"] = 0.0
        out["test_name"] = "all_equal"
        out["significant_uncorrected"] = False
        return out

    if prefer == "ttest":
        res = stats.ttest_1samp(diffs, popmean=0.0, alternative="two-sided")
        out["p_diff"] = float(res.pvalue)
        out["statistic"] = float(res.statistic)
        out["test_name"] = "paired_t"
        out["significant_uncorrected"] = bool(out["p_diff"] < alpha)
        return out

    try:
        res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided", correction=False)
        out["p_diff"] = float(res.pvalue)
        out["statistic"] = float(res.statistic)
        out["test_name"] = "wilcoxon"
    except ValueError:
        res = stats.ttest_1samp(diffs, popmean=0.0, alternative="two-sided")
        out["p_diff"] = float(res.pvalue)
        out["statistic"] = float(res.statistic)
        out["test_name"] = "paired_t_fallback"

    out["significant_uncorrected"] = bool(out["p_diff"] < alpha)
    return out


def cohen_dz(diffs: np.ndarray) -> float:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) <= 1:
        return float("nan")
    sd = float(np.std(diffs, ddof=1))
    if sd <= 0.0:
        return 0.0
    return float(np.mean(diffs) / sd)


def cliffs_like_sign_rate(diffs: np.ndarray) -> float:
    """Simple signed-rate effect summary in [-1, 1]."""
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return float("nan")
    pos = np.sum(diffs > 0)
    neg = np.sum(diffs < 0)
    return float((pos - neg) / len(diffs))


def parse_metric_map(metric_mode: str) -> Dict[str, str]:
    metric_mode = str(metric_mode).lower()
    if metric_mode == "raw":
        return dict(RAW_METRICS)
    raise ValueError(f"Unsupported metric mode: {metric_mode!r}")


def filter_dataframe(df: pd.DataFrame, query: Optional[str]) -> pd.DataFrame:
    if query is None or str(query).strip() == "":
        return df.copy()
    return df.query(query).copy()


def prepare_auc_table(
    df: pd.DataFrame,
    metric_cols: Dict[str, str],
    dataset_col: str,
    method_col: str,
    extra_group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    keep_cols = [dataset_col, method_col] + list(metric_cols.values())
    if extra_group_cols:
        keep_cols += extra_group_cols
    keep_cols = [c for c in keep_cols if c in df.columns]
    work = df[keep_cols].copy()

    group_cols = [dataset_col, method_col]
    if extra_group_cols:
        for c in extra_group_cols:
            if c in work.columns and c not in group_cols:
                group_cols.append(c)

    agg_cols = [c for c in metric_cols.values() if c in work.columns]
    if len(agg_cols) != len(metric_cols):
        missing = [c for c in metric_cols.values() if c not in work.columns]
        raise ValueError(f"Missing required AUC columns in CSV: {missing}")

    out = work.groupby(group_cols, dropna=False, as_index=False)[agg_cols].mean()
    return out


def summarize_methods(df: pd.DataFrame, dataset_col: str, method_col: str, metric_cols: Dict[str, str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for method, dfg in df.groupby(method_col, dropna=False):
        row: Dict[str, Any] = {
            "method": method,
            "n_datasets": int(dfg[dataset_col].nunique()),
        }
        for metric_name, col in metric_cols.items():
            values = dfg[col].to_numpy(dtype=float)
            ci_low, ci_high = mean_ci_t(values, alpha=0.05)
            row[f"{metric_name}_mean"] = float(np.mean(values))
            row[f"{metric_name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric_name}_ci95_low"] = float(ci_low)
            row[f"{metric_name}_ci95_high"] = float(ci_high)
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_tests_for_metric(
    df: pd.DataFrame,
    metric_name: str,
    metric_col: str,
    dataset_col: str,
    method_col: str,
    methods: Sequence[str],
    delta: float,
    alpha: float,
    difference_test: str,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    direction = "higher_better" if HIGHER_BETTER.get(metric_name, True) else "lower_better"

    for method_a, method_b in itertools.combinations(methods, 2):
        left = df[df[method_col] == method_a][[dataset_col, metric_col]].rename(columns={metric_col: "a"})
        right = df[df[method_col] == method_b][[dataset_col, metric_col]].rename(columns={metric_col: "b"})
        merged = left.merge(right, on=dataset_col, how="inner")
        diffs = merged["a"].to_numpy(dtype=float) - merged["b"].to_numpy(dtype=float)
        n = len(merged)
        if n == 0:
            continue

        diff_res = paired_difference_test(diffs, alpha=alpha, prefer=difference_test)
        tost_res = tost_paired(diffs, delta=delta, alpha=alpha)

        mean_a = float(np.mean(merged["a"]))
        mean_b = float(np.mean(merged["b"]))
        diff_ci_low, diff_ci_high = mean_ci_t(diffs, alpha=0.05)

        if HIGHER_BETTER.get(metric_name, True):
            better = method_a if mean_a > mean_b else method_b if mean_b > mean_a else "tie"
        else:
            better = method_a if mean_a < mean_b else method_b if mean_b < mean_a else "tie"

        rows.append(
            {
                "metric": metric_name,
                "direction": direction,
                "method_a": method_a,
                "method_b": method_b,
                "n_paired_datasets": int(n),
                "delta": float(delta),
                "mean_a": mean_a,
                "mean_b": mean_b,
                "mean_diff_a_minus_b": float(np.mean(diffs)),
                "median_diff_a_minus_b": float(np.median(diffs)),
                "diff_ci95_low": float(diff_ci_low),
                "diff_ci95_high": float(diff_ci_high),
                "cohen_dz": cohen_dz(diffs),
                "sign_rate": cliffs_like_sign_rate(diffs),
                "better_method_by_mean": better,
                "difference_test": diff_res["test_name"],
                "difference_statistic": diff_res["statistic"],
                "p_diff": diff_res["p_diff"],
                "significant_diff_uncorrected": bool(diff_res["significant_uncorrected"]),
                "p_tost": tost_res["p_tost"],
                "p_tost_lower": tost_res["p_lower"],
                "p_tost_upper": tost_res["p_upper"],
                "tost_ci90_low": tost_res["ci90_low"],
                "tost_ci90_high": tost_res["ci90_high"],
                "equivalent_uncorrected": bool(tost_res["equivalent_uncorrected"]),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["p_diff_holm"] = holm_adjust(out["p_diff"].fillna(1.0).to_numpy())
    out["significant_diff_holm"] = out["p_diff_holm"] < alpha

    out["p_tost_holm"] = holm_adjust(out["p_tost"].fillna(1.0).to_numpy())
    out["equivalent_holm"] = out["p_tost_holm"] < alpha

    return out.sort_values(["metric", "p_tost_holm", "p_diff_holm", "method_a", "method_b"]).reset_index(drop=True)


def build_text_report(
    summary_df: pd.DataFrame,
    pairwise_df: pd.DataFrame,
    alpha: float,
    delta: float,
) -> str:
    lines: List[str] = []
    lines.append("Faithfulness AUC statistical analysis")
    lines.append("===================================")
    lines.append("")
    lines.append(f"alpha = {alpha:.3f}")
    lines.append(f"equivalence margin delta = {delta:.4f} (absolute AUC units)")
    lines.append("")
    lines.append("Method summaries")
    lines.append("----------------")
    for _, row in summary_df.sort_values("method").iterrows():
        parts = [f"{row['method']}: n={int(row['n_datasets'])}"]
        for metric in ["insertion", "deletion"]:
            if f"{metric}_mean" in row.index:
                parts.append(
                    f"{metric}={row[f'{metric}_mean']:.4f} "
                    f"[95% CI {row[f'{metric}_ci95_low']:.4f}, {row[f'{metric}_ci95_high']:.4f}]"
                )
        lines.append("  - " + "; ".join(parts))
    lines.append("")

    for metric in ["insertion", "deletion"]:
        sub = pairwise_df[pairwise_df["metric"] == metric].copy()
        if sub.empty:
            continue
        lines.append(f"{metric.capitalize()} AUC pairwise results")
        lines.append("-" * (len(metric) + 27))

        eq = sub[sub["equivalent_holm"]]
        if len(eq) == 0:
            lines.append("  No pair was equivalent after Holm correction.")
        else:
            lines.append("  Equivalent pairs after Holm correction:")
            for _, r in eq.iterrows():
                lines.append(
                    f"    * {r['method_a']} vs {r['method_b']}: "
                    f"mean diff={r['mean_diff_a_minus_b']:.4f}, "
                    f"p_tost_holm={r['p_tost_holm']:.4g}"
                )

        diff = sub[sub["significant_diff_holm"]]
        if len(diff) == 0:
            lines.append("  No pair showed a significant difference after Holm correction.")
        else:
            lines.append("  Pairs with significant difference after Holm correction:")
            for _, r in diff.iterrows():
                lines.append(
                    f"    * {r['method_a']} vs {r['method_b']}: "
                    f"mean diff={r['mean_diff_a_minus_b']:.4f}, "
                    f"better={r['better_method_by_mean']}, "
                    f"p_diff_holm={r['p_diff_holm']:.4g}"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Statistical testing for faithfulness AUC results.")
    ap.add_argument("--auc-csv", type=str, required=True, help="Path to faithfulness_auc.csv")
    ap.add_argument("--out-dir", type=str, required=True, help="Directory where outputs will be written")
    ap.add_argument("--metric-mode", type=str, default="raw", choices=["raw"], help="Which AUC columns to analyze")
    ap.add_argument("--dataset-col", type=str, default="dataset", help="Dataset identifier column")
    ap.add_argument("--method-col", type=str, default="method", help="Method column")
    ap.add_argument("--methods", type=str, default="", help="Optional comma-separated subset / order of methods")
    ap.add_argument("--query", type=str, default="", help="Optional pandas query to filter rows before analysis")
    ap.add_argument("--extra-group-cols", type=str, default="", help="Optional comma-separated columns to keep when averaging duplicates before pairing")
    ap.add_argument("--alpha", type=float, default=0.05, help="Significance level")
    ap.add_argument("--delta", type=float, default=0.02, help="TOST equivalence margin in absolute AUC units")
    ap.add_argument("--difference-test", type=str, default="wilcoxon", choices=["wilcoxon", "ttest"], help="Paired difference test")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    metric_cols = parse_metric_map(args.metric_mode)
    df = pd.read_csv(args.auc_csv)
    df = filter_dataframe(df, args.query)

    extra_group_cols = [c.strip() for c in str(args.extra_group_cols).split(",") if c.strip()]
    auc_df = prepare_auc_table(
        df=df,
        metric_cols=metric_cols,
        dataset_col=args.dataset_col,
        method_col=args.method_col,
        extra_group_cols=extra_group_cols,
    )

    if str(args.methods).strip():
        methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
        auc_df = auc_df[auc_df[args.method_col].isin(methods)].copy()
    else:
        methods = sorted(auc_df[args.method_col].dropna().astype(str).unique().tolist())

    if len(methods) < 2:
        raise ValueError("Need at least two methods after filtering.")

    summary_df = summarize_methods(
        auc_df,
        dataset_col=args.dataset_col,
        method_col=args.method_col,
        metric_cols=metric_cols,
    )

    pairwise_frames: List[pd.DataFrame] = []
    for metric_name, metric_col in metric_cols.items():
        pairwise = pairwise_tests_for_metric(
            df=auc_df,
            metric_name=metric_name,
            metric_col=metric_col,
            dataset_col=args.dataset_col,
            method_col=args.method_col,
            methods=methods,
            delta=float(args.delta),
            alpha=float(args.alpha),
            difference_test=str(args.difference_test),
        )
        pairwise_frames.append(pairwise)

    pairwise_df = pd.concat(pairwise_frames, ignore_index=True) if pairwise_frames else pd.DataFrame()

    summary_path = out_dir / "faithfulness_auc_method_summary.csv"
    pairwise_path = out_dir / "faithfulness_auc_pairwise_tests.csv"
    report_path = out_dir / "faithfulness_auc_report.txt"

    summary_df.to_csv(summary_path, index=False)
    pairwise_df.to_csv(pairwise_path, index=False)

    report = build_text_report(
        summary_df=summary_df,
        pairwise_df=pairwise_df,
        alpha=float(args.alpha),
        delta=float(args.delta),
    )
    report_path.write_text(report, encoding="utf-8")

    print(f"[DONE] summary  -> {summary_path}")
    print(f"[DONE] pairwise -> {pairwise_path}")
    print(f"[DONE] report   -> {report_path}")


if __name__ == "__main__":
    main()
