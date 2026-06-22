#!/usr/bin/env python3
"""
create_tables/openml_dataset_summary.py

Creates two LaTeX tables (booktabs + multirow) summarizing OpenML datasets
grouped by feature_category {high, medium, small}.

Design (as requested):
- TWO separate tables: classification and regression
- Regime and dataset list are CENTERED and use \multirow spanning the 4 stat rows
- Stats are ON ROWS: min / median / mean / max
- For classification, K (n_classes) is reported only if there exists a non-binary dataset
  within the regime; otherwise all K stats are shown as "--".
- For regression, additionally reports std(y) and skew(y) across datasets (min/med/mean/max).

Requires (in LaTeX preamble): \\usepackage{booktabs,multirow}
If you use the optional column-width centering types, also add: \\usepackage{array}

Example:
python -m create_tables.openml_dataset_summary \
  --manifest-clf results/openml_manifest_clf.csv \
  --manifest-reg results/openml_manifest_reg.csv \
  --out-tex-clf results/tables/openml_dataset_summary_clf.tex \
  --out-tex-reg results/tables/openml_dataset_summary_reg.tex
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from utils import ensure_dir
from create_tables.latex_utils import category_label, latex_escape


STAT_ORDER = ["min", "median", "mean", "max"]
CAT_ORDER = ["high", "medium", "small"]


def _nan_safe_stats(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {k: np.nan for k in STAT_ORDER}
    return {
        "min": float(np.min(x)),
        "median": float(np.median(x)),
        "mean": float(np.mean(x)),
        "max": float(np.max(x)),
    }


def _fmt_count(v: float) -> str:
    if not np.isfinite(v):
        return "--"
    # counts: show as integer (mean rounded)
    return f"{int(np.round(v))}"


def _fmt_float(v: float, digits: int = 3) -> str:
    if not np.isfinite(v):
        return "--"
    return f"{v:.{digits}f}"


def _chunked(items: List[str], per_line: int) -> List[List[str]]:
    if per_line <= 0:
        return [items]
    return [items[i:i + per_line] for i in range(0, len(items), per_line)]


def format_dataset_cell(dataset_names: List[str], per_line: int, width: str) -> str:
    """
    Centered dataset list for a multirow cell.
    Uses a fixed-width parbox with manual line breaks to avoid ultra-wide tables.
    """
    names = [f"\\texttt{{{latex_escape(str(n))}}}" for n in dataset_names]
    lines = []
    for chunk in _chunked(names, per_line):
        lines.append(", ".join(chunk))
    inner = r" \\ ".join(lines) if lines else "--"
    # fixed-width centered cell
    return rf"\parbox[c]{{{width}}}{{\centering {inner}}}"


def _group_by_category(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for cat in CAT_ORDER:
        sub = df[df["feature_category"].astype(str).str.lower().eq(cat)].copy()
        out[cat] = sub
    # also include any "other" categories at the end (rare)
    other = df[~df["feature_category"].astype(str).str.lower().isin(CAT_ORDER)].copy()
    if not other.empty:
        for cat, sub in other.groupby(other["feature_category"].astype(str).str.lower()):
            out[str(cat)] = sub.copy()
    return out


def _compute_regression_y_stats(
    reg_manifest: pd.DataFrame,
    cache_path: Optional[Path],
) -> pd.DataFrame:
    """
    Returns a dataframe with columns: dataset_id, sigma_y, skew_y
    Uses sklearn.datasets.fetch_openml and manifest's target_name.

    Cache:
      - if cache_path exists, it's used/updated
      - if provided and missing some datasets, only missing ones are fetched
    """
    try:
        from sklearn.datasets import fetch_openml  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "scikit-learn is required to compute regression y statistics. "
            "Install it or pass --skip-regression-y-stats."
        ) from e

    want = reg_manifest[["dataset_id", "target_name"]].drop_duplicates().copy()
    want["dataset_id"] = want["dataset_id"].astype(int)

    cache: pd.DataFrame
    if cache_path is not None and cache_path.exists():
        cache = pd.read_csv(cache_path)
        if "dataset_id" in cache.columns:
            cache["dataset_id"] = pd.to_numeric(cache["dataset_id"], errors="coerce").astype("Int64")
    else:
        cache = pd.DataFrame(columns=["dataset_id", "sigma_y", "skew_y"])

    have_ids = set(pd.to_numeric(cache["dataset_id"], errors="coerce").dropna().astype(int).tolist())
    rows: List[Dict[str, float]] = []

    for r in want.itertuples(index=False):
        did = int(r.dataset_id)
        tgt = str(r.target_name)
        if did in have_ids:
            continue

        # Fetch y using the declared target_name.
        # return_X_y=True ensures we get y even if the dataset has no "default target".
        try:
            X, y = fetch_openml(data_id=did, as_frame=True, target_column=tgt, return_X_y=True, parser="auto")
        except TypeError:
            # older sklearn may not have parser arg
            X, y = fetch_openml(data_id=did, as_frame=True, target_column=tgt, return_X_y=True)

        y = pd.to_numeric(pd.Series(y), errors="coerce").dropna().to_numpy(dtype=float)
        if y.size < 2:
            sigma = np.nan
            skew = np.nan
        else:
            sigma = float(np.std(y, ddof=1))
            if sigma <= 0 or not np.isfinite(sigma):
                skew = np.nan
            else:
                z = (y - float(np.mean(y))) / sigma
                skew = float(np.mean(z ** 3))

        rows.append({"dataset_id": did, "sigma_y": sigma, "skew_y": skew})

    new = pd.DataFrame(rows)
    merged = pd.concat([cache, new], ignore_index=True)
    merged = merged.drop_duplicates(subset=["dataset_id"], keep="last")

    if cache_path is not None:
        ensure_dir(str(cache_path.parent))
        merged.to_csv(cache_path, index=False)

    return merged


def build_table_classification(
    clf_manifest: pd.DataFrame,
    dataset_col_width: str,
    datasets_per_line: int,
    label: str,
    caption: str,
) -> str:
    groups = _group_by_category(clf_manifest)

    # Build LaTeX manually to control multirow layout
    lines: List[str] = []
    lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{c c c r r r}",
        r"\toprule",
        r"Regime & Datasets & Stat & $n$ & $p$ & $K$ \\",
        r"\midrule",
    ]

    for cat, sub in groups.items():
        if sub.empty:
            continue

        regime_tex = category_label(cat)

        ds_names = sorted(sub["dataset_name"].astype(str).tolist())
        ds_cell = format_dataset_cell(ds_names, per_line=datasets_per_line, width=dataset_col_width)

        n_stats = _nan_safe_stats(sub["n_instances"].to_numpy(dtype=float))
        p_stats = _nan_safe_stats(sub["n_features"].to_numpy(dtype=float))

        # K: only show meaningful stats if there is at least one non-binary dataset
        k_vals = pd.to_numeric(sub["n_classes"], errors="coerce").fillna(0).to_numpy(dtype=float)
        non_binary = np.any(np.isfinite(k_vals) & (k_vals > 2))
        k_stats = _nan_safe_stats(k_vals[k_vals > 0]) if non_binary else {k: np.nan for k in STAT_ORDER}

        # multirow headers spanning 4 stat rows
        lines.append(rf"\multirow{{4}}{{*}}{{{regime_tex}}} & \multirow{{4}}{{*}}{{{ds_cell}}} & min"
                     rf" & {_fmt_count(n_stats['min'])} & {_fmt_count(p_stats['min'])} & {_fmt_count(k_stats['min'])} \\")
        lines.append(rf" &  & median & {_fmt_count(n_stats['median'])} & {_fmt_count(p_stats['median'])} & {_fmt_count(k_stats['median'])} \\")
        lines.append(rf" &  & mean & {_fmt_count(n_stats['mean'])} & {_fmt_count(p_stats['mean'])} & {_fmt_count(k_stats['mean'])} \\")
        lines.append(rf" &  & max & {_fmt_count(n_stats['max'])} & {_fmt_count(p_stats['max'])} & {_fmt_count(k_stats['max'])} \\")
        lines.append(r"\midrule")

    # replace last midrule with bottomrule
    if lines and lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    else:
        lines.append(r"\bottomrule")

    lines += [
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def build_table_regression(
    reg_manifest: pd.DataFrame,
    y_stats: Optional[pd.DataFrame],
    dataset_col_width: str,
    datasets_per_line: int,
    label: str,
    caption: str,
    digits_y: int = 3,
) -> str:
    groups = _group_by_category(reg_manifest)

    # Map dataset_id -> sigma_y, skew_y
    y_map: Dict[int, Tuple[float, float]] = {}
    if y_stats is not None and not y_stats.empty:
        for r in y_stats.itertuples(index=False):
            did = int(r.dataset_id)
            y_map[did] = (float(r.sigma_y), float(r.skew_y))

    lines: List[str] = []
    lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{c c c r r r r}",
        r"\toprule",
        r"Regime & Datasets & Stat & $n$ & $p$ & $\sigma(y)$ & skew$(y)$ \\",
        r"\midrule",
    ]

    for cat, sub in groups.items():
        if sub.empty:
            continue

        regime_tex = category_label(cat)
        ds_names = sorted(sub["dataset_name"].astype(str).tolist())
        ds_cell = format_dataset_cell(ds_names, per_line=datasets_per_line, width=dataset_col_width)

        n_stats = _nan_safe_stats(sub["n_instances"].to_numpy(dtype=float))
        p_stats = _nan_safe_stats(sub["n_features"].to_numpy(dtype=float))

        # y stats per dataset
        sigmas: List[float] = []
        skews: List[float] = []
        for r in sub[["dataset_id"]].drop_duplicates().itertuples(index=False):
            did = int(r.dataset_id)
            if did in y_map:
                s, k = y_map[did]
                sigmas.append(s)
                skews.append(k)

        sigma_stats = _nan_safe_stats(np.asarray(sigmas, dtype=float)) if len(sigmas) else {k: np.nan for k in STAT_ORDER}
        skew_stats = _nan_safe_stats(np.asarray(skews, dtype=float)) if len(skews) else {k: np.nan for k in STAT_ORDER}

        lines.append(rf"\multirow{{4}}{{*}}{{{regime_tex}}} & \multirow{{4}}{{*}}{{{ds_cell}}} & min"
                     rf" & {_fmt_count(n_stats['min'])} & {_fmt_count(p_stats['min'])} & {_fmt_float(sigma_stats['min'], digits_y)} & {_fmt_float(skew_stats['min'], digits_y)} \\")
        lines.append(rf" &  & median & {_fmt_count(n_stats['median'])} & {_fmt_count(p_stats['median'])} & {_fmt_float(sigma_stats['median'], digits_y)} & {_fmt_float(skew_stats['median'], digits_y)} \\")
        lines.append(rf" &  & mean & {_fmt_count(n_stats['mean'])} & {_fmt_count(p_stats['mean'])} & {_fmt_float(sigma_stats['mean'], digits_y)} & {_fmt_float(skew_stats['mean'], digits_y)} \\")
        lines.append(rf" &  & max & {_fmt_count(n_stats['max'])} & {_fmt_count(p_stats['max'])} & {_fmt_float(sigma_stats['max'], digits_y)} & {_fmt_float(skew_stats['max'], digits_y)} \\")
        lines.append(r"\midrule")

    if lines and lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    else:
        lines.append(r"\bottomrule")

    lines += [
        r"\end{tabular}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-clf", type=str, required=True)
    ap.add_argument("--manifest-reg", type=str, required=True)
    ap.add_argument("--out-tex-clf", type=str, required=True)
    ap.add_argument("--out-tex-reg", type=str, required=True)

    ap.add_argument("--datasets-per-line", type=int, default=4,
                    help="How many dataset names per line inside the dataset cell.")
    ap.add_argument("--dataset-col-width", type=str, default="6.5cm",
                    help="Width for the dataset-name column (used in a centered parbox).")

    ap.add_argument("--skip-regression-y-stats", action="store_true",
                    help="Do not fetch OpenML data to compute std(y) and skew(y).")
    ap.add_argument("--y-stats-cache", type=str, default="results/cache/openml_reg_y_stats.csv",
                    help="CSV cache path for regression y stats (sigma_y, skew_y).")
    ap.add_argument("--digits-y", type=int, default=3)

    ap.add_argument("--caption-clf", type=str, default="OpenML classification datasets summary by feature regime.")
    ap.add_argument("--label-clf", type=str, default="tab:openml-datasets-clf-summary")
    ap.add_argument("--caption-reg", type=str, default="OpenML regression datasets summary by feature regime.")
    ap.add_argument("--label-reg", type=str, default="tab:openml-datasets-reg-summary")

    args = ap.parse_args()

    clf = pd.read_csv(args.manifest_clf)
    reg = pd.read_csv(args.manifest_reg)

    # regression y stats (optional)
    y_stats = None
    if not args.skip_regression_y_stats:
        cache_path = Path(args.y_stats_cache) if args.y_stats_cache else None
        y_stats = _compute_regression_y_stats(reg, cache_path=cache_path)

    tex_clf = build_table_classification(
        clf_manifest=clf,
        dataset_col_width=args.dataset_col_width,
        datasets_per_line=args.datasets_per_line,
        label=args.label_clf,
        caption=args.caption_clf,
    )

    tex_reg = build_table_regression(
        reg_manifest=reg,
        y_stats=y_stats,
        dataset_col_width=args.dataset_col_width,
        datasets_per_line=args.datasets_per_line,
        label=args.label_reg,
        caption=args.caption_reg,
        digits_y=args.digits_y,
    )

    out_clf = Path(args.out_tex_clf)
    out_reg = Path(args.out_tex_reg)
    ensure_dir(str(out_clf.parent))
    ensure_dir(str(out_reg.parent))
    out_clf.write_text(tex_clf, encoding="utf-8")
    out_reg.write_text(tex_reg, encoding="utf-8")


if __name__ == "__main__":
    main()
