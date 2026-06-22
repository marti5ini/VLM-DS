#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from create_figures.plot_utils import (
    CLF_ORDER,
    REG_ORDER,
    ensure_parent_dir,
    metric_pretty,
    to_acronym,
)

"""
Example:

python -m create_figures.synth_expl_absence_sweep_simple \
  --in-glob "results/synthetic_absratio_all/absence_*/synth_expl_summary_all.csv" \
  --out-clf "results/synthetic_absratio_all/figures/sweep_absence_clf_spearman.png" \
  --out-reg "results/synthetic_absratio_all/figures/sweep_absence_reg_spearman.png" \
  --corr spearman \
  --role-label "All features"
"""

# --------------------------------
# Canonical plotting style by acronym
# --------------------------------
_COLOR = {
    "LM": "#de718e",
    "RR": "#d95f82",
    "EN": "#d64a72",
    "LR": "#de718e",
    "RC": "#d64a72",
    "VLM": "#6fa3e2",
    "VRR": "#4f88d4",
    "VEN": "#2f6fc6",
    "VLR": "#6fa3e2",
    "VRC": "#2f6fc6",
}

# same family -> same marker; V-version hollow
_MARKER = {
    "LM": "o",
    "VLM": "o",
    "RR": "s",
    "VRR": "s",
    "EN": "^",
    "VEN": "^",
    "LR": "o",
    "VLR": "o",
    "RC": "s",
    "VRC": "s",
}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Plot explanation-vs-ground-truth sweeps across absence-feature percentages."
    )
    ap.add_argument("--in-glob", type=str, required=True)
    ap.add_argument("--out-clf", type=Path, required=True)
    ap.add_argument("--out-reg", type=Path, required=True)
    ap.add_argument(
        "--corr",
        type=str,
        default="spearman",
        choices=["pearson", "spearman", "kendall"],
    )
    ap.add_argument("--y-col", type=str, default="corr")
    ap.add_argument(
        "--role-label",
        type=str,
        default=None,
        help="Kept for backward compatibility; not used by this script.",
    )
    ap.add_argument(
        "--aggregate",
        type=str,
        default="mean",
        choices=["mean", "median"],
        help="Center across datasets at each x-level.",
    )
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--height", type=float, default=4.8)
    ap.add_argument("--font-base", type=int, default=12)
    ap.add_argument("--font-label", type=int, default=13)
    ap.add_argument("--font-ticks", type=int, default=11)
    ap.add_argument("--font-legend", type=int, default=11)
    ap.add_argument("--line-width", type=float, default=2.0)
    ap.add_argument("--marker-size", type=float, default=6.0)
    ap.add_argument("--marker-edge-width", type=float, default=1.6)
    ap.add_argument("--capsize", type=float, default=3.0)
    return ap.parse_args()


def _infer_x_from_path(path: Path) -> float:
    for part in [path.parent.name, path.parent.parent.name, str(path)]:
        m_absence = re.search(r"absence_([0-9]*\.?[0-9]+)", part)
        if m_absence:
            try:
                return float(m_absence.group(1))
            except Exception:
                pass
    return float("nan")


def _load_one_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        return df

    df = df.copy()
    df["__source_path__"] = str(path)
    df["__x__"] = float(_infer_x_from_path(path))

    if "task" in df.columns:
        df["task"] = df["task"].astype(str).str.strip().str.lower()

    if "method" in df.columns:
        df["method"] = df["method"].astype(str).str.strip().str.lower()

    if "role_subset" in df.columns:
        df["role_subset"] = df["role_subset"].astype(str).str.strip().str.upper()

    if "model" not in df.columns:
        raise ValueError(f"Missing required column 'model' in {path}")

    # Keep raw model string, then normalize once into canonical acronym.
    df["model"] = df["model"].astype(str).str.strip()
    df["acr"] = df["model"].map(to_acronym)

    return df


def _load_all(glob_pattern: str) -> pd.DataFrame:
    paths = [Path(p) for p in sorted(glob.glob(glob_pattern))]
    if not paths:
        raise FileNotFoundError(f"No files matched: {glob_pattern}")

    parts = [_load_one_csv(p) for p in paths]
    out = pd.concat(parts, axis=0, ignore_index=True)

    if out.empty:
        raise ValueError("All matched CSVs were empty.")

    n_before = len(out)
    out = out.dropna(subset=["acr"]).copy()
    n_after = len(out)

    if n_after == 0:
        raise ValueError("No rows with recognized model acronyms were found.")
    if n_after < n_before:
        print(f"[INFO] dropped {n_before - n_after} rows with unrecognized model names")

    return out


def _aggregate_curve(
    df: pd.DataFrame,
    *,
    task: str,
    acr: str,
    y_col: str,
    agg: str,
) -> Optional[pd.DataFrame]:
    sub = df[(df["task"] == task) & (df["acr"] == acr)].copy()
    if sub.empty:
        return None

    rows = []
    for x_val, g in sub.groupby("__x__", dropna=True):
        y = pd.to_numeric(g[y_col], errors="coerce").to_numpy(dtype=float)
        y = y[np.isfinite(y)]
        if y.size == 0:
            continue

        center = float(np.mean(y)) if agg == "mean" else float(np.median(y))
        std = float(np.std(y, ddof=1)) if y.size > 1 else 0.0

        rows.append(
            {
                "x": float(x_val),
                "y": center,
                "std": std,
                "n": int(y.size),
            }
        )

    if not rows:
        return None

    return pd.DataFrame(rows).sort_values("x").reset_index(drop=True)


def _set_percent_xaxis(ax: plt.Axes) -> None:
    ticks = np.arange(0.0, 1.01, 0.2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(round(100 * t))}" for t in ticks])
    ax.set_xlim(-0.02, 1.02)


def _plot_one_model(
    ax: plt.Axes,
    curve: pd.DataFrame,
    acr: str,
    *,
    line_width: float,
    marker_size: float,
    marker_edge_width: float,
    capsize: float,
):
    color = _COLOR.get(acr, "tab:blue")
    marker = _MARKER.get(acr, "o")
    is_v = acr.startswith("V")

    marker_face = "white" if is_v else color
    marker_edge = color

    eb = ax.errorbar(
        curve["x"].to_numpy(dtype=float),
        curve["y"].to_numpy(dtype=float),
        yerr=curve["std"].to_numpy(dtype=float),
        color=color,
        linewidth=line_width,
        elinewidth=max(1.0, line_width - 0.5),
        capsize=capsize,
        marker=marker,
        markersize=marker_size,
        markerfacecolor=marker_face,
        markeredgecolor=marker_edge,
        markeredgewidth=marker_edge_width,
        label=acr,
    )
    return eb


def _plot_task_figure(
    *,
    df: pd.DataFrame,
    task: str,
    model_order: List[str],
    outpath: Path,
    corr: str,
    y_col: str,
    agg: str,
    width: float,
    height: float,
    dpi: int,
    font_base: int,
    font_label: int,
    font_ticks: int,
    font_legend: int,
    line_width: float,
    marker_size: float,
    marker_edge_width: float,
    capsize: float,
) -> None:
    plt.rcParams.update({"font.size": font_base})

    fig, ax = plt.subplots(1, 1, figsize=(width, height), constrained_layout=True)

    all_y: List[float] = []
    legend_handles = []
    legend_labels = []

    for acr in model_order:
        curve = _aggregate_curve(
            df=df,
            task=task,
            acr=acr,
            y_col=y_col,
            agg=agg,
        )
        if curve is None or curve.empty:
            continue

        all_y.extend(curve["y"].tolist())

        h = _plot_one_model(
            ax,
            curve,
            acr,
            line_width=line_width,
            marker_size=marker_size,
            marker_edge_width=marker_edge_width,
            capsize=capsize,
        )
        legend_handles.append(h)
        legend_labels.append(acr)

    _set_percent_xaxis(ax)
    ax.set_xlabel("% informative features with absent signal", fontsize=font_label)
    ax.set_ylabel(metric_pretty(corr), fontsize=font_label)
    ax.tick_params(axis="both", labelsize=font_ticks)

    # vertical grid only
    ax.set_axisbelow(True)
    ax.grid(axis="x", linestyle=":", linewidth=1.8, color="black")
    ax.grid(axis="y", visible=False)

    if all_y:
        y = np.asarray(all_y, dtype=float)
        y = y[np.isfinite(y)]
        if y.size:
            y_min = max(-1.02, float(np.min(y) - 0.06))
            y_max = min(1.02, float(np.max(y) + 0.06))
            if y_min > 0.0:
                y_min = max(0.0, y_min - 0.02)
            ax.set_ylim(0.3, 1.0)

    if legend_handles and task == "classification":
        ax.legend(
            legend_handles,
            legend_labels,
            loc="lower left",
            frameon=True,
            framealpha=1,
            fontsize=font_legend,
            ncol=2,
        )

    if legend_handles and task == "regression":
        ax.legend(
            legend_handles,
            legend_labels,
            loc="best",
            frameon=True,
            framealpha=1,
            fontsize=font_legend,
            ncol=3,
        )

    ensure_parent_dir(outpath)
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] wrote figure -> {outpath}")


def main() -> None:
    args = _parse_args()

    df = _load_all(args.in_glob)

    if "method" not in df.columns:
        raise ValueError("Input CSVs must contain a 'method' column.")
    if "task" not in df.columns:
        raise ValueError("Input CSVs must contain a 'task' column.")
    if "model" not in df.columns:
        raise ValueError("Input CSVs must contain a 'model' column.")
    if args.y_col not in df.columns:
        raise ValueError(f"Input CSVs must contain y column '{args.y_col}'.")

    df = df[df["method"] == args.corr.lower()].copy()
    df["__x__"] = pd.to_numeric(df["__x__"], errors="coerce")
    df[args.y_col] = pd.to_numeric(df[args.y_col], errors="coerce")
    df = df[np.isfinite(df["__x__"]) & np.isfinite(df[args.y_col])].copy()

    if df.empty:
        raise ValueError("No rows left after filtering by method/x/y.")

    _plot_task_figure(
        df=df,
        task="classification",
        model_order=CLF_ORDER,
        outpath=args.out_clf,
        corr=args.corr,
        y_col=args.y_col,
        agg=args.aggregate,
        width=args.width,
        height=args.height,
        dpi=args.dpi,
        font_base=args.font_base,
        font_label=args.font_label,
        font_ticks=args.font_ticks,
        font_legend=args.font_legend,
        line_width=args.line_width,
        marker_size=args.marker_size,
        marker_edge_width=args.marker_edge_width,
        capsize=args.capsize,
    )

    _plot_task_figure(
        df=df,
        task="regression",
        model_order=REG_ORDER,
        outpath=args.out_reg,
        corr=args.corr,
        y_col=args.y_col,
        agg=args.aggregate,
        width=args.width,
        height=args.height,
        dpi=args.dpi,
        font_base=args.font_base,
        font_label=args.font_label,
        font_ticks=args.font_ticks,
        font_legend=args.font_legend,
        line_width=args.line_width,
        marker_size=args.marker_size,
        marker_edge_width=args.marker_edge_width,
        capsize=args.capsize,
    )


if __name__ == "__main__":
    main()