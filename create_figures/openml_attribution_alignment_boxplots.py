#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot boxplots for explanation-alignment correlations (OpenML real-world datasets).

Accepts one OR two CSV files (--csv and optionally --csv2).
Order: Classification first, then Regression (separated by dashed line).

Input CSV schema (corr_clf / corr_reg):
dataset, fold, model, eps, eps_mode, corr, pooled_corr, ..., samplewise_mean, ..., task, ...
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from create_figures.plot_utils import (
    CLF_ORDER,
    REG_ORDER,
    to_acronym,
    metric_pretty,
    model_color,
    to_axfrac,
    ensure_parent_dir,
)
def _filter(df: pd.DataFrame, *, corr: str, eps: float, eps_mode: str) -> pd.DataFrame:
    df = df.copy()
    df = df[df["corr"].astype(str).str.lower() == str(corr).lower()]
    df = df[df["eps_mode"].astype(str) == str(eps_mode)]
    df = df[np.isclose(df["eps"].astype(float), float(eps))]
    return df

def plot_boxplot(
    df: pd.DataFrame,
    *,
    eps: float,
    corr: str,
    eps_mode: str,
    outpath: Path,
    y_col: str = "samplewise_mean",
    model_col: str = "model",
    ylabel: Optional[str] = None,
    box_alpha: float = 0.5,
    point_size: float = 24.0,
    point_alpha: float = 0.85,
    jitter: float = 0.16,
    dpi: int = 300,
    font_base: int = 16,
    font_label: int = 20,
    font_ticks: int = 18,
    font_title: int = 18,
    font_group: int = 14,
    group_label_y: float = -0.30,
    oracle_model: Optional[str] = None,
) -> None:
    df = df.copy()

    for col in ["dataset", "task", "fold", model_col, "eps", "eps_mode", "corr", y_col]:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}'. Found: {list(df.columns)}")

    # 1) Filter
    df = _filter(df, corr=corr, eps=eps, eps_mode=eps_mode)
    if df.empty:
        raise ValueError(f"No rows after filtering corr={corr}, eps={eps}, eps_mode={eps_mode}")
    if oracle_model is not None:
        if "oracle_model" not in df.columns:
            raise ValueError("oracle_model requested but column 'oracle_model' is missing.")
        df = df[df["oracle_model"].astype(str).str.lower() == str(oracle_model).lower()].copy()

    # 2) Map to acronyms
    df["acr"] = df[model_col].map(to_acronym)
    df = df.dropna(subset=["acr"]).copy()

    # 3) Aggregate across folds -> one point per dataset per model
    df_ds = df.groupby(["dataset", "task", "acr"], as_index=False)[y_col].mean()

    order: List[Optional[str]] = CLF_ORDER + [None] + REG_ORDER

    xpos: List[float] = []
    plot_models: List[str] = []
    x = 1.0
    for m in order:
        if m is None:
            x += 0.9   # extra gap for task separator
            continue
        xpos.append(x)
        plot_models.append(m)
        x += 1.0

    n_clf = len(CLF_ORDER)

    data: List[np.ndarray] = []
    for m in plot_models:
        vals = df_ds[df_ds["acr"] == m][y_col].to_numpy(dtype=float)
        data.append(vals)

    # Fonts
    plt.rcParams.update({"font.size": font_base})

    fig = plt.figure(figsize=(12.6, 4.8))
    ax = plt.gca()

    bp = ax.boxplot(
        data,
        positions=xpos,
        widths=0.62,
        patch_artist=True,
        showmeans=False,
        showfliers=False,
        medianprops=dict(linewidth=1.3, color=(0.20, 0.20, 0.20)),
    )

    # Colored boxes
    for box, acr in zip(bp["boxes"], plot_models):
        base_color = model_color(acr)
        box.set_facecolor(base_color)
        box.set_facecolor((*base_color[:3], box_alpha))
        box.set_edgecolor("black")
        box.set_linewidth(0.8)

    # Whiskers/caps
    for w in bp["whiskers"]:
        w.set_color((0, 0, 0))
        w.set_linewidth(1.5)
    for c in bp["caps"]:
        c.set_color((0, 0, 0))
        c.set_linewidth(1.5)

    # Gray dataset points (jittered)
    rng = np.random.default_rng(0)
    pt_color = (0.35, 0.35, 0.35)
    for xi, vals in zip(xpos, data):
        if vals.size == 0:
            continue
        jit = rng.uniform(-jitter, jitter, size=vals.size)
        ax.scatter(
            np.full_like(vals, xi) + jit,
            vals,
            s=point_size,
            alpha=point_alpha,
            color=pt_color,
            edgecolors=(0.15, 0.15, 0.15),
            linewidths=0.25,
            zorder=3,
        )

    # Dotted separators between pairs within each task group
    pair_boundaries_after_idx = [1, 5, 7]  # after vLR, after vLM, after vRR
    for idx in pair_boundaries_after_idx:
        if idx + 1 < len(xpos):
            xb = (xpos[idx] + xpos[idx + 1]) / 2.0
            ax.axvline(xb, linestyle=":", linewidth=2.3, color=(0.55, 0.55, 0.55), alpha=0.9)

    # Task separator between classification and regression (between vRC and LM)
    sep_x = (xpos[n_clf - 1] + xpos[n_clf]) / 2.0
    ax.axvline(sep_x, linestyle="--", linewidth=2, color=(0.0, 0.0, 0.0), zorder=1)

    # Ticks / labels
    ax.set_ylim(-0.4, 0.93)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
    ax.set_xticks(xpos)
    ax.set_xticklabels(plot_models, fontsize=font_ticks)
    ax.tick_params(axis="y", labelsize=font_ticks)

    if ylabel is None:
        ylabel = metric_pretty(corr)
    ax.set_ylabel(ylabel, fontsize=font_label)

    ax.grid(False)

    # -------------------------
    # Group labels below x-axis (same logic as synth_expl_boxplots.py)
    # -------------------------
    fig.tight_layout()  # call first so get_xlim() is stable

    # Classification label: centered over first n_clf models
    clf_xpos = xpos[:n_clf]
    clf_center_data = (clf_xpos[0] + clf_xpos[-1]) / 2.0
    ax.text(
        to_axfrac(ax, clf_center_data),
        group_label_y,
        "Classification",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=font_group
    )

    # Regression label: centered over last len(REG_MODELS) models
    reg_xpos = xpos[n_clf:]
    reg_center_data = (reg_xpos[0] + reg_xpos[-1]) / 2.0
    ax.text(
        to_axfrac(ax, reg_center_data),
        group_label_y,
        "Regression",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=font_group,
    )

    ensure_parent_dir(outpath)
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {outpath}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv",      type=str, required=True,
                    help="First CSV (e.g. corr_clf.csv or corr_reg.csv)")
    ap.add_argument("--csv2",     type=str, default=None,
                    help="Optional second CSV to merge (e.g. corr_reg.csv)")
    ap.add_argument("--out",      type=str, required=True,
                    help="Output figure path (.pdf or .png)")
    ap.add_argument("--eps",      type=float, required=True,
                    help="Epsilon value (column 'eps')")
    ap.add_argument("--eps-mode", type=str,   default="relative_maxabs")
    ap.add_argument("--corr",     type=str,   default="spearman",
                    choices=["pearson", "spearman", "kendall"])
    ap.add_argument("--y-col",    type=str,   default="samplewise_mean",
                    help="Column to plot, e.g. samplewise_mean or pooled_corr")
    ap.add_argument("--title",    type=str,   default="")
    # Font sizes
    ap.add_argument("--font-base",       type=int,   default=16)
    ap.add_argument("--font-label",      type=int,   default=25)
    ap.add_argument("--font-ticks",      type=int,   default=18)
    ap.add_argument("--font-title",      type=int,   default=18)
    ap.add_argument("--font-group",      type=int,   default=25,
                    help="Font size for Classification/Regression group labels")
    ap.add_argument("--group-label-y",   type=float, default=-0.15,
                    help="Vertical position of group labels in axes fraction (negative = below x-axis)")
    ap.add_argument("--dpi",             type=int,   default=300)
    ap.add_argument("--oracle-model", type=str, default=None, choices=["rf", "svm", "mlp"])
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    if args.csv2 is not None:
        df2 = pd.read_csv(args.csv2)
        df = pd.concat([df, df2], ignore_index=True)
        print(f"Merged {args.csv} and {args.csv2}: {len(df)} total rows")

    plot_boxplot(
        df,
        eps=float(args.eps),
        corr=str(args.corr),
        eps_mode=str(args.eps_mode),
        outpath=Path(args.out),
        y_col=str(args.y_col),
        font_base=int(args.font_base),
        font_label=int(args.font_label),
        font_ticks=int(args.font_ticks),
        font_title=int(args.font_title),
        font_group=int(args.font_group),
        group_label_y=float(args.group_label_y),
        dpi=int(args.dpi),
        oracle_model=args.oracle_model,
    )


if __name__ == "__main__":
    main()