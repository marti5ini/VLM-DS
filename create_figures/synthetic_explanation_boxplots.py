#!/usr/bin/env python3
# create_figures/synth_expl_boxplots_nomask.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from create_figures.plot_utils import (
    CLF_ORDER,
    REG_ORDER,
    to_acronym,
    metric_pretty,
    to_axfrac,
    ensure_parent_dir,
)


# -----------------------
# Colors
# -----------------------
def _lerp(c1: Tuple[float, float, float],
          c2: Tuple[float, float, float], t: float, ) -> Tuple[float, float, float]:
    c1 = np.array(c1, dtype=float)
    c2 = np.array(c2, dtype=float)
    out = (1.0 - t) * c1 + t * c2
    return float(out[0]), float(out[1]), float(out[2])


def _model_color(acr: str) -> Tuple[float, float, float]:
    red_light = (1.0, 0.78, 0.82)
    red_dark = (0.78, 0.10, 0.28)
    blue_light = (0.74, 0.88, 1.00)
    blue_dark = (0.06, 0.33, 0.73)

    acr = str(acr)
    is_v = acr.startswith("V")
    base = acr[1:] if is_v else acr

    base_t: Dict[str, float] = {
        "LM": 0.35,
        "RR": 0.55,
        "EN": 0.75,
        "LR": 0.45,
        "RC": 0.65,
    }
    t = base_t.get(base, 0.5)
    return _lerp(blue_light, blue_dark, t) if is_v else _lerp(red_light, red_dark, t)


# -----------------------
# Role subset helpers
# -----------------------
def normalize_role_subset(x: str) -> str:
    s = str(x).strip().upper()
    if s == "ALL":
        return "all"
    if s == "A":
        return "A"
    if s == "B":
        return "B"
    if s == "AB":
        return "AB"
    return s


def role_subset_pretty(x: str) -> str:
    x = normalize_role_subset(x)
    mapping = {
        "all": "all features",
        "A": "A only",
        "B": "B only",
        "AB": "A+B only",
    }
    return mapping.get(x, str(x))


def filter_role_subset(df: pd.DataFrame, role_subset: Optional[str]) -> pd.DataFrame:
    df = df.copy()

    if "role_subset" not in df.columns:
        return df

    df["role_subset_norm"] = df["role_subset"].map(normalize_role_subset)

    if role_subset is None:
        vals = sorted(df["role_subset_norm"].dropna().unique().tolist())
        chosen = "all" if "all" in vals else vals[0]
        print(f"[INFO] using role_subset={chosen}")
        return df[df["role_subset_norm"] == chosen].copy()

    chosen = normalize_role_subset(role_subset)
    return df[df["role_subset_norm"] == chosen].copy()


# -----------------------
# Filtering
# -----------------------
def _filter_method(df: pd.DataFrame, method: str) -> pd.DataFrame:
    df = df.copy()

    if "method" not in df.columns:
        raise ValueError("Missing required column 'method'.")

    df["method_norm"] = df["method"].astype(str).str.strip().str.lower()

    method_in = str(method).strip().lower()
    alias = {"spearmanr": "spearman", "pearsonr": "pearson", "kendalltau": "kendall"}
    method_in = alias.get(method_in, method_in)

    avail_methods = sorted(df["method_norm"].dropna().unique().tolist())
    if method_in not in avail_methods:
        raise ValueError(f"method='{method}' not found. Available: {avail_methods}")

    return df[df["method_norm"] == method_in].copy()


# -----------------------
# Aggregation for per-feature CSV
# -----------------------
def aggregate_per_feature_to_dataset_level(
        df: pd.DataFrame,
        *,
        corr_col: str,
        model_col: str,
) -> pd.DataFrame:
    required = {"dataset", "task", "fold", model_col, "method", "feature", corr_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for per-feature CSV: {sorted(missing)}")

    # 1) mean over features inside each dataset/fold/model/method
    df_fold = (
        df.groupby(
            ["dataset", "task", "fold", model_col, "method"],
            as_index=False
        )[corr_col]
        .mean()
    )

    # 2) map models to acronyms
    df_fold["acr"] = df_fold[model_col].map(to_acronym)
    df_fold = df_fold.dropna(subset=["acr"]).copy()

    # 3) mean over folds -> one point per dataset/task/model
    df_ds = (
        df_fold.groupby(["dataset", "task", "acr"], as_index=False)[corr_col]
        .mean()
    )

    return df_ds


def _infer_plot_order(df_ds: pd.DataFrame) -> Tuple[List[Optional[str]], int]:
    available = set(df_ds["acr"].dropna().unique().tolist())
    clf_models = [m for m in CLF_ORDER if m in available]
    reg_models = [m for m in REG_ORDER if m in available]

    order: List[Optional[str]] = clf_models.copy()
    if clf_models and reg_models:
        order.append(None)
    order.extend(reg_models)
    return order, len(clf_models)


# -----------------------
# Plot
# -----------------------
def plot_boxplot(
        df: pd.DataFrame,
        *,
        method: str,
        outpath: Path,
        corr_col: str = "corr",
        model_col: str = "model",
        title: Optional[str] = None,
        ylabel: Optional[str] = None,
        box_alpha: float = 0.35,
        point_size: float = 24.0,
        point_alpha: float = 0.85,
        jitter: float = 0.16,
        dpi: int = 300,
        font_base: int = 16,
        font_label: int = 20,
        font_ticks: int = 18,
        font_group: int = 12,
        group_label_y: float = -0.115,
) -> None:
    df = df.copy()

    if model_col not in df.columns:
        raise ValueError(f"model_col='{model_col}' not in columns: {list(df.columns)}")

    if "feature" not in df.columns:
        raise ValueError(
            "This script expects a PER-FEATURE CSV, so a column named 'feature' must be present."
        )

    df = _filter_method(df, method=method)
    if df.empty:
        raise ValueError(f"No rows after filtering: method={method}")

    df_ds = aggregate_per_feature_to_dataset_level(
        df,
        corr_col=corr_col,
        model_col=model_col,
    )

    order, n_clf = _infer_plot_order(df_ds)
    if not order:
        raise ValueError("No recognized models found after aggregation.")

    xpos: List[float] = []
    plot_models: List[str] = []
    x = 1.0
    for m in order:
        if m is None:
            x += 0.9
            continue
        xpos.append(x)
        plot_models.append(m)
        x += 1.0

    data: List[np.ndarray] = []
    for m in plot_models:
        vals = df_ds.loc[df_ds["acr"] == m, corr_col].to_numpy(dtype=float)
        data.append(vals)

    plt.rcParams.update({"font.size": font_base})

    fig = plt.figure(figsize=(12.6, 6.4))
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

    for box, acr in zip(bp["boxes"], plot_models):
        box.set_facecolor(_model_color(acr))
        box.set_alpha(box_alpha)
        box.set_edgecolor((0.35, 0.35, 0.35))
        box.set_linewidth(1.0)

    for w in bp["whiskers"]:
        w.set_color((0.35, 0.35, 0.35))
        w.set_linewidth(1.0)

    for c in bp["caps"]:
        c.set_color((0.35, 0.35, 0.35))
        c.set_linewidth(1.0)

    rng = np.random.default_rng(0)
    pt_color = (0.35, 0.35, 0.35)

    for xi, vals in zip(xpos, data):
        if vals.size == 0:
            continue
        jit = rng.uniform(-jitter, jitter, size=vals.size)
        ax.scatter(
            np.full(vals.shape, xi, dtype=float) + jit,
            vals,
            s=point_size,
            alpha=point_alpha,
            color=pt_color,
            edgecolors=(0.15, 0.15, 0.15),
            linewidths=0.25,
            zorder=3,
        )

    # dotted separators between baseline and v-model counterparts
    for idx in range(1, len(plot_models) - 1, 2):
        if n_clf > 0 and idx == n_clf - 1:
            continue
        xb = (xpos[idx] + xpos[idx + 1]) / 2.0
        ax.axvline(xb, linestyle=":", linewidth=1.0, color=(0.55, 0.55, 0.55), alpha=0.9)

    # dashed separator between classification and regression
    if n_clf > 0 and n_clf < len(plot_models):
        sep_x = (xpos[n_clf - 1] + xpos[n_clf]) / 2.0
        ax.axvline(sep_x, linestyle="--", linewidth=1.1, color=(0.0, 0.0, 0.0), alpha=0.75)

    ax.set_xticks(xpos)
    ax.set_xticklabels(plot_models, fontsize=font_ticks)
    ax.tick_params(axis="y", labelsize=font_ticks)

    if ylabel is None:
        ylabel = metric_pretty(method)

    ax.set_ylabel(ylabel, fontsize=font_label)

    if n_clf > 0:
        clf_center = (1 + n_clf) / 2.0
        ax.text(
            to_axfrac(ax, clf_center),
            group_label_y,
            "Classification",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=font_group
        )

    n_reg = len(plot_models) - n_clf
    if n_reg > 0:
        reg_start = n_clf + 3
        reg_center = (reg_start + len(plot_models)) / 2.0
        ax.text(
            to_axfrac(ax, reg_center),
            group_label_y,
            "Regression",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=font_group
        )

    ax.grid(False)

    ensure_parent_dir(outpath)
    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", type=str, default="spearman", choices=["pearson", "spearman", "kendall"])
    ap.add_argument("--corr-col", type=str, default="corr")
    ap.add_argument("--model-col", type=str, default="model")
    ap.add_argument("--font-base", type=int, default=16)
    ap.add_argument("--font-label", type=int, default=20)
    ap.add_argument("--font-ticks", type=int, default=18)
    ap.add_argument("--font-title", type=int, default=18)
    ap.add_argument("--font-group", type=int, default=16)
    ap.add_argument("--group-label-y", type=float, default=-0.115)
    ap.add_argument(
        "--role-subset",
        type=str,
        default=None,
        choices=["all", "A", "B", "AB"],
    )
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    df = filter_role_subset(df, args.role_subset)

    print(f"[INFO] rows after role filter: {len(df)}")
    print(f"[INFO] loaded rows: {len(df)}")
    print(f"[INFO] columns: {list(df.columns)}")

    if "feature" not in df.columns:
        raise ValueError("Expected a per-feature CSV with a 'feature' column.")

    plot_boxplot(
        df,
        method=str(args.method),
        outpath=args.out,
        corr_col=str(args.corr_col),
        model_col=str(args.model_col),
        font_base=int(args.font_base),
        font_label=int(args.font_label),
        font_ticks=int(args.font_ticks),
        font_title=int(args.font_title),
        font_group=int(args.font_group),
        group_label_y=float(args.group_label_y),
        role_subset=args.role_subset,
    )


if __name__ == "__main__":
    main()
