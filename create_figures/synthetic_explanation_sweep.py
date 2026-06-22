#!/usr/bin/env python3
# create_figures/synth_expl_sweep.py

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import _MODEL_ACRONYM


# ============================================================
# Colors
# ============================================================
def _lerp(
    c1: Tuple[float, float, float],
    c2: Tuple[float, float, float],
    t: float,
) -> Tuple[float, float, float]:
    c1 = np.array(c1, dtype=float)
    c2 = np.array(c2, dtype=float)
    out = (1.0 - t) * c1 + t * c2
    return float(out[0]), float(out[1]), float(out[2])


def _model_color(acr: str) -> Tuple[float, float, float]:
    red_light = (1.0, 0.78, 0.82)
    red_dark = (0.78, 0.10, 0.28)
    blue_light = (0.74, 0.88, 1.00)
    blue_dark = (0.06, 0.33, 0.73)

    base = acr[1:] if acr.startswith("v") else acr
    base_t: Dict[str, float] = {
        "LM": 0.35,
        "RR": 0.55,
        "EN": 0.75,
        "LR": 0.45,
        "RC": 0.65,
    }
    t = base_t.get(base, 0.5)

    if acr.startswith("v"):
        return _lerp(blue_light, blue_dark, t)
    return _lerp(red_light, red_dark, t)


# ============================================================
# Model name normalization
# ============================================================
_LOWER_TO_ACR = {
    "lm": "LM", "vlm": "vLM",
    "rr": "RR", "vrr": "vRR",
    "en": "EN", "ven": "vEN",
    "lr": "LR", "vlr": "vLR",
    "rc": "RC", "vrc": "vRC",
}

_SYNONYMS = {
    "VLinearRidge": "VRidgeRegression",
    "VLinearElasticNet": "VElasticNetRegression",
    "VLinearRidgeRegression": "VRidgeRegression",
    "VLinearElasticNetRegression": "VElasticNetRegression",
}


def to_acronym(model_name: str) -> Optional[str]:
    if model_name is None:
        return None

    s = str(model_name).strip()

    if s in {"LM", "vLM", "RR", "vRR", "EN", "vEN", "LR", "vLR", "RC", "vRC"}:
        return s

    sl = s.lower()
    if sl in _LOWER_TO_ACR:
        return _LOWER_TO_ACR[sl]

    if s in _MODEL_ACRONYM:
        return _MODEL_ACRONYM[s]

    if s in _SYNONYMS and _SYNONYMS[s] in _MODEL_ACRONYM:
        return _MODEL_ACRONYM[_SYNONYMS[s]]

    return None


# ============================================================
# Filtering utilities
# ============================================================
def normalize_method_name(s: str) -> str:
    s = str(s).strip().lower()
    alias = {
        "spearmanr": "spearman",
        "pearsonr": "pearson",
        "kendalltau": "kendall",
    }
    return alias.get(s, s)


def filter_method(df: pd.DataFrame, method: str) -> pd.DataFrame:
    df = df.copy()
    df["method_norm"] = df["method"].map(normalize_method_name)

    method = normalize_method_name(method)
    available = sorted(df["method_norm"].dropna().unique().tolist())
    if method not in available:
        raise ValueError(f"method='{method}' not found. Available: {available}")

    return df[df["method_norm"] == method].copy()


# ============================================================
# Aggregation
# ============================================================
def aggregate_per_feature_csv(
    df: pd.DataFrame,
    *,
    corr_col: str,
    model_col: str,
) -> pd.DataFrame:
    """
    Input: per-feature rows
      one row ~ (dataset, task, fold, model, method, alpha, feature, corr)

    Output:
      one row per (dataset, task, acr, alpha)
      after:
        1) averaging over features
        2) averaging over folds
    """
    required = {
        "dataset", "task", "fold", model_col, "method", "alpha", "feature", corr_col
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Step 1: average over features within each fold
    df_fold = (
        df.groupby(
            ["dataset", "task", "fold", model_col, "method", "alpha"],
            as_index=False
        )[corr_col]
        .mean()
    )

    # Normalize model names
    df_fold["acr"] = df_fold[model_col].map(to_acronym)
    df_fold = df_fold.dropna(subset=["acr"]).copy()

    # Step 2: average over folds
    df_dataset = (
        df_fold.groupby(
            ["dataset", "task", "acr", "alpha"],
            as_index=False
        )[corr_col]
        .mean()
    )

    return df_dataset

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
def summarize_for_plot(
    df_dataset: pd.DataFrame,
    *,
    corr_col: str,
) -> pd.DataFrame:
    """
    Input:
      one row per (dataset, task, acr, alpha)

    Output:
      one row per (task, acr, alpha) with:
        mean across datasets
        standard error across datasets
        number of datasets
    """
    rows = []

    for (task, acr, alpha), sub in df_dataset.groupby(["task", "acr", "alpha"]):
        vals = sub[corr_col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        n = int(vals.size)
        if n == 0:
            mean = np.nan
            se = np.nan
        elif n == 1:
            mean = float(vals[0])
            se = 0.0
        else:
            mean = float(np.mean(vals))
            se = float(np.std(vals, ddof=1) / np.sqrt(n))

        rows.append(
            {
                "task": task,
                "acr": acr,
                "alpha": float(alpha),
                "mean": mean,
                "se": se,
                "n_datasets": n,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["task", "acr", "alpha"]).reset_index(drop=True)
    return out


# ============================================================
# Plot
# ============================================================
def plot_sweep(
    df_plot: pd.DataFrame,
    *,
    method: str,
    outpath: Path,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    dpi: int = 300,
    role_subset: Optional[str] = None,
    font_base: int = 15,
    font_label: int = 18,
    font_ticks: int = 15,
    font_title: int = 17,
) -> None:
    reg_order = ["LM", "vLM", "RR", "vRR", "EN", "vEN"]
    clf_order = ["LR", "vLR", "RC", "vRC"]

    plt.rcParams.update({"font.size": font_base})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), sharey=True)

    panels = [
        ("regression", reg_order, axes[0], "Regression"),
        ("classification", clf_order, axes[1], "Classification"),
    ]

    for task_name, order, ax, panel_title in panels:
        sub = df_plot[df_plot["task"].astype(str).str.lower() == task_name].copy()

        for acr in order:
            cur = sub[sub["acr"] == acr].sort_values("alpha")
            if cur.empty:
                continue

            x = cur["alpha"].to_numpy(dtype=float)
            y = cur["mean"].to_numpy(dtype=float)
            se = cur["se"].to_numpy(dtype=float)

            color = _model_color(acr)

            ax.plot(
                x,
                y,
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=4.5,
                label=acr,
            )
            ax.fill_between(
                x,
                y - se,
                y + se,
                color=color,
                alpha=0.16,
                linewidth=0.0,
            )

        ax.set_title(panel_title, fontsize=font_title)
        ax.tick_params(axis="both", labelsize=font_ticks)
        ax.grid(False)

        if xlabel is None:
            ax.set_xlabel(r"Near-zero level $\alpha$", fontsize=font_label)
        else:
            ax.set_xlabel(xlabel, fontsize=font_label)

    if ylabel is None:
        metric_label = {
            "spearman": "Spearman (ρ)",
            "pearson": "Pearson (r)",
            "kendall": "Kendall (τ)",
        }.get(str(method).lower(), method)
        ylabel = f"{metric_label} correlation of per-feature explanations"

    axes[0].set_ylabel(ylabel, fontsize=font_label)

    axes[0].legend(frameon=False, fontsize=12, ncol=2, loc="best")
    axes[1].legend(frameon=False, fontsize=12, ncol=2, loc="best")

    role_txt = ""
    if role_subset is not None:
        role_txt = f" [{role_subset_pretty(role_subset)}]"

    if title is None:
        title = f"Per-feature explanation alignment across near-zero levels ({method}){role_txt}"
    fig.suptitle(title, fontsize=font_title + 1)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)


# ============================================================
# Main
# ============================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", type=str, default="spearman", choices=["pearson", "spearman", "kendall"])
    ap.add_argument("--corr-col", type=str, default="corr")
    ap.add_argument("--model-col", type=str, default="model")
    ap.add_argument("--font-label", type=int, default=18)
    ap.add_argument("--font-ticks", type=int, default=15)
    ap.add_argument("--font-title", type=int, default=17)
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
        raise ValueError("Expected a per-feature CSV, but column 'feature' was not found.")

    df = filter_method(df, args.method)

    df_dataset = aggregate_per_feature_csv(
        df,
        corr_col=args.corr_col,
        model_col=args.model_col,
    )

    print(f"[INFO] dataset-level rows after aggregation: {len(df_dataset)}")

    df_plot = summarize_for_plot(
        df_dataset,
        corr_col=args.corr_col,
    )

    print(f"[INFO] plot rows: {len(df_plot)}")

    plot_sweep(
        df_plot,
        method=args.method,
        outpath=args.out,
        font_label=args.font_label,
        font_ticks=args.font_ticks,
        font_title=args.font_title,
        role_subset=args.role_subset,
    )


if __name__ == "__main__":
    main()