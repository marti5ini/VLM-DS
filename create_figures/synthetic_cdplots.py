#!/usr/bin/env python
from __future__ import annotations

"""
Autorank CD diagrams for synthetic predictive performance.

Outputs (PDFs in --out-dir):
  - fig_cd_clf_accuracy.pdf
  - fig_cd_clf_f1.pdf
  - fig_cd_reg_r2.pdf
  - fig_cd_reg_rmse.pdf
"""

import argparse
import re
from pathlib import Path
from typing import List, Tuple

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import model_label, ensure_dir, HIGHER_BETTER


_DS_RE = re.compile(r".*_ds(\d+)$")


def ds_sort_key(name: str) -> Tuple[int, str]:
    m = _DS_RE.match(str(name))
    if m:
        return (int(m.group(1)), str(name))
    return (10**9, str(name))


def _require_autorank():
    try:
        from autorank import autorank, plot_stats  # type: ignore
        return autorank, plot_stats
    except Exception as e:
        raise ImportError(
            "This script needs 'autorank'. Install it with: pip install autorank"
        ) from e


def mean_over_folds_one(df: pd.DataFrame) -> pd.DataFrame:
    needed = {"dataset", "task", "model", "metric", "value"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Folds CSV missing columns: {sorted(missing)} (found: {list(df.columns)})")

    out = (
        df.groupby(["dataset", "task", "model", "metric"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": "score"})
    )
    out["dataset"] = out["dataset"].astype(str)
    out["task"] = out["task"].astype(str).str.lower()
    out["model"] = out["model"].astype(str)
    out["metric"] = out["metric"].astype(str).str.lower()
    return out


def load_mean_scores(
    *,
    clf_folds_csv: Path | None,
    reg_folds_csv: Path | None,
) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []

    if clf_folds_csv is not None:
        frames.append(mean_over_folds_one(pd.read_csv(clf_folds_csv)))

    if reg_folds_csv is not None:
        frames.append(mean_over_folds_one(pd.read_csv(reg_folds_csv)))

    if not frames:
        raise ValueError("Provide --folds-csv or at least one of --clf-folds-csv / --reg-folds-csv.")

    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["dataset", "task", "model", "metric"], keep="last")
    return out


def pick_metric(df_mean: pd.DataFrame, task: str, candidates: List[str]) -> str:
    avail = set(df_mean[df_mean["task"] == task]["metric"].unique().tolist())
    for c in candidates:
        if c.lower() in avail:
            return c.lower()
    raise ValueError(f"No metric found for task={task}. Tried {candidates}. Available: {sorted(avail)}")


def ordered_treatments(task: str, treatments: List[str]) -> List[str]:
    if task == "classification":
        pref = ["LogisticRegression", "VLogisticRegression", "RidgeClassifier", "VRidgeClassifier"]
    else:
        pref = ["LinearRegression", "VLinearRegression", "Ridge", "VRidgeRegression", "ElasticNet", "VElasticNetRegression"]
    pref = [m for m in pref if m in treatments]
    rest = [m for m in treatments if m not in pref]
    return pref + sorted(rest)


def _dedupe(labels: List[str]) -> List[str]:
    seen = {}
    out = []
    for s in labels:
        if s not in seen:
            seen[s] = 0
            out.append(s)
        else:
            seen[s] += 1
            out.append(f"{s}({seen[s]+1})")
    return out


def build_matrix(df_mean: pd.DataFrame, *, task: str, metric: str) -> pd.DataFrame:
    d = df_mean[(df_mean["task"] == task) & (df_mean["metric"] == metric)].copy()
    if d.empty:
        raise ValueError(f"No rows for task={task} metric={metric}.")

    pivot = d.pivot(index="dataset", columns="model", values="score")
    pivot = pivot.loc[sorted(pivot.index.tolist(), key=ds_sort_key)]
    pivot = pivot.dropna(axis=0)

    if pivot.shape[0] < 5:
        raise ValueError(f"autorank needs >=5 datasets (rows). Got {pivot.shape[0]} for {task}/{metric}.")
    if pivot.shape[1] < 2:
        raise ValueError(f"Need >=2 models; got {pivot.shape[1]} for {task}/{metric}.")

    cols = ordered_treatments(task, pivot.columns.astype(str).tolist())
    cols = [c for c in cols if c in pivot.columns]
    pivot = pivot[cols]

    labels = [model_label(c) for c in pivot.columns]
    pivot.columns = _dedupe(labels)
    return pivot


def save_cd_pdf(
    mat: pd.DataFrame,
    *,
    metric: str,
    alpha: float,
    out_pdf: Path,
    fig_width: float = 13.0,
    fig_height: float = 5.0,
) -> None:
    autorank, plot_stats = _require_autorank()
    higher_is_better = HIGHER_BETTER.get(metric, True)
    order = "descending" if higher_is_better else "ascending"

    res = autorank(
        mat,
        alpha=float(alpha),
        verbose=False,
        order=order,
        approach="frequentist",
        force_mode="nonparametric",
    )

    metric_labels = {
        "r2": "$R^2$",
        "rmse": "nRMSE",
        "accuracy": "Accuracy",
        "macro_f1": "F1-score",
    }

    plt.rcParams.update(
        {
            "font.size": 18,
            "axes.titlesize": 25,
            "axes.labelsize": 18,
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "legend.fontsize": 16,
        }
    )

    plt.figure(figsize=(fig_width, fig_height))
    ax = plot_stats(res, allow_insignificant=True)
    fig = ax.figure if ax is not None else plt.gcf()

    if ax is not None:
        ax.set_title(metric_labels.get(metric, metric), fontsize=18, pad=12)
        ax.tick_params(axis="both", labelsize=13)
        for txt in ax.texts:
            txt.set_fontsize(17)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clf-folds-csv", type=Path, default=None, help="Classification folds CSV from synthetic-performance.")
    ap.add_argument("--reg-folds-csv", type=Path, default=None, help="Regression folds CSV from synthetic-performance.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--fig-width", type=float, default=13.0)
    ap.add_argument("--fig-height", type=float, default=5.0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    df_mean = load_mean_scores(
        clf_folds_csv=args.clf_folds_csv,
        reg_folds_csv=args.reg_folds_csv,
    )
    tasks = set(df_mean["task"].unique().tolist())

    if "classification" in tasks:
        clf_acc = pick_metric(df_mean, "classification", ["accuracy"])
        clf_f1 = pick_metric(df_mean, "classification", ["macro_f1", "f1", "f1_macro", "f1_score"])
        mat_acc = build_matrix(df_mean, task="classification", metric=clf_acc)
        mat_f1 = build_matrix(df_mean, task="classification", metric=clf_f1)

        acc_path = args.out_dir / "fig_cd_clf_accuracy.pdf"
        f1_path = args.out_dir / "fig_cd_clf_f1.pdf"
        save_cd_pdf(mat_acc, metric=clf_acc, alpha=float(args.alpha), out_pdf=acc_path, fig_width=float(args.fig_width), fig_height=float(args.fig_height))
        save_cd_pdf(mat_f1, metric=clf_f1, alpha=float(args.alpha), out_pdf=f1_path, fig_width=float(args.fig_width), fig_height=float(args.fig_height))
        if not args.quiet:
            print("[OK] clf_accuracy ->", acc_path)
            print("[OK] clf_f1       ->", f1_path)

    if "regression" in tasks:
        reg_r2 = pick_metric(df_mean, "regression", ["r2"])
        reg_rmse = pick_metric(df_mean, "regression", ["rmse"])
        mat_r2 = build_matrix(df_mean, task="regression", metric=reg_r2)
        mat_rmse = build_matrix(df_mean, task="regression", metric=reg_rmse)

        r2_path = args.out_dir / "fig_cd_reg_r2.pdf"
        rmse_path = args.out_dir / "fig_cd_reg_rmse.pdf"
        save_cd_pdf(mat_r2, metric=reg_r2, alpha=float(args.alpha), out_pdf=r2_path, fig_width=float(args.fig_width), fig_height=float(args.fig_height))
        save_cd_pdf(mat_rmse, metric=reg_rmse, alpha=float(args.alpha), out_pdf=rmse_path, fig_width=float(args.fig_width), fig_height=float(args.fig_height))
        if not args.quiet:
            print("[OK] reg_r2   ->", r2_path)
            print("[OK] reg_rmse ->", rmse_path)

    if not args.quiet:
        print("[DONE] Tasks found:", sorted(tasks))


if __name__ == "__main__":
    main()
