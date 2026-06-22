#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from matplotlib.patches import Rectangle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

BASELINE_COLOR = mpl.colormaps["Accent"].colors[5]
V_COLOR = mpl.colormaps["Accent"].colors[4]

CLF_ORDER_CANDIDATES = [
    "LogisticRegression", "VLogisticRegression",
    "RidgeClassifier", "VRidgeClassifier",
]

REG_ORDER_CANDIDATES = [
    "LinearRegression", "VLinearRegression",
    "Ridge", "VRidgeRegression",
    "ElasticNet", "VElasticNetRegression",
]

_MODEL_ACRONYM = {
    "LogisticRegression": "LR",
    "VLogisticRegression": "VLR",
    "RidgeClassifier": "RC",
    "VRidgeClassifier": "VRC",
    "LinearRegression": "LM",
    "VLinearRegression": "VLM",
    "Ridge": "RR",
    "VRidgeRegression": "VRR",
    "ElasticNet": "EN",
    "VElasticNetRegression": "VEN",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create runtime boxplots for OpenML classification/regression benchmarks."
    )
    parser.add_argument("--clf-csv", type=Path, required=True,
                        help="Path to the classification runtime CSV.")
    parser.add_argument("--reg-csv", type=Path, required=True,
                        help="Path to the regression runtime CSV.")
    parser.add_argument("--outdir", type=Path, default=Path("results/figures"),
                        help="Output directory.")
    parser.add_argument("--stem", type=str,
                        default="runtime_boxplot_openml_2panels_taskdistinct_refined",
                        help="Base filename stem for generated files.")
    parser.add_argument("--dpi", type=int, default=300,
                        help="PNG resolution.")
    parser.add_argument("--separate-phase-pdfs", action="store_true",
                        help="Also save fit and predict as separate PDF/PNG figures.")
    parser.add_argument("--font-base", type=float, default=25,
                        help="Base font size for panel titles.")
    parser.add_argument("--font-label", type=float, default=26,
                        help="Font size for axis labels.")
    parser.add_argument("--font-ticks", type=float, default=25,
                        help="Font size for tick labels.")
    parser.add_argument("--font-group", type=float, default=25,
                        help="Font size for Classification/Regression group labels.")
    return parser.parse_args()


def load_and_prepare(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path).copy()
    df = df[df["phase"].isin(["fit", "predict"])].copy()
    df["value"] = df["seconds"].astype(float)
    pred_mask = df["phase"] == "predict"
    df.loc[pred_mask, "value"] = (
        df.loc[pred_mask, "seconds"] / df.loc[pred_mask, "n_test"] * 1e6
    )
    return df


def infer_orders(clf_df: pd.DataFrame, reg_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    clf_models = set(clf_df["model"].dropna().unique().tolist())
    reg_models = set(reg_df["model"].dropna().unique().tolist())
    clf_order = [m for m in CLF_ORDER_CANDIDATES if m in clf_models]
    reg_order = [m for m in REG_ORDER_CANDIDATES if m in reg_models]
    return clf_order, reg_order


def _to_axfrac(ax: plt.Axes, x: float) -> float:
    xmin, xmax = ax.get_xlim()
    return (x - xmin) / (xmax - xmin)


def _draw_pair_separators(ax: plt.Axes, n_models: int, n_clf: int) -> None:
    for x in np.arange(2.5, n_clf, 2.0):
        ax.axvline(x=x, color="0.85", linewidth=0.8, linestyle=":", zorder=0)
    for x in np.arange(n_clf + 2.5, n_models, 2.0):
        ax.axvline(x=x, color="0.85", linewidth=0.8, linestyle=":", zorder=0)

def _draw_pair_bands(ax: plt.Axes, pair_starts: list[int]) -> None:
    ymin, ymax = ax.get_ylim()
    for start in pair_starts:
        rect = Rectangle(
            (start - 0.35, ymin),
            1.70,                 # copre la coppia start, start+1
            ymax - ymin,
            facecolor="0.96",
            edgecolor="none",
            zorder=0,
            clip_on=True,
        )
        ax.add_patch(rect)

def draw_panel(
    ax: plt.Axes,
    df_phase: pd.DataFrame,
    order: list[str],
    clf_order: list[str],
    ylabel: str,
    panel_title: str,
    font_base: float,
    font_label: float,
    font_ticks: float,
    font_group: float,
    group_label_y: float = -0.115,
) -> None:
    models = []
    summaries = []   # (q1, med, q3)

    for model_name in order:
        vals = (
            df_phase.loc[df_phase["model"] == model_name, "value"]
            .dropna()
            .to_numpy(dtype=float)
        )
        if len(vals) == 0:
            continue

        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        models.append(model_name)
        summaries.append((q1, med, q3))

    positions = np.arange(1, len(models) + 1)

    all_q1 = np.array([s[0] for s in summaries], dtype=float)
    all_q3 = np.array([s[2] for s in summaries], dtype=float)

    ymin = float(np.min(all_q1))
    ymax = float(np.max(all_q3))

    ax.set_yscale("log")
    ax.set_ylim(ymin / 1.18, ymax * 1.18)

    # IQR verticale + marker mediana
    for x_pos, model_name, (q1, med, q3) in zip(positions, models, summaries):
        is_v = model_name.startswith("V")

        ax.vlines(
            x_pos, q1, q3,
            color="black",
            linewidth=1.2,
            zorder=2,
        )

        ax.scatter(
            x_pos,
            med,
            s=55,
            marker="s" if is_v else "o",   # quadrato per V, pallino per baseline
            facecolors=V_COLOR if is_v else BASELINE_COLOR,
            edgecolors="black",
            alpha=0.8,
            linewidths=0.85,
            zorder=3,
        )

    # styling generale
    ax.set_title(panel_title, fontsize=font_base, pad=6)
    ax.set_ylabel(ylabel, fontsize=font_label)
    ax.set_xticks(positions)
    ax.set_xticklabels([_MODEL_ACRONYM[m] for m in models], fontsize=font_ticks)
    ax.tick_params(axis="y", labelsize=font_ticks)
    ax.tick_params(axis="x", pad=1.5, labelsize=font_ticks)

    #ax.grid(axis="y", linestyle=":", linewidth=0.55, alpha=0.45, color="0.80")
    ax.set_axisbelow(True)

    """"ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)"""
    for side in ["top", "right", "left", "bottom"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.8)
        ax.spines[side].set_color("black")

    split = len(clf_order)
    ax.axvline(
        x=split + 0.5,
        color="black",
        linewidth=0.9,
        linestyle="--",
        zorder=1,
    )

    # separatori leggeri tra coppie
    for x in np.arange(2.5, split, 2.0):
        ax.axvline(x=x, linestyle=":", linewidth=1.4, color=(0.55, 0.55, 0.55), alpha=1)
    for x in np.arange(split + 2.5, len(models), 2.0):
        ax.axvline(x=x, linestyle=":", linewidth=1.4, color=(0.55, 0.55, 0.55), alpha=1)

    clf_center = (1 + split) / 2
    reg_center = (split + 1 + len(models)) / 2

    ax.text(
        _to_axfrac(ax, clf_center),
        group_label_y,
        "Classification",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=font_group,
    )
    ax.text(
        _to_axfrac(ax, reg_center),
        group_label_y,
        "Regression",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=font_group,
    )


def save_figure(fig: plt.Figure, out_base: Path, dpi: int) -> None:
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    #fig.savefig(out_base.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.02)


def make_two_panel_figure(
    combined_df: pd.DataFrame,
    full_order: list[str],
    clf_order: list[str],
    out_base: Path,
    dpi: int,
    group_label_y: float,
    font_base: float,
    font_label: float,
    font_ticks: float,
    font_group: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 1.7), constrained_layout=True)

    draw_panel(
        axes[0],
        combined_df[combined_df["phase"] == "fit"],
        full_order,
        clf_order,
        ylabel="Seconds",
        panel_title="Training time",
        font_base=font_base,
        font_label=font_label,
        font_ticks=font_ticks,
        font_group=font_group,
        group_label_y=group_label_y,
    )
    draw_panel(
        axes[1],
        combined_df[combined_df["phase"] == "predict"],
        full_order,
        clf_order,
        ylabel="Microseconds",
        panel_title="Inference time",
        font_base=font_base,
        font_label=font_label,
        font_ticks=font_ticks,
        font_group=font_group,
        group_label_y=group_label_y,
    )

    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.02)
    save_figure(fig, out_base, dpi)
    plt.close(fig)


def make_single_phase_figure(
    combined_df: pd.DataFrame,
    full_order: list[str],
    clf_order: list[str],
    phase: str,
    out_base: Path,
    dpi: int,
    group_label_y: float,
    font_base: float,
    font_label: float,
    font_ticks: float,
    font_group: float,
) -> None:
    ylabel = "Seconds" if phase == "fit" else "Microseconds"
    title = "Training time" if phase == "fit" else "Inference time"

    fig, ax = plt.subplots(1, 1, figsize=(5.1, 2), constrained_layout=True)

    draw_panel(
        ax,
        combined_df[combined_df["phase"] == phase],
        full_order,
        clf_order,
        ylabel=ylabel,
        panel_title=title,
        font_base=font_base,
        font_label=font_label,
        font_ticks=font_ticks,
        font_group=font_group,
        group_label_y=group_label_y,
    )

    fig.set_constrained_layout_pads(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    save_figure(fig, out_base, dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    clf_df = load_and_prepare(args.clf_csv)
    reg_df = load_and_prepare(args.reg_csv)

    clf_order, reg_order = infer_orders(clf_df, reg_df)
    full_order = clf_order + reg_order
    combined_df = pd.concat([clf_df, reg_df], ignore_index=True)

    group_label_y = -0.175

    main_out = args.outdir / args.stem
    """make_two_panel_figure(
        combined_df=combined_df,
        full_order=full_order,
        clf_order=clf_order,
        out_base=main_out,
        dpi=args.dpi,
        group_label_y=group_label_y,
    )"""

    if args.separate_phase_pdfs:
        make_single_phase_figure(
            combined_df=combined_df,
            full_order=full_order,
            clf_order=clf_order,
            phase="fit",
            out_base=args.outdir / f"{args.stem}_fit",
            dpi=args.dpi,
            group_label_y=group_label_y,
            font_base=args.font_base,
            font_label=args.font_label,
            font_ticks=args.font_ticks,
            font_group=args.font_group,
        )
        make_single_phase_figure(
            combined_df=combined_df,
            full_order=full_order,
            clf_order=clf_order,
            phase="predict",
            out_base=args.outdir / f"{args.stem}_predict",
            dpi=args.dpi,
            group_label_y=group_label_y,
            font_base=args.font_base,
            font_label=args.font_label,
            font_ticks=args.font_ticks,
            font_group=args.font_group,
        )

    #print(f"[OK] wrote {main_out.with_suffix('.pdf')}")
    if args.separate_phase_pdfs:
        print(f"[OK] wrote {args.outdir / f'{args.stem}_fit.pdf'}")
        print(f"[OK] wrote {args.outdir / f'{args.stem}_predict.pdf'}")


if __name__ == "__main__":
    main()