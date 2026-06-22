from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from create_figures.plot_utils import ensure_parent_dir, parse_list


# -----------------------------------------------------------------------------
# Paper-consistent order / labels / styles
# -----------------------------------------------------------------------------
DEFAULT_METHOD_ORDER = [
    "GlobalVLM",      # shown as VLM
    "RF_GlobalVLM",   # shown as gVLM
    "RF_LocalVLM",    # shown as lVLM
    "RF_SHAP",
    "RF_LIME",
]

DISPLAY_LABELS = {
    "GlobalVLM": "VLM",
    "RF_GlobalVLM": "gVLM",
    "RF_LocalVLM": "lVLM",
    "RF_SHAP": "SHAP",
    "RF_LIME": "LIME",
}

METHOD_LINESTYLES = {
    "GlobalVLM": "-",
    "RF_GlobalVLM": "--",
    "RF_LocalVLM": (0, (5, 2)),
    "RF_SHAP": "-.",
    "RF_LIME": ":",
}


# -----------------------------------------------------------------------------
# Palette matching the paper script
# -----------------------------------------------------------------------------
def _accent_color(idx: int) -> Tuple[float, float, float]:
    cmap = plt.get_cmap("Accent")
    colors = list(getattr(cmap, "colors", []))
    if colors:
        return tuple(colors[idx][:3])
    return tuple(cmap(idx / 7.0)[:3])


def _mix(
    c1: Tuple[float, float, float],
    c2: Tuple[float, float, float],
    t: float,
) -> Tuple[float, float, float]:
    a = np.array(c1, dtype=float)
    b = np.array(c2, dtype=float)
    out = (1.0 - t) * a + t * b
    return tuple(out.tolist())


def _make_color_map(methods: Sequence[str]) -> Dict[str, Tuple[float, float, float]]:
    base_blue = _accent_color(4)

    fixed = {
        "GlobalVLM": base_blue,
        "RF_GlobalVLM": _mix(base_blue, (1.0, 1.0, 1.0), 0.55),
        "RF_LocalVLM": _mix(base_blue, (0.0, 0.0, 0.0), 0.45),
        "RF_SHAP": _accent_color(2),
        "RF_LIME": _accent_color(0),
    }

    fallback_palette = [_accent_color(i) for i in [1, 6, 7, 3, 5, 2, 0, 4]]

    out: Dict[str, Tuple[float, float, float]] = {}
    j = 0
    for method in methods:
        if method in fixed:
            out[method] = fixed[method]
        else:
            out[method] = fallback_palette[j % len(fallback_palette)]
            j += 1
    return out


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _z_value(ci_level: float) -> float:
    mapping = {
        0.80: 1.2815515655446004,
        0.90: 1.6448536269514722,
        0.95: 1.959963984540054,
        0.98: 2.3263478740408408,
        0.99: 2.5758293035489004,
    }
    return mapping.get(round(float(ci_level), 2), 1.959963984540054)


def _prepare_curves(
    curves_df: pd.DataFrame,
    *,
    task: Optional[str],
    methods: Optional[Sequence[str]],
) -> pd.DataFrame:
    df = curves_df.copy()
    if task is not None and "task" in df.columns:
        df = df[df["task"].astype(str) == str(task)].copy()
    if methods is not None:
        df = df[df["method"].isin(list(methods))].copy()
    if df.empty:
        raise ValueError("No rows left in curves CSV after filtering.")
    required = {"dataset", "method", "curve", "fraction", "mean_score"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Curves CSV missing required columns: {sorted(missing)}")
    df["fraction"] = pd.to_numeric(df["fraction"], errors="coerce").astype(float).clip(0.0, 1.0)
    df["mean_score"] = pd.to_numeric(df["mean_score"], errors="coerce").astype(float)
    return df


def _prepare_auc_external(
    auc_df: pd.DataFrame,
    *,
    task: Optional[str],
    methods: Optional[Sequence[str]],
) -> pd.DataFrame:
    df = auc_df.copy()
    if task is not None and "task" in df.columns:
        df = df[df["task"].astype(str) == str(task)].copy()
    if methods is not None:
        df = df[df["method"].isin(list(methods))].copy()
    required = {"dataset", "method", "insertion_auc_mean", "deletion_auc_mean"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"AUC CSV missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("No rows left in AUC CSV after filtering.")
    return df


def _interp_one_curve(sub: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    tmp = (
        sub.groupby("fraction", as_index=False)["mean_score"]
        .mean()
        .sort_values("fraction")
        .reset_index(drop=True)
    )
    x = tmp["fraction"].to_numpy(dtype=float)
    y = tmp["mean_score"].to_numpy(dtype=float)

    if len(x) == 0:
        return np.full_like(grid, np.nan, dtype=float)
    if len(x) == 1:
        return np.full_like(grid, y[0], dtype=float)

    keep = np.isfinite(x) & np.isfinite(y)
    x = x[keep]
    y = y[keep]
    if len(x) == 0:
        return np.full_like(grid, np.nan, dtype=float)
    if len(x) == 1:
        return np.full_like(grid, y[0], dtype=float)

    if x[0] > 0.0:
        x = np.insert(x, 0, 0.0)
        y = np.insert(y, 0, y[0])
    if x[-1] < 1.0:
        x = np.append(x, 1.0)
        y = np.append(y, y[-1])

    return np.interp(grid, x, y)


def _normalize_insertion(y: np.ndarray, eps: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    denom = float(y[-1] - y[0])
    if not np.isfinite(denom) or abs(denom) <= float(eps):
        return np.full_like(y, np.nan, dtype=float)
    return (y - y[0]) / denom


def _normalize_deletion_keep_decreasing(y: np.ndarray, eps: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    denom = float(y[0] - y[-1])
    if not np.isfinite(denom) or abs(denom) <= float(eps):
        return np.full_like(y, np.nan, dtype=float)
    return (y - y[-1]) / denom


def build_interpolated_curves(
    curves_df: pd.DataFrame,
    *,
    grid_points: int,
    eps: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    grid = np.linspace(0.0, 1.0, int(grid_points), dtype=float)
    per_dataset_rows: List[Dict[str, object]] = []
    auc_rows: List[Dict[str, object]] = []

    key_cols = ["dataset", "method", "curve"]
    extra_cols = [
        c for c in ["task", "openml_task_id", "openml_dataset_id", "shap_mode", "eval_target"]
        if c in curves_df.columns
    ]

    for dataset, method, curve in curves_df[key_cols].drop_duplicates().itertuples(index=False):
        sub = curves_df[
            (curves_df["dataset"].astype(str) == str(dataset))
            & (curves_df["method"].astype(str) == str(method))
            & (curves_df["curve"].astype(str) == str(curve))
        ].copy()

        y_raw = _interp_one_curve(sub, grid)
        if str(curve) == "insertion":
            y_norm = _normalize_insertion(y_raw, eps=eps)
            higher_better = True
        elif str(curve) == "deletion":
            y_norm = _normalize_deletion_keep_decreasing(y_raw, eps=eps)
            higher_better = False
        else:
            continue

        meta = {c: sub.iloc[0][c] for c in extra_cols}
        raw_auc = float(np.trapezoid(y_raw, x=grid)) if np.isfinite(y_raw).any() else np.nan
        norm_auc = float(np.trapezoid(y_norm, x=grid)) if np.isfinite(y_norm).all() else np.nan

        auc_rows.append(
            {
                "dataset": dataset,
                "method": method,
                "curve": curve,
                "raw_auc": raw_auc,
                "normalized_auc": norm_auc,
                "higher_better": bool(higher_better),
                "raw_start": float(y_raw[0]) if np.isfinite(y_raw[0]) else np.nan,
                "raw_end": float(y_raw[-1]) if np.isfinite(y_raw[-1]) else np.nan,
                "norm_start": float(y_norm[0]) if np.isfinite(y_norm[0]) else np.nan,
                "norm_end": float(y_norm[-1]) if np.isfinite(y_norm[-1]) else np.nan,
                **meta,
            }
        )

        for i, frac in enumerate(grid):
            per_dataset_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "curve": curve,
                    "fraction": float(frac),
                    "raw_score": float(y_raw[i]) if np.isfinite(y_raw[i]) else np.nan,
                    "normalized_score": float(y_norm[i]) if np.isfinite(y_norm[i]) else np.nan,
                    **meta,
                }
            )

    return pd.DataFrame(per_dataset_rows), pd.DataFrame(auc_rows)


def aggregate_curve_across_datasets(
    curves_interp_df: pd.DataFrame,
    *,
    curve_name: str,
    score_col: str,
    ci_level: float,
) -> pd.DataFrame:
    df = curves_interp_df[curves_interp_df["curve"].astype(str) == str(curve_name)].copy()
    if df.empty:
        raise ValueError(f"No rows found for curve='{curve_name}'.")

    def _nanmean(x: pd.Series) -> float:
        vals = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return np.nan
        return float(np.mean(vals))

    def _nanstd(x: pd.Series) -> float:
        vals = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 2:
            return 0.0
        return float(np.std(vals, ddof=1))

    def _nvalid(x: pd.Series) -> int:
        vals = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
        return int(np.isfinite(vals).sum())

    grp = (
        df.groupby(["method", "fraction"], as_index=False)
        .agg(
            mean_score=(score_col, _nanmean),
            std_across_datasets=(score_col, _nanstd),
            n_datasets=(score_col, _nvalid),
        )
    )
    grp["sem_across_datasets"] = grp["std_across_datasets"] / np.sqrt(np.maximum(grp["n_datasets"], 1))
    grp["ci_halfwidth"] = _z_value(ci_level) * grp["sem_across_datasets"]
    grp["y_lo"] = grp["mean_score"] - grp["ci_halfwidth"]
    grp["y_hi"] = grp["mean_score"] + grp["ci_halfwidth"]
    return grp.sort_values(["method", "fraction"]).reset_index(drop=True)


def aggregate_auc_internal(
    auc_detail_df: pd.DataFrame,
    *,
    curve_name: str,
    auc_col: str,
) -> pd.DataFrame:
    df = auc_detail_df[auc_detail_df["curve"].astype(str) == str(curve_name)].copy()
    if df.empty:
        raise ValueError(f"No AUC rows found for curve='{curve_name}'.")

    grp = (
        df.groupby("method", as_index=False)
        .agg(
            auc_mean=(auc_col, "mean"),
            auc_std=(auc_col, lambda x: float(np.std(pd.to_numeric(x, errors="coerce"), ddof=1)) if np.isfinite(pd.to_numeric(x, errors="coerce")).sum() >= 2 else 0.0),
            n_datasets=("dataset", "nunique"),
        )
    )
    return grp.sort_values("method").reset_index(drop=True)


def aggregate_auc_external(
    auc_df: pd.DataFrame,
    *,
    curve_name: str,
) -> pd.DataFrame:
    col = "insertion_auc_mean" if str(curve_name) == "insertion" else "deletion_auc_mean"
    grp = (
        auc_df.groupby("method", as_index=False)
        .agg(
            auc_mean=(col, "mean"),
            auc_std=(col, lambda x: float(np.std(pd.to_numeric(x, errors="coerce"), ddof=1)) if len(x) >= 2 else 0.0),
            n_datasets=("dataset", "nunique"),
        )
    )
    return grp.sort_values("method").reset_index(drop=True)


def _legend_label(method: str, auc_lookup: Dict[str, float], decimals: int) -> str:
    label = DISPLAY_LABELS.get(method, method)
    if method in auc_lookup and np.isfinite(auc_lookup[method]):
        return f"{label} (AUC={auc_lookup[method]:.{decimals}f})"
    return label


def plot_one_curve(
    curves_interp_df: pd.DataFrame,
    auc_lookup_df: pd.DataFrame,
    *,
    curve_name: str,
    methods: Sequence[str],
    out_path: Path,
    curve_scale: str,
    show_ci: bool,
    alpha: float,
    font_size: float,
    label_fontsize: float,
    tick_fontsize: float,
    legend_fontsize: float,
    title_fontsize: float,
    fig_width: float,
    fig_height: float,
    line_width: float,
    marker_size: float,
    ci_level: float,
    auc_decimals: int,
    legend_loc: str,
    xlabel: str,
    ylabel: str,
    dpi: int,
    output_format: str,
) -> None:
    score_col = "normalized_score" if curve_scale == "normalized" else "raw_score"

    agg_curve = aggregate_curve_across_datasets(
        curves_interp_df,
        curve_name=curve_name,
        score_col=score_col,
        ci_level=ci_level,
    )
    auc_lookup = dict(zip(auc_lookup_df["method"], auc_lookup_df["auc_mean"]))
    color_map = _make_color_map(methods)

    plt.rcParams.update(
        {
            "font.size": font_size,
            "axes.labelsize": label_fontsize,
            "xtick.labelsize": tick_fontsize,
            "ytick.labelsize": tick_fontsize,
            "legend.fontsize": legend_fontsize,
            "axes.titlesize": title_fontsize,
        }
    )

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    for method in methods:
        sub = agg_curve[agg_curve["method"] == method].sort_values("fraction")
        if sub.empty:
            continue

        x = 100.0 * sub["fraction"].to_numpy(dtype=float)
        y = sub["mean_score"].to_numpy(dtype=float)
        y_lo = sub["y_lo"].to_numpy(dtype=float)
        y_hi = sub["y_hi"].to_numpy(dtype=float)

        color = color_map[method]
        label = _legend_label(method, auc_lookup, auc_decimals)

        ax.plot(
            x,
            y,
            label=label,
            color=color,
            alpha=alpha,
            linestyle=METHOD_LINESTYLES.get(method, "-"),
            linewidth=line_width,
            marker=None,
            markersize=marker_size,
        )
        if show_ci:
            ax.fill_between(
                x,
                y_lo,
                y_hi,
                color=color,
                alpha=min(alpha * 0.22, 0.25),
                linewidth=0.0,
            )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlim(0, 100)

    if curve_scale == "raw":
        ax.set_yticks(np.arange(0.45, 0.76, 0.10))
        ax.grid(True, axis="x", alpha=0.9, linestyle=":", linewidth=2)
    else:
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, axis="x", alpha=0.9, linestyle=":", linewidth=2)

    ax.legend(loc=legend_loc, frameon=True, framealpha=1, ncols=2, fontsize=legend_fontsize)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format=output_format, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves-csv", type=str, required=True, help="Path to faithfulness_curves.csv")
    ap.add_argument("--auc-csv", type=str, default="", help="Optional path to faithfulness_auc.csv from experiments.openml_faithfulness")
    ap.add_argument("--out-dir", type=str, required=True, help="Directory where figures and summary CSVs will be saved")
    ap.add_argument("--out-prefix", type=str, default="faithfulness", help="Prefix for outputs")
    ap.add_argument("--task", type=str, default="classification", help="Optional task filter, e.g. classification")
    ap.add_argument("--methods", type=str, default=",".join(DEFAULT_METHOD_ORDER), help="Comma-separated method order/subset")
    ap.add_argument("--curve-scale", type=str, choices=["raw", "normalized"], default="raw")
    ap.add_argument("--auc-mode", type=str, choices=["raw", "normalized"], default="raw")
    ap.add_argument("--grid-points", type=int, default=101, help="Interpolation grid size on [0,1]")
    ap.add_argument("--norm-eps", type=float, default=1e-12, help="Stability epsilon for endpoint normalization")
    ap.add_argument("--show-ci", action="store_true", help="Show CI bands across datasets")
    ap.add_argument("--hide-ci", action="store_true", help="Disable CI bands")
    ap.add_argument("--ci-level", type=float, default=0.95, help="Confidence level for CI bands")
    ap.add_argument("--alpha", type=float, default=0.95, help="Alpha for lines")
    ap.add_argument("--font-size", type=float, default=12.0, help="Base font size")
    ap.add_argument("--label-fontsize", type=float, default=13.0, help="Axis label font size")
    ap.add_argument("--tick-fontsize", type=float, default=11.0, help="Tick label font size")
    ap.add_argument("--legend-fontsize", type=float, default=10.5, help="Legend font size")
    ap.add_argument("--title-fontsize", type=float, default=13.0, help="Title font size")
    ap.add_argument("--fig-width", type=float, default=6.2, help="Figure width in inches")
    ap.add_argument("--fig-height", type=float, default=4.2, help="Figure height in inches")
    ap.add_argument("--line-width", type=float, default=2.5, help="Line width")
    ap.add_argument("--marker-size", type=float, default=5.5, help="Marker size placeholder for style parity")
    ap.add_argument("--legend-loc", type=str, default="best", help="Matplotlib legend location")
    ap.add_argument("--auc-decimals", type=int, default=2, help="Decimals for AUC in legend")
    ap.add_argument("--xlabel", type=str, default="", help="Optional explicit X-axis label override")
    ap.add_argument("--ylabel-raw", type=str, default="Faithfulness", help="Y-axis label for raw curves")
    ap.add_argument("--ylabel-normalized-insertion", type=str, default="Normalized probability gain")
    ap.add_argument("--ylabel-normalized-deletion", type=str, default="Normalized remaining probability")
    ap.add_argument("--output-format", type=str, choices=["pdf", "png"], default="pdf", help="Figure format")
    ap.add_argument("--dpi", type=int, default=300, help="Savefig DPI")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    methods = parse_list(args.methods) or list(DEFAULT_METHOD_ORDER)
    show_ci = bool(args.show_ci) and (not bool(args.hide_ci))

    curves_df = pd.read_csv(args.curves_csv)
    curves_df = _prepare_curves(curves_df, task=args.task, methods=methods)

    curves_interp_df, auc_internal_df = build_interpolated_curves(
        curves_df,
        grid_points=int(args.grid_points),
        eps=float(args.norm_eps),
    )

    external_auc_df: Optional[pd.DataFrame] = None
    auc_csv_text = str(args.auc_csv).strip()
    if auc_csv_text:
        external_auc_df = pd.read_csv(auc_csv_text)
        external_auc_df = _prepare_auc_external(external_auc_df, task=args.task, methods=methods)

    if str(args.auc_mode) == "raw" and external_auc_df is not None:
        insertion_auc_df = aggregate_auc_external(external_auc_df, curve_name="insertion")
        deletion_auc_df = aggregate_auc_external(external_auc_df, curve_name="deletion")
        auc_source = "external_raw_auc_csv"
    else:
        auc_col = "normalized_auc" if str(args.auc_mode) == "normalized" else "raw_auc"
        insertion_auc_df = aggregate_auc_internal(auc_internal_df, curve_name="insertion", auc_col=auc_col)
        deletion_auc_df = aggregate_auc_internal(auc_internal_df, curve_name="deletion", auc_col=auc_col)
        auc_source = f"internal_{auc_col}"

    out_dir = Path(args.out_dir)
    ensure_parent_dir(out_dir)

    curves_out = out_dir / f"{args.out_prefix}_curves_interpolated.csv"
    auc_out = out_dir / f"{args.out_prefix}_auc_summary.csv"
    curves_interp_df.to_csv(curves_out, index=False)

    auc_summary_df = pd.concat(
        [
            insertion_auc_df.assign(curve="insertion"),
            deletion_auc_df.assign(curve="deletion"),
        ],
        ignore_index=True,
    )
    auc_summary_df["auc_source"] = auc_source
    auc_summary_df.to_csv(auc_out, index=False)

    suffix = str(args.output_format)
    insertion_path = out_dir / f"{args.out_prefix}_insertion.{suffix}"
    deletion_path = out_dir / f"{args.out_prefix}_deletion.{suffix}"

    insertion_xlabel = str(args.xlabel).strip() or "% inserted features"
    deletion_xlabel = str(args.xlabel).strip() or "% removed features"

    plot_one_curve(
        curves_interp_df,
        insertion_auc_df,
        curve_name="insertion",
        methods=methods,
        out_path=insertion_path,
        curve_scale=str(args.curve_scale),
        show_ci=show_ci,
        alpha=float(args.alpha),
        font_size=float(args.font_size),
        label_fontsize=float(args.label_fontsize),
        tick_fontsize=float(args.tick_fontsize),
        legend_fontsize=float(args.legend_fontsize),
        title_fontsize=float(args.title_fontsize),
        fig_width=float(args.fig_width),
        fig_height=float(args.fig_height),
        line_width=float(args.line_width),
        marker_size=float(args.marker_size),
        ci_level=float(args.ci_level),
        auc_decimals=int(args.auc_decimals),
        legend_loc=str(args.legend_loc),
        xlabel=insertion_xlabel,
        ylabel=(
            str(args.ylabel_normalized_insertion)
            if str(args.curve_scale) == "normalized"
            else str(args.ylabel_raw)
        ),
        dpi=int(args.dpi),
        output_format=str(args.output_format),
    )

    plot_one_curve(
        curves_interp_df,
        deletion_auc_df,
        curve_name="deletion",
        methods=methods,
        out_path=deletion_path,
        curve_scale=str(args.curve_scale),
        show_ci=show_ci,
        alpha=float(args.alpha),
        font_size=float(args.font_size),
        label_fontsize=float(args.label_fontsize),
        tick_fontsize=float(args.tick_fontsize),
        legend_fontsize=float(args.legend_fontsize),
        title_fontsize=float(args.title_fontsize),
        fig_width=float(args.fig_width),
        fig_height=float(args.fig_height),
        line_width=float(args.line_width),
        marker_size=float(args.marker_size),
        ci_level=float(args.ci_level),
        auc_decimals=int(args.auc_decimals),
        legend_loc=str(args.legend_loc),
        xlabel=deletion_xlabel,
        ylabel=(
            str(args.ylabel_normalized_deletion)
            if str(args.curve_scale) == "normalized"
            else str(args.ylabel_raw)
        ),
        dpi=int(args.dpi),
        output_format=str(args.output_format),
    )

    print(f"[OK] wrote {curves_out}")
    print(f"[OK] wrote {auc_out}")
    print(f"[OK] wrote {insertion_path}")
    print(f"[OK] wrote {deletion_path}")


if __name__ == "__main__":
    main()
