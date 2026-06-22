#!/usr/bin/env python
from __future__ import annotations

"""
2D Critical Difference diagrams for synthetic predictive performance.

Each 2D plot shows one metric across multiple synthetic generation modes.
Rows are generation modes, points/lines are models, and the x-axis is the
average rank.

Example:
python -m create_figures.synthetic_cdplots_2d \
  --clf-folds-csv \
    gaussian=results/synthetic/basis_variants/gaussian/synthetic_folds_classification.csv \
    laplace=results/synthetic/basis_variants/laplace/synthetic_folds_classification.csv \
    rational=results/synthetic/basis_variants/rational/synthetic_folds_classification.csv \
    indicator=results/synthetic/basis_variants/indicator/synthetic_folds_classification.csv \
    cosine=results/synthetic/basis_variants/cosine/synthetic_folds_classification.csv \
  --reg-folds-csv \
    gaussian=results/synthetic/basis_variants/gaussian/synthetic_folds_regression.csv \
    laplace=results/synthetic/basis_variants/laplace/synthetic_folds_regression.csv \
    rational=results/synthetic/basis_variants/rational/synthetic_folds_regression.csv \
    indicator=results/synthetic/basis_variants/indicator/synthetic_folds_regression.csv \
    cosine=results/synthetic/basis_variants/cosine/synthetic_folds_regression.csv \
  --out-dir results/figures/synthetic/basis_variants_2d_cd \
  --ext tex
"""

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib as mpl
import numpy as np
import pandas as pd


HIGHER_BETTER = {
    "accuracy": True,
    "macro_f1": True,
    "f1": True,
    "f1_macro": True,
    "f1_score": True,
    "r2": True,
    "rmse": False,
    "log_loss": False,
    "ece": False,
}

_DS_RE = re.compile(r".*_ds(\d+)$")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def cd_generator_label(name: str) -> str:
    labels = {
        "gaussian": "Smooth",
        "laplace": "Peaked",
        "rational": "Heavy-tailed",
        "indicator": "Threshold",
        "cosine": "Oscillating",
    }
    return labels.get(str(name), str(name))


def _require_critdd():
    try:
        from critdd import Diagrams  # type: ignore
        return Diagrams
    except Exception as e:
        raise ImportError(
            "This script needs critdd. Install it with:\n"
            "pip install 'critdd @ git+https://github.com/mirkobunse/critdd'"
        ) from e


def parse_labeled_path(text: str) -> Tuple[str, Path]:
    if "=" not in text:
        path = Path(text)
        return path.parent.name, path

    label, path = text.split("=", 1)
    label = label.strip()
    path = Path(path.strip())

    if not label:
        raise ValueError(f"Empty label in argument: {text}")

    return label, path


def ds_sort_key(name: str) -> Tuple[int, str]:
    m = _DS_RE.match(str(name))
    if m:
        return int(m.group(1)), str(name)
    return 10**9, str(name)


def cd_model_label(model_name: str) -> str:
    labels = {
        # Classification
        "LogisticRegression": "LR",
        "VLogisticRegression": "VLR",
        "RidgeClassifier": "RC",
        "VRidgeClassifier": "VRC",

        # Regression
        "LinearRegression": "LM",
        "VLinearRegression": "VLM",
        "Ridge": "RR",
        "VRidgeRegression": "VRR",
        "ElasticNet": "EN",
        "VElasticNetRegression": "VEN",
    }
    return labels.get(str(model_name), str(model_name))


_COLOR_BASELINE = mpl.colormaps["Accent"].colors[5]
_COLOR_VMODEL = mpl.colormaps["Accent"].colors[4]


def _rgb_to_hex(rgb: Tuple[float, float, float]) -> str:
    r, g, b = rgb[:3]
    return f"{int(round(255 * r)):02X}{int(round(255 * g)):02X}{int(round(255 * b)):02X}"


def _rgb_to_tikz(rgb: Tuple[float, float, float]) -> str:
    r, g, b = rgb[:3]
    return (
        "{rgb,255:red,"
        f"{int(round(255 * r))};green,{int(round(255 * g))};blue,{int(round(255 * b))}"
        "}"
    )


def model_marker(acr: str) -> str:
    base = str(acr)
    if base.startswith("V"):
        base = base[1:]

    markers = {
        # Classification
        "LR": "*",
        "RC": "square*",

        # Regression
        "LM": "*",
        "RR": "diamond*",
        "EN": "triangle*",
    }
    return markers.get(base, "o")


def is_vmodel(acr: str) -> bool:
    return str(acr).startswith("V")


def model_color_spec(acr: str) -> str:
    rgb = _COLOR_VMODEL if is_vmodel(acr) else _COLOR_BASELINE
    return _rgb_to_tikz(rgb)


def make_cycle_list(treatment_names: List[str]) -> str:
    styles = []

    for acr in treatment_names:
        color = model_color_spec(acr)
        marker = model_marker(acr)

        if is_vmodel(acr):
            style = (
                "{"
                f"color={color},"
                f"mark={marker},"
                "solid,"
                f"mark options={{draw={color},fill=white}}"
                "}"
            )
        else:
            style = (
                "{"
                f"color={color},"
                f"mark={marker},"
                "solid,"
                f"mark options={{draw={color},fill={color}}}"
                "}"
            )

        styles.append(style)

    return ",".join(styles)


def ordered_treatments(task: str, treatments: List[str]) -> List[str]:
    if task == "classification":
        pref = [
            "LogisticRegression",
            "VLogisticRegression",
            "RidgeClassifier",
            "VRidgeClassifier",
        ]
    else:
        pref = [
            "LinearRegression",
            "VLinearRegression",
            "Ridge",
            "VRidgeRegression",
            "ElasticNet",
            "VElasticNetRegression",
        ]

    pref = [m for m in pref if m in treatments]
    rest = [m for m in treatments if m not in pref]
    return pref + sorted(rest)


def mean_over_folds_one(csv_path: Path, variant: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    needed = {"dataset", "task", "model", "metric", "value"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path} missing columns: {sorted(missing)}. "
            f"Found: {list(df.columns)}"
        )

    out = (
        df.groupby(["dataset", "task", "model", "metric"], as_index=False)["value"]
        .mean()
        .rename(columns={"value": "score"})
    )

    out["variant"] = str(variant)
    out["dataset"] = out["dataset"].astype(str)
    out["task"] = out["task"].astype(str).str.lower()
    out["model"] = out["model"].astype(str)
    out["metric"] = out["metric"].astype(str).str.lower()

    return out


def load_scores(
    clf_folds_csv: Optional[List[str]],
    reg_folds_csv: Optional[List[str]],
) -> Tuple[pd.DataFrame, List[str]]:
    frames: List[pd.DataFrame] = []
    variant_order: List[str] = []

    for entry in clf_folds_csv or []:
        variant, path = parse_labeled_path(entry)
        frames.append(mean_over_folds_one(path, variant))
        if variant not in variant_order:
            variant_order.append(variant)

    for entry in reg_folds_csv or []:
        variant, path = parse_labeled_path(entry)
        frames.append(mean_over_folds_one(path, variant))
        if variant not in variant_order:
            variant_order.append(variant)

    if not frames:
        raise ValueError("Provide at least one CSV with --clf-folds-csv or --reg-folds-csv.")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(
        subset=["variant", "dataset", "task", "model", "metric"],
        keep="last",
    )

    return df, variant_order


def pick_metric(df: pd.DataFrame, task: str, candidates: List[str]) -> str:
    avail = set(df[df["task"] == task]["metric"].unique().tolist())
    for c in candidates:
        if c.lower() in avail:
            return c.lower()

    raise ValueError(
        f"No metric found for task={task}. Tried {candidates}. "
        f"Available: {sorted(avail)}"
    )


def build_2d_sequence(
    df: pd.DataFrame,
    *,
    task: str,
    metric: str,
    variant_order: List[str],
) -> Tuple[List[np.ndarray], List[str], List[str]]:
    d = df[(df["task"] == task) & (df["metric"] == metric)].copy()

    if d.empty:
        raise ValueError(f"No rows for task={task}, metric={metric}.")

    variants = [v for v in variant_order if v in set(d["variant"])]
    if len(variants) < 2:
        raise ValueError(
            f"2D CD plot needs at least two generation variants. "
            f"Found: {variants}"
        )

    model_sets = []
    for variant in variants:
        dv = d[d["variant"] == variant]
        model_sets.append(set(dv["model"].unique().tolist()))

    common_models = set.intersection(*model_sets)
    if len(common_models) < 2:
        raise ValueError(
            f"Need at least two common models across variants for {task}/{metric}."
        )

    models = ordered_treatments(task, sorted(common_models))

    Xs: List[np.ndarray] = []
    kept_variants: List[str] = []

    for variant in variants:
        dv = d[d["variant"] == variant]
        pivot = dv.pivot(index="dataset", columns="model", values="score")
        pivot = pivot.loc[sorted(pivot.index.tolist(), key=ds_sort_key)]
        pivot = pivot[models]
        pivot = pivot.dropna(axis=0)

        if pivot.shape[0] < 5:
            print(
                f"[WARN] Skip {variant} for {task}/{metric}: "
                f"only {pivot.shape[0]} complete datasets."
            )
            continue

        Xs.append(pivot.to_numpy(dtype=float))
        kept_variants.append(variant)

        print(
            f"[INFO] {task}/{metric}/{variant}: "
            f"{pivot.shape[0]} datasets, {pivot.shape[1]} models."
        )

    if len(Xs) < 2:
        raise ValueError(f"Need at least two valid variants for {task}/{metric}.")

    treatment_names = [cd_model_label(m) for m in models]
    return Xs, kept_variants, treatment_names


def common_axis_options(
    *,
    metric: str,
    treatment_names: List[str],
    n_rows: int,
) -> Dict[str, str]:
    metric_labels = {
        "accuracy": "Accuracy",
        "macro_f1": "F1-score",
        "f1": "F1-score",
        "f1_macro": "F1-score",
        "f1_score": "F1-score",
        "r2": r"$R^2$",
        "rmse": "nRMSE",
    }

    is_regression_plot = len(treatment_names) > 4

    axis_options = {
        "width": r"0.48\textwidth",
        "height": r"0.20\textwidth",
        "title": metric_labels.get(metric, metric),

        #"xmin": "0.75",
        #"xmax": "6.25",
        "xtick": r"{1,2,3,4,5,6}" if is_regression_plot else r"{1,2,3,4}",

        "cycle list": make_cycle_list(treatment_names),
        "every axis plot/.append style": r"{line width=1.1pt}",
        "mark size": "4pt" if is_regression_plot else "3.3pt",

        #"legend style": (
        #    r"{font=\footnotesize, "
        #    r"at={(0.5,-0.30)}, "
        #    r"anchor=north, "
        #    r"legend columns=-1, "
        #    r"draw=none, "
        #    r"/tikz/every even column/.append style={column sep=3pt}}"
        #),
        "scale only axis": "true",
        "tick label style": r"{font=\large}",
        "label style": r"{font=\large}",
        "title style": r"{font=\Large, yshift=6pt}",
    }

    margin = 0.02
    axis_options["ymin"] = f"{1 - margin:.2f}"
    axis_options["ymax"] = f"{n_rows + margin:.2f}"

    return axis_options


def save_2d_cd(
    Xs: List[np.ndarray],
    *,
    diagram_names: List[str],
    treatment_names: List[str],
    metric: str,
    out_path: Path,
    alpha: float,
    adjustment: str,
) -> None:
    Diagrams = _require_critdd()

    diagram_names = [cd_generator_label(v) for v in diagram_names]
    maximize = HIGHER_BETTER.get(metric, True)

    diagram = Diagrams(
        Xs,
        diagram_names=diagram_names,
        treatment_names=treatment_names,
        maximize_outcome=maximize,
    )

    preamble = "\n".join(
        [
            rf"\definecolor{{cBaseline}}{{HTML}}{{{_rgb_to_hex(_COLOR_BASELINE)}}}",
            rf"\definecolor{{cVModel}}{{HTML}}{{{_rgb_to_hex(_COLOR_VMODEL)}}}",
        ]
    )

    axis_options = common_axis_options(
        metric=metric,
        treatment_names=treatment_names,
        n_rows=len(diagram_names),
    )

    ensure_dir(out_path.parent)

    try:
        diagram.to_file(
            out_path,
            alpha=float(alpha),
            adjustment=adjustment,
            reverse_x=False,
            preamble=preamble,
            axis_options=axis_options,
        )
        print("[OK]", out_path)

    except Exception as e:
        fallback = out_path.with_suffix(".tex")
        print(f"[WARN] Could not write {out_path.name}: {e}")
        print(f"[WARN] Writing TikZ/LaTeX fallback instead: {fallback}")

        diagram.to_file(
            fallback,
            alpha=float(alpha),
            adjustment=adjustment,
            reverse_x=False,
            preamble=preamble,
            axis_options=axis_options,
        )
        print("[OK]", fallback)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--clf-folds-csv",
        nargs="*",
        default=None,
        help="Classification CSVs as label=path.csv.",
    )
    ap.add_argument(
        "--reg-folds-csv",
        nargs="*",
        default=None,
        help="Regression CSVs as label=path.csv.",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument(
        "--adjustment",
        type=str,
        default="holm",
        choices=["holm", "bonferroni"],
    )
    ap.add_argument("--ext", type=str, default="pdf", choices=["pdf", "tex", "tikz"])
    ap.add_argument("--out-mean-csv", type=Path, default=None)

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.out_dir)

    df, variant_order = load_scores(
        clf_folds_csv=args.clf_folds_csv,
        reg_folds_csv=args.reg_folds_csv,
    )

    print(
        df.groupby(["variant", "task", "metric"])["dataset"]
        .nunique()
        .sort_index()
    )

    if args.out_mean_csv is not None:
        ensure_dir(args.out_mean_csv.parent)
        df.to_csv(args.out_mean_csv, index=False)
        print("[OK] mean scores ->", args.out_mean_csv)

    tasks = set(df["task"].unique().tolist())

    if "classification" in tasks:
        acc = pick_metric(df, "classification", ["accuracy"])
        f1 = pick_metric(df, "classification", ["macro_f1", "f1", "f1_macro", "f1_score"])

        for metric, name in [(acc, "clf_accuracy"), (f1, "clf_f1")]:
            Xs, diagram_names, treatment_names = build_2d_sequence(
                df,
                task="classification",
                metric=metric,
                variant_order=variant_order,
            )

            save_2d_cd(
                Xs,
                diagram_names=diagram_names,
                treatment_names=treatment_names,
                metric=metric,
                out_path=args.out_dir / f"fig_cd2d_{name}.{args.ext}",
                alpha=float(args.alpha),
                adjustment=args.adjustment,
            )

    if "regression" in tasks:
        r2 = pick_metric(df, "regression", ["r2"])
        rmse = pick_metric(df, "regression", ["rmse"])

        for metric, name in [(r2, "reg_r2"), (rmse, "reg_rmse")]:
            Xs, diagram_names, treatment_names = build_2d_sequence(
                df,
                task="regression",
                metric=metric,
                variant_order=variant_order,
            )

            save_2d_cd(
                Xs,
                diagram_names=diagram_names,
                treatment_names=treatment_names,
                metric=metric,
                out_path=args.out_dir / f"fig_cd2d_{name}.{args.ext}",
                alpha=float(args.alpha),
                adjustment=args.adjustment,
            )


if __name__ == "__main__":
    main()