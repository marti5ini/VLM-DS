# create_tables/table_performance_all.py
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from create_tables.table_performance import (
    read_manifest,
    read_folds,
    mean_over_folds,
    compute_deltas,
    wtl_counts_tuple,
    wtl_inline_dash,
    wtl_inline_label,
)


def metric_schema_compact(task: str):
    task = str(task).lower()
    if task == "classification":
        return [
            ("accuracy", r"\textit{Accuracy}", "max"),
            ("macro_f1", r"\textit{F1-score}", "max"),
        ]
    if task == "regression":
        return [
            ("r2", r"$R^2$", "max"),
            ("rmse", r"\textit{nRMSE}", "min"),
        ]
    raise ValueError(f"Unknown task: {task}")


def model_label(task: str, family: str) -> str:
    if task == "classification":
        mapping = {
            "Logistic": r"\textsc{lr}",
            "Ridge": r"\textsc{rc}",
        }
    else:
        mapping = {
            "OLS": r"\textsc{lm}",
            "Ridge": r"\textsc{rr}",
            "EN": r"\textsc{en}",
        }
    return mapping.get(family, family)


def fmt_delta(vals: pd.Series, digits: int) -> str:
    arr = pd.to_numeric(vals, errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return "--"

    mu = float(np.median(arr))

    if mu < 0:
        return r"$-$" + f"{abs(mu):.{digits}f}"
    return r"$+$" + f"{mu:.{digits}f}"


def fmt_cell(
    vals: pd.Series,
    direction: str,
    digits: int,
    tie_eps: float,
    wtl_mode: str,
    wtl_fontsize: str,
) -> str:
    vals = pd.to_numeric(vals, errors="coerce").dropna()
    if vals.empty:
        return "--"

    stat = fmt_delta(vals, digits=digits)
    wtl = wtl_counts_tuple(vals, direction, eps=tie_eps)

    if wtl_mode == "dash":
        return stat + wtl_inline_dash(wtl, fontsize_cmd=wtl_fontsize)
    if wtl_mode == "label":
        return stat + wtl_inline_label(wtl, fontsize_cmd=wtl_fontsize)
    return stat


def build_rows_all(
    deltas: pd.DataFrame,
    manifest: pd.DataFrame,
    task: str,
    model_families_in_order: list[str],
    digits: int,
    tie_eps: float,
    wtl_mode: str,
    wtl_fontsize: str,
) -> list[dict]:
    schema = metric_schema_compact(task)

    df = deltas.merge(
        manifest[["dataset_id"]].drop_duplicates(),
        on="dataset_id",
        how="inner",
    )
    if df.empty:
        raise ValueError("No overlap between manifest datasets and folds results.")

    required = {(fam, met) for fam in model_families_in_order for met, _, _ in schema}

    ok_ds = []
    for did, g in df.groupby("dataset_id"):
        present = set(zip(g["model_family"], g["metric"]))
        if required.issubset(present):
            ok_ds.append(int(did))

    df = df[df["dataset_id"].isin(ok_ds)].copy()
    if df.empty:
        raise ValueError("No complete datasets after filtering.")

    rows = []
    for fam in model_families_in_order:
        sub = df[df["model_family"] == fam]
        out = {
            "model_family": fam,
            "model_label": model_label(task, fam),
        }

        for met, _, direction in schema:
            vals = sub[sub["metric"] == met]["delta"]
            out[met] = fmt_cell(
                vals=vals,
                direction=direction,
                digits=digits,
                tie_eps=tie_eps,
                wtl_mode=wtl_mode,
                wtl_fontsize=wtl_fontsize,
            )

        rows.append(out)

    return rows


def latex_table_combined(
    rows_clf: list[dict],
    rows_reg: list[dict],
    caption: str,
    label: str,
) -> str:
    clf = {r["model_family"]: r for r in rows_clf}
    reg = {r["model_family"]: r for r in rows_reg}

    clf_order = ["Logistic", "Ridge"]
    reg_order = ["OLS", "Ridge", "EN"]

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{" + caption + "}")
    lines.append(r"\label{" + label + "}")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{1.6mm}")
    lines.append("")
    lines.append(r"\begin{tabular}{c c c c c c}")
    lines.append(r"\toprule")
    lines.append(
        r"\multicolumn{3}{c}{\textbf{Classification}} "
        r"& \multicolumn{3}{c}{\textbf{Regression}} \\"
    )
    lines.append(r"\cmidrule(lr){1-3} \cmidrule(lr){4-6}")
    lines.append(
        r"Model "
        r"& \shortstack[c]{\textit{Accuracy} $\uparrow$\\{\scriptsize [W--T--L]}} "
        r"& \shortstack[c]{\textit{F1-score} $\uparrow$\\{\scriptsize [W--T--L]}} "
        r"& Model "
        r"& \shortstack[c]{$R^2$ $\uparrow$\\{\scriptsize [W--T--L]}} "
        r"& \shortstack[c]{\textit{nRMSE} $\downarrow$\\{\scriptsize [W--T--L]}} \\"
    )
    lines.append(r"\midrule")

    for i in range(3):
        if i < len(clf_order):
            c = clf[clf_order[i]]
            clf_cells = [c["model_label"], c["accuracy"], c["macro_f1"]]
        else:
            clf_cells = ["", "", ""]

        r = reg[reg_order[i]]
        reg_cells = [r["model_label"], r["r2"], r["rmse"]]

        lines.append(" & ".join(clf_cells + reg_cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append("")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds-clf", type=Path, required=True)
    ap.add_argument("--folds-reg", type=Path, required=True)
    ap.add_argument("--manifest-clf", type=Path, required=True)
    ap.add_argument("--manifest-reg", type=Path, required=True)
    ap.add_argument(
        "--out-tex",
        type=Path,
        default=Path("results/tables/openml_performance_delta_all.tex"),
    )
    ap.add_argument("--digits", type=int, default=2)
    ap.add_argument("--tie-eps", type=float, default=1e-6)
    ap.add_argument(
        "--wtl-mode",
        type=str,
        default="dash",
        choices=["none", "dash", "label"],
    )
    ap.add_argument("--wtl-fontsize", type=str, default=r"\scriptsize")
    ap.add_argument("--label", type=str, default="tab:delta")

    args = ap.parse_args()

    pairs_clf = [
        ("Logistic", "VLogisticRegression", "LogisticRegression"),
        ("Ridge", "VRidgeClassifier", "RidgeClassifier"),
    ]
    pairs_reg = [
        ("OLS", "VLinearRegression", "LinearRegression"),
        ("Ridge", "VRidgeRegression", "Ridge"),
        ("EN", "VElasticNetRegression", "ElasticNet"),
    ]

    folds_clf = read_folds(args.folds_clf)
    folds_clf = folds_clf[folds_clf["task"] == "classification"].copy()
    manifest_clf = read_manifest(args.manifest_clf)

    means_clf = mean_over_folds(folds_clf)
    deltas_clf = compute_deltas(means_clf, pairs_clf)

    rows_clf = build_rows_all(
        deltas=deltas_clf,
        manifest=manifest_clf,
        task="classification",
        model_families_in_order=[p[0] for p in pairs_clf],
        digits=args.digits,
        tie_eps=args.tie_eps,
        wtl_mode=args.wtl_mode,
        wtl_fontsize=args.wtl_fontsize,
    )

    folds_reg = read_folds(args.folds_reg)
    folds_reg = folds_reg[folds_reg["task"] == "regression"].copy()
    manifest_reg = read_manifest(args.manifest_reg)

    means_reg = mean_over_folds(folds_reg)
    deltas_reg = compute_deltas(means_reg, pairs_reg)

    rows_reg = build_rows_all(
        deltas=deltas_reg,
        manifest=manifest_reg,
        task="regression",
        model_families_in_order=[p[0] for p in pairs_reg],
        digits=args.digits,
        tie_eps=args.tie_eps,
        wtl_mode=args.wtl_mode,
        wtl_fontsize=args.wtl_fontsize,
    )

    caption = (
        r"Median performance differences ($\Delta$) between each \textsc{vlm} "
        r"and its baseline, aggregated over all real-world datasets. "
        r"$\Delta$ is computed from outer-fold mean scores; brackets report "
        r"win--tie--loss counts across datasets."
    )

    tex = latex_table_combined(
        rows_clf=rows_clf,
        rows_reg=rows_reg,
        caption=caption,
        label=args.label,
    )

    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_tex.write_text(tex, encoding="utf-8")
    print(f"[OK] wrote {args.out_tex}")


if __name__ == "__main__":
    main()