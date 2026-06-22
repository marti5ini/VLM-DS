#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from create_tables.latex_utils import category_label


def fmt_num(x: float, digits: int = 3, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    if signed:
        return f"{x:+.{digits}f}"
    return f"{x:.{digits}f}"


def fmt_ci(lo: float, hi: float, digits: int = 3) -> str:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "--"
    return f"[{lo:.{digits}f}, {hi:.{digits}f}]"


def fmt_p(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    if x < 1e-4:
        return r"$<10^{-4}$"
    if x < 1e-3:
        return f"{x:.1e}"
    return f"{x:.3f}"


def fmt_equiv(x: bool) -> str:
    return r"\textsc{Yes}" if bool(x) else r"\textsc{No}"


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


CLASSIFICATION_METRICS = {"Acc.", "Macro-F1"}

CLASSIFICATION_METRIC_DISPLAY = {
    "Acc.": "Accuracy",
    "Macro-F1": "F1-score",
}


def metric_order(task: str) -> dict[str, int]:
    if task == "classification":
        return {
            "Accuracy": 0,
            "F1-score": 1,
        }
    return {
        r"$R^2$": 0,
        "nRMSE": 1,
        "MAE": 2,
    }


def family_order(task: str) -> dict[str, int]:
    if task == "classification":
        return {"Logistic": 0, "Ridge": 1}
    return {"OLS": 0, "Ridge": 1, "EN": 2}


def prepare_rows(df: pd.DataFrame, task: str) -> pd.DataFrame:
    sub = df[df["task"] == task].copy()
    if sub.empty:
        raise ValueError(f"No rows found for task={task}")

    # For classification, keep only Accuracy and F1-score and rename for display
    if task == "classification":
        sub = sub[sub["metric_label"].isin(CLASSIFICATION_METRICS)].copy()
        if sub.empty:
            raise ValueError(
                f"No rows found for task={task} after filtering to {CLASSIFICATION_METRICS}"
            )
        sub["metric_label"] = sub["metric_label"].map(CLASSIFICATION_METRIC_DISPLAY)

    sub["category_label"] = sub["feature_category"].map(category_label)
    sub["model_label"] = sub["model_family"].map(lambda x: model_label(task, x))

    cat_ord = {"high": 0, "medium": 1, "small": 2}
    fam_ord = family_order(task)
    met_ord = metric_order(task)

    sub["cat_ord"] = sub["feature_category"].map(cat_ord)
    sub["fam_ord"] = sub["model_family"].map(fam_ord)
    sub["met_ord"] = sub["metric_label"].map(met_ord).fillna(99)

    sub = sub.sort_values(["cat_ord", "fam_ord", "met_ord"]).reset_index(drop=True)
    return sub


def latex_table_long(
    df: pd.DataFrame,
    task: str,
    caption: str,
    label: str,
    digits: int = 3,
) -> str:
    sub = prepare_rows(df, task)

    lines: list[str] = []
    lines.append(r"\begin{table}")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{4.5pt}")
    lines.append(r"\caption{" + caption + "}")
    lines.append(r"\label{" + label + "}")
    lines.append(r"\begin{tabular}{c c c c c c c}")
    lines.append(r"\toprule")
    lines.append(
        r"Regime & Model & Metric & Mean $\Delta$ & 95\% CI & $\delta$ & $p_{\mathrm{Holm}}$ & Eq. \\"
    )
    lines.append(r"\midrule")

    grouped = {}
    for _, row in sub.iterrows():
        grouped.setdefault(row["feature_category"], []).append(row)

    for cat in ["high", "medium", "small"]:
        if cat not in grouped:
            continue

        rows_cat = grouped[cat]
        k = len(rows_cat)
        cat_cell = r"\multirow{" + str(k) + r"}{*}{" + rows_cat[0]["category_label"] + r"}"

        for i, r in enumerate(rows_cat):
            regime_cell = cat_cell if i == 0 else ""
            model_cell = r["model_label"]
            metric_cell = r["metric_label"]
            mean_cell = fmt_num(r["mean_delta"], digits=digits, signed=True)
            ci_cell = fmt_ci(r["ci95_low"], r["ci95_high"], digits=digits)
            delta_cell = fmt_num(r["equivalence_margin"], digits=digits, signed=False)
            p_cell = fmt_p(r["p_tost_holm"])
            eq_cell = fmt_equiv(r["equivalent_holm"])

            lines.append(
                " & ".join(
                    [
                        regime_cell,
                        model_cell,
                        metric_cell,
                        mean_cell,
                        ci_cell,
                        delta_cell,
                        p_cell,
                        eq_cell,
                    ]
                )
                + r" \\"
            )
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    else:
        lines.append(r"\bottomrule")

    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-csv", type=Path, required=True)
    ap.add_argument(
        "--out-clf-tex",
        type=Path,
        default=Path("results/tables/equivalence_tost_classification.tex"),
    )
    ap.add_argument(
        "--out-reg-tex",
        type=Path,
        default=Path("results/tables/equivalence_tost_regression.tex"),
    )
    ap.add_argument("--digits", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    required = {
        "task",
        "feature_category",
        "model_family",
        "metric_label",
        "mean_delta",
        "ci95_low",
        "ci95_high",
        "equivalence_margin",
        "p_tost_holm",
        "equivalent_holm",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {args.in_csv}: {missing}")

    cap_clf = (
        r"Paired TOST equivalence results for classification. "
        r"For each regime, model family, and metric, the table reports the mean paired "
        r"performance difference $\Delta$ (V minus baseline), its 95\% confidence interval, "
        r"the pre-specified equivalence margin $\delta$, the Holm-corrected TOST $p$-value, "
        r"and the final equivalence decision."
    )

    cap_reg = (
        r"Paired TOST equivalence results for regression. "
        r"For each regime, model family, and metric, the table reports the mean paired "
        r"performance difference $\Delta$ (V minus baseline), its 95\% confidence interval, "
        r"the pre-specified equivalence margin $\delta$, the Holm-corrected TOST $p$-value, "
        r"and the final equivalence decision."
    )

    tex_clf = latex_table_long(
        df=df,
        task="classification",
        caption=cap_clf,
        label="tab:tost-equivalence-clf",
        digits=args.digits,
    )
    tex_reg = latex_table_long(
        df=df,
        task="regression",
        caption=cap_reg,
        label="tab:tost-equivalence-reg",
        digits=args.digits,
    )

    args.out_clf_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_reg_tex.parent.mkdir(parents=True, exist_ok=True)

    args.out_clf_tex.write_text(tex_clf, encoding="utf-8")
    args.out_reg_tex.write_text(tex_reg, encoding="utf-8")

    print(f"[OK] wrote {args.out_clf_tex}")
    print(f"[OK] wrote {args.out_reg_tex}")


if __name__ == "__main__":
    main()