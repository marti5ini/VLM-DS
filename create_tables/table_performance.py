# table_performance
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from create_tables.latex_utils import metric_schema, category_label


def fmt_stat(x: pd.Series, digits: int = 3, include_std: bool = False) -> str:
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    if x.size == 0:
        return "--"
    mu = float(np.mean(x))
    if not include_std:
        return f"{mu:.{digits}f}"
    sd = float(np.std(x, ddof=1)) if x.size >= 2 else float("nan")
    if not np.isfinite(sd):
        return f"{mu:.{digits}f}"
    return f"{mu:.{digits}f} $\\pm$ {sd:.{digits}f}"


def wtl_counts_tuple(x: pd.Series, direction: str, eps: float = 1e-6) -> tuple[int, int, int] | None:
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy(dtype=float)
    if x.size == 0:
        return None
    if direction == "max":
        w = int(np.sum(x > eps))
        t = int(np.sum(np.abs(x) <= eps))
        l = int(np.sum(x < -eps))
    else:
        # for "min" metrics (losses), a win means delta < 0
        w = int(np.sum(x < -eps))
        t = int(np.sum(np.abs(x) <= eps))
        l = int(np.sum(x > eps))
    return w, t, l


def wtl_inline_dash(wtl: tuple[int, int, int] | None, fontsize_cmd: str = r"\scriptsize") -> str:
    """Professional compact display: [W–T–L] with an en-dash (LaTeX: --)."""
    if wtl is None:
        return ""
    w, t, l = wtl
    return r" {" + fontsize_cmd + r" [" + f"{w}--{t}--{l}" + r"]}"


def wtl_inline_label(wtl: tuple[int, int, int] | None, fontsize_cmd: str = r"\scriptsize") -> str:
    """Explicit label variant: [W/T/L= w/t/l]."""
    if wtl is None:
        return ""
    w, t, l = wtl
    return r" {" + fontsize_cmd + r" [W/T/L=" + f"{w}/{t}/{l}" + r"]}"


def read_manifest(manifest_csv: Path) -> pd.DataFrame:
    m = pd.read_csv(manifest_csv)
    required = {"dataset_id", "feature_category"}
    missing = required - set(m.columns)
    if missing:
        raise ValueError(f"{manifest_csv} missing columns: {missing}")
    m = m.copy()
    m["dataset_id"] = m["dataset_id"].astype(int)
    m["feature_category"] = m["feature_category"].astype(str).str.lower()
    return m


def read_folds(folds_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(folds_csv)
    needed = {"task", "model", "fold", "metric", "value", "openml_dataset_id"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{folds_csv} missing columns: {missing}")
    df = df.copy()
    df["openml_dataset_id"] = df["openml_dataset_id"].astype(int)
    return df


def mean_over_folds(folds: pd.DataFrame) -> pd.DataFrame:
    return (
        folds.groupby(["openml_dataset_id", "task", "model", "metric"], as_index=False)["value"]
        .mean()
        .rename(columns={"openml_dataset_id": "dataset_id", "value": "score"})
    )


def compute_deltas(means: pd.DataFrame, pairs: list[tuple[str, str, str]]) -> pd.DataFrame:
    tasks = means["task"].unique().tolist()
    if len(tasks) != 1:
        raise ValueError(f"Expected one task in means, got {tasks}")
    task = tasks[0]

    idx = means.set_index(["dataset_id", "task", "model", "metric"])["score"]
    out = []
    dataset_ids = means["dataset_id"].unique().tolist()
    metrics = means["metric"].unique().tolist()

    for label, v_name, b_name in pairs:
        for did in dataset_ids:
            for met in metrics:
                kv = (did, task, v_name, met)
                kb = (did, task, b_name, met)
                if kv not in idx.index or kb not in idx.index:
                    continue
                v = float(idx.loc[kv])
                b = float(idx.loc[kb])


                delta = v - b

                out.append(
                    {
                        "dataset_id": int(did),
                        "task": task,
                        "model_family": label,
                        "metric": met,
                        "delta": float(delta),
                    }
                )
    return pd.DataFrame(out)


def build_rows_by_category(
    deltas: pd.DataFrame,
    manifest: pd.DataFrame,
    task: str,
    model_families_in_order: list[str],
    digits: int,
    tie_eps: float,
    include_std: bool,
    wtl_mode: str,
    wtl_fontsize: str,
) -> list[dict]:
    schema = metric_schema(task)

    df = deltas.merge(manifest[["dataset_id", "feature_category"]], on="dataset_id", how="inner")
    if df.empty:
        raise ValueError("No overlap between manifest datasets and folds results.")

    required_pairs = {(fam, met) for fam in model_families_in_order for met, _, _ in schema}

    rows = []
    for cat in ["high", "medium", "small"]:
        df_cat = df[df["feature_category"] == cat]
        if df_cat.empty:
            continue

        ok_ds = []
        for did, g in df_cat.groupby("dataset_id"):
            present = set(zip(g["model_family"], g["metric"]))
            if required_pairs.issubset(present):
                ok_ds.append(int(did))

        df_cat = df_cat[df_cat["dataset_id"].isin(ok_ds)]
        if df_cat.empty:
            continue

        n_ds = int(df_cat["dataset_id"].nunique())

        for fam in model_families_in_order:
            sub = df_cat[df_cat["model_family"] == fam]
            metric_cells = {}
            for met, _, direction in schema:
                vals = sub[sub["metric"] == met]["delta"]
                stat = fmt_stat(vals, digits=digits, include_std=include_std)
                wtl = wtl_counts_tuple(vals, direction, eps=tie_eps)

                if wtl_mode == "dash":
                    metric_cells[met] = stat + wtl_inline_dash(wtl, fontsize_cmd=wtl_fontsize)
                elif wtl_mode == "label":
                    metric_cells[met] = stat + wtl_inline_label(wtl, fontsize_cmd=wtl_fontsize)
                else:
                    metric_cells[met] = stat

            rows.append(
                {
                    "feature_category": cat,
                    "category_label": category_label(cat),
                    "n": n_ds,
                    "model_family": fam,
                    **metric_cells,
                }
            )
    return rows


def latex_table_multirow(
    rows: list[dict],
    task: str,
    caption: str,
    label: str,
    wtl_mode: str,
) -> str:
    schema = metric_schema(task)

    metric_headers = []
    for _, name, direction in schema:
        arrow = r"$\uparrow$" if direction == "max" else r"$\downarrow$"
        if wtl_mode == "dash":
            metric_headers.append(r"\shortstack[c]{" + f"{name} {arrow}" + r"\\{\scriptsize [W--T--L]}}" )
        elif wtl_mode == "label":
            metric_headers.append(r"\shortstack[c]{" + f"{name} {arrow}" + r"\\{\scriptsize (W/T/L)}}" )
        else:
            metric_headers.append(f"{name} {arrow}")

    order_cat = {"high": 0, "medium": 1, "small": 2}
    fam_order = {}
    i = 0
    for r in rows:
        if r["model_family"] not in fam_order:
            fam_order[r["model_family"]] = i
            i += 1
    rows_sorted = sorted(rows, key=lambda r: (order_cat.get(r["feature_category"], 99), fam_order.get(r["model_family"], 99)))

    grouped: dict[str, list[dict]] = {}
    for r in rows_sorted:
        grouped.setdefault(r["feature_category"], []).append(r)

    col_format = "ccc" + ("c" * len(schema))

    lines = []
    lines.append(r"\begin{table}")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{5pt}")
    lines.append(r"\caption{" + caption + "}")
    lines.append(r"\label{" + label + "}")
    #lines.append(r"\resizebox{\linewidth}{!}{%")
    lines.append(r"\begin{tabular}{" + col_format + r"}")
    lines.append(r"\toprule")

    header = ["Regime", r"$|\mathcal{D}|$", "Model"] + metric_headers
    lines.append(" & ".join(header) + r" \\")
    lines.append(r"\midrule")

    for cat in ["high", "medium", "small"]:
        if cat not in grouped:
            continue
        rs = grouped[cat]
        k = len(rs)
        cat_cell = r"\multirow{" + str(k) + r"}{*}{" + rs[0]["category_label"] + r"}"
        n_cell = r"\multirow{" + str(k) + r"}{*}{" + str(rs[0]["n"]) + r"}"
        for j, r in enumerate(rs):
            model_cell = r["model_family"]
            metric_cells = [r[met] for met, _, _ in schema]
            if j == 0:
                row_cells = [cat_cell, n_cell, model_cell] + metric_cells
            else:
                row_cells = ["", "", model_cell] + metric_cells
            lines.append(" & ".join(row_cells) + r" \\")
        lines.append(r"\midrule")

    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    else:
        lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    #lines.append(r"}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds-clf", type=Path, required=True)
    ap.add_argument("--folds-reg", type=Path, required=True)
    ap.add_argument("--manifest-clf", type=Path, required=True)
    ap.add_argument("--manifest-reg", type=Path, required=True)
    ap.add_argument("--out-clf-tex", type=Path, default=Path("results/tables/openml_delta_classification.tex"))
    ap.add_argument("--out-reg-tex", type=Path, default=Path("results/tables/openml_delta_regression.tex"))
    ap.add_argument("--digits", type=int, default=3)
    ap.add_argument("--tie-eps", type=float, default=1e-6)
    ap.add_argument("--include-std", action="store_true", help="If set, report mean ± std (default: mean only).")

    ap.add_argument(
        "--wtl-mode",
        type=str,
        default="dash",
        choices=["none", "dash", "label"],
        help="How to show wins/ties/losses inline: none, dash ([W--T--L] in header, values as [w--t--l]), or label ([W/T/L=...]).",
    )
    ap.add_argument(
        "--wtl-fontsize",
        type=str,
        default=r"\scriptsize",
        help=r"LaTeX font size command used for the inline W/T/L (e.g., \\tiny, \\scriptsize).",
    )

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

    # --- Classification
    folds_clf = read_folds(args.folds_clf)
    folds_clf = folds_clf[folds_clf["task"] == "classification"]
    manifest_clf = read_manifest(args.manifest_clf)

    means_clf = mean_over_folds(folds_clf)
    deltas_clf = compute_deltas(means_clf, pairs_clf)

    rows_clf = build_rows_by_category(
        deltas=deltas_clf,
        manifest=manifest_clf,
        task="classification",
        model_families_in_order=[p[0] for p in pairs_clf],
        digits=args.digits,
        tie_eps=args.tie_eps,
        include_std=args.include_std,
        wtl_mode=args.wtl_mode,
        wtl_fontsize=args.wtl_fontsize,
    )

    cap_clf = (
        r"Classification: $\Delta$ between each VLinear model and its baseline, "
        "aggregated over datasets within each feature regime. "
        " $\Delta$ is computed from outer-fold mean scores; brackets report win–tie–loss counts across datasets."
    )

    tex_clf = latex_table_multirow(rows_clf, "classification", cap_clf, "tab:openml-delta-clf", args.wtl_mode)
    args.out_clf_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_clf_tex.write_text(tex_clf, encoding="utf-8")

    # --- Regression
    folds_reg = read_folds(args.folds_reg)
    folds_reg = folds_reg[folds_reg["task"] == "regression"]
    manifest_reg = read_manifest(args.manifest_reg)

    means_reg = mean_over_folds(folds_reg)
    deltas_reg = compute_deltas(means_reg, pairs_reg)

    rows_reg = build_rows_by_category(
        deltas=deltas_reg,
        manifest=manifest_reg,
        task="regression",
        model_families_in_order=[p[0] for p in pairs_reg],
        digits=args.digits,
        tie_eps=args.tie_eps,
        include_std=args.include_std,
        wtl_mode=args.wtl_mode,
        wtl_fontsize=args.wtl_fontsize,
    )

    cap_reg = (
            r"Regression: $\Delta$ between each VLinear model and its baseline, "
            "aggregated over datasets within each feature regime. "
            " $\Delta$ is computed from outer-fold mean scores; brackets report win–tie–loss counts across datasets."
    )
    tex_reg = latex_table_multirow(rows_reg, "regression", cap_reg, "tab:openml-delta-reg", args.wtl_mode)
    args.out_reg_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_reg_tex.write_text(tex_reg, encoding="utf-8")


if __name__ == "__main__":
    main()
