import numpy as np
from experiments.exp_utils import TaskType
from typing import Literal, Dict
from utils import ensure_dir
import os
import pandas as pd

DISPLAY_DATASET = {
        "credit_g": "german",
        "synth_vlinear_clf": "synthetic",
        "breast_cancer": "breast cancer",
        "california_housing": "california",
        "synth_vlinear_reg": "synthetic"
    }


def fmt(mean: float, std: float, precision: int = 3) -> str:
    if not np.isfinite(mean):
        return "--"
    if not np.isfinite(std):
        return f"{mean:.{precision}f}"
    return f"{mean:.{precision}f} $\\pm$ {std:.{precision}f}"

def category_label(cat: str) -> str:
    cat = str(cat).strip().lower()
    if cat == "small":
        return r"\texttt{small}"# ($p<10$)"
    if cat == "medium":
        return r"\texttt{medium}"# ($10\leq p\leq 30$)"
    if cat == "high":
        return r"\texttt{high}"# ($p>30$)"
    return cat

def metric_schema(task: str):
    task = str(task).lower()
    if task == "classification":
        return [
            ("accuracy", "Acc.", "max"),
            ("macro_f1", "Macro-F1", "max"),
            ("log_loss", "Log-loss", "min"),
            ("ece", "ECE", "min"),
        ]
    if task == "regression":
        return [
            ("r2", r"$R^2$", "max"),
            ("rmse", "nRMSE", "min"),
        ]
    raise ValueError(f"Unknown task: {task}")

def metric_directions(task: TaskType) -> Dict[str, Literal["max", "min"]]:
    if task == "regression":
        return {"r2": "max", "rmse": "min"}
    return {"accuracy": "max", "macro_f1": "max", "log_loss": "min", "ece": "min"}

def latex_escape(text: str) -> str:
    """Minimal LaTeX escaping for table text."""
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
        .replace("_", " ")  # richiesta: niente underscore nel nome stampato
    )

def dataset_display_name(dataset_id: str) -> str:
    """Pretty dataset name (mapped + cleaned) for tables."""
    return latex_escape(DISPLAY_DATASET.get(dataset_id, dataset_id))

def dataset_tt(dataset_id: str) -> str:
    """Dataset name formatted as \\texttt{...}."""
    return f"\\texttt{{{dataset_display_name(dataset_id)}}}"

def task_sort_key(task: str, classification_first: bool = True) -> int:
    """Sorting helper to group tasks in tables."""
    if classification_first:
        order = {"classification": 0, "regression": 1}
    else:
        order = {"regression": 0, "classification": 1}
    return int(order.get(task, 99))

def save_tex_table(
    df: pd.DataFrame,
    out_path: str,
    caption: str,
    label: str,
    font_size: str = r"\small",
    tabcolsep: str = "3pt",
) -> None:
    """
    Writes a self-contained LaTeX table (booktabs) to out_path.
    """
    ensure_dir(os.path.dirname(out_path))
    body = df.to_latex(index=False, escape=False)
    tex = "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        font_size,
        rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        body,
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
        ""
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(tex)
