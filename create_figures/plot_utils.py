from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from utils import _MODEL_ACRONYM


def parse_list(text: Optional[str]) -> Optional[List[str]]:
    if text is None:
        return None
    vals = [x.strip() for x in str(text).split(",") if x.strip()]
    return vals or None

LOWER_TO_ACRONYM: Dict[str, str] = {
    "lm": "LM",
    "vlm": "VLM",
    "rr": "RR",
    "vrr": "VRR",
    "en": "EN",
    "ven": "VEN",
    "lr": "LR",
    "vlr": "VLR",
    "rc": "RC",
    "vrc": "VRC",
}

MODEL_SYNONYMS: Dict[str, str] = {
    "VLinearRidge": "VRidgeRegression",
    "VLinearElasticNet": "VElasticNetRegression",
    "VLinearRidgeRegression": "VRidgeRegression",
    "VLinearElasticNetRegression": "VElasticNetRegression",
}

CLF_ORDER: List[str] = ["LR", "VLR", "RC", "VRC"]
REG_ORDER: List[str] = ["LM", "VLM", "RR", "VRR", "EN", "VEN"]


def to_acronym(model_name: str) -> Optional[str]:
    if model_name is None:
        return None

    s = str(model_name).strip()
    if s in CLF_ORDER or s in REG_ORDER:
        return s

    sl = s.lower()
    if sl in LOWER_TO_ACRONYM:
        return LOWER_TO_ACRONYM[sl]

    if s in _MODEL_ACRONYM:
        return _MODEL_ACRONYM[s]

    if s in MODEL_SYNONYMS:
        canon = MODEL_SYNONYMS[s]
        return _MODEL_ACRONYM.get(canon)

    return None


def metric_pretty(name: str) -> str:
    return {
        "spearman": "Spearman",
        "pearson": "Pearson",
        "kendall": "Kendall",
    }.get(str(name).lower(), str(name))


def ensure_parent_dir(path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def to_axfrac(ax: plt.Axes, x: float) -> float:
    xmin, xmax = ax.get_xlim()
    return (x - xmin) / (xmax - xmin)


def infer_plot_order(
    available_models: List[str],
) -> Tuple[List[Optional[str]], int]:
    available = set(available_models)

    clf_models = [m for m in CLF_ORDER if m in available]
    reg_models = [m for m in REG_ORDER if m in available]

    order: List[Optional[str]] = clf_models.copy()
    if clf_models and reg_models:
        order.append(None)
    order.extend(reg_models)

    return order, len(clf_models)


# --------------------------------------------------
# Shared paper palette: baseline vs V-model
# --------------------------------------------------
_COLOR_BASELINE = mpl.colormaps["Accent"].colors[5]
_COLOR_VMODEL = mpl.colormaps["Accent"].colors[4]


def model_color(acr: str) -> Tuple[float, float, float]:
    return _COLOR_VMODEL if str(acr).startswith("V") else _COLOR_BASELINE