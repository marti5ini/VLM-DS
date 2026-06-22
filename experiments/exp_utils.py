import numpy as np
import pandas as pd
import openml
from sklearn.base import BaseEstimator
from typing import Any, Literal
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from pathlib import Path
import json
from pathlib import Path
from typing import Any, Dict, List, Literal

from scipy.stats import kendalltau, pearsonr, spearmanr

TaskType = Literal["regression", "classification"]

def completed_datasets(path: Path) -> set[str]:
    if not path.exists() or path.stat().st_size == 0:
        return set()
    try:
        prev = pd.read_csv(path, usecols=["dataset"])
        return set(prev["dataset"].astype(str).unique().tolist())
    except Exception:
        return set()

def append_csv(df: pd.DataFrame, path: Path) -> None:
    if df is None or df.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not path.exists()) or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=write_header, index=False)

# ---------------------------
# Preprocessing (impute + scale + OHE)
# ---------------------------

def _ohe_dense() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def build_preprocessor(X: Any) -> ColumnTransformer:
    if isinstance(X, pd.DataFrame):
        cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        num_cols = [c for c in X.columns if c not in cat_cols]
    else:
        cat_cols = []
        num_cols = list(range(X.shape[1]))

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", _ohe_dense()),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,  # force dense output (VLinear currently expects dense)
        verbose_feature_names_out=False,
    )



# ---------------------------
# Probability helpers + ECE
# ---------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _softmax(Z: np.ndarray) -> np.ndarray:
    Z = np.asarray(Z, dtype=float)
    Zm = Z - np.max(Z, axis=1, keepdims=True)
    e = np.exp(Zm)
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)


def predict_proba_like(est: BaseEstimator, X: Any) -> np.ndarray:
    """
    If predict_proba exists, use it.
    Else use decision_function -> sigmoid (binary) / softmax (multiclass).
    """
    if hasattr(est, "predict_proba"):
        P = np.asarray(est.predict_proba(X), dtype=float)
        return np.clip(P, 1e-15, 1.0 - 1e-15)

    if hasattr(est, "decision_function"):
        scores = np.asarray(est.decision_function(X), dtype=float)
        if scores.ndim == 1:
            p1 = np.clip(_sigmoid(scores), 1e-15, 1.0 - 1e-15)
            return np.column_stack([1.0 - p1, p1])
        P = np.clip(_softmax(scores), 1e-15, 1.0 - 1e-15)
        return P

    # fallback: hard preds
    yhat = np.asarray(est.predict(X))
    classes = np.unique(yhat)
    P = np.zeros((len(yhat), len(classes)), dtype=float)
    for i, c in enumerate(classes):
        P[:, i] = (yhat == c).astype(float)
    return np.clip(P, 1e-15, 1.0 - 1e-15)


def expected_calibration_error(proba: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """
    Multiclass ECE:
      confidence = max_k p_k
      prediction = argmax_k p_k
    """
    proba = np.asarray(proba, dtype=float)
    y_true = np.asarray(y_true)
    conf = np.max(proba, axis=1)
    pred = np.argmax(proba, axis=1)
    acc = (pred == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 < 1.0:
            m = (conf >= b0) & (conf < b1)
        else:
            m = (conf >= b0) & (conf <= b1)
        if not np.any(m):
            continue
        ece += float(np.abs(acc[m].mean() - conf[m].mean()) * m.mean())
    return float(ece)


def primary_metric(task: TaskType) -> str:
    return "r2" if task == "regression" else "accuracy"

# ---------------------------
# OpenML loading
# ---------------------------
def load_openml_for_task(task_id: int) -> tuple[pd.DataFrame, np.ndarray, TaskType, str]:
    task = openml.tasks.get_task(task_id)
    ttype = str(task.task_type).lower()

    if "classification" in ttype:
        task_kind: TaskType = "classification"
    elif "regression" in ttype:
        task_kind = "regression"
    else:
        raise ValueError(f"Unsupported OpenML task type: {task.task_type}")

    dataset = task.get_dataset()
    X, y, _, _ = dataset.get_data(dataset_format="dataframe", target=task.target_name)

    y = np.asarray(y)

    # classification must be 0..K-1 ints
    if task_kind == "classification":
        le = LabelEncoder()
        y = le.fit_transform(pd.Series(y).astype(str).values)

    dataset_name = f"openml_{dataset.dataset_id}_{dataset.name}"
    return X, y, task_kind, dataset_name


# ---------------------------
# Shared helpers for experiment scripts
# ---------------------------

CorrKind = Literal["pearson", "spearman", "kendall"]


def parse_float_list(text: str) -> List[float]:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("Empty float list.")
    return vals


def to_dense(X: Any) -> np.ndarray:
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=float)


def json_load_params(text: Any) -> Dict[str, Any]:
    if text is None:
        return {}
    if isinstance(text, dict):
        return dict(text)
    s = str(text).strip()
    if s == "" or s == "{}" or s.lower() == "nan":
        return {}
    return json.loads(s)


def strip_model_prefix(params: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in params.items():
        k = str(k)
        if k.startswith("model__"):
            k = k[len("model__"):]
        out[k] = v
    return out


def clean_best_params(text: Any) -> Dict[str, Any]:
    return strip_model_prefix(json_load_params(text))


def safe_corr(kind: CorrKind, x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]

    if x.size < 2:
        return np.nan
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return np.nan

    if kind == "pearson":
        return float(pearsonr(x, y)[0])
    if kind == "spearman":
        return float(spearmanr(x, y)[0])
    if kind == "kendall":
        return float(kendalltau(x, y)[0])

    raise ValueError(f"Unknown correlation kind: {kind}")


def reduce_valid(vals: np.ndarray, how: str = "mean") -> float:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    if how == "mean":
        return float(np.mean(v))
    if how == "median":
        return float(np.median(v))
    raise ValueError(f"Unknown reduction: {how}")


def ensure_parent_dir(path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)