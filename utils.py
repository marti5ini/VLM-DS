import os

# -----------------------------
# Config: metric names + directions
# -----------------------------
METRIC_ALIASES = {
    "accuracy": ["accuracy", "acc"],
    "macro_f1": ["macro_f1", "f1_macro", "macro-f1", "macro_f1_score"],
    "r2": ["r2", "r_squared", "r2_score"],
    "rmse": ["rmse", "root_mean_squared_error"],
}

HIGHER_BETTER = {"accuracy": True, "macro_f1": True, "r2": True, "rmse": False}

# -----------------------------
# Paper model naming (single source of truth)
# -----------------------------
_MODEL_ACRONYM = {
    # Classification
    "LogisticRegression": "LR",
    "RidgeClassifier": "RC",
    "VLogisticRegression": "VLR",
    "VRidgeClassifier": "VRC",
    # Regression
    "LinearRegression": "LM",
    "Ridge": "RR",
    "ElasticNet": "EN",
    "VLinearRegression": "VLM",
    "VRidgeRegression": "VRR",
    "VElasticNetRegression": "VEN",
}

def model_acronym(model_name: str) -> str:
    return _MODEL_ACRONYM.get(str(model_name), str(model_name))

def model_label(model_name: str, *, latex: bool = False) -> str:
    a = model_acronym(model_name)
    if not latex:
        return a
    return r"\textsc{" + a + "}"

# Backward-compatible mapping
MODEL_PRETTY = {k: model_label(k, latex=False) for k in _MODEL_ACRONYM.keys()}

def feature_category(p: int) -> str:
    if p <= 10:
        return "small"
    elif 10 < p <= 30:
        return "medium"
    else:
        return "high"

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
