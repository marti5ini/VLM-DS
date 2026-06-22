from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline


from experiments.exp_utils import (
    predict_proba_like,
    expected_calibration_error,
    primary_metric,
    build_preprocessor,
    TaskType
)

from vlinear_models import VLinearRegression, VLogisticRegression, VRidgeClassifier


logger = logging.getLogger("predictive_performance")


def setup_logging(verbose: int) -> None:
    level = logging.WARNING if verbose <= 0 else (logging.INFO if verbose == 1 else logging.DEBUG)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------
# Model specs + grids
# ---------------------------

@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    param_grid: Optional[List[Dict[str, Any]]]

"""def make_model_specs(task: TaskType) -> Tuple[List[ModelSpec], List[str], List[str]]:
    MAX_ITER = 5000
    TOL = 1e-6

    if task == "regression":
        alphas_ridge = np.logspace(-4, 4, 7)
        alphas_en = np.logspace(-4, 2, 7)
        l1s = [0.2, 0.8]

        classical = ["LinearRegression", "RidgeRegression", "ElasticNetRegression"]
        vlinear = ["VLinearRegression", "VRidgeRegression", "VElasticNetRegression"]

        models: List[ModelSpec] = [
            # -------- baselines (fixed family) --------
            ModelSpec("LinearRegression", LinearRegression(), None),
            ModelSpec("RidgeRegression", Ridge(random_state=0), [{"model__alpha": alphas_ridge}]),
            ModelSpec(
                "ElasticNetRegression",
                ElasticNet(max_iter=MAX_ITER, tol=TOL, random_state=0),
                [{"model__alpha": alphas_en, "model__l1_ratio": l1s}],
            ),

            # OLS counterpart: no penalty
            ModelSpec(
                "VLinearRegression",
                VLinearRegression(fit_intercept=True, max_iter=MAX_ITER, tol=TOL),
                [{
                    "model__penalty": [None],
                    "model__profiled": [False, True],
                    "model__v_strength": [0.5, 1.0, 2.0],
                }],
            ),

            # Ridge counterpart: L2 with same alpha grid
            ModelSpec(
                "VRidgeRegression",
                VLinearRegression(fit_intercept=True, max_iter=MAX_ITER, tol=TOL),
                [{
                    "model__penalty": ["l2"],
                    "model__alpha": alphas_ridge,
                    "model__v_strength": [0.5, 1.0, 2.0],
                }],
            ),

            # ElasticNet counterpart: EN with same alpha + l1_ratio grids
            ModelSpec(
                "VElasticNetRegression",
                VLinearRegression(fit_intercept=True, max_iter=MAX_ITER, tol=TOL),
                [{
                    "model__penalty": ["elasticnet"],
                    "model__alpha": alphas_en,
                    "model__l1_ratio": l1s,
                    "model__v_strength": [0.5, 1.0, 2.0],
                }],
            ),
        ]
        return models, classical, vlinear

    # ---------------- classification ----------------
    Cs = np.logspace(-3, 3, 5)
    alphas_rc = np.logspace(-4, 4, 5)

    classical = ["LogisticRegression", "RidgeClassifier"]
    vlinear = ["VLogisticRegression", "VRidgeClassifier"]

    models = [
        ModelSpec(
            "LogisticRegression",
            LogisticRegression(
                max_iter=MAX_ITER,
                tol=TOL,
                solver="saga",
                l1_ratio=0,
            ),
            [{"model__C": Cs}],
        ),

        # RidgeClassifier ↔ VRidgeClassifier (same alpha grid)
        ModelSpec(
            "RidgeClassifier",
            RidgeClassifier(),
            [{"model__alpha": alphas_rc}],
        ),

        # V counterparts: same C/alpha grids + v_strength
        ModelSpec(
            "VLogisticRegression",
            VLogisticRegression(max_iter=MAX_ITER, tol=TOL, v_strength=1.0),
            [{"model__C": Cs, "model__v_strength": [0.5, 1.0, 2.0]}],
        ),
        ModelSpec(
            "VRidgeClassifier",
            VRidgeClassifier(v_strength=1.0),
            [{"model__alpha": alphas_rc, "model__v_strength": [0.5, 1.0, 2.0]}],
        ),
    ]
    return models, classical, vlinear"""

def make_model_specs(task: TaskType) -> Tuple[List[ModelSpec], List[str], List[str]]:
    if task == "regression":
        alphas_ridge = np.logspace(-4, 4, 5)

        # Baselines
        models = [
            ModelSpec("LinearRegression", LinearRegression(), None),
            ModelSpec("Ridge", Ridge(random_state=0), [{"model__alpha": alphas_ridge}]),
            ModelSpec(
                "ElasticNet",
                ElasticNet(max_iter=1000, random_state=0),
                [{"model__alpha": np.logspace(-4, 4, 7),
                  "model__l1_ratio": [0.2, 0.8]}],
            ),

            # VLinear variants (family fixed for one-to-one comparisons)
            ModelSpec(
                "VLinearRegression",  # matches LinearRegression (no penalty)
                VLinearRegression(fit_intercept=True, max_iter=1000, tol=1e-4),
                [
                    {
                        "model__penalty": [None],
                        "model__profiled": [True],
                        "model__v_strength": [0.5, 1.0, 2.0],
                    }
                ],
            ),
            ModelSpec(
                "VRidgeRegression",  # matches Ridge (L2)
                VLinearRegression(fit_intercept=True, max_iter=1000, tol=1e-4),
                [
                    {
                        "model__penalty": ["l2"],
                        "model__alpha": alphas_ridge,
                        "model__v_strength": [0.5, 1.0, 2.0],
                    }
                ],
            ),
            ModelSpec(
                "VElasticNetRegression",  # matches ElasticNet (EN)
                VLinearRegression(fit_intercept=True, max_iter=1000, tol=1e-4),
                [
                    {
                        "model__penalty": ["elasticnet"],
                        "model__alpha": np.logspace(-4, 4, 7),   # allineato a ElasticNet baseline
                        "model__l1_ratio": [0.2, 0.8],      # allineato a ElasticNet baseline
                        "model__v_strength": [0.5, 1.0],
                    }
                ],
            ),
        ]

        classical = ["LinearRegression", "Ridge", "ElasticNet"]
        vlinear = ["VLinearRegression", "VRidgeRegression", "VElasticNetRegression"]
        return models, classical, vlinear

    # classification
    Cs = np.logspace(-3, 3, 5)
    models = [
        ModelSpec(
            "LogisticRegression",
            LogisticRegression(max_iter=300, tol=1e-6, solver="lbfgs", l1_ratio=0),
            [
                #{"model__l1_ratio": [0.0, 0.5, 1.0], "model__C": Cs},
                {"model__C": Cs}
            ],
        ),
        ModelSpec(
            "RidgeClassifier",
            RidgeClassifier(),
            [{"model__alpha": np.logspace(-4, 4, 5)}],
        ),
        ModelSpec(
            "VLogisticRegression",
            VLogisticRegression(max_iter=300, tol=1e-6, v_strength=1.0),
            [{"model__C": Cs, "model__v_strength": [0.5, 1.0, 2.0]}],
        ),
        ModelSpec(
            "VRidgeClassifier",
            VRidgeClassifier(v_strength=1.0),
            [{"model__alpha": np.logspace(-4, 4, 5), "model__v_strength": [0.5, 1.0, 2.0]}],
        ),
    ]
    return models, ["LogisticRegression", "RidgeClassifier"], ["VLogisticRegression", "VRidgeClassifier"]

# ---------------------------
# Fit/eval (Nested CV)
# ---------------------------

def _grid_size(param_grid: Optional[List[Dict[str, Any]]]) -> int:
    if not param_grid:
        return 1
    return sum(len(list(ParameterGrid(g))) for g in param_grid)


def _to_jsonable(x: Any) -> Any:
    """Convert numpy/scalar containers into JSON-serializable Python types."""
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x


def _params_to_json(params: Dict[str, Any]) -> str:
    """Stable JSON encoding for parameter dicts (useful for grouping / modes)."""
    return json.dumps(_to_jsonable(params), sort_keys=True)

def fit_best_model(
    X_train: Any,
    y_train: np.ndarray,
    spec: ModelSpec,
    task: TaskType,
    inner_cv,
    n_jobs: int,
    verbose: int,
) -> Tuple[Pipeline, Dict[str, Any], float]:
    pre = build_preprocessor(X_train)
    pipe = Pipeline([("preprocess", pre), ("model", clone(spec.estimator))])

    if spec.param_grid:
        t0 = time.perf_counter()
        if verbose >= 2:
            logger.info(f"    [GridSearch] {spec.name}: { _grid_size(spec.param_grid) } configs, inner_cv={inner_cv.get_n_splits()}")

        gs = GridSearchCV(
            pipe,
            spec.param_grid,
            scoring=primary_metric(task),
            refit=True,
            cv=inner_cv,
            n_jobs=n_jobs,
            error_score="raise",
        )
        gs.fit(X_train, y_train)

        if verbose >= 2:
            dt = time.perf_counter() - t0
            logger.info(f"    [Done] {spec.name}: best_score={gs.best_score_:.4f} time={dt:.1f}s best_params={gs.best_params_}")

        return gs.best_estimator_, gs.best_params_, float(gs.best_score_)

    t0 = time.perf_counter()
    if verbose >= 3:
        logger.debug(f"    [Fit] {spec.name} (no grid)")
    pipe.fit(X_train, y_train)
    if verbose >= 3:
        logger.debug(f"    [Done] {spec.name} time={(time.perf_counter() - t0):.1f}s")
    return pipe, {}, float('nan')

def _safe_scale_std(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=float).reshape(-1)
    s = float(np.std(y, ddof=1))
    if (not np.isfinite(s)) or s <= 1e-12:
        return 1.0
    return s

def evaluate(est: Pipeline, X_test: Any, y_test: np.ndarray, task: TaskType, y_scale: float | None = None) -> Dict[str, float]:
    if task == "regression":
        y_pred = np.asarray(est.predict(X_test), dtype=float)
        rmse = float(math.sqrt(mean_squared_error(y_test, y_pred)))
        scale = float(y_scale) if (y_scale is not None) else _safe_scale_std(y_test)
        return {
            "r2": float(r2_score(y_test, y_pred)),
            "rmse": rmse / max(scale, 1e-12),
        }

    y_pred = np.asarray(est.predict(X_test))
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))

    proba = predict_proba_like(est, X_test)
    ll = float(log_loss(y_test, proba))
    ece = float(expected_calibration_error(proba, y_test))
    return {"accuracy": acc, "macro_f1": f1, "log_loss": ll, "ece": ece}

def evaluate_timed(
    est: Pipeline,
    X_test: Any,
    y_test: np.ndarray,
    task: TaskType,
    *,
    y_scale: float | None = None,
) -> tuple[Dict[str, float], Dict[str, float]]:
    timings: Dict[str, float] = {}

    if task == "regression":
        t0 = time.perf_counter()
        y_pred = np.asarray(est.predict(X_test), dtype=float)
        timings["predict_seconds"] = float(time.perf_counter() - t0)

        rmse_raw = float(math.sqrt(mean_squared_error(y_test, y_pred)))
        scale = float(y_scale) if (y_scale is not None) else _safe_scale_std(y_test)
        metrics = {
            "r2": float(r2_score(y_test, y_pred)),
            "rmse": rmse_raw / max(scale, 1e-12),  # nRMSE
        }
        return metrics, timings

    # classification
    t0 = time.perf_counter()
    y_pred = np.asarray(est.predict(X_test))
    timings["predict_seconds"] = float(time.perf_counter() - t0)

    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="macro"))

    t1 = time.perf_counter()
    proba = predict_proba_like(est, X_test)
    timings["predict_proba_seconds"] = float(time.perf_counter() - t1)

    ll = float(log_loss(y_test, proba))
    ece = float(expected_calibration_error(proba, y_test))
    return {"accuracy": acc, "macro_f1": f1, "log_loss": ll, "ece": ece}, timings

def _run_core(
    *,
    X: Any,
    y: np.ndarray,
    dataset_name: str,
    task: TaskType,
    seed: int,
    outer_folds: int,
    inner_folds: int,
    n_jobs: int,
    noninferiority_delta: float,
    verbose: int,
    collect_runtime: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    models, classical_names, vlinear_names = make_model_specs(task)

    if task == "classification":
        outer_cv = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
        inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed + 1)
    else:
        outer_cv = KFold(n_splits=outer_folds, shuffle=True, random_state=seed)
        inner_cv = KFold(n_splits=inner_folds, shuffle=True, random_state=seed + 1)

    if verbose >= 1:
        n = X.shape[0]
        d = X.shape[1] if not isinstance(X, pd.DataFrame) else X.shape[1]
        logger.info(f"[Dataset] {dataset_name} task={task} n={n} d={d} outer={outer_folds} inner={inner_folds} models={len(models)}")

    metric_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    for fold, (tr, te) in enumerate(outer_cv.split(X, y)):
        if verbose >= 1:
            logger.info(f"  [Outer fold {fold+1}/{outer_folds}] train={len(tr)} test={len(te)}")

        X_tr = X.iloc[tr] if isinstance(X, pd.DataFrame) else X[tr]
        X_te = X.iloc[te] if isinstance(X, pd.DataFrame) else X[te]
        y_tr = np.asarray(y)[tr]
        y_te = np.asarray(y)[te]

        # nRMSE scaling factor (outer TRAIN fold only)
        y_scale = _safe_scale_std(y_tr) if task == "regression" else None

        n_train = int(len(tr))
        n_test = int(len(te))
        d = int(X_tr.shape[1] if not isinstance(X_tr, pd.DataFrame) else X_tr.shape[1])

        for spec in models:
            # --- fit timing (include nested CV / GridSearch if present)
            t_fit0 = time.perf_counter()
            est, best_params, best_score = fit_best_model(X_tr, y_tr, spec, task, inner_cv, n_jobs, verbose)
            fit_seconds = float(time.perf_counter() - t_fit0)

            if collect_runtime:
                runtime_rows.append({
                    "dataset": dataset_name,
                    "task": task,
                    "model": spec.name,
                    "fold": int(fold),
                    "phase": "fit",
                    "seconds": fit_seconds,
                    "n_train": n_train,
                    "n_test": n_test,
                    "d": d,
                    "grid_size": int(_grid_size(spec.param_grid)),
                    "y_scale": float(y_scale) if y_scale is not None else float("nan"),
                })

            # --- predict timing + metrics
            mets, tdict = evaluate_timed(est, X_te, y_te, task, y_scale=y_scale)

            if collect_runtime:
                runtime_rows.append({
                    "dataset": dataset_name,
                    "task": task,
                    "model": spec.name,
                    "fold": int(fold),
                    "phase": "predict",
                    "seconds": float(tdict.get("predict_seconds", float("nan"))),
                    "n_train": n_train,
                    "n_test": n_test,
                    "d": d,
                    "grid_size": int(_grid_size(spec.param_grid)),
                    "y_scale": float(y_scale) if y_scale is not None else float("nan"),
                })

                if task == "classification" and "predict_proba_seconds" in tdict:
                    runtime_rows.append({
                        "dataset": dataset_name,
                        "task": task,
                        "model": spec.name,
                        "fold": int(fold),
                        "phase": "predict_proba",
                        "seconds": float(tdict["predict_proba_seconds"]),
                        "n_train": n_train,
                        "n_test": n_test,
                        "d": d,
                        "grid_size": int(_grid_size(spec.param_grid)),
                        "y_scale": float("nan"),
                    })

            for m, v in mets.items():
                metric_rows.append({
                    "dataset": dataset_name,
                    "task": task,
                    "model": spec.name,
                    "fold": fold,
                    "best_params": _params_to_json(best_params),
                    "best_score": float(best_score),
                    "metric": m,
                    "value": float(v),
                })

    folds_df = pd.DataFrame(metric_rows)
    runtime_df = pd.DataFrame(runtime_rows)

    return folds_df, runtime_df


def run(
    *,
    X: Any,
    y: np.ndarray,
    dataset_name: str,
    task: TaskType,
    seed: int,
    outer_folds: int,
    inner_folds: int,
    n_jobs: int,
    noninferiority_delta: float,
    verbose: int,
):
    folds_df, _ = _run_core(
        X=X, y=y, dataset_name=dataset_name, task=task, seed=seed,
        outer_folds=outer_folds, inner_folds=inner_folds, n_jobs=n_jobs,
        noninferiority_delta=noninferiority_delta, verbose=verbose,
        collect_runtime=False,
    )
    return folds_df


def run_with_runtime(
    *,
    X: Any,
    y: np.ndarray,
    dataset_name: str,
    task: TaskType,
    seed: int,
    outer_folds: int,
    inner_folds: int,
    n_jobs: int,
    noninferiority_delta: float,
    verbose: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return _run_core(
        X=X, y=y, dataset_name=dataset_name, task=task, seed=seed,
        outer_folds=outer_folds, inner_folds=inner_folds, n_jobs=n_jobs,
        noninferiority_delta=noninferiority_delta, verbose=verbose,
        collect_runtime=True,
    )

def _append_csv(df: pd.DataFrame, path: Path) -> None:
    """Append rows to CSV, writing header only if file doesn't exist."""
    if df is None or df.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=write_header, index=False)


def _completed_datasets(path: Path) -> set[str]:
    """Return dataset names already present in an existing fold-level CSV."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    try:
        prev = pd.read_csv(path, usecols=["dataset"])
        return set(prev["dataset"].astype(str).unique().tolist())
    except Exception:
        return set()


