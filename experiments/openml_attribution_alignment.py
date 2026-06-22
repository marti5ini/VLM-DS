from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import time

from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, Ridge, RidgeClassifier
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.svm import SVC, SVR
from sklearn.neural_network import MLPClassifier, MLPRegressor

from vlinear_models import VLinearRegression, VLogisticRegression, VRidgeClassifier


try:
    from experiments.exp_utils import (
        load_openml_for_task,
        build_preprocessor,
        parse_float_list,
        to_dense,
        clean_best_params,
        safe_corr,
    )  # type: ignore
except Exception as e:  # pragma: no cover
    raise ImportError(
        "Could not import experiments.exp_utils. Run this script from the repo root/env "
        "used for openml_performance."
    ) from e


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# -----------------------------------------------------------------------------
# Model specs aligned with predictive_performance.py
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator



def make_model_specs(task: str) -> List[ModelSpec]:
    task = str(task).lower()
    if task == "regression":
        return [
            ModelSpec("LinearRegression", LinearRegression()),
            ModelSpec("Ridge", Ridge(random_state=0)),
            ModelSpec("ElasticNet", ElasticNet(max_iter=1000, random_state=0)),
            ModelSpec("VLinearRegression", VLinearRegression(fit_intercept=True, max_iter=1000, tol=1e-4)),
            ModelSpec("VRidgeRegression", VLinearRegression(fit_intercept=True, max_iter=1000, tol=1e-4)),
            ModelSpec("VElasticNetRegression", VLinearRegression(fit_intercept=True, max_iter=1000, tol=1e-4)),
        ]
    if task == "classification":
        return [
            ModelSpec("LogisticRegression", LogisticRegression(max_iter=300, solver="saga")),
            ModelSpec("RidgeClassifier", RidgeClassifier()),
            ModelSpec("VLogisticRegression", VLogisticRegression(max_iter=300, tol=1e-6, v_strength=1.0)),
            ModelSpec("VRidgeClassifier", VRidgeClassifier(v_strength=1.0)),
        ]
    raise ValueError(f"Unknown task: {task}")


# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------

def build_outer_cv(task: str, outer_folds: int, seed: int):
    if task == "classification":
        return StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    return KFold(n_splits=outer_folds, shuffle=True, random_state=seed)


# -----------------------------------------------------------------------------
# Local explanations on transformed space
# -----------------------------------------------------------------------------



def standard_regression_contrib(est: BaseEstimator, Xt: np.ndarray, Xt_bg: np.ndarray) -> np.ndarray:
    coef = np.asarray(est.coef_, dtype=float).reshape(-1)
    raw = Xt * coef.reshape(1, -1)
    raw_bg = Xt_bg * coef.reshape(1, -1)
    return raw - raw_bg.mean(axis=0, keepdims=True)



def v_regression_contrib(est: VLinearRegression, Xt: np.ndarray, Xt_bg: np.ndarray) -> np.ndarray:
    raw = np.asarray(est.local_explanation(Xt, centered=False), dtype=float)
    raw_bg = np.asarray(est.local_explanation(Xt_bg, centered=False), dtype=float)
    return raw - raw_bg.mean(axis=0, keepdims=True)



def standard_classifier_tensor(
    est: BaseEstimator, Xt: np.ndarray, Xt_bg: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    Xt = np.asarray(Xt, dtype=float)
    Xt_bg = np.asarray(Xt_bg, dtype=float)

    classes = np.asarray(est.classes_)
    coef = np.asarray(est.coef_, dtype=float)

    if coef.ndim == 1:
        if classes.size == 2:
            coef = np.vstack([-coef, coef])
        else:
            coef = coef.reshape(1, -1)

    if coef.ndim == 2 and coef.shape[0] == 1 and classes.size == 2:
        coef = np.vstack([-coef[0], coef[0]])

    raw = Xt[:, None, :] * coef[None, :, :]
    raw_bg = Xt_bg[:, None, :] * coef[None, :, :]
    centered = raw - raw_bg.mean(axis=0, keepdims=True)
    return centered, classes



def v_classifier_tensor(est: BaseEstimator, Xt: np.ndarray, Xt_bg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(est.local_explanation(Xt, centered=False), dtype=float)
    raw_bg = np.asarray(est.local_explanation(Xt_bg, centered=False), dtype=float)
    centered = raw - raw_bg.mean(axis=0, keepdims=True)
    return centered, np.asarray(est.classes_)


# -----------------------------------------------------------------------------
# Random Forest + SHAP proxy GT
# -----------------------------------------------------------------------------



"""def fit_rf_proxy(task: str, seed: int, n_estimators: int, max_depth: Optional[int]):
    if task == "regression":
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=seed,
            n_jobs=-1,
        )
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
        n_jobs=-1,
    )
"""
def fit_oracle_model(
    task: str,
    oracle_model: str,
    seed: int,
    rf_n_estimators: int,
    rf_max_depth: Optional[int],
):
    oracle_model = str(oracle_model).lower()

    if oracle_model == "rf":
        if task == "regression":
            return RandomForestRegressor(
                n_estimators=rf_n_estimators,
                max_depth=rf_max_depth,
                random_state=seed,
                n_jobs=-1,
            )
        return RandomForestClassifier(
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            random_state=seed,
            n_jobs=-1,
        )

    if oracle_model == "svm":
        if task == "regression":
            return SVR(kernel="rbf", C=10.0, gamma="scale")
        return SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,
            random_state=seed,
        )

    if oracle_model == "mlp":
        if task == "regression":
            return MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                alpha=1e-4,
                learning_rate_init=1e-3,
                max_iter=500,
                early_stopping=True,
                random_state=seed,
            )
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=500,
            early_stopping=True,
            random_state=seed,
        )

    raise ValueError(f"Unknown oracle_model={oracle_model}")

def _subsample_rows(X: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if max_rows <= 0 or X.shape[0] <= max_rows:
        return X
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(X.shape[0], size=int(max_rows), replace=False))
    return X[idx]


def oracle_shap_proxy(
    *,
    task: str,
    oracle_model: str,
    oracle: BaseEstimator,
    Xt_train: np.ndarray,
    Xt_test: np.ndarray,
    kernel_background_size: int,
    kernel_nsamples: str,
    kernel_batch_size: int,
    seed: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    import shap

    oracle_model = str(oracle_model).lower()

    if oracle_model == "rf":
        explainer = shap.TreeExplainer(oracle)
        shap_values = explainer.shap_values(Xt_test)
    else:
        X_bg = _subsample_rows(Xt_train, int(kernel_background_size), int(seed))
        predict_fn = oracle.predict if task == "regression" else oracle.predict_proba
        explainer = shap.KernelExplainer(predict_fn, X_bg)

        rows = []
        nsamples = kernel_nsamples if str(kernel_nsamples).lower() == "auto" else int(kernel_nsamples)

        for start in range(0, Xt_test.shape[0], int(kernel_batch_size)):
            end = min(start + int(kernel_batch_size), Xt_test.shape[0])
            rows.append(explainer.shap_values(Xt_test[start:end], nsamples=nsamples))

        if isinstance(rows[0], list):
            shap_values = [np.vstack([r[k] for r in rows]) for k in range(len(rows[0]))]
        else:
            shap_values = np.vstack(rows)

    if task == "regression":
        return shap_to_regression_matrix(shap_values), None

    K = int(len(getattr(oracle, "classes_", [])))
    tensor = shap_to_classification_tensor(
        shap_values,
        p_expected=Xt_test.shape[1],
        K_expected=K,
    )
    pred_class = np.asarray(oracle.predict(Xt_test))
    return tensor, pred_class


def shap_to_regression_matrix(shap_values: Any) -> np.ndarray:
    sv = np.asarray(shap_values, dtype=float)
    if sv.ndim != 2:
        raise ValueError(f"Unexpected regression SHAP shape: {sv.shape}")
    return sv



def shap_to_classification_tensor(shap_values: Any, *, p_expected: int, K_expected: int) -> np.ndarray:
    sv = shap_values

    if isinstance(sv, list):
        arrs = [np.asarray(a, dtype=float) for a in sv]
        return np.stack(arrs, axis=1)

    arr = np.asarray(sv, dtype=float)

    if arr.ndim == 2:
        if K_expected != 2:
            raise ValueError(f"Got 2D SHAP array for multiclass K={K_expected}: shape={arr.shape}")
        if arr.shape[1] != p_expected:
            raise ValueError(f"2D SHAP shape mismatch: expected p={p_expected}, got {arr.shape}")
        return np.stack([-arr, arr], axis=1)

    if arr.ndim != 3:
        raise ValueError(f"Unexpected classification SHAP ndim: {arr.ndim}, shape={arr.shape}")

    if arr.shape[0] > 2 and arr.shape[1] == p_expected and arr.shape[2] == K_expected:
        return np.transpose(arr, (0, 2, 1))

    if arr.shape[0] > 2 and arr.shape[1] == K_expected and arr.shape[2] == p_expected:
        return arr

    if arr.shape[0] == K_expected and arr.shape[1] > 2 and arr.shape[2] == p_expected:
        return np.transpose(arr, (1, 0, 2))

    raise ValueError(
        f"Could not infer SHAP tensor layout. "
        f"shape={arr.shape}, expected p={p_expected}, K={K_expected}"
    )



def rf_shap_proxy(
    *,
    task: str,
    rf_model: BaseEstimator,
    Xt_train: np.ndarray,
    Xt_test: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    import shap

    _ = Xt_train  # kept in signature for compatibility / future use
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(Xt_test)

    if task == "regression":
        return shap_to_regression_matrix(shap_values), None

    K = int(len(getattr(rf_model, "classes_", [])))
    tensor = shap_to_classification_tensor(shap_values, p_expected=Xt_test.shape[1], K_expected=K)
    pred_class = np.asarray(rf_model.predict(Xt_test))
    return tensor, pred_class


# -----------------------------------------------------------------------------
# Feature selection masks
# -----------------------------------------------------------------------------



def epsilon_mask(gt_vec: np.ndarray, eps: float, mode: str) -> np.ndarray:
    g = np.abs(np.asarray(gt_vec, dtype=float))
    if mode == "absolute":
        return g <= float(eps)

    if mode == "relative_maxabs":
        denom = np.max(g)
        if not np.isfinite(denom) or denom <= 1e-12:
            return np.ones_like(g, dtype=bool)
        return (g / denom) <= float(eps)

    if mode == "relative_range":
        gmin = np.min(g)
        grng = np.max(g) - gmin
        if not np.isfinite(grng) or grng <= 1e-12:
            return np.ones_like(g, dtype=bool)
        return ((g - gmin) / grng) <= float(eps)

    raise ValueError(f"Unknown eps mode: {mode}")



def centrality_mask(x_vec: np.ndarray, *, tau: float, eps: float) -> np.ndarray:
    """
    Mask 'near-zero' features using centrality A = exp(-|x|/tau).

    We interpret eps in [0,1] so that:
      eps=1.0 => include ALL features  (threshold t = 0)
      eps=0.0 => include ONLY exact zeros (threshold t = 1)

    i.e., t = 1 - eps, mask = (A >= t).
    """
    x = np.asarray(x_vec, dtype=float).ravel()
    tau = float(tau)
    if (not np.isfinite(tau)) or tau <= 1e-12:
        tau = 1.0

    A = np.exp(-np.abs(x) / tau)
    t = 1.0 - float(eps)
    t = float(np.clip(t, 0.0, 1.0))
    return A >= t


# -----------------------------------------------------------------------------
# Evaluation core: pooled correlation only
# -----------------------------------------------------------------------------



def evaluate_one_model(
    *,
    dataset_name: str,
    fold: int,
    model_name: str,
    gt_test: np.ndarray,
    ex_test: np.ndarray,
    x_test: np.ndarray,
    eps_list: List[float],
    eps_mode: str,
    tau: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for eps in eps_list:
        if eps_mode == "centrality_exp":
            masks = [centrality_mask(x_test[i], tau=tau, eps=eps) for i in range(x_test.shape[0])]
        else:
            masks = [epsilon_mask(gt_test[i], eps, eps_mode) for i in range(gt_test.shape[0])]

        for corr_kind in ("pearson", "spearman", "kendall"):
            pooled_gt: List[np.ndarray] = []
            pooled_ex: List[np.ndarray] = []
            selected_samples = 0

            for i, m in enumerate(masks):
                m = np.asarray(m, dtype=bool)
                if int(m.sum()) < 1:
                    continue
                pooled_gt.append(np.asarray(gt_test[i, m], dtype=float))
                pooled_ex.append(np.asarray(ex_test[i, m], dtype=float))
                selected_samples += 1

            if pooled_gt:
                pooled_gt_all = np.concatenate(pooled_gt)
                pooled_ex_all = np.concatenate(pooled_ex)
                pooled_corr = safe_corr(corr_kind, pooled_gt_all, pooled_ex_all)
                total_selected = int(pooled_gt_all.size)
            else:
                pooled_corr = np.nan
                total_selected = 0

            rows.append(
                {
                    "dataset": dataset_name,
                    "fold": int(fold),
                    "model": model_name,
                    "eps": float(eps),
                    "eps_mode": eps_mode,
                    "corr": corr_kind,
                    "pooled_corr": pooled_corr,
                    "total_selected_entries": total_selected,
                    "selected_samples": int(selected_samples),
                    "tau": float(tau) if eps_mode == "centrality_exp" else np.nan,
                }
            )
    return rows


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------



def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Compare local explanation vectors of linear and v-linear models on OpenML tasks, "
            "using Random Forest + SHAP as proxy GT and reusing saved best_params from openml_performance."
        )
    )
    ap.add_argument("--task", choices=["classification", "regression"], required=True)
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--folds-csv", type=str, required=True)
    ap.add_argument("--out-csv", type=str, required=True)
    ap.add_argument("--out-sample-csv", type=str, default="")
    ap.add_argument("--outer-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps-list", type=str, default="0.05,0.10,0.20,0.30,0.50,0.75,1.0")
    ap.add_argument("--tau", type=float, default=1.0, help="Centrality scale for A=exp(-|x|/tau).")
    ap.add_argument(
        "--eps-mode",
        choices=["relative_maxabs", "relative_range", "absolute", "centrality_exp"],
        default="centrality_exp",
    )
    ap.add_argument("--rf-n-estimators", type=int, default=300)
    ap.add_argument("--rf-max-depth", type=int, default=8)
    ap.add_argument("--max-datasets", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out-runtime-csv", type=str, default="")
    ap.add_argument("--oracle-model", choices=["rf", "svm", "mlp"], default="rf")
    ap.add_argument("--kernel-background-size", type=int, default=50)
    ap.add_argument("--kernel-shap-nsamples", type=str, default="300")
    ap.add_argument("--kernel-batch-size", type=int, default=10)
    args = ap.parse_args()

    if args.out_sample_csv:
        print("[WARN] --out-sample-csv is ignored in this simplified version (pooled_corr only).")

    print(f"[INIT] task={args.task}  folds-csv={args.folds_csv}")

    manifest = pd.read_csv(args.manifest)
    folds_df = pd.read_csv(args.folds_csv)
    eps_list = parse_float_list(args.eps_list)

    specs = {spec.name: spec for spec in make_model_specs(args.task)}
    wanted_models = list(specs.keys())

    fold_params = (
        folds_df[folds_df["model"].isin(wanted_models)]
        [["dataset", "fold", "model", "best_params", "openml_task_id", "openml_dataset_id"]]
        .drop_duplicates(subset=["dataset", "fold", "model"])
        .copy()
    )

    manifest = manifest.rename(columns={"task_kind": "task"})
    manifest = manifest[manifest["task"] == args.task].copy()

    if args.max_datasets > 0:
        manifest = manifest.head(int(args.max_datasets)).copy()

    print(f"[INIT] {len(manifest)} datasets to process")

    out_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    for ds_idx, (_, mrow) in enumerate(manifest.iterrows()):
        task_id = int(mrow["task_id"])
        dataset_id = int(mrow["dataset_id"])

        X, y, task_kind, dataset_name = load_openml_for_task(task_id)
        if str(task_kind) != str(args.task):
            continue

        print(f"\n[{ds_idx + 1}/{len(manifest)}] {dataset_name}  (task_id={task_id})")

        X_all = X
        y_all = np.asarray(y)

        outer_cv = build_outer_cv(args.task, int(args.outer_folds), int(args.seed))
        split_iter = outer_cv.split(X_all, y_all) if args.task == "classification" else outer_cv.split(X_all)

        dataset_params = fold_params[fold_params["openml_task_id"] == task_id].copy()
        if dataset_params.empty:
            print(f"  [SKIP] No saved fold params for task_id={task_id}.")
            continue

        for fold, (tr, te) in enumerate(split_iter):
            X_tr = X_all.iloc[tr] if isinstance(X_all, pd.DataFrame) else X_all[tr]
            X_te = X_all.iloc[te] if isinstance(X_all, pd.DataFrame) else X_all[te]
            y_tr = y_all[tr]
            y_te = y_all[te]

            fold_saved = dataset_params[dataset_params["fold"] == fold].copy()
            if fold_saved.empty:
                print(f"  [SKIP] Missing saved params for fold={fold}.")
                continue

            pre = build_preprocessor(X_tr)
            Xt_tr = to_dense(pre.fit_transform(X_tr))
            Xt_te = to_dense(pre.transform(X_te))

            """rf = fit_rf_proxy(
                args.task,
                seed=args.seed + fold,
                n_estimators=args.rf_n_estimators,
                max_depth=args.rf_max_depth,
            )

            t_rf_fit0 = time.perf_counter()
            rf.fit(Xt_tr, y_tr)
            t_rf_fit = time.perf_counter() - t_rf_fit0

            t_gt0 = time.perf_counter()
            gt_obj, rf_pred_class = rf_shap_proxy(task=args.task, rf_model=rf, Xt_train=Xt_tr, Xt_test=Xt_te)
            t_gt = time.perf_counter() - t_gt0
"""
            oracle = fit_oracle_model(
                args.task,
                oracle_model=args.oracle_model,
                seed=args.seed + fold,
                rf_n_estimators=args.rf_n_estimators,
                rf_max_depth=args.rf_max_depth,
            )

            t_oracle_fit0 = time.perf_counter()
            oracle.fit(Xt_tr, y_tr)
            t_oracle_fit = time.perf_counter() - t_oracle_fit0

            t_gt0 = time.perf_counter()
            gt_obj, oracle_pred_class = oracle_shap_proxy(
                task=args.task,
                oracle_model=args.oracle_model,
                oracle=oracle,
                Xt_train=Xt_tr,
                Xt_test=Xt_te,
                kernel_background_size=args.kernel_background_size,
                kernel_nsamples=args.kernel_shap_nsamples,
                kernel_batch_size=args.kernel_batch_size,
                seed=args.seed + fold,
            )
            t_gt = time.perf_counter() - t_gt0

            """if args.task == "regression":
                gt_test = np.asarray(gt_obj, dtype=float)
            else:
                gt_tensor = np.asarray(gt_obj, dtype=float)
                rf_classes = np.asarray(rf.classes_)
                rf_pred_idx = np.array([int(np.where(rf_classes == c)[0][0]) for c in rf_pred_class], dtype=int)
                gt_test = gt_tensor[np.arange(gt_tensor.shape[0]), rf_pred_idx, :]"""

            if args.task == "regression":
                gt_test = np.asarray(gt_obj, dtype=float)
            else:
                gt_tensor = np.asarray(gt_obj, dtype=float)
                oracle_classes = np.asarray(oracle.classes_)
                oracle_pred_idx = np.array(
                    [int(np.where(oracle_classes == c)[0][0]) for c in oracle_pred_class],
                    dtype=int,
                )
                gt_test = gt_tensor[np.arange(gt_tensor.shape[0]), oracle_pred_idx, :]

            models_in_fold = fold_saved["model"].tolist()
            print(f"  fold={fold}  models={models_in_fold}")

            for model_name in wanted_models:
                row = fold_saved[fold_saved["model"] == model_name]
                if row.empty:
                    continue
                best_params_json = str(row.iloc[0]["best_params"])
                spec = specs[model_name]

                est = clone(spec.estimator)
                params = clean_best_params(best_params_json)
                if params:
                    est.set_params(**params)

                t_fit0 = time.perf_counter()
                est.fit(Xt_tr, y_tr)
                t_fit = time.perf_counter() - t_fit0

                t_expl0 = time.perf_counter()
                if args.task == "regression":
                    if model_name.startswith("V"):
                        ex_test = v_regression_contrib(est, Xt_te, Xt_tr)
                    else:
                        ex_test = standard_regression_contrib(est, Xt_te, Xt_tr)
                else:
                    if model_name.startswith("V"):
                        ex_tensor, classes = v_classifier_tensor(est, Xt_te, Xt_tr)
                    else:
                        ex_tensor, classes = standard_classifier_tensor(est, Xt_te, Xt_tr)

                    class_to_idx = {c: i for i, c in enumerate(classes)}
                    #chosen_idx = np.array([class_to_idx[c] for c in rf_pred_class], dtype=int)
                    chosen_idx = np.array([class_to_idx[c] for c in oracle_pred_class], dtype=int)
                    ex_test = ex_tensor[np.arange(ex_tensor.shape[0]), chosen_idx, :]
                t_expl = time.perf_counter() - t_expl0

                t_eval0 = time.perf_counter()
                model_rows = evaluate_one_model(
                    dataset_name=dataset_name,
                    fold=fold,
                    model_name=model_name,
                    gt_test=gt_test,
                    ex_test=ex_test,
                    x_test=Xt_te,
                    eps_list=eps_list,
                    eps_mode=args.eps_mode,
                    tau=float(args.tau),
                )
                t_eval = time.perf_counter() - t_eval0

                for r in model_rows:
                    r["task"] = args.task
                    r["openml_task_id"] = task_id
                    r["openml_dataset_id"] = dataset_id
                    r["n_test"] = int(len(te))
                    r["n_features_transformed"] = int(Xt_te.shape[1])
                    r["t_fit_s"] = float(t_fit)
                    r["t_explain_s"] = float(t_expl)
                    r["t_eval_s"] = float(t_eval)
                    r["oracle_model"] = str(args.oracle_model)
                    r["shap_backend"] = "tree" if args.oracle_model == "rf" else "kernel"

                out_rows.extend(model_rows)

                runtime_rows.append(
                    {
                        "dataset": dataset_name,
                        "task": args.task,
                        "openml_task_id": task_id,
                        "openml_dataset_id": dataset_id,
                        "fold": int(fold),
                        "model": model_name,
                        "n_test": int(len(te)),
                        "n_features_transformed": int(Xt_te.shape[1]),
                        "eps_mode": args.eps_mode,
                        "n_eps": int(len(eps_list)),
                        "t_fit_s": float(t_fit),
                        "t_explain_s": float(t_expl),
                        "t_eval_s": float(t_eval),
                        #"t_rf_fit_s": float(t_rf_fit),
                        #"t_gt_shap_s": float(t_gt),
                        "oracle_model": str(args.oracle_model),
                        "shap_backend": "tree" if args.oracle_model == "rf" else "kernel",
                        "t_oracle_fit_s": float(t_oracle_fit),
                        "t_gt_shap_s": float(t_gt),
                    }
                )

    out_df = pd.DataFrame(out_rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(f"\n[DONE] {len(out_rows)} rows -> {out_path}")

    if args.out_runtime_csv:
        rt_df = pd.DataFrame(runtime_rows)
        rt_path = Path(args.out_runtime_csv)
        rt_path.parent.mkdir(parents=True, exist_ok=True)
        rt_df.to_csv(rt_path, index=False)
        print(f"[DONE] runtime -> {rt_path}")


if __name__ == "__main__":
    main()
