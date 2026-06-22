#!/usr/bin/env python3
# synthetic_explanation_alignment.py
#
# Explanation correctness on synthetic datasets using:
#   - the SAVED train/test split stored in each dataset metadata
#   - best hyperparameters loaded from params_csv
#
# This version computes LOCAL explanation alignment:
#   - PER FEATURE across SAMPLES
#   - under a near-zero mask controlled by alpha
#
# For each dataset / model / alpha / correlation method:
#   1) load saved split from metadata
#   2) fit model on saved train split
#   3) compute local explanations on saved test split
#   4) build near-zero mask on test
#   5) for each feature j:
#         corr_j = corr( GT[mask[:,j], j], A[mask[:,j], j] )
#   6) aggregate corr_j across selected features
#
# Optional feature-role restriction:
#   - all : all features
#   - A   : absence_only
#   - B   : both
#   - AB  : absence_only union both
#
# Outputs:
# - summary CSV (aggregated across features)
# - per-feature CSV (optional)
# - runtime CSV (optional)

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple, Optional

import numpy as np
import pandas as pd

from sklearn.linear_model import (
    ElasticNet,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeClassifier,
)

try:
    from experiments.exp_utils import (
        parse_float_list,
        clean_best_params,
        safe_corr,
        reduce_valid,
        ensure_parent_dir,
    )  # type: ignore
except Exception as e:  # pragma: no cover
    raise ImportError(
        "Could not import experiments.exp_utils. Run this script from the repo root/env."
    ) from e

from vlinear_models import VLinearRegression, VLogisticRegression, VRidgeClassifier


Method = Literal["pearson", "spearman", "kendall"]
Task = Literal["regression", "classification"]


# ============================================================
# Helpers
# ============================================================

def _positive_class_index(classes: Optional[np.ndarray]) -> int:
    if classes is None:
        return -1
    classes = np.asarray(classes)
    idx = np.where(classes == 1)[0]
    return int(idx[0]) if idx.size else int(len(classes) - 1)


# ============================================================
# Load synthetic dataset
# ============================================================
def load_synthetic_dataset(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, Task, Dict[str, Any]]:
    df = pd.read_csv(csv_path)

    target_candidates = ["target", "y", "label", "class"]
    target_col = next((c for c in target_candidates if c in df.columns), None)
    if target_col is None:
        raise ValueError(f"No target column found in {csv_path.name}. Expected one of {target_candidates}.")

    feat_cols = [c for c in df.columns if c.startswith("x")]
    try:
        feat_cols = sorted(feat_cols, key=lambda s: int(s[1:]))
    except Exception:
        feat_cols = sorted(feat_cols)

    if not feat_cols:
        raise ValueError(f"No feature columns x* found in {csv_path.name}.")

    X = df[feat_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy()

    meta_path = csv_path.with_name(csv_path.stem + "_meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta JSON: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    task = str(meta.get("task", "regression")).lower()
    if task not in ("regression", "classification"):
        raise ValueError(f"Unknown task in meta: {task}")

    y = y.astype(int) if task == "classification" else y.astype(float)
    return X, y, task, meta


# ============================================================
# Ground-truth reconstruction
# ============================================================
def _absence_basis(X: np.ndarray, kind: str, width: float, power: float) -> np.ndarray:
    ax = np.abs(np.asarray(X, dtype=float)) / float(width)
    kind = str(kind).lower()

    if kind == "gaussian":
        return np.exp(-(ax ** float(power)))
    if kind == "laplace":
        return np.exp(-ax)
    if kind == "rational":
        return 1.0 / (1.0 + (ax ** float(power)))
    raise ValueError(kind)


def _absence_spec_from_meta(meta: Dict[str, Any]) -> Tuple[str, float, float]:
    spec = meta.get("spec", meta.get("synthetic_spec", meta))
    basis = meta.get("absence_basis", {}) if isinstance(meta.get("absence_basis", {}), dict) else {}

    kind = str(
        basis.get("name", spec.get("absence_fn", spec.get("absence_basis", "gaussian")))
    ).lower()
    width = float(basis.get("width", spec.get("absence_width", 1.0)))
    power = float(basis.get("power", spec.get("absence_power", 2.0)))

    if not np.isfinite(width) or width <= 1e-12:
        width = 1.0
    if not np.isfinite(power) or power <= 0.0:
        power = 2.0

    return kind, width, power


def build_ground_truth(meta: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    beta = np.asarray(meta.get("beta_gt", []), dtype=float)
    gamma = np.asarray(meta.get("gamma_gt", []), dtype=float)

    if beta.size == 0 or gamma.size == 0:
        raise ValueError("Meta must contain beta_gt and gamma_gt.")
    if beta.size != X.shape[1] or gamma.size != X.shape[1]:
        raise ValueError("beta_gt/gamma_gt mismatch with X.shape[1]")

    z_def = str(meta.get("z_definition", "")).lower()

    if "1 - |x|" in z_def or "1-|x|" in z_def or "z = 1 - |x|" in z_def:
        Z = 1.0 - np.abs(X)
        GT = X * beta.reshape(1, -1) + Z * gamma.reshape(1, -1)
    else:
        spec = meta.get("spec", meta.get("synthetic_spec", meta))
        kind = spec.get("absence_fn", spec.get("absence_basis", "gaussian"))
        width = float(spec.get("absence_width", 1.0))
        power = float(spec.get("absence_power", 2.0))
        try:
            A = _absence_basis(X, kind=str(kind), width=width, power=power)
            GT = X * beta.reshape(1, -1) + A * gamma.reshape(1, -1)
        except Exception:
            Z = 1.0 - np.abs(X)
            GT = X * beta.reshape(1, -1) + Z * gamma.reshape(1, -1)

    temp = meta.get("temperature", None)
    if temp is not None:
        try:
            t = float(temp)
            if t != 0.0 and str(meta.get("task", "")).lower() == "classification":
                GT = GT / t
        except Exception:
            pass

    return np.asarray(GT, dtype=float)


# ============================================================
# Saved split
# ============================================================
def _saved_split_from_meta(meta: Dict[str, Any], n: int) -> Tuple[np.ndarray, np.ndarray]:
    split = meta.get("split", {})
    tr_idx = np.asarray(split.get("train_idx", []), dtype=int)
    te_idx = np.asarray(split.get("test_idx", []), dtype=int)

    if tr_idx.size == 0 or te_idx.size == 0:
        raise ValueError("Saved split not found in meta['split'].")

    if tr_idx.min() < 0 or te_idx.min() < 0 or tr_idx.max() >= n or te_idx.max() >= n:
        raise ValueError("Saved split indices are out of bounds.")

    if np.intersect1d(tr_idx, te_idx).size > 0:
        raise ValueError("Saved split has overlapping train/test indices.")

    return tr_idx, te_idx


# ============================================================
# Role subset
# ============================================================
def build_role_subset_mask(meta: Dict[str, Any], p: int, role_subset: str) -> np.ndarray:
    role_subset = str(role_subset).strip().upper()
    mask = np.zeros(p, dtype=bool)

    roles = meta.get("roles", {})
    idx_A = np.asarray(roles.get("absence_only", []), dtype=int)
    idx_B = np.asarray(roles.get("both", []), dtype=int)

    if role_subset == "ALL":
        mask[:] = True
        return mask
    if role_subset == "A":
        mask[idx_A] = True
        return mask
    if role_subset == "B":
        mask[idx_B] = True
        return mask
    if role_subset == "AB":
        mask[idx_A] = True
        mask[idx_B] = True
        return mask

    raise ValueError(f"Unknown role_subset={role_subset}")


# ============================================================
# Models
# ============================================================
@dataclass
class ModelFactory:
    key: str
    short: str
    make: Any


def _factories() -> List[ModelFactory]:
    return [
        ModelFactory("LinearRegression", "lm", lambda: LinearRegression()),
        ModelFactory("Ridge", "rr", lambda: Ridge(random_state=0)),
        ModelFactory("ElasticNet", "en", lambda: ElasticNet(max_iter=5000, tol=1e-5, random_state=0)),

        ModelFactory(
            "VLinearRegression", "vlm",
            lambda: VLinearRegression(penalty=None, profiled=True, max_iter=5000, tol=1e-6)
        ),
        ModelFactory(
            "VRidgeRegression", "vrr",
            lambda: VLinearRegression(penalty="l2", alpha=1.0, max_iter=5000, tol=1e-6)
        ),
        ModelFactory(
            "VElasticNetRegression", "ven",
            lambda: VLinearRegression(penalty="elasticnet", alpha=1.0, l1_ratio=0.5, max_iter=5000, tol=1e-6)
        ),

        ModelFactory("LogisticRegression", "lr", lambda: LogisticRegression(max_iter=3000, solver="lbfgs")),
        ModelFactory("RidgeClassifier", "rc", lambda: RidgeClassifier()),

        ModelFactory("VLogisticRegression", "vlr", lambda: VLogisticRegression(max_iter=3000, tol=1e-6)),
        ModelFactory("VRidgeClassifier", "vrc", lambda: VRidgeClassifier()),
    ]


def _factory_map() -> Dict[str, ModelFactory]:
    return {f.key: f for f in _factories()}


def _pi0_cols_from_meta(meta: Dict[str, Any], role_subset: str) -> Dict[str, float]:
    pi0 = meta.get("pi0", {})
    xg = meta.get("x_generation", {})
    pi0_pg = xg.get("pi0_per_group", {}) if isinstance(xg, dict) else {}

    pi0_A = float(pi0.get("A", pi0_pg.get("A", float("nan"))))
    pi0_B = float(pi0.get("B", pi0_pg.get("B", float("nan"))))
    pi0_C = float(pi0.get("C", pi0_pg.get("C", float("nan"))))
    pi0_dummy = float(pi0.get("dummy", pi0_pg.get("dummy", float("nan"))))

    same_ab = (
        np.isfinite(pi0_A)
        and np.isfinite(pi0_B)
        and abs(pi0_A - pi0_B) <= 1e-12
    )

    role_subset = str(role_subset).strip().upper()
    if role_subset == "A":
        pi0_eval = pi0_A
    elif role_subset == "B":
        pi0_eval = pi0_B
    elif role_subset == "AB" and same_ab:
        pi0_eval = pi0_A
    else:
        pi0_eval = float("nan")

    return {
        "pi0_A": pi0_A,
        "pi0_B": pi0_B,
        "pi0_C": pi0_C,
        "pi0_dummy": pi0_dummy,
        "pi0_common": pi0_A if same_ab else float("nan"),
        "pi0_eval": pi0_eval,
    }

def _pick_params_for_saved_split(sub: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """
    params_csv is fold-indexed, but each synthetic dataset has one saved train/test split.
    We collapse folds and keep one parameter set per model:
    choose the most frequent best_params string across folds.
    """
    out: Dict[str, Dict[str, Any]] = {}

    for model_key, g in sub.groupby("model"):
        vals = g["best_params"].dropna().astype(str)
        if vals.empty:
            out[str(model_key)] = {}
            continue

        chosen = vals.value_counts().index[0]
        out[str(model_key)] = clean_best_params(chosen)

    return out


def make_estimator(model_key: str, best_params: Dict[str, Any]) -> Any:
    fmap = _factory_map()
    if model_key not in fmap:
        raise ValueError(f"Model '{model_key}' not recognized. Known: {sorted(fmap.keys())}")

    est = fmap[model_key].make()

    try:
        est.set_params(**best_params)
    except Exception:
        valid = est.get_params(deep=True)
        filt = {k: v for k, v in best_params.items() if k in valid}
        est.set_params(**filt)

    return est

def _role_ratio_cols_from_meta(meta: Dict[str, Any]) -> Dict[str, float]:
    roles = meta.get("roles", {})
    p_inf = int(meta.get("p_informative", 0))

    if p_inf <= 0:
        return {
            "abs_ratio_realized": float("nan"),
            "both_ratio_realized": float("nan"),
            "beta_ratio_realized": float("nan"),
            "dummy_ratio_total": float("nan"),
            "n_abs_features": 0,
            "n_both_features": 0,
            "n_beta_features": 0,
            "n_dummy_features": 0,
            "p_informative": 0,
            "p_total": int(meta.get("p_total", 0)),
        }

    n_abs = int(len(roles.get("absence_only", [])))
    n_both = int(len(roles.get("both", [])))
    n_beta = int(len(roles.get("beta_only", [])))
    n_dummy = int(len(roles.get("dummy", [])))
    p_total = int(meta.get("p_total", p_inf + n_dummy))

    return {
        "abs_ratio_realized": float(n_abs / p_inf),
        "both_ratio_realized": float(n_both / p_inf),
        "beta_ratio_realized": float(n_beta / p_inf),
        "dummy_ratio_total": float(n_dummy / max(p_total, 1)),
        "n_abs_features": n_abs,
        "n_both_features": n_both,
        "n_beta_features": n_beta,
        "n_dummy_features": n_dummy,
        "p_informative": p_inf,
        "p_total": p_total,
    }

def explain(model: Any, X: np.ndarray, task: Task) -> np.ndarray:
    """
    Return local contributions as (n,p):
      - regression: contribution to yhat
      - classification: contribution to positive-class logit/score
    """
    X = np.asarray(X, dtype=float)

    if hasattr(model, "local_explanation"):
        A = np.asarray(model.local_explanation(X, centered=False), dtype=float)
        if A.ndim == 3:
            k = _positive_class_index(getattr(model, "classes_", None))
            return A[:, k, :]
        return A

    coef = np.asarray(model.coef_, dtype=float)
    if coef.ndim == 2:
        coef = coef[-1]
    return X * coef.reshape(1, -1)


# ============================================================
# Near-zero masks
# ============================================================
def mask_from_x_per_feature(
    Xtr: np.ndarray,
    Xte: np.ndarray,
    q: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    q = float(np.clip(q, 0.0, 1.0))
    abs_tr = np.abs(np.asarray(Xtr, dtype=float))
    abs_te = np.abs(np.asarray(Xte, dtype=float))

    tau = np.quantile(abs_tr, q, axis=0)
    mask = abs_te <= tau.reshape(1, -1)

    return mask, {
        "mask_kind": "x_per_feature_trainq",
        "tau": tau.astype(float),
        "threshold": float("nan"),
        "centrality_mean": float("nan"),
        "centrality_median": float("nan"),
        "absence_kind": None,
        "absence_width": float("nan"),
        "absence_power": float("nan"),
    }


def mask_from_absence_centrality(
    Xte: np.ndarray,
    *,
    kind: str,
    width: float,
    power: float,
    eps: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    eps = float(np.clip(eps, 0.0, 1.0))
    A = _absence_basis(np.asarray(Xte, dtype=float), kind=kind, width=width, power=power)
    t = float(1.0 - eps)
    mask = A >= t

    return mask, {
        "mask_kind": f"centrality_{kind}",
        "tau": None,
        "threshold": t,
        "centrality_mean": float(np.mean(A)),
        "centrality_median": float(np.median(A)),
        "absence_kind": kind,
        "absence_width": float(width),
        "absence_power": float(power),
    }


def build_mask(
    Xtr: np.ndarray,
    Xte: np.ndarray,
    *,
    alpha: float,
    mask_kind: str,
    meta: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    mask_kind = str(mask_kind).lower()

    if mask_kind == "x_per_feature_trainq":
        return mask_from_x_per_feature(Xtr, Xte, q=float(alpha))

    if mask_kind == "centrality_absence":
        kind, width, power = _absence_spec_from_meta(meta)
        return mask_from_absence_centrality(
            Xte, kind=kind, width=width, power=power, eps=float(alpha)
        )

    raise ValueError(f"Unknown --mask-kind={mask_kind}")


# ============================================================
# Correlation per feature
# ============================================================
def corr_per_feature_masked(
    GT: np.ndarray,
    A: np.ndarray,
    mask: np.ndarray,
    method: Method,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each feature j, correlate GT[:,j] vs A[:,j]
    across the samples selected by mask[:,j].

    Returns:
      corr_f : (p,)
      kept_f : (p,)
    """
    GT = np.asarray(GT, dtype=float)
    A = np.asarray(A, dtype=float)
    mask = np.asarray(mask, dtype=bool)

    p = GT.shape[1]
    corr_f = np.full((p,), np.nan, dtype=float)
    kept_f = mask.sum(axis=0).astype(int)

    for j in range(p):
        use = mask[:, j]
        if np.sum(use) < 2:
            continue
        corr_f[j] = safe_corr(method, GT[use, j], A[use, j])

    return corr_f, kept_f


# ============================================================
# Main
# ============================================================
def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--synthetic-dir", type=Path, required=True)
    ap.add_argument("--params-csv", type=Path, required=True)

    ap.add_argument("--out-summary-csv", type=Path, required=True)
    ap.add_argument("--out-per-feature-csv", type=Path, default=None)
    ap.add_argument("--out-runtime-csv", type=Path, default=None)

    ap.add_argument("--pattern", type=str, default="synthetic_*.csv")

    ap.add_argument(
        "--alpha-list",
        type=str,
        default="0.05,0.1,0.2,0.4,0.6,0.8,1.0",
        help="x_per_feature_trainq: alpha=q ; centrality_absence: alpha=eps",
    )
    ap.add_argument(
        "--mask-kind",
        choices=["x_per_feature_trainq", "centrality_absence"],
        default="centrality_absence",
    )
    ap.add_argument(
        "--role-subset",
        choices=["all", "A", "B", "AB"],
        default="all",
        help="Which feature roles to evaluate.",
    )
    ap.add_argument("--reduce", choices=["mean", "median"], default="mean")

    args = ap.parse_args()
    alphas = parse_float_list(args.alpha_list)

    folds_df = pd.read_csv(args.params_csv)
    need_cols = {"dataset", "task", "model", "fold", "best_params"}
    if not need_cols.issubset(set(folds_df.columns)):
        raise SystemExit(f"--params-csv must contain columns {sorted(need_cols)}; got {list(folds_df.columns)}")

    folds_df = folds_df.drop_duplicates(subset=["dataset", "task", "model", "fold"], keep="first").copy()

    allowed_datasets = set(folds_df["dataset"].astype(str).unique())
    csv_files = sorted(args.synthetic_dir.glob(args.pattern))
    if not csv_files:
        raise SystemExit(f"No files matched {args.pattern} in {args.synthetic_dir}")

    fmap = _factory_map()

    summary_rows: List[Dict[str, Any]] = []
    per_feature_rows: List[Dict[str, Any]] = []
    runtime_rows: List[Dict[str, Any]] = []

    for csv_path in csv_files:
        dataset = csv_path.stem
        if dataset not in allowed_datasets:
            continue

        X, y, task, meta = load_synthetic_dataset(csv_path)
        GT = build_ground_truth(meta, X)
        role_mask = build_role_subset_mask(meta, X.shape[1], args.role_subset)
        pi0_cols = _pi0_cols_from_meta(meta, args.role_subset)
        ratio_cols = _role_ratio_cols_from_meta(meta)

        print(
            f"[DATASET] {dataset} | task={task} | n={X.shape[0]} | p={X.shape[1]} "
            f"| role_subset={args.role_subset} | selected_features={int(np.sum(role_mask))}"
        )

        sub = folds_df[
            (folds_df["dataset"].astype(str) == dataset)
            & (folds_df["task"].str.lower() == str(task).lower())
        ]
        if sub.empty:
            continue

        params_by_model = _pick_params_for_saved_split(sub)

        tr_idx, te_idx = _saved_split_from_meta(meta, X.shape[0])
        Xtr, Xte = X[tr_idx], X[te_idx]
        ytr = y[tr_idx]
        GTte = GT[te_idx]

        fold_id = 0
        models_this_dataset = sorted(params_by_model.keys())
        print(f"  [SPLIT] saved split | train={len(tr_idx)} test={len(te_idx)} | models={len(models_this_dataset)}")

        for model_key in models_this_dataset:
            if model_key not in fmap:
                continue

            bp = params_by_model.get(model_key, {})
            est = make_estimator(model_key, bp)

            t0 = time.perf_counter()
            est.fit(Xtr, ytr)
            fit_seconds = float(time.perf_counter() - t0)

            t1 = time.perf_counter()
            A = explain(est, Xte, task)
            explain_seconds = float(time.perf_counter() - t1)

            print(
                f"    [MODEL] {fmap[model_key].short} | fit={fit_seconds:.3f}s "
                f"| explain={explain_seconds:.3f}s | A_shape={A.shape}"
            )

            runtime_rows.append(
                dict(
                    dataset=dataset,
                    task=task,
                    fold=int(fold_id),
                    model=fmap[model_key].short,
                    model_key=model_key,
                    n_train=int(len(tr_idx)),
                    n_test=int(len(te_idx)),
                    p=int(X.shape[1]),
                    fit_seconds=fit_seconds,
                    explain_seconds=explain_seconds,
                    role_subset=str(args.role_subset),
                )
            )

            for alpha in alphas:
                mask, mask_info = build_mask(
                    Xtr, Xte, alpha=float(alpha), mask_kind=str(args.mask_kind), meta=meta
                )

                tau = mask_info.get("tau", None)

                for method in ("pearson", "spearman", "kendall"):
                    corr_f, kept_f = corr_per_feature_masked(
                        GTte, A, mask, method=method
                    )

                    corr_f_sel = corr_f[role_mask]
                    kept_f_sel = kept_f[role_mask]

                    agg = reduce_valid(corr_f_sel, how=str(args.reduce))
                    finite = np.isfinite(corr_f_sel)
                    n_used = int(np.sum(finite))
                    n_candidates = int(np.sum(role_mask))
                    coverage = float(n_used / n_candidates) if n_candidates > 0 else float("nan")

                    print(f"        [{method}] used_features={n_used}/{n_candidates} agg={agg:.4f}")

                    summary_rows.append(
                        dict(
                            dataset=dataset,
                            task=task,
                            fold=int(fold_id),
                            model=fmap[model_key].short,
                            model_key=model_key,
                            method=method,
                            alpha=float(alpha),
                            corr=agg,
                            role_subset=str(args.role_subset),
                            **pi0_cols,
                            **ratio_cols,
                            n_features_candidate=n_candidates,
                            n_features_used=n_used,
                            coverage=coverage,
                            kept_samples_mean=float(np.mean(kept_f_sel)) if kept_f_sel.size else float("nan"),
                            kept_samples_median=float(np.median(kept_f_sel)) if kept_f_sel.size else float("nan"),
                            kept_frac_mean=float(
                                np.mean(kept_f_sel / float(Xte.shape[0]))) if kept_f_sel.size else float("nan"),
                            kept_frac_median=float(
                                np.median(kept_f_sel / float(Xte.shape[0]))) if kept_f_sel.size else float("nan"),
                            tau_mean=(float(np.mean(tau)) if tau is not None else float("nan")),
                            tau_median=(float(np.median(tau)) if tau is not None else float("nan")),
                            centrality_threshold=float(mask_info.get("threshold", float("nan"))),
                            centrality_mean=float(mask_info.get("centrality_mean", float("nan"))),
                            centrality_median=float(mask_info.get("centrality_median", float("nan"))),
                            absence_kind=mask_info.get("absence_kind", None),
                            absence_width=float(mask_info.get("absence_width", float("nan"))),
                            absence_power=float(mask_info.get("absence_power", float("nan"))),
                            mask_kind=str(mask_info.get("mask_kind", args.mask_kind)),
                            best_params=json.dumps(bp, sort_keys=True),
                        )
                    )

                    if args.out_per_feature_csv is not None:
                        for j, c in enumerate(corr_f):
                            if not role_mask[j]:
                                continue
                            if not np.isfinite(c):
                                continue

                            per_feature_rows.append(
                                dict(
                                    dataset=dataset,
                                    task=task,
                                    fold=int(fold_id),
                                    model=fmap[model_key].short,
                                    model_key=model_key,
                                    method=method,
                                    alpha=float(alpha),
                                    feature=int(j),
                                    corr=float(c),
                                    **pi0_cols,
                                    **ratio_cols,
                                    kept_samples=int(kept_f[j]),
                                    kept_frac=float(kept_f[j] / float(Xte.shape[0])),
                                    mask_kind=str(mask_info.get("mask_kind", args.mask_kind)),
                                    role_subset=str(args.role_subset),
                                )
                            )

    out_sum = Path(args.out_summary_csv)
    ensure_parent_dir(out_sum)
    pd.DataFrame(summary_rows).to_csv(out_sum, index=False)
    print(f"[OK] wrote summary -> {out_sum}")

    if args.out_per_feature_csv is not None:
        out_pf = Path(args.out_per_feature_csv)
        ensure_parent_dir(out_pf)
        pd.DataFrame(per_feature_rows).to_csv(out_pf, index=False)
        print(f"[OK] wrote per-feature -> {out_pf}")

    if args.out_runtime_csv is not None:
        out_rt = Path(args.out_runtime_csv)
        ensure_parent_dir(out_rt)
        pd.DataFrame(runtime_rows).to_csv(out_rt, index=False)
        print(f"[OK] wrote runtime -> {out_rt}")


if __name__ == "__main__":
    main()