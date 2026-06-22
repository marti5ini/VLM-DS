from __future__ import annotations
import warnings
warnings.filterwarnings(
    "ignore",
)
"""
Faithfulness curves for classification tasks on OpenML datasets.

Revised variant:
- evaluation is RAW-feature-wise (one raw feature at a time)
- baseline is computed in RAW space (median for numeric, mode for categorical)
- explanations produced in transformed space are aggregated back to RAW features
- RF_GlobalVLM is trained as an oracle surrogate on a mix of real samples and
  synthetic queries sampled feature-wise from the empirical marginal distribution
- RF_LocalVLM is made LIME-style by reusing the SAME neighborhood generation,
  distances, and kernel weights as LIME; only the local surrogate changes
- default ranking is signed descending for the true class (not absolute value)

Outputs:
  - curves CSV with one row per dataset / method / curve / k
  - AUC CSV with one row per dataset / method
"""

import argparse
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from experiments.exp_utils import build_preprocessor, load_openml_for_task
from vlinear_models import VLogisticRegression

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

METHODS = [
    "GlobalVLM",
    "RF_GlobalVLM",
    "RF_SHAP",
    "RF_LIME",
    "RF_LocalVLM",
]

SHAP_MODES = ["tree", "kernel"]


def fmt_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60.0)
    rem = seconds - 60.0 * minutes
    return f"{minutes}m {rem:.1f}s"


def log_timed(prefix: str, start_time: float) -> None:
    print(f"{prefix} [{fmt_seconds(time.perf_counter() - start_time)}]", flush=True)


def to_dense(X: Any) -> np.ndarray:
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=float)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_csv(df: pd.DataFrame, path: Path) -> None:
    if df is None or df.empty:
        return
    ensure_parent(path)
    write_header = (not path.exists()) or path.stat().st_size == 0
    df.to_csv(path, mode="a", header=write_header, index=False)


def parse_int_list(text: Optional[str]) -> Optional[List[int]]:
    if text is None:
        return None
    vals = [int(x.strip()) for x in str(text).split(",") if x.strip()]
    return vals or None


def parse_str_list(text: Optional[str]) -> List[str]:
    if text is None:
        return []
    return [x.strip().lower() for x in str(text).split(",") if x.strip()]


def select_rows(X: Any, idx: Sequence[int]) -> Any:
    idx = np.asarray(idx, dtype=int)
    if isinstance(X, pd.DataFrame):
        return X.iloc[idx].copy()
    return np.asarray(X)[idx]


def stratified_cap_indices(y: np.ndarray, cap: int, seed: int) -> np.ndarray:
    n = int(len(y))
    if cap <= 0 or n <= cap:
        return np.arange(n, dtype=int)
    idx_all = np.arange(n, dtype=int)
    keep, _ = train_test_split(
        idx_all,
        train_size=int(cap),
        random_state=int(seed),
        stratify=y,
    )
    return np.sort(np.asarray(keep, dtype=int))


def class_indexer(classes: np.ndarray) -> Dict[int, int]:
    return {int(c): i for i, c in enumerate(np.asarray(classes))}


def as_dataframe(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    return pd.DataFrame(arr, columns=[f"x{j}" for j in range(arr.shape[1])])


def raw_feature_names(X: pd.DataFrame) -> List[str]:
    return [str(c) for c in X.columns.tolist()]


def raw_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    return [str(c) for c in num_cols], [str(c) for c in cat_cols]


def compute_raw_baseline(X_train_raw: pd.DataFrame) -> pd.Series:
    baseline = {}
    num_cols, cat_cols = raw_feature_types(X_train_raw)

    for c in num_cols:
        s = pd.to_numeric(X_train_raw[c], errors="coerce")
        baseline[c] = float(s.median()) if s.notna().any() else 0.0

    for c in cat_cols:
        s = X_train_raw[c]
        mode = s.mode(dropna=True)
        if len(mode) > 0:
            baseline[c] = mode.iloc[0]
        elif len(s) > 0:
            baseline[c] = s.iloc[0]
        else:
            baseline[c] = None

    return pd.Series(baseline)[X_train_raw.columns]


def build_raw_to_transformed_groups(
    pre,
    X_train_raw: pd.DataFrame,
) -> Tuple[List[str], List[List[int]], List[str]]:
    """
    Map each raw feature to the corresponding transformed columns.

    Important: use the FITTED transformers stored in pre.named_transformers_,
    not the template objects from build_preprocessor(...).
    """
    raw_names = raw_feature_names(X_train_raw)
    groups: Dict[str, List[int]] = {name: [] for name in raw_names}
    transformed_names: List[str] = []
    offset = 0

    num_cols, cat_cols = raw_feature_types(X_train_raw)
    num_cols = [str(c) for c in num_cols]
    cat_cols = [str(c) for c in cat_cols]

    if len(num_cols) > 0:
        for c in num_cols:
            groups[c].append(offset)
            transformed_names.append(c)
            offset += 1

    if len(cat_cols) > 0:
        cat_pipe = pre.named_transformers_["cat"]
        ohe = cat_pipe.named_steps["onehot"] if hasattr(cat_pipe, "named_steps") else cat_pipe
        cat_out = list(ohe.get_feature_names_out(cat_cols))

        pos = 0
        for c, cats in zip(cat_cols, ohe.categories_):
            m = len(cats)
            idxs = list(range(offset + pos, offset + pos + m))
            groups[c].extend(idxs)
            transformed_names.extend(cat_out[pos: pos + m])
            pos += m
        offset += len(cat_out)

    group_list = [groups[c] for c in raw_names]
    return raw_names, group_list, transformed_names


def aggregate_transformed_to_raw(
    attributions_transformed: np.ndarray,
    groups: List[List[int]],
) -> np.ndarray:
    A = np.asarray(attributions_transformed, dtype=float)
    out = np.zeros((A.shape[0], len(groups)), dtype=float)
    for j, idxs in enumerate(groups):
        if len(idxs) == 1:
            out[:, j] = A[:, idxs[0]]
        else:
            out[:, j] = A[:, idxs].sum(axis=1)
    return out


def shap_to_classification_tensor(shap_values: Any, *, p_expected: int, k_expected: int) -> np.ndarray:
    sv = shap_values

    if isinstance(sv, list):
        arrs = [np.asarray(a, dtype=float) for a in sv]
        return np.stack(arrs, axis=1)

    arr = np.asarray(sv, dtype=float)

    if arr.ndim == 2:
        if k_expected != 2:
            raise ValueError(f"Got 2D SHAP array for multiclass K={k_expected}: shape={arr.shape}")
        if arr.shape[1] != p_expected:
            raise ValueError(f"2D SHAP shape mismatch: expected p={p_expected}, got {arr.shape}")
        return np.stack([-arr, arr], axis=1)

    if arr.ndim != 3:
        raise ValueError(f"Unexpected classification SHAP ndim: {arr.ndim}, shape={arr.shape}")

    if arr.shape[0] > 2 and arr.shape[1] == p_expected and arr.shape[2] == k_expected:
        return np.transpose(arr, (0, 2, 1))
    if arr.shape[0] > 2 and arr.shape[1] == k_expected and arr.shape[2] == p_expected:
        return arr
    if arr.shape[0] == k_expected and arr.shape[1] > 2 and arr.shape[2] == p_expected:
        return np.transpose(arr, (1, 0, 2))

    raise ValueError(
        f"Could not infer SHAP tensor layout. shape={arr.shape}, expected p={p_expected}, K={k_expected}"
    )


def _subsample_rows(X: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if max_rows <= 0 or X.shape[0] <= max_rows:
        return X
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(X.shape[0], size=int(max_rows), replace=False))
    return X[idx]


def rf_shap_true_class(
    rf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    shap_mode: str = "tree",
    background: Optional[np.ndarray] = None,
    kernel_background_size: int = 100,
    kernel_nsamples: int | str = "auto",
    kernel_batch_size: int = 25,
    seed: int = 42,
    progress_every: int = 25,
) -> np.ndarray:
    try:
        import shap
    except Exception as e:
        raise ImportError("Missing dependency 'shap'. Install it before running this script.") from e

    shap_mode = str(shap_mode).lower()
    if shap_mode not in SHAP_MODES:
        raise ValueError(f"Unknown shap_mode={shap_mode!r}. Expected one of {SHAP_MODES}.")

    classes = np.asarray(rf.classes_)
    class_to_idx = class_indexer(classes)
    k = int(len(classes))

    if shap_mode == "tree":
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X_test)
        tensor = shap_to_classification_tensor(shap_values, p_expected=X_test.shape[1], k_expected=k)
        chosen = np.array([class_to_idx[int(c)] for c in y_test], dtype=int)
        return tensor[np.arange(X_test.shape[0]), chosen, :]

    if background is None:
        raise ValueError("background must be provided when shap_mode='kernel'.")

    X_bg = _subsample_rows(np.asarray(background, dtype=float), int(kernel_background_size), int(seed))
    explain_fn = rf.predict_proba
    explainer = shap.KernelExplainer(explain_fn, X_bg)

    n_test = int(X_test.shape[0])
    rows = []
    t0 = time.perf_counter()
    for start in range(0, n_test, int(max(kernel_batch_size, 1))):
        end = min(start + int(max(kernel_batch_size, 1)), n_test)
        if progress_every > 0 and (start == 0 or end == n_test or end % progress_every == 0):
            elapsed = time.perf_counter() - t0
            done = end
            rate = elapsed / max(done, 1)
            eta = rate * max(n_test - done, 0)
            print(
                f"      [RF_SHAP kernel] {done}/{n_test} instances done "
                f"(elapsed={fmt_seconds(elapsed)}, eta={fmt_seconds(eta)})",
                flush=True,
            )

        shap_values = explainer.shap_values(X_test[start:end], nsamples=kernel_nsamples)
        tensor = shap_to_classification_tensor(shap_values, p_expected=X_test.shape[1], k_expected=k)
        chosen = np.array([class_to_idx[int(c)] for c in y_test[start:end]], dtype=int)
        rows.append(tensor[np.arange(end - start), chosen, :])

    return np.vstack(rows)


def make_lime_explainer(
    X_train: np.ndarray,
    class_names: Sequence[str],
    seed: int,
    kernel_width: Optional[float],
):
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except Exception as e:
        raise ImportError(
            "Missing dependency 'lime'. Install it before running this script, for example: pip install lime"
        ) from e

    p = int(X_train.shape[1])
    feature_names = [f"f{j}" for j in range(p)]
    return LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=list(class_names),
        mode="classification",
        discretize_continuous=False,
        sample_around_instance=True,
        feature_selection="none",
        kernel_width=kernel_width,
        random_state=int(seed),
    )


def lime_vector_for_class(
    explainer: Any,
    predict_proba_fn,
    x0: np.ndarray,
    target_class: int,
    num_samples: int,
    p: int,
) -> np.ndarray:
    exp = explainer.explain_instance(
        data_row=np.asarray(x0, dtype=float),
        predict_fn=predict_proba_fn,
        labels=(int(target_class),),
        num_features=int(p),
        num_samples=int(num_samples),
        distance_metric="euclidean",
    )
    vec = np.zeros(int(p), dtype=float)
    for j, w in exp.local_exp[int(target_class)]:
        vec[int(j)] = float(w)
    return vec


def lime_neighborhood_and_weights(
    explainer: Any,
    x0: np.ndarray,
    num_samples: int,
    distance_metric: str = "euclidean",
) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.metrics import pairwise_distances

    # the closest way to guarantee the same local neighborhood.
    data, inverse = explainer._LimeTabularExplainer__data_inverse(  # type: ignore[attr-defined]
        np.asarray(x0, dtype=float),
        int(num_samples),
    )

    data = np.asarray(data, dtype=float)
    inverse = np.asarray(inverse, dtype=float)

    scaled_data = (data - explainer.scaler.mean_) / explainer.scaler.scale_
    distances = pairwise_distances(
        scaled_data,
        scaled_data[0].reshape(1, -1),
        metric=distance_metric,
    ).ravel()
    weights = np.asarray(explainer.base.kernel_fn(distances), dtype=float)
    weights[0] = 1.0
    return inverse, weights


def fit_direct_vlm(X_train: np.ndarray, y_train: np.ndarray) -> VLogisticRegression:
    est = VLogisticRegression(
        C=1.0,
        fit_intercept=True,
        max_iter=300,
        tol=1e-6,
        v_strength=1.0,
    )
    est.fit(X_train, y_train)
    return est


def sample_empirical_marginals_df(
    X_train_raw: pd.DataFrame,
    n_samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    cols = list(X_train_raw.columns)
    out = {}
    n = len(X_train_raw)
    for c in cols:
        idx = rng.integers(0, n, size=int(n_samples))
        out[c] = X_train_raw.iloc[idx][c].to_numpy(copy=True)
    return pd.DataFrame(out, columns=cols)


def fit_rf_global_vlm_surrogate(
    X_train_raw: pd.DataFrame,
    pre,
    rf: RandomForestClassifier,
    seed: int,
    n_queries: int,
    real_multiplier: int,
) -> VLogisticRegression:
    rng = np.random.default_rng(int(seed))
    X_syn_raw = sample_empirical_marginals_df(X_train_raw, n_samples=int(n_queries), rng=rng)

    oracle_blocks = []
    real_multiplier = max(int(real_multiplier), 0)
    for _ in range(real_multiplier):
        oracle_blocks.append(X_train_raw.copy())
    oracle_blocks.append(X_syn_raw)
    X_oracle_raw = pd.concat(oracle_blocks, ignore_index=True)

    X_oracle = to_dense(pre.transform(X_oracle_raw))
    pseudo_y = np.asarray(rf.predict(X_oracle))

    est = VLogisticRegression(
        C=1.0,
        fit_intercept=True,
        max_iter=300,
        tol=1e-6,
        v_strength=1.0,
    )
    est.fit(X_oracle, pseudo_y)
    return est


def vlm_true_class_attributions(
    est: VLogisticRegression,
    X: np.ndarray,
    y_target: np.ndarray,
) -> np.ndarray:
    tensor = np.asarray(est.local_explanation(X, centered=False), dtype=float)
    classes = np.asarray(est.classes_)
    class_to_idx = class_indexer(classes)
    chosen = np.array([class_to_idx[int(c)] for c in y_target], dtype=int)
    return tensor[np.arange(X.shape[0]), chosen, :]


def v_transform(X: np.ndarray, max_abs: np.ndarray) -> np.ndarray:
    max_abs = np.asarray(max_abs, dtype=float)
    max_abs_safe = np.where(max_abs <= 1e-12, 1.0, max_abs)
    Z = 1.0 - (np.abs(X) / max_abs_safe)
    return np.clip(Z, 0.0, 1.0)


def weighted_local_vlm_attribution(
    x0: np.ndarray,
    X_local: np.ndarray,
    y_local: np.ndarray,
    sample_weights: np.ndarray,
    ridge_alpha: float,
) -> np.ndarray:
    x0 = np.asarray(x0, dtype=float).ravel()
    X_local = np.asarray(X_local, dtype=float)
    y_local = np.asarray(y_local, dtype=float).ravel()
    sw = np.sqrt(np.clip(np.asarray(sample_weights, dtype=float).ravel(), 1e-12, np.inf))

    n, p = X_local.shape
    M = np.max(np.abs(X_local), axis=0)
    Z_local = v_transform(X_local, M)
    D = np.hstack([np.ones((n, 1), dtype=float), X_local, Z_local])

    Dw = D * sw[:, None]
    yw = y_local * sw

    q = D.shape[1]
    P = np.eye(q, dtype=float)
    P[0, 0] = 0.0

    A = Dw.T @ Dw + float(ridge_alpha) * P
    b = Dw.T @ yw
    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(A, b, rcond=None)[0]

    beta = coef[1 : 1 + p]
    gamma = coef[1 + p : 1 + 2 * p]
    z0 = v_transform(x0.reshape(1, -1), M)[0]
    return beta * x0 + gamma * z0


def rf_local_vlm_true_class_lime_style(
    rf: RandomForestClassifier,
    lime_explainer: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_samples: int,
    ridge_alpha: float,
    progress_every: int = 25,
) -> np.ndarray:
    n_test, p = X_test.shape
    out = np.zeros((n_test, p), dtype=float)

    classes = np.asarray(rf.classes_)
    class_to_idx = class_indexer(classes)
    t_local = time.perf_counter()

    for i in range(n_test):
        if progress_every > 0 and (i == 0 or (i + 1) % progress_every == 0 or (i + 1) == n_test):
            elapsed = time.perf_counter() - t_local
            rate = elapsed / max(i + 1, 1)
            eta = rate * max(n_test - (i + 1), 0)
            print(
                f"      [RF_LocalVLM] {i + 1}/{n_test} instances done "
                f"(elapsed={fmt_seconds(elapsed)}, eta={fmt_seconds(eta)})",
                flush=True,
            )

        x0 = np.asarray(X_test[i], dtype=float)
        target_idx = class_to_idx[int(y_test[i])]

        Xn, weights = lime_neighborhood_and_weights(
            explainer=lime_explainer,
            x0=x0,
            num_samples=int(n_samples),
            distance_metric="euclidean",
        )
        y_local = np.asarray(rf.predict_proba(Xn), dtype=float)[:, target_idx]

        out[i] = weighted_local_vlm_attribution(
            x0=x0,
            X_local=Xn,
            y_local=y_local,
            sample_weights=weights,
            ridge_alpha=float(ridge_alpha),
        )

    return out


def rank_order(scores: np.ndarray, mode: str) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if mode == "signed_desc":
        return np.argsort(-scores, kind="stable")
    if mode == "positive_then_rest":
        pos = np.where(scores > 0, scores, -np.inf)
        return np.argsort(-pos, kind="stable")
    if mode == "abs_desc":
        return np.argsort(-np.abs(scores), kind="stable")
    raise ValueError(f"Unknown rank mode: {mode}")

def evaluate_insertion_deletion_raw_featurewise(
    predict_proba_fn,
    classes: np.ndarray,
    pre,
    X_test_raw: pd.DataFrame,
    y_test: np.ndarray,
    attributions_raw: np.ndarray,
    baseline_raw: pd.Series,
    rank_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_test_raw = as_dataframe(X_test_raw)
    y_test = np.asarray(y_test)
    attributions_raw = np.asarray(attributions_raw, dtype=float)
    baseline_raw = pd.Series(baseline_raw)[X_test_raw.columns]

    raw_names = raw_feature_names(X_test_raw)
    n = len(X_test_raw)
    p = len(raw_names)
    k_counts = np.arange(0, p + 1, dtype=int)
    fractions = k_counts / float(max(p, 1))
    s = int(len(k_counts))

    deletion = np.zeros((n, s), dtype=float)
    insertion = np.zeros((n, s), dtype=float)

    classes = np.asarray(classes)
    class_to_idx = class_indexer(classes)

    for i in range(n):
        x0 = X_test_raw.iloc[i].copy()
        target_idx = class_to_idx[int(y_test[i])]
        order = rank_order(attributions_raw[i], mode=rank_mode)

        rows_del = [x0.copy()]
        rows_ins = [baseline_raw.copy()]
        cur_del = x0.copy()
        cur_ins = baseline_raw.copy()

        for j in order:
            col = raw_names[int(j)]
            cur_del[col] = baseline_raw[col]
            cur_ins[col] = x0[col]
            rows_del.append(cur_del.copy())
            rows_ins.append(cur_ins.copy())

        X_del_raw = pd.DataFrame(rows_del, columns=raw_names)
        X_ins_raw = pd.DataFrame(rows_ins, columns=raw_names)

        X_del = to_dense(pre.transform(X_del_raw))
        X_ins = to_dense(pre.transform(X_ins_raw))

        deletion[i] = np.asarray(predict_proba_fn(X_del), dtype=float)[:, target_idx]
        insertion[i] = np.asarray(predict_proba_fn(X_ins), dtype=float)[:, target_idx]

    return deletion, insertion, fractions


def curve_rows_from_scores(
    *,
    dataset: str,
    task: str,
    openml_task_id: int,
    openml_dataset_id: int,
    method: str,
    fractions: np.ndarray,
    deletion_scores: np.ndarray,
    insertion_scores: np.ndarray,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    n = int(deletion_scores.shape[0])
    n_steps = int(len(fractions))
    n_features_eval = int(n_steps - 1)

    for curve_name, arr in (("deletion", deletion_scores), ("insertion", insertion_scores)):
        means = np.mean(arr, axis=0)
        stds = np.std(arr, axis=0, ddof=1) if n >= 2 else np.zeros(arr.shape[1], dtype=float)
        sems = stds / np.sqrt(max(n, 1))

        for step, frac in enumerate(fractions):
            rows.append(
                {
                    "dataset": dataset,
                    "task": task,
                    "openml_task_id": int(openml_task_id),
                    "openml_dataset_id": int(openml_dataset_id),
                    "method": method,
                    "curve": curve_name,
                    "step": int(step),
                    "k_features": int(step),
                    "n_features_eval": int(n_features_eval),
                    "fraction": float(frac),
                    "mean_score": float(means[step]),
                    "std_score": float(stds[step]),
                    "sem_score": float(sems[step]),
                    "n_instances": int(n),
                }
            )

    return pd.DataFrame(rows)


def auc_rows_from_scores(
    *,
    dataset: str,
    task: str,
    openml_task_id: int,
    openml_dataset_id: int,
    method: str,
    fractions: np.ndarray,
    deletion_scores: np.ndarray,
    insertion_scores: np.ndarray,
) -> pd.DataFrame:
    deletion_auc = np.trapezoid(deletion_scores, x=fractions, axis=1)
    insertion_auc = np.trapezoid(insertion_scores, x=fractions, axis=1)
    n = int(len(deletion_auc))

    row = {
        "dataset": dataset,
        "task": task,
        "openml_task_id": int(openml_task_id),
        "openml_dataset_id": int(openml_dataset_id),
        "method": method,
        "n_instances": int(n),
        "n_features_eval": int(len(fractions) - 1),
        "deletion_auc_mean": float(np.mean(deletion_auc)),
        "deletion_auc_std": float(np.std(deletion_auc, ddof=1)) if n >= 2 else 0.0,
        "insertion_auc_mean": float(np.mean(insertion_auc)),
        "insertion_auc_std": float(np.std(insertion_auc, ddof=1)) if n >= 2 else 0.0,
        "deletion_start_mean": float(np.mean(deletion_scores[:, 0])),
        "deletion_end_mean": float(np.mean(deletion_scores[:, -1])),
        "insertion_start_mean": float(np.mean(insertion_scores[:, 0])),
        "insertion_end_mean": float(np.mean(insertion_scores[:, -1])),
    }
    return pd.DataFrame([row])


def run_one_dataset(
    *,
    task_id: int,
    dataset_id: int,
    test_size: float,
    seed: int,
    rf_n_estimators: int,
    rf_max_depth: Optional[int],
    rf_min_samples_leaf: int,
    max_train_samples: int,
    max_test_samples: int,
    shap_mode: str,
    shap_background_size: int,
    kernel_shap_nsamples: str,
    kernel_shap_batch_size: int,
    lime_num_samples: int,
    local_vlm_num_samples: int,
    local_ridge_alpha: float,
    surrogate_num_queries: int,
    surrogate_real_multiplier: int,
    rank_mode: str,
    progress_every: int,
    global_vlm_eval_target: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    dataset_t0 = time.perf_counter()
    print(f"  [LOAD] task_id={task_id} dataset_id={dataset_id}", flush=True)
    t0 = time.perf_counter()
    X_raw, y, task_kind, dataset_name = load_openml_for_task(int(task_id))
    X_raw = as_dataframe(X_raw)
    log_timed(f"  [LOAD DONE] dataset={dataset_name}", t0)
    if str(task_kind) != "classification":
        raise ValueError(f"Expected classification task, got: {task_kind}")

    t0 = time.perf_counter()
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_raw,
        np.asarray(y),
        test_size=float(test_size),
        random_state=int(seed),
        stratify=np.asarray(y),
    )

    tr_keep = stratified_cap_indices(np.asarray(y_tr), int(max_train_samples), int(seed))
    te_keep = stratified_cap_indices(np.asarray(y_te), int(max_test_samples), int(seed) + 1)
    X_tr_raw = as_dataframe(select_rows(X_tr_raw, tr_keep))
    X_te_raw = as_dataframe(select_rows(X_te_raw, te_keep))
    y_tr = np.asarray(y_tr)[tr_keep]
    y_te = np.asarray(y_te)[te_keep]
    log_timed(f"  [SPLIT/CAP DONE] train={len(y_tr)} test={len(y_te)}", t0)

    t0 = time.perf_counter()
    pre = build_preprocessor(X_tr_raw)
    X_tr = to_dense(pre.fit_transform(X_tr_raw))
    X_te = to_dense(pre.transform(X_te_raw))
    raw_names, groups, _ = build_raw_to_transformed_groups(pre, X_tr_raw)
    baseline_raw = compute_raw_baseline(X_tr_raw)
    log_timed(
        f"  [PREPROCESS DONE] X_train={X_tr.shape} X_test={X_te.shape} raw_p={len(raw_names)}",
        t0,
    )

    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=int(rf_n_estimators),
        max_depth=rf_max_depth,
        min_samples_leaf=int(rf_min_samples_leaf),
        random_state=int(seed),
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    log_timed(f"  [RF FIT DONE] n_estimators={rf_n_estimators}", t0)

    t0 = time.perf_counter()
    vlm_direct = fit_direct_vlm(X_tr, y_tr)
    attr_direct_t = vlm_true_class_attributions(vlm_direct, X_te, y_te)
    attr_direct = aggregate_transformed_to_raw(attr_direct_t, groups)
    log_timed("  [GlobalVLM ATTR DONE]", t0)

    t0 = time.perf_counter()
    vlm_global = fit_rf_global_vlm_surrogate(
        X_train_raw=X_tr_raw,
        pre=pre,
        rf=rf,
        seed=int(seed),
        n_queries=int(surrogate_num_queries),
        real_multiplier=int(surrogate_real_multiplier),
    )
    attr_rf_global_t = vlm_true_class_attributions(vlm_global, X_te, y_te)
    attr_rf_global = aggregate_transformed_to_raw(attr_rf_global_t, groups)
    log_timed("  [RF_GlobalVLM ATTR DONE]", t0)

    t0 = time.perf_counter()
    attr_rf_shap_t = rf_shap_true_class(
        rf,
        X_te,
        y_te,
        shap_mode=str(shap_mode),
        background=X_tr,
        kernel_background_size=int(shap_background_size),
        kernel_nsamples=(kernel_shap_nsamples if str(kernel_shap_nsamples).lower() == "auto" else int(kernel_shap_nsamples)),
        kernel_batch_size=int(kernel_shap_batch_size),
        seed=int(seed),
        progress_every=int(progress_every),
    )
    attr_rf_shap = aggregate_transformed_to_raw(attr_rf_shap_t, groups)
    log_timed("  [RF_SHAP ATTR DONE]", t0)

    t0 = time.perf_counter()
    lime_explainer = make_lime_explainer(
        X_train=X_tr,
        class_names=[str(c) for c in rf.classes_],
        seed=int(seed),
        kernel_width=None,
    )
    p_t = int(X_te.shape[1])
    lime_rows_t = []
    lime_t0 = time.perf_counter()
    for i in range(X_te.shape[0]):
        if progress_every > 0 and (i == 0 or (i + 1) % progress_every == 0 or (i + 1) == X_te.shape[0]):
            elapsed = time.perf_counter() - lime_t0
            rate = elapsed / max(i + 1, 1)
            eta = rate * max(X_te.shape[0] - (i + 1), 0)
            print(
                f"      [RF_LIME] {i + 1}/{X_te.shape[0]} instances done "
                f"(elapsed={fmt_seconds(elapsed)}, eta={fmt_seconds(eta)})",
                flush=True,
            )
        lime_rows_t.append(
            lime_vector_for_class(
                explainer=lime_explainer,
                predict_proba_fn=rf.predict_proba,
                x0=X_te[i],
                target_class=int(y_te[i]),
                num_samples=int(lime_num_samples),
                p=p_t,
            )
        )
    attr_rf_lime_t = np.vstack(lime_rows_t)
    attr_rf_lime = aggregate_transformed_to_raw(attr_rf_lime_t, groups)
    log_timed("  [RF_LIME ATTR DONE]", t0)

    t0 = time.perf_counter()
    attr_rf_local_vlm_t = rf_local_vlm_true_class_lime_style(
        rf=rf,
        lime_explainer=lime_explainer,
        X_test=X_te,
        y_test=y_te,
        n_samples=int(local_vlm_num_samples),
        ridge_alpha=float(local_ridge_alpha),
        progress_every=int(progress_every),
    )
    attr_rf_local_vlm = aggregate_transformed_to_raw(attr_rf_local_vlm_t, groups)
    log_timed("  [RF_LocalVLM ATTR DONE]", t0)

    method_to_attr = {
        "GlobalVLM": attr_direct,
        "RF_GlobalVLM": attr_rf_global,
        "RF_SHAP": attr_rf_shap,
        "RF_LIME": attr_rf_lime,
        "RF_LocalVLM": attr_rf_local_vlm,
    }
    method_to_eval = {
        "GlobalVLM": (
            vlm_direct.predict_proba if str(global_vlm_eval_target) == "self" else rf.predict_proba,
            vlm_direct.classes_ if str(global_vlm_eval_target) == "self" else rf.classes_,
        ),
        "RF_GlobalVLM": (rf.predict_proba, rf.classes_),
        "RF_SHAP": (rf.predict_proba, rf.classes_),
        "RF_LIME": (rf.predict_proba, rf.classes_),
        "RF_LocalVLM": (rf.predict_proba, rf.classes_),
    }

    curve_frames: List[pd.DataFrame] = []
    auc_frames: List[pd.DataFrame] = []

    for method, attr in method_to_attr.items():
        t_eval = time.perf_counter()
        predict_proba_fn, eval_classes = method_to_eval[method]

        deletion_scores, insertion_scores, fractions = evaluate_insertion_deletion_raw_featurewise(
            predict_proba_fn=predict_proba_fn,
            classes=np.asarray(eval_classes),
            pre=pre,
            X_test_raw=X_te_raw,
            y_test=y_te,
            attributions_raw=attr,
            baseline_raw=baseline_raw,
            rank_mode=rank_mode,
        )
        log_timed(f"  [EVAL DONE] {method}", t_eval)
        curve_df = curve_rows_from_scores(
            dataset=dataset_name,
            task="classification",
            openml_task_id=int(task_id),
            openml_dataset_id=int(dataset_id),
            method=method,
            fractions=fractions,
            deletion_scores=deletion_scores,
            insertion_scores=insertion_scores,
        )
        auc_df = auc_rows_from_scores(
            dataset=dataset_name,
            task="classification",
            openml_task_id=int(task_id),
            openml_dataset_id=int(dataset_id),
            method=method,
            fractions=fractions,
            deletion_scores=deletion_scores,
            insertion_scores=insertion_scores,
        )
        curve_df["eval_target"] = ""
        auc_df["eval_target"] = ""

        if method == "GlobalVLM":
            curve_df["eval_target"] = str(global_vlm_eval_target)
            auc_df["eval_target"] = str(global_vlm_eval_target)
        elif method in {"RF_GlobalVLM", "RF_SHAP", "RF_LIME", "RF_LocalVLM"}:
            curve_df["eval_target"] = "rf"
            auc_df["eval_target"] = "rf"
        curve_df["shap_mode"] = str(shap_mode) if method == "RF_SHAP" else ""
        auc_df["shap_mode"] = str(shap_mode) if method == "RF_SHAP" else ""
        curve_frames.append(curve_df)
        auc_frames.append(auc_df)

    log_timed(f"  [DATASET DONE] {dataset_name}", dataset_t0)
    return pd.concat(curve_frames, ignore_index=True), pd.concat(auc_frames, ignore_index=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Raw-feature-wise faithfulness curves (insertion/deletion) for OpenML classification tasks."
    )
    ap.add_argument("--manifest", type=str, required=True, help="Path to openml_manifest_clf.csv")
    ap.add_argument("--out-curves-csv", type=str, required=True, help="Output CSV for the aggregated curves")
    ap.add_argument("--out-auc-csv", type=str, required=True, help="Output CSV for the AUC summary")
    ap.add_argument("--dataset-ids", type=str, default=None, help="Optional comma-separated OpenML dataset ids")
    ap.add_argument("--task-ids", type=str, default=None, help="Optional comma-separated OpenML task ids")
    ap.add_argument("--max-datasets", type=int, default=0, help="Process only the first N datasets from the manifest (0 = all)")
    ap.add_argument("--max-raw-features", type=int, default=800, help="Exclude datasets with manifest n_features above this threshold")
    ap.add_argument("--exclude-dataset-names", type=str, default="cnae-9,analcatdata_authorship", help="Comma-separated dataset names to exclude explicitly")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.30)
    ap.add_argument("--rf-n-estimators", type=int, default=200)
    ap.add_argument("--rf-max-depth", type=int, default=None)
    ap.add_argument("--rf-min-samples-leaf", type=int, default=1)
    ap.add_argument("--max-train-samples", type=int, default=5000, help="Cap training size per dataset; <=0 keeps all")
    ap.add_argument("--max-test-samples", type=int, default=400, help="Cap test size per dataset; <=0 keeps all")
    ap.add_argument("--shap-mode", type=str, default="tree", choices=SHAP_MODES, help="SHAP backend to use for RF_SHAP")
    ap.add_argument("--shap-background-size", type=int, default=100, help="Background rows used by KernelSHAP")
    ap.add_argument("--kernel-shap-nsamples", type=str, default=1000, help="KernelSHAP nsamples parameter: integer or 'auto'")
    ap.add_argument("--kernel-shap-batch-size", type=int, default=25, help="Batch size for KernelSHAP explanations")
    ap.add_argument("--lime-num-samples", type=int, default=1000, help="Neighborhood size for LIME")
    ap.add_argument("--local-vlm-num-samples", type=int, default=1000, help="Neighborhood size for the local VLM surrogate; use same as LIME for parity")
    ap.add_argument("--local-ridge-alpha", type=float, default=1e-3, help="Ridge stabilization for RF_LocalVLM")
    ap.add_argument("--surrogate-num-queries", type=int, default=5000, help="Synthetic oracle queries for RF_GlobalVLM")
    ap.add_argument("--surrogate-real-multiplier", type=int, default=1, help="How many copies of the real train set to mix with synthetic oracle queries")
    ap.add_argument("--rank-mode", type=str, default="abs_desc", choices=["signed_desc", "positive_then_rest", "abs_desc"], help="Feature ranking used by insertion/deletion")
    ap.add_argument("--progress-every", type=int, default=25)
    ap.add_argument(
        "--global-vlm-eval-target",
        type=str,
        default="self",
        choices=["rf", "self"],
        help="Evaluation target for GlobalVLM: rf = evaluate on Random Forest, self = evaluate on the VLM itself",
    )
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()

    manifest = pd.read_csv(args.manifest)
    if "task_kind" in manifest.columns:
        manifest = manifest[manifest["task_kind"].astype(str) == "classification"].copy()

    dataset_ids = parse_int_list(args.dataset_ids)
    if dataset_ids is not None:
        manifest = manifest[manifest["dataset_id"].isin(dataset_ids)].copy()

    task_ids = parse_int_list(args.task_ids)
    if task_ids is not None:
        manifest = manifest[manifest["task_id"].isin(task_ids)].copy()

    if int(args.max_raw_features) > 0 and "n_features" in manifest.columns:
        manifest = manifest[manifest["n_features"].astype(int) <= int(args.max_raw_features)].copy()

    excluded_names = set(parse_str_list(args.exclude_dataset_names))
    if excluded_names and "dataset_name" in manifest.columns:
        manifest = manifest[~manifest["dataset_name"].astype(str).str.lower().isin(excluded_names)].copy()

    if int(args.max_datasets) > 0:
        manifest = manifest.head(int(args.max_datasets)).copy()

    curves_path = Path(args.out_curves_csv)
    auc_path = Path(args.out_auc_csv)
    ensure_parent(curves_path)
    ensure_parent(auc_path)

    if curves_path.exists():
        curves_path.unlink()
    if auc_path.exists():
        auc_path.unlink()

    print(f"[INIT] {len(manifest)} classification datasets", flush=True)

    for i, (_, row) in enumerate(manifest.iterrows(), start=1):
        task_id = int(row["task_id"])
        dataset_id = int(row["dataset_id"])
        dataset_name = str(row.get("dataset_name", dataset_id))
        print(f"[{i}/{len(manifest)}] task_id={task_id} dataset_id={dataset_id} dataset={dataset_name}", flush=True)

        curves_df, auc_df = run_one_dataset(
            task_id=task_id,
            dataset_id=dataset_id,
            test_size=float(args.test_size),
            seed=int(args.seed),
            rf_n_estimators=int(args.rf_n_estimators),
            rf_max_depth=args.rf_max_depth,
            rf_min_samples_leaf=int(args.rf_min_samples_leaf),
            max_train_samples=int(args.max_train_samples),
            max_test_samples=int(args.max_test_samples),
            shap_mode=str(args.shap_mode),
            shap_background_size=int(args.shap_background_size),
            kernel_shap_nsamples=str(args.kernel_shap_nsamples),
            kernel_shap_batch_size=int(args.kernel_shap_batch_size),
            lime_num_samples=int(args.lime_num_samples),
            local_vlm_num_samples=int(args.local_vlm_num_samples),
            local_ridge_alpha=float(args.local_ridge_alpha),
            surrogate_num_queries=int(args.surrogate_num_queries),
            surrogate_real_multiplier=int(args.surrogate_real_multiplier),
            rank_mode=str(args.rank_mode),
            progress_every=int(args.progress_every),
            global_vlm_eval_target=str(args.global_vlm_eval_target)
        )

        t_write = time.perf_counter()
        append_csv(curves_df, curves_path)
        append_csv(auc_df, auc_path)
        log_timed("  [WRITE DONE]", t_write)

    print(f"[DONE] curves -> {curves_path}", flush=True)
    print(f"[DONE] auc    -> {auc_path}", flush=True)


if __name__ == "__main__":
    main()
