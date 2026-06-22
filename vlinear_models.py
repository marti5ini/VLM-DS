# vlinear_models.py
from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, Literal, Union

from sklearn.base import BaseEstimator, RegressorMixin, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted

ArrayLike = Union[np.ndarray]


class _DesignUtils:
    @staticmethod
    def _residualize(Y: np.ndarray, W: np.ndarray) -> np.ndarray:
        """
        Residualize Y w.r.t. columns of W via least squares, returning Y - Proj_W(Y).
        """
        if W.size == 0 or W.shape[1] == 0:
            return Y
        B, *_ = np.linalg.lstsq(W, Y, rcond=None)
        return Y - W @ B

    @staticmethod
    def _check_bisigned(X: np.ndarray) -> bool:
        """
        Returns True iff every feature has at least one positive and one negative value.
        """
        pos = (X > 0).any(axis=0)
        neg = (X < 0).any(axis=0)
        return bool(np.all(pos & neg))


class VBase(BaseEstimator):
    """
    Shared utilities for VLinear-family estimators.
    """

    def __init__(
        self,
        *,
        fit_intercept: bool = True,
        enforce_bisigned: bool = False,
        degeneracy: Literal["min_norm", "raise"] = "min_norm",
        v_strength: float = 1.0,
    ):
        self.fit_intercept = bool(fit_intercept)
        self.enforce_bisigned = bool(enforce_bisigned)
        self.degeneracy = degeneracy
        self.v_strength = float(v_strength)

        # Learned during fit
        self.max_abs_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None

    # -------------------------
    # Validation & transformations
    # -------------------------
    def _validate_X(self, X) -> np.ndarray:
        X = check_array(X, accept_sparse=False, dtype=float)
        return X

    def _validate_X_fitted(self, X) -> np.ndarray:
        check_is_fitted(self, ["max_abs_", "n_features_in_"])
        X = self._validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Incompatible number of features: got {X.shape[1]}, expected {self.n_features_in_}."
            )
        return X

    def _fit_set_max_abs(self, X: np.ndarray) -> None:
        self.n_features_in_ = int(X.shape[1])
        self.max_abs_ = np.max(np.abs(X), axis=0)

    @staticmethod
    def _zero_one_from_max_abs(X: np.ndarray, max_abs: np.ndarray, *, clip: bool = True) -> np.ndarray:
        """
        Pure transformation: Z = 1 - |X| / max_abs, with optional clipping to [0, 1].
        """
        max_abs = np.asarray(max_abs, dtype=float)
        max_abs_safe = np.where(max_abs == 0.0, 1.0, max_abs)
        Z = 1.0 - (np.abs(X) / max_abs_safe)
        if clip:
            Z = np.clip(Z, 0.0, 1.0)
        return Z

    def _transform_Z_fit(self, X: np.ndarray) -> np.ndarray:
        """
        Z-transform used during fit, after max_abs_ has been set.
        """
        if self.max_abs_ is None:
            raise RuntimeError("Internal error: max_abs_ must be set before calling _transform_Z_fit.")
        Z = self._zero_one_from_max_abs(X, self.max_abs_, clip=True)
        return self.v_strength * Z

    def _transform_Z(self, X: np.ndarray) -> np.ndarray:
        """
        Z-transform at inference time (requires fitted max_abs_).
        """
        check_is_fitted(self, ["max_abs_", "n_features_in_"])
        Z = self._zero_one_from_max_abs(X, self.max_abs_, clip=True)
        return self.v_strength * Z

    def _design_matrix_fit(self, X: np.ndarray) -> np.ndarray:
        """
        Design matrix during fit: [1, X, Z] if fit_intercept else [X, Z].
        """
        Z = self._transform_Z_fit(X)
        if self.fit_intercept:
            return np.hstack([np.ones((X.shape[0], 1), dtype=float), X, Z])
        return np.hstack([X, Z])

    def _design_matrix(self, X: np.ndarray) -> np.ndarray:
        """
        Design matrix at inference: [1, X, Z] if fit_intercept else [X, Z].
        """
        Z = self._transform_Z(X)
        if self.fit_intercept:
            return np.hstack([np.ones((X.shape[0], 1), dtype=float), X, Z])
        return np.hstack([X, Z])

    def _check_and_handle_degeneracy(self, X: np.ndarray) -> None:
        if self.enforce_bisigned and not _DesignUtils._check_bisigned(X):
            raise ValueError(
                "VLinear models require both positive and negative values per feature when enforce_bisigned=True."
            )

    def _split_linear_coef(self, w: np.ndarray, p: int) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Split w into (intercept, beta, gamma) following the design matrix layout.
        """
        if self.fit_intercept:
            intercept = float(w[0])
            beta = w[1 : 1 + p].copy()
            gamma = w[1 + p : 1 + 2 * p].copy()
            return intercept, beta, gamma
        else:
            intercept = 0.0
            beta = w[:p].copy()
            gamma = w[p : 2 * p].copy()
            return intercept, beta, gamma


class VLinearRegression(VBase, RegressorMixin):
    """
    VLinear regression with optional penalties:
      - penalty=None : least squares (stable via lstsq; optional profiled variant)
      - penalty='l2' : ridge
      - penalty='l1' : lasso via coordinate descent
      - penalty='elasticnet' : elastic net via coordinate descent
    """

    def __init__(
        self,
        penalty: Optional[str] = None,
        alpha: float = 0.0,
        l1_ratio: float = 0.5,
        fit_intercept: bool = True,
        profiled: bool = False,
        enforce_bisigned: bool = False,
        degeneracy: Literal["min_norm", "raise"] = "min_norm",
        tiny_ridge: float = 1e-8,
        v_strength: float = 1.0,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ):
        super().__init__(
            fit_intercept=fit_intercept,
            enforce_bisigned=enforce_bisigned,
            degeneracy=degeneracy,
            v_strength=v_strength,
        )
        self.penalty = penalty
        self.alpha = float(alpha)
        self.l1_ratio = float(l1_ratio)
        self.profiled = bool(profiled)
        self.tiny_ridge = float(tiny_ridge)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        self.intercept_: Optional[float] = None
        self.beta_: Optional[np.ndarray] = None
        self.gamma_: Optional[np.ndarray] = None

    def fit(self, X, y):
        X = self._validate_X(X)
        y = np.asarray(y, dtype=float).reshape(-1)
        if y.shape[0] != X.shape[0]:
            raise ValueError("X and y have incompatible shapes.")

        self._check_and_handle_degeneracy(X)
        self._fit_set_max_abs(X)

        n, p = X.shape
        Z = self._transform_Z_fit(X)

        # Centralized design matrix
        D = self._design_matrix_fit(X)

        pen = None if self.penalty is None else str(self.penalty).lower()

        # -------------------------
        # Unpenalized least squares
        # -------------------------
        if pen is None:
            if self.profiled and self.fit_intercept:
                # Profile out (intercept, gamma) in a two-step residualized solve.
                W = np.hstack([np.ones((n, 1), dtype=float), Z])  # [1, Z]
                y_r = _DesignUtils._residualize(y.reshape(-1, 1), W).reshape(-1)
                X_r = _DesignUtils._residualize(X, W)
                beta_hat, *_ = np.linalg.lstsq(X_r, y_r, rcond=None)

                r = y - X @ beta_hat
                G = W  # [1, Z]
                g_params, *_ = np.linalg.lstsq(G, r, rcond=None)
                intercept_hat = float(g_params[0])
                gamma_hat = g_params[1:].copy()

                self.intercept_ = intercept_hat
                self.beta_ = beta_hat.copy()
                self.gamma_ = gamma_hat
                return self

            # Stable least squares (minimum-norm if rank-deficient)
            w, residuals, rank, s = np.linalg.lstsq(D, y, rcond=None)
            if self.degeneracy == "raise" and rank < D.shape[1]:
                raise np.linalg.LinAlgError(
                    f"Rank-deficient design matrix: rank={rank} < {D.shape[1]}."
                )

            self.intercept_, self.beta_, self.gamma_ = self._split_linear_coef(w, p)
            return self

        # -------------------------
        # L2 (ridge)
        # -------------------------
        if pen == "l2":
            q = D.shape[1]
            P = np.eye(q, dtype=float)
            if self.fit_intercept:
                P[0, 0] = 0.0  # do not penalize intercept
            A = D.T @ D + self.alpha * P
            b = D.T @ y
            try:
                w = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                if self.degeneracy == "raise":
                    raise
                # mild stabilizer
                w = np.linalg.lstsq(A + self.tiny_ridge * np.eye(q), b, rcond=None)[0]

            self.intercept_, self.beta_, self.gamma_ = self._split_linear_coef(w, p)
            return self

        # -------------------------
        # L1 / ElasticNet (coordinate descent)
        # -------------------------
        if pen in ("l1", "elasticnet"):
            # Centering for intercept handling:
            if self.fit_intercept:
                y_c = y - y.mean()
                D_use = D.copy()
                # do not center intercept column
                D_use[:, 1:] -= D_use[:, 1:].mean(axis=0)
                base_intercept = float(y.mean())
            else:
                y_c = y
                D_use = D
                base_intercept = 0.0

            if pen == "l1":
                l1 = self.alpha
                l2 = 0.0
            else:
                l1 = self.alpha * self.l1_ratio
                l2 = self.alpha * (1.0 - self.l1_ratio)

            q = D_use.shape[1]
            w = np.zeros(q, dtype=float)

            # Intercept is never penalized
            penalize = np.ones(q, dtype=bool)
            if self.fit_intercept:
                penalize[0] = False

            col_norm2 = np.sum(D_use * D_use, axis=0)
            col_norm2 = np.where(col_norm2 == 0.0, 1e-12, col_norm2)

            # residual-based coordinate descent (much faster)
            r = y_c - D_use @ w  # initial residual

            for _ in range(self.max_iter):
                max_delta = 0.0
                for j in range(q):
                    # add back feature j contribution to form partial residual
                    r_j = r + D_use[:, j] * w[j]
                    rho = float(D_use[:, j].T @ r_j)

                    if penalize[j]:
                        denom = col_norm2[j] + l2
                        if rho > l1:
                            w_new = (rho - l1) / denom
                        elif rho < -l1:
                            w_new = (rho + l1) / denom
                        else:
                            w_new = 0.0
                    else:
                        w_new = rho / col_norm2[j]

                    delta = w_new - w[j]
                    if delta != 0.0:
                        w[j] = w_new
                        r -= D_use[:, j] * delta  # keep residual updated
                        if abs(delta) > max_delta:
                            max_delta = abs(delta)

                if max_delta < self.tol:
                    break

            if self.fit_intercept:
                w0 = w[0]
                w_lin = w[1:]
                intercept = base_intercept + w0
            else:
                w_lin = w
                intercept = 0.0

            beta = w_lin[:p].copy()
            gamma = w_lin[p:].copy()

            self.intercept_ = float(intercept)
            self.beta_ = beta
            self.gamma_ = gamma
            return self

        raise ValueError(f"Unsupported penalty type: {self.penalty!r}")

    def predict(self, X):
        check_is_fitted(self, ["max_abs_", "beta_", "gamma_", "intercept_", "n_features_in_"])
        X = self._validate_X_fitted(X)
        Z = self._transform_Z(X)
        return float(self.intercept_) + X @ self.beta_ + Z @ self.gamma_

    def local_explanation(self, X, centered: bool = True) -> np.ndarray:
        check_is_fitted(self, ["max_abs_", "beta_", "gamma_", "intercept_", "n_features_in_"])
        X = self._validate_X_fitted(X)
        Z = self._transform_Z(X)

        if centered:
            x_bar = np.mean(X, axis=0)
            z_bar = np.mean(Z, axis=0)
            return (X - x_bar) * self.beta_ + (Z - z_bar) * self.gamma_
        else:
            return X * self.beta_ + Z * self.gamma_

    def global_explanation(
        self,
        X: Optional[np.ndarray] = None,
        mode: Literal["tilt_asym", "polar", "mean_contribution"] = "tilt_asym",
    ):
        check_is_fitted(self, ["max_abs_", "beta_", "gamma_", "intercept_", "n_features_in_"])
        M = np.asarray(self.max_abs_, dtype=float)
        Msafe = np.where(M == 0.0, 1.0, M)

        if mode == "tilt_asym":
            return self.beta_.copy(), self.gamma_ / Msafe

        if mode == "polar":
            g_over_M = self.gamma_ / Msafe
            E = np.sqrt(self.beta_**2 + g_over_M**2)
            phi = np.arctan2(g_over_M, self.beta_)
            return E, phi

        if mode == "mean_contribution":
            if X is None:
                raise ValueError("X must be provided for mode='mean_contribution'.")
            X = self._validate_X_fitted(X)
            Z = self._transform_Z(X)
            return np.mean(X * self.beta_ + Z * self.gamma_, axis=0)

        raise ValueError(f"Unknown mode: {mode!r}")

    def score(self, X, y):
        from sklearn.metrics import r2_score

        y = np.asarray(y, dtype=float).reshape(-1)
        y_pred = self.predict(X)
        return r2_score(y, y_pred)


class VLogisticRegression(VBase, ClassifierMixin):
    """
    VLogisticRegression:
      - OvR training by Newton/IRLS per class
      - Binary case stores both:
          * _w_bin_ (true separator)
          * coef_ as [-w, +w] for consistent decision_function and explanations
      - predict_proba:
          * binary: sigmoid(score for positive class)
          * multiclass: OvR sigmoid + row normalization (heuristic, not multinomial)
    """

    def __init__(
        self,
        C: float = 1.0,
        fit_intercept: bool = True,
        max_iter: int = 200,
        tol: float = 1e-6,
        enforce_bisigned: bool = False,
        degeneracy: Literal["min_norm", "raise"] = "min_norm",
        v_strength: float = 1.0,
    ):
        super().__init__(
            fit_intercept=fit_intercept,
            enforce_bisigned=enforce_bisigned,
            degeneracy=degeneracy,
            v_strength=v_strength,
        )
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        self.classes_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self._w_bin_: Optional[np.ndarray] = None

    @staticmethod
    def _sigmoid(t: np.ndarray) -> np.ndarray:
        """
        Numerically stable sigmoid applied elementwise.
        """
        t = np.asarray(t, dtype=float)
        out = np.empty_like(t, dtype=float)

        pos = t >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))

        exp_t = np.exp(t[~pos])  # safe because t[~pos] < 0
        out[~pos] = exp_t / (1.0 + exp_t)
        return out

    def _fit_binary_from_design(self, D: np.ndarray, y01: np.ndarray) -> np.ndarray:
        """
        Fit a binary classifier by Newton/IRLS on design matrix D and labels y01 in {0,1}.
        L2 penalty with strength lam = 1/C, intercept unpenalized.
        """
        y01 = np.asarray(y01, dtype=float).reshape(-1)
        n, q = D.shape

        w = np.zeros(q, dtype=float)
        lam = 1.0 / max(self.C, 1e-12)

        P = np.eye(q, dtype=float)
        if self.fit_intercept:
            P[0, 0] = 0.0

        # Newton iterations
        for _ in range(self.max_iter):
            z = D @ w
            p = self._sigmoid(z)

            # weights for IRLS
            W = p * (1.0 - p)
            # Avoid exact zeros causing singular Hessian
            W = np.clip(W, 1e-12, np.inf)

            # Hessian and gradient
            XWX = D.T @ (W[:, None] * D)
            grad = D.T @ (y01 - p) - lam * (P @ w)
            H = XWX + lam * P

            try:
                delta = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                if self.degeneracy == "raise":
                    raise
                delta = np.linalg.lstsq(H, grad, rcond=None)[0]

            w_new = w + delta
            if np.linalg.norm(delta) < self.tol * (1.0 + np.linalg.norm(w)):
                w = w_new
                break
            w = w_new

        return w

    def fit(self, X, y):
        X = self._validate_X(X)
        y = np.asarray(y)

        self._check_and_handle_degeneracy(X)
        self._fit_set_max_abs(X)

        classes = np.unique(y)
        self.classes_ = classes
        K = int(classes.size)

        D = self._design_matrix_fit(X)

        if K == 2:
            y01 = (y == classes[1]).astype(float)
            w = self._fit_binary_from_design(D, y01)
            self._w_bin_ = w.copy()

            # store as two rows for consistent decision_function / explanations
            self.coef_ = np.vstack([-w, w])
            return self

        # OvR: one w per class
        ws = []
        for c in classes:
            yk = (y == c).astype(float)
            w = self._fit_binary_from_design(D, yk)
            ws.append(w)
        self.coef_ = np.vstack(ws)
        self._w_bin_ = None
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        X = self._validate_X_fitted(X)
        D = self._design_matrix(X)
        return D @ self.coef_.T

    def predict_proba(self, X):
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        scores = self.decision_function(X)

        if self.classes_.size == 2:
            # With coef_ = [-w, +w], positive-class score is scores[:,1] = D@w
            logit = scores[:, 1]
            p1 = self._sigmoid(logit)
            p1 = np.clip(p1, 1e-15, 1.0 - 1e-15)
            return np.column_stack([1.0 - p1, p1])

        # OvR heuristic: sigmoid then normalize
        P = self._sigmoid(scores)
        P = np.clip(P, 1e-15, 1.0 - 1e-15)
        row_sum = P.sum(axis=1, keepdims=True)
        return P / (row_sum + 1e-12)

    def predict(self, X):
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def local_explanation(self, X, centered: bool = True) -> np.ndarray:
        """
        Per-sample, per-class, per-feature contribution tensor of shape (n, K, p).
        """
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        X = self._validate_X_fitted(X)
        Z = self._transform_Z(X)

        x_bar = X.mean(axis=0) if centered else 0.0
        z_bar = Z.mean(axis=0) if centered else 0.0

        n, p = X.shape
        K = int(self.classes_.size)
        out = np.zeros((n, K, p), dtype=float)

        for k in range(K):
            if self.fit_intercept:
                beta = self.coef_[k, 1 : 1 + p]
                gamma = self.coef_[k, 1 + p : 1 + 2 * p]
            else:
                beta = self.coef_[k, :p]
                gamma = self.coef_[k, p : 2 * p]
            out[:, k, :] = (X - x_bar) * beta + (Z - z_bar) * gamma

        return out

    def global_explanation(self):
        """
        Returns (beta, gamma_over_M) of shape (K, p) each.
        """
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        M = np.asarray(self.max_abs_, dtype=float)
        Msafe = np.where(M == 0.0, 1.0, M)

        p = int(self.n_features_in_)
        K = int(self.classes_.size)

        beta = np.zeros((K, p), dtype=float)
        gamma_over_M = np.zeros((K, p), dtype=float)

        for k in range(K):
            if self.fit_intercept:
                beta_k = self.coef_[k, 1 : 1 + p]
                gamma_k = self.coef_[k, 1 + p : 1 + 2 * p]
            else:
                beta_k = self.coef_[k, :p]
                gamma_k = self.coef_[k, p : 2 * p]
            beta[k] = beta_k
            gamma_over_M[k] = gamma_k / Msafe

        return beta, gamma_over_M

    def score(self, X, y):
        from sklearn.metrics import accuracy_score

        y = np.asarray(y)
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)


class VRidgeClassifier(VBase, ClassifierMixin):
    """
    Multi-class ridge classifier on the VLinear design matrix via one-vs-rest regression on +/-1 targets.
    Prediction is argmax of linear scores.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        enforce_bisigned: bool = False,
        degeneracy: Literal["min_norm", "raise"] = "min_norm",
        v_strength: float = 1.0,
    ):
        super().__init__(
            fit_intercept=fit_intercept,
            enforce_bisigned=enforce_bisigned,
            degeneracy=degeneracy,
            v_strength=v_strength,
        )
        self.alpha = float(alpha)

        self.classes_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None

    def fit(self, X, y):
        X = self._validate_X(X)
        y = np.asarray(y)

        self._check_and_handle_degeneracy(X)
        self._fit_set_max_abs(X)

        D = self._design_matrix_fit(X)
        n, q = D.shape

        classes = np.unique(y)
        self.classes_ = classes
        K = int(classes.size)

        P = np.eye(q, dtype=float)
        if self.fit_intercept:
            P[0, 0] = 0.0

        A = D.T @ D + self.alpha * P
        # Slight stabilizer only when degeneracy is tolerated
        if self.degeneracy == "min_norm":
            A = A + 1e-12 * np.eye(q, dtype=float)

        Ws = np.zeros((K, q), dtype=float)
        Dt = D.T
        for k, c in enumerate(classes):
            yk = (y == c).astype(float) * 2.0 - 1.0
            b = Dt @ yk
            try:
                w = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                if self.degeneracy == "raise":
                    raise
                w = np.linalg.lstsq(A, b, rcond=None)[0]
            Ws[k] = w

        self.coef_ = Ws
        return self

    def decision_function(self, X):
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        X = self._validate_X_fitted(X)
        D = self._design_matrix(X)
        return D @ self.coef_.T

    def predict(self, X):
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def local_explanation(self, X, centered: bool = True) -> np.ndarray:
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        X = self._validate_X_fitted(X)
        Z = self._transform_Z(X)

        x_bar = X.mean(axis=0) if centered else 0.0
        z_bar = Z.mean(axis=0) if centered else 0.0

        n, p = X.shape
        K = int(self.classes_.size)
        out = np.zeros((n, K, p), dtype=float)

        for k in range(K):
            if self.fit_intercept:
                beta = self.coef_[k, 1 : 1 + p]
                gamma = self.coef_[k, 1 + p : 1 + 2 * p]
            else:
                beta = self.coef_[k, :p]
                gamma = self.coef_[k, p : 2 * p]
            out[:, k, :] = (X - x_bar) * beta + (Z - z_bar) * gamma

        return out

    def global_explanation(self):
        check_is_fitted(self, ["coef_", "classes_", "max_abs_", "n_features_in_"])
        M = np.asarray(self.max_abs_, dtype=float)
        Msafe = np.where(M == 0.0, 1.0, M)

        p = int(self.n_features_in_)
        K = int(self.classes_.size)

        beta = np.zeros((K, p), dtype=float)
        gamma_over_M = np.zeros((K, p), dtype=float)

        for k in range(K):
            if self.fit_intercept:
                beta_k = self.coef_[k, 1 : 1 + p]
                gamma_k = self.coef_[k, 1 + p : 1 + 2 * p]
            else:
                beta_k = self.coef_[k, :p]
                gamma_k = self.coef_[k, p : 2 * p]
            beta[k] = beta_k
            gamma_over_M[k] = gamma_k / Msafe

        return beta, gamma_over_M

    def score(self, X, y):
        from sklearn.metrics import accuracy_score

        y = np.asarray(y)
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)