from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class TrendTerm:
    name: str
    kind: str  # intercept/main/interaction/quadratic
    idx: Tuple[int, ...]  # indices into numeric coded vector
    power: Tuple[int, ...]  # power for each idx (quadratic -> (2,))

    def eval_numpy(self, X: np.ndarray) -> np.ndarray:
        # X: (n, d_num)
        if self.kind == "intercept":
            return np.ones((X.shape[0],), dtype=np.float32)
        if self.kind == "main":
            i = self.idx[0]
            return X[:, i].astype(np.float32)
        if self.kind == "quadratic":
            i = self.idx[0]
            return (X[:, i] ** 2).astype(np.float32)
        if self.kind == "interaction":
            i, j = self.idx
            return (X[:, i] * X[:, j]).astype(np.float32)
        raise ValueError(f"Unknown term kind: {self.kind}")


@dataclass
class TrendSpec:
    num_cols: List[str]
    terms: List[TrendTerm]
    beta_prior: np.ndarray  # (p,)
    precision_prior: np.ndarray  # (p,p)
    phi_transform: Optional[np.ndarray] = None  # (p,p) right-multiplier applied to phi basis

    def n_terms(self) -> int:
        return len(self.terms)

    def build_phi_numpy(self, X_num_coded: np.ndarray) -> np.ndarray:
        feats = [t.eval_numpy(X_num_coded) for t in self.terms]
        Phi = np.stack(feats, axis=1).astype(np.float32)
        if self.phi_transform is not None:
            Phi = (Phi @ self.phi_transform.astype(np.float32)).astype(np.float32)
        return Phi


def _parse_trend_term(name: str, num_cols: List[str]) -> TrendTerm:
    # Name conventions from statsmodels formula
    if name == "Intercept":
        return TrendTerm(name=name, kind="intercept", idx=(), power=())
    if name.startswith("I(") and "** 2" in name:
        # I(x ** 2)
        # extract column name between 'I(' and ' **'
        inside = name[len("I("):-1]  # e.g. "x1 ** 2"
        col = inside.split("**")[0].strip()
        i = num_cols.index(col)
        return TrendTerm(name=name, kind="quadratic", idx=(i,), power=(2,))
    if ":" in name:
        a, b = [s.strip() for s in name.split(":")]
        i = num_cols.index(a)
        j = num_cols.index(b)
        return TrendTerm(name=name, kind="interaction", idx=(i, j), power=(1, 1))
    # otherwise numeric main
    if name in num_cols:
        i = num_cols.index(name)
        return TrendTerm(name=name, kind="main", idx=(i,), power=(1,))
    # If unknown, treat as intercept-like (should not happen for selected terms)
    return TrendTerm(name=name, kind="intercept", idx=(), power=())


def build_trend_spec(
    *,
    num_cols: List[str],
    trend_terms: List[str],
    beta: np.ndarray,
    cov: np.ndarray,
    alpha_ridge: float = 0.0,
) -> TrendSpec:
    terms = [_parse_trend_term(n, num_cols) for n in trend_terms]
    beta = np.asarray(beta, dtype=np.float64).reshape(-1)
    cov = np.asarray(cov, dtype=np.float64)
    # add ridge to covariance inverse for numerical stability if requested
    # precision = inv(cov + alpha*I)
    jitter = 1e-9
    cov_reg = cov + (alpha_ridge + jitter) * np.eye(cov.shape[0], dtype=np.float64)
    prec = np.linalg.inv(cov_reg)
    return TrendSpec(
        num_cols=num_cols,
        terms=terms,
        beta_prior=beta.astype(np.float32),
        precision_prior=prec.astype(np.float32),
        phi_transform=None,
    )


def orthonormalize_phi(
    Phi: np.ndarray,
    *,
    beta_prior: np.ndarray,
    precision_prior: np.ndarray,
    eps: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''
    Compute T such that Phi' = Phi @ T has (approximately) orthonormal columns using QR on Phi.

    If Phi = Q R, then Phi @ inv(R) = Q. We return T = inv(R).

    Under the reparametrization w = T w', the prior transforms as:
      beta' = T^{-1} beta
      P'    = T^T P T
    '''
    # QR decomposition
    Q, R = np.linalg.qr(Phi.astype(np.float64), mode="reduced")
    # Stabilize R inversion
    diag = np.diag(R)
    diag = np.where(np.abs(diag) < eps, np.sign(diag) * eps + eps, diag)
    R_stable = R.copy()
    np.fill_diagonal(R_stable, diag)
    T = np.linalg.inv(R_stable)

    beta = beta_prior.astype(np.float64)
    P = precision_prior.astype(np.float64)
    beta_prime = np.linalg.solve(T, beta)  # T^{-1} beta
    P_prime = (T.T @ P @ T)

    return T.astype(np.float32), beta_prime.astype(np.float32), P_prime.astype(np.float32)
