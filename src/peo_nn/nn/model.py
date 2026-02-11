from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from ..doe.spec import TrendSpec
from .losses import predictive_aleatoric_var, sigma2_from_raw


def _make_mlp(in_dim: int, hidden_sizes: Tuple[int, ...], dropout: float, activation: str) -> nn.Sequential:
    act = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}.get(activation.lower(), nn.ReLU)
    layers: List[nn.Module] = []
    d = in_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(d, h))
        layers.append(act())
        if dropout and dropout > 0:
            layers.append(nn.Dropout(dropout))
        d = h
    return nn.Sequential(*layers)


class DOETrendResidualNet(nn.Module):
    """Hybrid surrogate: DoE trend + residual neural net.

    forward() returns:
      mean, raw_var, Phi, trend, resid

    where:
      mean  = trend + resid
      trend = Phi(x) @ w_trend
      resid = NN(x)
    """

    def __init__(
        self,
        *,
        d_num: int,
        d_cat: int,
        trend_spec: TrendSpec,
        hidden_sizes: Tuple[int, ...] = (128, 128),
        dropout: float = 0.05,
        activation: str = "relu",
        likelihood: str = "student_t",
        student_t_df: float = 4.0,
        variance_param: str = "softplus",
        sigma_floor: float = 1e-3,
        resid_prior_enabled: bool = False,
        resid_prior_gamma_a: float = 2.0,
        resid_prior_gamma_b: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_num = int(d_num)
        self.d_cat = int(d_cat)
        self.likelihood = str(likelihood)
        self.student_t_df = float(student_t_df)
        self.variance_param = str(variance_param)
        self.sigma_floor = float(sigma_floor)

        self.term_kinds: List[str] = [t.kind for t in trend_spec.terms]
        self.term_idx: List[Tuple[int, ...]] = [t.idx for t in trend_spec.terms]

        p = len(trend_spec.terms)
        # Trend weights in the (possibly transformed) basis
        self.w_trend = nn.Parameter(torch.zeros((p,), dtype=torch.float32))

        # Store priors as buffers
        self.register_buffer("beta_prior", torch.tensor(trend_spec.beta_prior, dtype=torch.float32))
        self.register_buffer("precision_prior", torch.tensor(trend_spec.precision_prior, dtype=torch.float32))
        if trend_spec.phi_transform is not None:
            self.register_buffer("phi_transform", torch.tensor(trend_spec.phi_transform, dtype=torch.float32))
        else:
            self.phi_transform = None

        # Posterior covariance buffer (filled when bayes_update_trend is called)
        self.register_buffer("posterior_cov", torch.zeros((p, p), dtype=torch.float32))
        self.register_buffer("posterior_cov_valid", torch.zeros((1,), dtype=torch.float32))

        in_dim = self.d_num + self.d_cat
        self.residual_body = _make_mlp(in_dim, hidden_sizes, dropout, activation)
        last_dim = hidden_sizes[-1] if len(hidden_sizes) > 0 else in_dim
        self.mean_head = nn.Linear(last_dim, 1)
        self.var_head = nn.Linear(last_dim, 1)

        # v3.1: DoE-informed hierarchical prior for residual network input weights
        self.resid_prior_enabled = bool(resid_prior_enabled)
        self.resid_prior_gamma_a = float(resid_prior_gamma_a)
        self.resid_prior_gamma_b = float(resid_prior_gamma_b)
        self.register_buffer("resid_in_weights", torch.ones((in_dim,), dtype=torch.float32))
        if self.resid_prior_enabled:
            # learnable precision (Gamma hyperprior in resid_prior_loss)
            self.log_resid_precision = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.log_resid_precision = None

    def build_phi(self, x_num: torch.Tensor) -> torch.Tensor:
        # x_num: (n, d_num) coded in [-1,1]
        n = x_num.shape[0]
        feats: List[torch.Tensor] = []
        for kind, idx in zip(self.term_kinds, self.term_idx):
            if kind == "intercept":
                feats.append(torch.ones((n, 1), device=x_num.device, dtype=x_num.dtype))
            elif kind == "main":
                feats.append(x_num[:, idx[0] : idx[0] + 1])
            elif kind == "quadratic":
                feats.append(x_num[:, idx[0] : idx[0] + 1] ** 2)
            elif kind == "interaction":
                i, j = idx
                feats.append((x_num[:, i : i + 1] * x_num[:, j : j + 1]))
            else:
                feats.append(torch.ones((n, 1), device=x_num.device, dtype=x_num.dtype))
        Phi = torch.cat(feats, dim=1)
        if self.phi_transform is not None:
            Phi = Phi @ self.phi_transform
        return Phi

    def forward(
        self, x_num: torch.Tensor, x_cat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Phi = self.build_phi(x_num)
        x = torch.cat([x_num, x_cat], dim=1)
        h = self.residual_body(x)
        resid = self.mean_head(h).squeeze(-1)
        raw_var = self.var_head(h).squeeze(-1)
        trend = (Phi @ self.w_trend).squeeze(-1)
        mean = trend + resid
        return mean, raw_var, Phi, trend, resid

    def prior_loss(self) -> torch.Tensor:
        d = self.w_trend - self.beta_prior
        return (d.unsqueeze(0) @ self.precision_prior @ d.unsqueeze(1)).squeeze()


    def set_resid_in_weights(self, w: "np.ndarray") -> None:
        """Set per-input weights for the residual hierarchical prior.

        Parameters
        - w: array of shape (d_num + d_cat,). Larger values imply *stronger*
          shrinkage on weights connected to that input dimension.
        """
        import numpy as np

        w = np.asarray(w, dtype=np.float32).reshape(-1)
        if w.shape[0] != int(self.resid_in_weights.shape[0]):
            raise ValueError(
                f"resid_in_weights length mismatch: got {w.shape[0]} expected {int(self.resid_in_weights.shape[0])}"
            )
        with torch.no_grad():
            self.resid_in_weights.copy_(torch.tensor(w, dtype=torch.float32, device=self.resid_in_weights.device))

    def resid_prior_loss(self) -> torch.Tensor:
        """Negative log prior for residual weights (v3.1).

        Implements an empirical-Bayes style ARD prior on the *input columns*
        of the residual network's first linear map. The prior precision is a
        learnable scalar with a Gamma hyperprior.

        This is designed for tiny-data regimes: DoE effect strengths can be
        converted to per-input weights so the residual net is discouraged from
        overfitting along weakly supported directions.
        """
        if (not self.resid_prior_enabled) or (self.log_resid_precision is None):
            return torch.tensor(0.0, device=self.w_trend.device)

        # Softplus ensures positivity.
        lam = torch.nn.functional.softplus(self.log_resid_precision) + 1e-9

        # First linear map of residual_body, or mean_head if residual_body is empty.
        W_mean = None
        for m in self.residual_body:
            if isinstance(m, nn.Linear):
                W_mean = m.weight
                break
        if W_mean is None:
            W_mean = self.mean_head.weight  # (1, in_dim)

        W_var = self.var_head.weight  # (1, last_dim) but only aligns with input if residual_body is empty
        # If residual_body is non-empty, var_head acts on hidden reps; we only regularize the first map.
        if W_mean is self.mean_head.weight:
            # linear residual: include both heads
            col_norm2 = (W_mean ** 2).sum(dim=0) + (W_var ** 2).sum(dim=0)
        else:
            col_norm2 = (W_mean ** 2).sum(dim=0)

        w = self.resid_in_weights.to(col_norm2.device)
        penalty = torch.sum(w * col_norm2)

        # Gaussian weight prior with precision lam
        nll_weights = 0.5 * lam * penalty

        # Gamma(a,b) hyperprior on lam (shape a, rate b)
        a = float(self.resid_prior_gamma_a)
        b = float(self.resid_prior_gamma_b)
        nll_hyper = b * lam - (a - 1.0) * torch.log(lam)

        return nll_weights + nll_hyper

    @torch.no_grad()
    def bayes_update_trend(self, x_num: torch.Tensor, x_cat: torch.Tensor, y: torch.Tensor) -> None:
        self.eval()
        _mean, raw_var, Phi, _trend, resid = self.forward(x_num, x_cat)
        y_tilde = y - resid

        sigma2 = sigma2_from_raw(raw_var, variance_param=self.variance_param, sigma_floor=self.sigma_floor)
        w = 1.0 / (sigma2 + 1e-9)
        P0 = self.precision_prior
        W_Phi = Phi * w.unsqueeze(1)
        Pt = P0 + (Phi.T @ W_Phi)
        rhs = (P0 @ self.beta_prior.unsqueeze(1)).squeeze(1) + (Phi.T @ (w * y_tilde))
        mu = torch.linalg.solve(Pt, rhs)
        self.w_trend.copy_(mu)
        cov = torch.linalg.inv(Pt)
        self.posterior_cov.copy_(cov)
        self.posterior_cov_valid.fill_(1.0)

    def trend_epistemic_var(self, Phi: torch.Tensor) -> Optional[torch.Tensor]:
        if float(self.posterior_cov_valid.item()) < 0.5:
            return None
        A = Phi @ self.posterior_cov
        return (A * Phi).sum(dim=1)

    def predictive_aleatoric_var(self, raw_var: torch.Tensor) -> torch.Tensor:
        return predictive_aleatoric_var(
            raw_var,
            likelihood=self.likelihood,
            df=self.student_t_df,
            variance_param=self.variance_param,
            sigma_floor=self.sigma_floor,
        )
