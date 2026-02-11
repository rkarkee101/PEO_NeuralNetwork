from __future__ import annotations

from typing import Literal
import torch
import torch.nn.functional as F
import math

VarianceParam = Literal["softplus", "exp"]


def sigma2_from_raw(raw: torch.Tensor, *, variance_param: VarianceParam = "softplus", sigma_floor: float = 1e-3) -> torch.Tensor:
    # raw -> positive variance (scale^2)
    if variance_param == "exp":
        s2 = torch.exp(torch.clamp(raw, min=-20.0, max=20.0))
    else:
        s2 = F.softplus(torch.clamp(raw, min=-50.0, max=50.0))
    return s2 + (sigma_floor ** 2)


def gaussian_nll(
    mean: torch.Tensor,
    raw_var: torch.Tensor,
    y: torch.Tensor,
    *,
    variance_param: VarianceParam = "softplus",
    sigma_floor: float = 1e-3,
    reduce: bool = True,
) -> torch.Tensor:
    '''
    Heteroscedastic Gaussian negative log-likelihood (up to an additive constant):
      (y-μ)^2 / (2 σ^2) + 0.5 log σ^2
    where σ^2(x) is input-dependent and parameterized by raw_var.
    '''
    sigma2 = sigma2_from_raw(raw_var, variance_param=variance_param, sigma_floor=sigma_floor)
    nll = (y - mean) ** 2 / (2.0 * sigma2) + 0.5 * torch.log(sigma2)
    return nll.mean() if reduce else nll


def student_t_nll(
    mean: torch.Tensor,
    raw_var: torch.Tensor,
    y: torch.Tensor,
    *,
    df: float,
    variance_param: VarianceParam = "softplus",
    sigma_floor: float = 1e-3,
    reduce: bool = True,
) -> torch.Tensor:
    '''
    Negative log-likelihood for Student-t with df ν, location μ, and scale s where s^2 = σ^2(x).
    Uses heteroscedastic scale.

    pdf(y) = Γ((ν+1)/2) / (Γ(ν/2) * sqrt(νπ) * s) * (1 + ((y-μ)^2)/(ν s^2))^{-(ν+1)/2}
    '''
    if df <= 2.0:
        # invalid / infinite variance; penalize heavily
        return torch.tensor(1e6, device=mean.device, dtype=mean.dtype)

    nu = torch.tensor(df, device=mean.device, dtype=mean.dtype)
    sigma2 = sigma2_from_raw(raw_var, variance_param=variance_param, sigma_floor=sigma_floor)
    s = torch.sqrt(sigma2)

    z2 = ((y - mean) / s) ** 2
    # nll
    c = torch.lgamma((nu + 1.0) / 2.0) - torch.lgamma(nu / 2.0) - 0.5 * (torch.log(nu) + math.log(math.pi)) - torch.log(s)
    nll = -(c - (nu + 1.0) / 2.0 * torch.log1p(z2 / nu))
    return nll.mean() if reduce else nll


def predictive_aleatoric_var(
    raw_var: torch.Tensor,
    *,
    likelihood: str,
    df: float,
    variance_param: VarianceParam = "softplus",
    sigma_floor: float = 1e-3,
) -> torch.Tensor:
    '''
    Returns aleatoric predictive variance for the observation model.
    - Gaussian: σ^2(x)
    - Student-t: σ^2(x) * ν/(ν-2)  (ν>2)
    '''
    sigma2 = sigma2_from_raw(raw_var, variance_param=variance_param, sigma_floor=sigma_floor)
    if likelihood == "student_t":
        if df <= 2.0:
            return sigma2 * 1e3
        return sigma2 * (df / (df - 2.0))
    return sigma2
