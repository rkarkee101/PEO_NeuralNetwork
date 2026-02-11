import math

import numpy as np
import torch

from peo_nn.nn.losses import gaussian_nll, student_t_nll


def test_gaussian_nll_matches_closed_form():
    # One-sample check against manual formula.
    y = torch.tensor([2.0])
    mean = torch.tensor([1.5])
    sigma2 = torch.tensor([0.25])
    # gaussian_nll expects the *raw* variance parameter (pre-softplus/exp).
    # Use the exp-parameterization so raw_var=log(sigma2).
    raw_var = torch.log(sigma2)
    loss = gaussian_nll(mean, raw_var, y, variance_param="exp", sigma_floor=0.0)
    manual = ((y - mean) ** 2) / (2 * sigma2) + 0.5 * torch.log(sigma2)
    assert torch.allclose(loss, manual)


def test_student_t_is_more_robust_than_gaussian_for_outlier():
    # Student-t should penalize a large residual less than Gaussian when df is small.
    y = torch.tensor([0.0, 100.0])
    mean = torch.tensor([0.0, 0.0])
    sigma2 = torch.tensor([1.0, 1.0])
    raw_var = torch.log(sigma2)  # exp-parameterization

    gauss = gaussian_nll(mean, raw_var, y, variance_param="exp", sigma_floor=0.0).mean().item()
    t_small_df = student_t_nll(mean, raw_var, y, df=4.0, variance_param="exp", sigma_floor=0.0).mean().item()

    assert t_small_df < gauss


def test_student_t_requires_df_gt_2_for_finite_variance():
    y = torch.tensor([0.0])
    mean = torch.tensor([0.0])
    sigma2 = torch.tensor([1.0])
    raw_var = torch.log(sigma2)

    # df <= 2 should not crash; should return a finite loss.
    loss = student_t_nll(mean, raw_var, y, df=2.0, variance_param="exp", sigma_floor=0.0)
    assert torch.isfinite(loss).all()
