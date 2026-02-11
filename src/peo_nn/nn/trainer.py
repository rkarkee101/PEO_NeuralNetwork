from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from ..utils import set_global_seed, device_from_arg
from ..doe.analyzer import DoEAnalysis
from ..doe.spec import TrendSpec
from .model import DOETrendResidualNet
from .losses import gaussian_nll, student_t_nll
from .regularizers import (
    gradient_effect_matching_loss,
    monotonicity_penalty,
    alias_aware_effect_matching_loss,
)


@dataclass
class TrainResult:
    model: DOETrendResidualNet
    history: Dict[str, List[float]]
    best_val: float


def _split_indices(n: int, val_split: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_val = max(1, int(round(n * val_split)))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    if len(train_idx) == 0:
        train_idx, val_idx = val_idx, train_idx
    return train_idx, val_idx


def _nll(
    mean: torch.Tensor,
    raw_var: torch.Tensor,
    y: torch.Tensor,
    *,
    likelihood: str,
    df: float,
    variance_param: str,
    sigma_floor: float,
) -> torch.Tensor:
    if likelihood == "gaussian":
        return gaussian_nll(mean, raw_var, y, variance_param=variance_param, sigma_floor=sigma_floor, reduce=True)
    return student_t_nll(mean, raw_var, y, df=df, variance_param=variance_param, sigma_floor=sigma_floor, reduce=True)


def _doe_in_weights(
    doe: DoEAnalysis,
    *,
    d_num: int,
    d_cat: int,
    doe_power: float,
) -> np.ndarray:
    """Convert DoE main-effect t-stats into per-input shrinkage weights."""

    # Default weights 1.0 => regularize normally.
    w = np.ones((d_num + d_cat,), dtype=np.float32)

    # Map main effect name -> strength.
    strength: Dict[str, float] = {}
    for t in doe.terms:
        if t.kind != "main":
            continue
        if t.name in doe.num_cols:
            tv = float(t.t_value)
            if not np.isfinite(tv):
                tv = 0.0
            strength[t.name] = abs(tv)

    for j, col in enumerate(doe.num_cols[:d_num]):
        s = float(strength.get(col, 0.0))
        # Important factors (large t) -> smaller shrink weight.
        # Unimportant factors -> weight ~ 1.
        w[j] = (1.0 / (1.0 + s)) ** float(doe_power)

    return w


def train_target(
    *,
    X_num: np.ndarray,
    X_cat: np.ndarray,
    y: np.ndarray,
    trend_spec: TrendSpec,
    doe: DoEAnalysis,
    hidden_sizes: Tuple[int, ...],
    dropout: float,
    activation: str,
    likelihood: str,
    student_t_df: float,
    variance_param: str,
    sigma_floor: float,
    trend_update: str,
    lambda_prior: float,
    lambda_grad: float,
    lambda_mono: float,
    mono_confidence_power: float,
    # v3.1: confounding-aware DoE regularization
    lambda_alias: float = 0.0,
    # v3.1: DoE-informed hierarchical prior for residual weights
    resid_prior_enabled: bool = False,
    lambda_resid_prior: float = 0.0,
    resid_prior_gamma_a: float = 2.0,
    resid_prior_gamma_b: float = 1.0,
    resid_prior_doe_power: float = 1.0,
    # v3.1: optional multitask warm-start
    init_residual_body_state: Optional[dict] = None,
    init_mean_head_state: Optional[dict] = None,
    init_var_head_state: Optional[dict] = None,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    early_stop_patience: int,
    val_split: float,
    seed: int,
    device: str,
) -> TrainResult:
    set_global_seed(seed)
    dev = device_from_arg(device)

    X_num_t = torch.tensor(X_num, dtype=torch.float32)
    X_cat_t = torch.tensor(X_cat, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    train_idx, val_idx = _split_indices(len(y), val_split, seed)

    ds_train = TensorDataset(X_num_t[train_idx], X_cat_t[train_idx], y_t[train_idx])
    ds_val = TensorDataset(X_num_t[val_idx], X_cat_t[val_idx], y_t[val_idx])

    dl_train = DataLoader(ds_train, batch_size=min(batch_size, len(ds_train)), shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=min(batch_size, len(ds_val)), shuffle=False)

    model = DOETrendResidualNet(
        d_num=X_num.shape[1],
        d_cat=X_cat.shape[1],
        trend_spec=trend_spec,
        hidden_sizes=hidden_sizes,
        dropout=dropout,
        activation=activation,
        likelihood=likelihood,
        student_t_df=student_t_df,
        variance_param=variance_param,
        sigma_floor=sigma_floor,
        resid_prior_enabled=bool(resid_prior_enabled),
        resid_prior_gamma_a=float(resid_prior_gamma_a),
        resid_prior_gamma_b=float(resid_prior_gamma_b),
    ).to(dev)

    # Initialize trend weights at prior mean
    with torch.no_grad():
        model.w_trend.copy_(model.beta_prior)

    # Optional warm-start from multitask residual pretraining
    if init_residual_body_state is not None:
        model.residual_body.load_state_dict(init_residual_body_state)
    if init_mean_head_state is not None:
        model.mean_head.load_state_dict(init_mean_head_state)
    if init_var_head_state is not None:
        model.var_head.load_state_dict(init_var_head_state)

    # DoE-informed residual prior weights (first-layer ARD)
    if bool(resid_prior_enabled):
        w_in = _doe_in_weights(doe, d_num=X_num.shape[1], d_cat=X_cat.shape[1], doe_power=float(resid_prior_doe_power))
        model.set_resid_in_weights(w_in)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history: Dict[str, List[float]] = {
        "train": [],
        "val": [],
        "nll": [],
        "prior": [],
        "grad": [],
        "alias": [],
        "mono": [],
        "resid_prior": [],
    }
    best_val = float("inf")
    best_state = None
    patience = 0

    for _epoch in range(int(epochs)):
        model.train()
        tr_losses = []

        for xb_num, xb_cat, yb in dl_train:
            xb_num = xb_num.to(dev)
            xb_cat = xb_cat.to(dev)
            yb = yb.to(dev)

            mean, raw_var, _Phi, _trend, _resid = model(xb_num, xb_cat)
            loss_nll = _nll(
                mean,
                raw_var,
                yb,
                likelihood=likelihood,
                df=student_t_df,
                variance_param=variance_param,
                sigma_floor=sigma_floor,
            )

            # DoE regularizers
            loss_prior = model.prior_loss()
            loss_grad = gradient_effect_matching_loss(model, doe=doe, device=dev) if float(lambda_grad) > 0 else torch.tensor(0.0, device=dev)
            loss_alias = (
                alias_aware_effect_matching_loss(model, doe=doe, device=dev)
                if float(lambda_alias) > 0
                else torch.tensor(0.0, device=dev)
            )
            loss_mono = (
                monotonicity_penalty(model, doe=doe, x_num_batch=xb_num, x_cat_batch=xb_cat, confidence_power=mono_confidence_power)
                if float(lambda_mono) > 0
                else torch.tensor(0.0, device=dev)
            )
            loss_resid_prior = model.resid_prior_loss() if float(lambda_resid_prior) > 0 else torch.tensor(0.0, device=dev)

            loss = (
                loss_nll
                + float(lambda_prior) * loss_prior
                + float(lambda_grad) * loss_grad
                + float(lambda_alias) * loss_alias
                + float(lambda_mono) * loss_mono
                + float(lambda_resid_prior) * loss_resid_prior
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            tr_losses.append(float(loss.detach().cpu()))

        # Bayes trend update on full training split (stabilizes small data)
        if trend_update == "bayes":
            with torch.no_grad():
                model.bayes_update_trend(X_num_t[train_idx].to(dev), X_cat_t[train_idx].to(dev), y_t[train_idx].to(dev))

        # eval: use predictive NLL for early stopping.
        model.eval()
        with torch.no_grad():
            val_losses = []
            for xb_num, xb_cat, yb in dl_val:
                xb_num = xb_num.to(dev)
                xb_cat = xb_cat.to(dev)
                yb = yb.to(dev)
                mean, raw_var, _Phi, _trend, _resid = model(xb_num, xb_cat)
                loss_nll = _nll(
                    mean,
                    raw_var,
                    yb,
                    likelihood=likelihood,
                    df=student_t_df,
                    variance_param=variance_param,
                    sigma_floor=sigma_floor,
                )
                val_losses.append(float(loss_nll.detach().cpu()))
            val = float(np.mean(val_losses)) if val_losses else float("inf")

        history["train"].append(float(np.mean(tr_losses)) if tr_losses else float("inf"))
        history["val"].append(val)

        if val < best_val - 1e-6:
            best_val = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= int(early_stop_patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return TrainResult(model=model, history=history, best_val=best_val)
