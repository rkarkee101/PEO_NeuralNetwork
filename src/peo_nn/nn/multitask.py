from __future__ import annotations

"""Lightweight multi-target transfer for tiny data (v3.1).

This module implements *shared residual trunk pretraining*.

Motivation
----------
With very small datasets, training per-target networks independently can lead to
high variance and unstable inverse design. Many process datasets have multiple
properties measured for the same recipes (e.g., thickness, stress, resistivity).

We exploit this by pretraining a shared representation ("residual trunk") to
predict *DoE-trend residuals* across all targets, then warm-start each per-target
DOETrendResidualNet from this trunk.

This is deliberately simple:
  - It never changes the final deployed architecture (still per-target models)
  - It does not require extra libraries (only torch)
  - It is robust to missing targets (targets with NaNs are skipped per batch)
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..utils import device_from_arg, set_global_seed


def _make_mlp(in_dim: int, hidden_sizes: Tuple[int, ...], dropout: float, activation: str) -> nn.Sequential:
    act = str(activation).lower()
    if act == "relu":
        Act = nn.ReLU
    elif act == "gelu":
        Act = nn.GELU
    elif act == "tanh":
        Act = nn.Tanh
    else:
        Act = nn.ReLU

    layers = []
    d = in_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(d, int(h)))
        layers.append(Act())
        if float(dropout) > 0:
            layers.append(nn.Dropout(p=float(dropout)))
        d = int(h)
    return nn.Sequential(*layers)


@dataclass
class PretrainResult:
    residual_body_state: Dict[str, torch.Tensor]


class _TrunkHeads(nn.Module):
    def __init__(self, in_dim: int, hidden_sizes: Tuple[int, ...], dropout: float, activation: str, targets: list[str]):
        super().__init__()
        self.trunk = _make_mlp(in_dim, hidden_sizes, dropout, activation)
        last = in_dim if len(hidden_sizes) == 0 else int(hidden_sizes[-1])
        self.heads = nn.ModuleDict({t: nn.Linear(last, 1) for t in targets})

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(x)
        out: Dict[str, torch.Tensor] = {}
        for t, head in self.heads.items():
            out[t] = head(h).squeeze(-1)
        return out


def pretrain_shared_residual_trunk(
    *,
    X_num: np.ndarray,
    X_cat: np.ndarray,
    resid_by_target: Dict[str, np.ndarray],
    hidden_sizes: Tuple[int, ...],
    dropout: float,
    activation: str,
    likelihood: str = "gaussian",  # kept for API compatibility; currently MSE
    student_t_df: float = 4.0,
    variance_param: str = "softplus",
    sigma_floor: float = 1e-3,
    epochs: int = 120,
    lr: float = 2e-3,
    weight_decay: float = 5e-4,
    noise_std: float = 0.02,
    seed: int = 0,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Pretrain a shared residual representation and return its state_dict.

    Parameters
    ----------
    X_num, X_cat:
        Coded numeric features (N,d_num) and one-hot categorical (N,d_cat).
    resid_by_target:
        Mapping target -> residual array (N,) in *original target units*.
        Residuals are typically y - (DoE trend prior).

    Returns
    -------
    state_dict for a trunk compatible with DOETrendResidualNet.residual_body.

    Notes
    -----
    - Uses a simple robust objective: per-target standardized MSE, ignoring NaNs.
    - Head weights are discarded; we only warm-start the trunk.
    """

    set_global_seed(int(seed))
    dev = device_from_arg(device)

    X_num = np.asarray(X_num, dtype=np.float32)
    X_cat = np.asarray(X_cat, dtype=np.float32) if X_cat is not None else np.zeros((len(X_num), 0), dtype=np.float32)
    x = np.concatenate([X_num, X_cat], axis=1).astype(np.float32)

    targets = [t for t, y in resid_by_target.items() if y is not None]
    if len(targets) == 0:
        return {}

    y_arr: Dict[str, np.ndarray] = {}
    scale: Dict[str, float] = {}
    for t in targets:
        y = np.asarray(resid_by_target[t], dtype=np.float32).reshape(-1)
        y_arr[t] = y
        s = float(np.nanstd(y))
        scale[t] = s if (np.isfinite(s) and s > 1e-8) else 1.0

    model = _TrunkHeads(in_dim=x.shape[1], hidden_sizes=hidden_sizes, dropout=float(dropout), activation=str(activation), targets=targets).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    x_t = torch.tensor(x, dtype=torch.float32, device=dev)

    for _ in range(int(max(1, epochs))):
        model.train()
        opt.zero_grad(set_to_none=True)

        x_in = x_t
        if float(noise_std) > 0:
            # noise only on numeric portion (coded in [-1,1])
            n = x_t.shape[0]
            dnum = X_num.shape[1]
            noise = torch.zeros((n, x_t.shape[1]), device=dev)
            noise[:, :dnum] = torch.randn((n, dnum), device=dev) * float(noise_std)
            x_in = x_t + noise

        pred = model(x_in)
        loss = torch.tensor(0.0, device=dev)
        n_terms = 0
        for t in targets:
            y = torch.tensor(y_arr[t], dtype=torch.float32, device=dev)
            mask = torch.isfinite(y)
            if mask.sum() < 2:
                continue
            mu = pred[t]
            s = float(scale[t])
            # standardized MSE is stable for very small datasets
            l = torch.mean(((y[mask] - mu[mask]) / s) ** 2)
            loss = loss + l
            n_terms += 1
        if n_terms == 0:
            break
        (loss / float(n_terms)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        opt.step()

    # return only trunk weights
    return {k: v.detach().cpu() for k, v in model.trunk.state_dict().items()}
