from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import set_global_seed, device_from_arg


class MDN(nn.Module):
    '''
    Mixture Density Network for p(x | y, cat) with diagonal Gaussian components.
    Input: y (scalar or vector) + cat onehot
    Output: mixture logits + means + log_scales
    '''
    def __init__(self, in_dim: int, out_dim: int, n_components: int = 8, hidden: Tuple[int, ...] = (128, 128), dropout: float = 0.05):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.K = n_components
        layers: List[nn.Module] = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.logits = nn.Linear(d, self.K)
        self.means = nn.Linear(d, self.K * out_dim)
        self.log_scales = nn.Linear(d, self.K * out_dim)

    def forward(self, x_in: torch.Tensor):
        h = self.body(x_in)
        logits = self.logits(h)  # (N,K)
        means = self.means(h).view(-1, self.K, self.out_dim)  # (N,K,D)
        log_scales = torch.clamp(self.log_scales(h).view(-1, self.K, self.out_dim), min=-7.0, max=4.0)
        return logits, means, log_scales

    def nll(self, x_in: torch.Tensor, x_out: torch.Tensor) -> torch.Tensor:
        logits, means, log_scales = self.forward(x_in)
        # compute log prob under each component
        # diagonal gaussian: sum dims
        scales = torch.exp(log_scales)
        z = (x_out.unsqueeze(1) - means) / scales
        log_det = log_scales.sum(dim=2)
        log_norm = 0.5 * self.out_dim * np.log(2.0 * np.pi)
        log_prob = -log_norm - log_det - 0.5 * (z ** 2).sum(dim=2)  # (N,K)
        log_mix = F.log_softmax(logits, dim=1)
        log_px = torch.logsumexp(log_mix + log_prob, dim=1)  # (N,)
        return (-log_px).mean()

    @torch.no_grad()
    def sample(self, x_in: torch.Tensor, n: int = 1) -> torch.Tensor:
        logits, means, log_scales = self.forward(x_in)
        probs = torch.softmax(logits, dim=1)  # (N,K)
        # sample component index per row
        idx = torch.multinomial(probs, num_samples=1).squeeze(1)  # (N,)
        # gather means/scales
        m = means[torch.arange(means.shape[0]), idx]
        s = torch.exp(log_scales[torch.arange(log_scales.shape[0]), idx])
        eps = torch.randn((means.shape[0], self.out_dim), device=x_in.device)
        return m + s * eps


@dataclass
class MDNFit:
    model: MDN
    history: List[float]


def fit_mdn(
    *,
    y: np.ndarray,
    x_cont: np.ndarray,
    x_cat: np.ndarray,
    n_components: int = 8,
    epochs: int = 400,
    lr: float = 2e-3,
    seed: int = 0,
    device: str = "cpu",
) -> MDNFit:
    set_global_seed(seed)
    dev = device_from_arg(device)
    y_t = torch.tensor(y, dtype=torch.float32, device=dev).reshape(-1, 1)
    xcat_t = torch.tensor(x_cat, dtype=torch.float32, device=dev)
    xin = torch.cat([y_t, xcat_t], dim=1)
    xout = torch.tensor(x_cont, dtype=torch.float32, device=dev)

    model = MDN(in_dim=xin.shape[1], out_dim=xout.shape[1], n_components=n_components).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    hist: List[float] = []
    for _ in range(int(epochs)):
        model.train()
        loss = model.nll(xin, xout)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        hist.append(float(loss.detach().cpu()))
    model.eval()
    return MDNFit(model=model, history=hist)
