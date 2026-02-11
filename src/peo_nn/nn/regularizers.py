from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F

from ..doe.analyzer import DoEAnalysis


def _parse_main(name: str) -> str:
    return name


def _parse_interaction(name: str) -> Tuple[str, str]:
    a, b = [s.strip() for s in name.split(":")]
    return a, b


def _parse_quadratic(name: str) -> str:
    # I(x ** 2)
    inside = name[len("I("):-1]
    col = inside.split("**")[0].strip()
    return col


def gradient_effect_matching_loss(
    model,
    *,
    doe: DoEAnalysis,
    device: torch.device,
    weight_by_stderr: bool = True,
) -> torch.Tensor:
    '''
    Penalize mismatch between model derivatives at origin and DoE-coded coefficients.

    For coded polynomial:
      main:        ∂μ/∂x_i |0      ≈ β_i
      interaction: ∂²μ/∂x_i∂x_j|0   ≈ β_ij
      quadratic:   ∂²μ/∂x_i²|0      ≈ 2 β_ii
    '''
    # reference point at origin in coded space; cats all-zero
    d_num = len(doe.num_cols)
    x_num = torch.zeros((1, d_num), device=device, dtype=torch.float32, requires_grad=True)
    x_cat = torch.zeros((1, 0), device=device, dtype=torch.float32)
    if getattr(model, "d_cat", 0) > 0:
        x_cat = torch.zeros((1, model.d_cat), device=device, dtype=torch.float32)

    mean, raw_var, Phi, _trend, _resid = model(x_num, x_cat)
    mu = mean.squeeze()

    # first derivatives
    grads = torch.autograd.grad(mu, x_num, create_graph=True)[0].squeeze(0)  # (d_num,)

    loss_terms: List[torch.Tensor] = []

    # main terms
    for term in doe.terms:
        if term.kind != "main":
            continue
        if term.name not in doe.num_cols:
            continue
        i = doe.num_cols.index(term.name)
        target = torch.tensor(term.coef, device=device, dtype=torch.float32)
        w = 1.0
        if weight_by_stderr:
            w = 1.0 / (float(term.stderr) ** 2 + 1e-9)
        loss_terms.append(w * (grads[i] - target) ** 2)

    # second derivatives
    for term in doe.terms:
        if term.kind == "interaction":
            a, b = _parse_interaction(term.name)
            if a in doe.num_cols and b in doe.num_cols:
                i = doe.num_cols.index(a); j = doe.num_cols.index(b)
                # d/dx_j (grad_i)
                gij = torch.autograd.grad(grads[i], x_num, retain_graph=True, create_graph=False)[0].squeeze(0)[j]
                target = torch.tensor(term.coef, device=device, dtype=torch.float32)
                w = 1.0
                if weight_by_stderr:
                    w = 1.0 / (float(term.stderr) ** 2 + 1e-9)
                loss_terms.append(w * (gij - target) ** 2)
        elif term.kind == "quadratic":
            col = _parse_quadratic(term.name)
            if col in doe.num_cols:
                i = doe.num_cols.index(col)
                gii = torch.autograd.grad(grads[i], x_num, retain_graph=True, create_graph=False)[0].squeeze(0)[i]
                target = torch.tensor(2.0 * term.coef, device=device, dtype=torch.float32)
                w = 1.0
                if weight_by_stderr:
                    w = 1.0 / (float(term.stderr) ** 2 + 1e-9)
                loss_terms.append(w * (gii - target) ** 2)

    if not loss_terms:
        return torch.tensor(0.0, device=device)
    return torch.stack(loss_terms).mean()


def monotonicity_penalty(
    model,
    *,
    doe: DoEAnalysis,
    x_num_batch: torch.Tensor,
    x_cat_batch: torch.Tensor,
    confidence_power: float = 1.0,
) -> torch.Tensor:
    '''
    Soft monotonicity inferred from DoE main-effect signs.

    For each numeric feature i with estimated coefficient β_i:
      sign = +1 if P(β_i>0) >= 0.5 else -1
      confidence = 2*|P(β_i>0) - 0.5| in [0,1]
      penalty = confidence^p * ReLU(-sign * ∂μ/∂x_i)
    '''
    # compute gradients for batch
    x_num = x_num_batch.detach().clone().requires_grad_(True)
    mean, raw_var, Phi, _trend, _resid = model(x_num, x_cat_batch)
    mu = mean
    # sum for grad
    s = mu.sum()
    grads = torch.autograd.grad(s, x_num, create_graph=False)[0]  # (n,d)

    penalties: List[torch.Tensor] = []
    for term in doe.terms:
        if term.kind != "main":
            continue
        if term.name not in doe.num_cols:
            continue
        i = doe.num_cols.index(term.name)
        prob_pos = float(term.prob_pos)
        sign = 1.0 if prob_pos >= 0.5 else -1.0
        conf = 2.0 * abs(prob_pos - 0.5)
        w = conf ** float(confidence_power)
        if w <= 0:
            continue
        g = grads[:, i]
        penalties.append(w * F.relu(-sign * g))
    if not penalties:
        return torch.tensor(0.0, device=x_num_batch.device)
    return torch.stack(penalties, dim=0).mean()


def _coef_from_term(doe: DoEAnalysis, name: str) -> float:
    for t in doe.terms:
        if t.name == name:
            return float(t.coef)
    return 0.0


def alias_aware_effect_matching_loss(
    model,
    *,
    doe: DoEAnalysis,
    device: torch.device,
    include_intercept: bool = False,
    ridge: float = 1e-6,
) -> torch.Tensor:
    """Confounding-aware effect matching using the DoE covariance matrix.

    Motivation (v3.1): in fractional/few-run DoE, many polynomial effects are
    *aliased* (confounded). Matching each effect independently can overconstrain
    the model in directions that are not identifiable. Instead, we match the
    **vector of effects** using a Mahalanobis metric derived from the OLS
    covariance (including off-diagonal correlation structure).

    This loss reduces to:
        (e_model - beta)^T (Cov + ridge I)^{-1} (e_model - beta)

    where e_model extracts the equivalent polynomial coefficients from the
    neural model derivatives at the DoE origin.
    """
    # Reference point at origin in coded space; cats all-zero
    d_num = len(doe.num_cols)
    x_num = torch.zeros((1, d_num), device=device, dtype=torch.float32, requires_grad=True)
    x_cat = torch.zeros((1, getattr(model, 'd_cat', 0)), device=device, dtype=torch.float32)

    mean, _raw_var, _Phi, _trend, _resid = model(x_num, x_cat)
    mu0 = mean.squeeze()

    grads = torch.autograd.grad(mu0, x_num, create_graph=True)[0].squeeze(0)  # (d_num,)

    # Build coefficient vector in the same order as doe.trend_terms
    term_names = list(doe.trend_terms)

    # Optionally drop intercept (usually safer because residual net may carry a bias)
    keep = []
    for i, nm in enumerate(term_names):
        if (not include_intercept) and nm == 'Intercept':
            continue
        keep.append(i)
    if not keep:
        return torch.tensor(0.0, device=device)

    # Compute second derivatives lazily
    # We only need them for interaction/quadratic terms present in keep.
    need_second = any((':' in term_names[i]) or term_names[i].startswith('I(') for i in keep)
    second_cache = None
    if need_second:
        # Hessian row-by-row via autograd on grads
        # For tiny d_num this is fine; for large d_num, users should disable alias loss.
        second_cache = []
        for k in range(d_num):
            gk = grads[k]
            row = torch.autograd.grad(gk, x_num, retain_graph=True, create_graph=False)[0].squeeze(0)
            second_cache.append(row)
        # second_cache[k][j] = d^2 mu / dx_k dx_j

    e_list = []
    b_list = []

    for i in keep:
        nm = term_names[i]
        beta = _coef_from_term(doe, nm)
        if nm == 'Intercept':
            e = mu0
        elif nm.startswith('I('):
            # quadratic: I(x ** 2) with coef beta -> second derivative = 2 beta
            # so coefficient-equivalent is 0.5 * d2/dx^2
            inside = nm[len('I('):-1]
            col = inside.split('**')[0].strip()
            if col in doe.num_cols and second_cache is not None:
                j = doe.num_cols.index(col)
                e = 0.5 * second_cache[j][j]
            else:
                e = torch.tensor(0.0, device=device)
        elif ':' in nm:
            a, b = [s.strip() for s in nm.split(':')]
            if a in doe.num_cols and b in doe.num_cols and second_cache is not None:
                ia = doe.num_cols.index(a)
                ib = doe.num_cols.index(b)
                e = second_cache[ia][ib]
            else:
                e = torch.tensor(0.0, device=device)
        else:
            # main effect
            if nm in doe.num_cols:
                j = doe.num_cols.index(nm)
                e = grads[j]
            else:
                e = torch.tensor(0.0, device=device)

        e_list.append(e)
        b_list.append(torch.tensor(beta, device=device, dtype=torch.float32))

    e_vec = torch.stack(e_list).to(torch.float32)
    b_vec = torch.stack(b_list)
    d = (e_vec - b_vec).unsqueeze(0)  # (1,p)

    # Covariance submatrix for kept terms
    import numpy as np

    cov = np.asarray(doe.cov, dtype=np.float64)
    cov_sub = cov[np.ix_(keep, keep)]
    cov_sub = cov_sub + float(ridge) * np.eye(cov_sub.shape[0], dtype=np.float64)
    try:
        prec = np.linalg.inv(cov_sub)
    except Exception:
        prec = np.linalg.pinv(cov_sub)
    P = torch.tensor(prec, device=device, dtype=torch.float32)

    loss = (d @ P @ d.transpose(0, 1)).squeeze()
    return loss
