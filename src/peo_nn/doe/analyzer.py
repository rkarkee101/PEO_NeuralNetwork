from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats


@dataclass
class DoETerm:
    name: str
    kind: str  # intercept/main/interaction/quadratic/cat
    coef: float
    stderr: float
    t_value: float
    p_value: float
    # sign confidence used for soft monotonicity
    prob_pos: float

    def sign(self) -> int:
        return 1 if self.coef >= 0 else -1


@dataclass
class DoEAnalysis:
    target: str
    num_cols: List[str]
    cat_cols: List[str]
    terms: List[DoETerm]
    # covariance for selected trend weights (same order as trend_terms list)
    trend_terms: List[str]
    cov: np.ndarray
    df_resid: float


def _prob_pos_normal(coef: float, stderr: float) -> float:
    if stderr <= 0 or not np.isfinite(stderr):
        return 0.5
    z = coef / stderr
    return float(stats.norm.cdf(z))


def analyze_doe(
    df_coded: pd.DataFrame,
    *,
    target: str,
    num_cols: List[str],
    cat_cols: List[str],
    max_interactions: int = 10,
    max_quadratics: int = 10,
    include_intercept: bool = True,
    alpha_ridge: float = 0.0,
) -> DoEAnalysis:
    # Build formula. We include categorical main effects as C(cat).
    # For simplicity and stability, we include only numeric-numeric interactions and numeric quadratics.
    main_terms = []
    if include_intercept:
        main_terms.append("1")
    else:
        main_terms.append("0")

    main_terms += [f"{c}" for c in num_cols]
    main_terms += [f"C({c})" for c in cat_cols]

    # full interactions among numerics
    inter_terms = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            inter_terms.append(f"{num_cols[i]}:{num_cols[j]}")

    quad_terms = [f"I({c} ** 2)" for c in num_cols]

    formula = f"{target} ~ " + " + ".join(main_terms + inter_terms + quad_terms)

    # OLS (or ridge-like via fit_regularized not providing p-values).
    # For alpha_ridge>0, we still fit OLS for p-values but will later inflate prior precision via alpha.
    model = smf.ols(formula=formula, data=df_coded).fit()

    params = model.params.to_dict()
    bse = model.bse.to_dict()
    tvals = model.tvalues.to_dict()
    pvals = model.pvalues.to_dict()
    df_resid = float(model.df_resid)

    terms: List[DoETerm] = []
    for name, coef in params.items():
        stderr = float(bse.get(name, np.nan))
        t = float(tvals.get(name, np.nan))
        p = float(pvals.get(name, np.nan))
        if name == "Intercept":
            kind = "intercept"
        elif name.startswith("C("):
            kind = "cat"
        elif ": " in name:
            kind = "interaction"
        elif ":" in name:
            kind = "interaction"
        elif name.startswith("I("):
            kind = "quadratic"
        else:
            kind = "main"
        prob_pos = _prob_pos_normal(float(coef), stderr)
        terms.append(
            DoETerm(
                name=name,
                kind=kind,
                coef=float(coef),
                stderr=stderr if np.isfinite(stderr) else 1e6,
                t_value=t if np.isfinite(t) else 0.0,
                p_value=p if np.isfinite(p) else 1.0,
                prob_pos=prob_pos,
            )
        )

    # Select trend terms used by the neural trend component:
    # include intercept and numeric main effects always; then top interactions/quadratics by p-value.
    selected: List[DoETerm] = []
    # intercept + numeric mains
    for term in terms:
        if term.kind == "intercept":
            selected.append(term)
    for c in num_cols:
        # in formula, numeric main names are just column names
        for term in terms:
            if term.name == c:
                selected.append(term)
                break

    # add categorical terms as-is (they become part of residual net inputs; trend uses only numeric polynomials)
    # For trend basis, we do NOT include cat dummies; they remain in residual net only.

    interactions = sorted([t for t in terms if t.kind == "interaction"], key=lambda t: t.p_value)
    quadratics = sorted([t for t in terms if t.kind == "quadratic"], key=lambda t: t.p_value)

    selected += interactions[: max_interactions]
    selected += quadratics[: max_quadratics]

    trend_terms = [t.name for t in selected]
    cov = model.cov_params().loc[trend_terms, trend_terms].to_numpy()
    cov = np.asarray(cov, dtype=np.float64)

    return DoEAnalysis(
        target=target,
        num_cols=num_cols,
        cat_cols=cat_cols,
        terms=terms,
        trend_terms=trend_terms,
        cov=cov,
        df_resid=df_resid,
    )
