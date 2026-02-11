from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from ..config import RunConfig
from ..nn.ensemble import ForwardEnsemble


def _torch_ensemble_stats_for_target(models, x_num, x_cat):
    """Return (mu, ale_var, epi_var, total_var) tensors of shape (N,)."""
    means = []
    ale = []
    trend = []
    for m in models:
        m.eval()
        mean, raw_var, Phi, _trend, _resid = m(x_num, x_cat)
        means.append(mean)
        ale.append(m.predictive_aleatoric_var(raw_var))
        tv = m.trend_epistemic_var(Phi)
        if tv is None:
            trend.append(torch.zeros_like(mean))
        else:
            trend.append(tv)
    means_t = torch.stack(means, dim=0)  # (M,N)
    ale_t = torch.stack(ale, dim=0)
    trend_t = torch.stack(trend, dim=0)
    mu = means_t.mean(dim=0)
    ale_var = ale_t.mean(dim=0)
    epi_var = means_t.var(dim=0, unbiased=False) + trend_t.mean(dim=0)
    total_var = ale_var + epi_var
    return mu, ale_var, epi_var, total_var


def _normal_cdf(z: np.ndarray) -> np.ndarray:
    # Φ(z) using erf; vectorized
    from math import erf, sqrt

    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))


def _prob_hit(mu: np.ndarray, sd: np.ndarray, goal: float, *, tol_abs: float, tol_rel: float) -> np.ndarray:
    sd = np.maximum(np.asarray(sd, dtype=float), 1e-12)
    mu = np.asarray(mu, dtype=float)
    eps = max(float(tol_abs), float(tol_rel) * abs(float(goal)))
    lo = (-(eps) - (mu - goal)) / sd
    hi = ((eps) - (mu - goal)) / sd
    return np.clip(_normal_cdf(hi) - _normal_cdf(lo), 0.0, 1.0)


def gradient_inverse(
    ensemble: ForwardEnsemble,
    cfg: RunConfig,
    goals: Dict[str, float],
    *,
    n_solutions: int = 8,
    random_state: int = 0,
) -> pd.DataFrame:
    """Gradient-based inverse design.

    v3 improvements:
      - explicit support penalty to avoid extreme extrapolation
      - probability-of-hit scoring (goal band vs predicted std)
      - optional clustering for readability

    Returns a compact set of candidate process settings with forward predictions + error bars.
    """
    rng = np.random.default_rng(int(random_state))
    dev = torch.device(cfg.train.device if cfg.train.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

    d_num = len(ensemble.num_cols)
    combos = ensemble.catenc.enumerate_combos(ensemble.cat_cols, max_combos=cfg.inv.max_cat_combos)

    # support points for differentiable-ish penalty
    S = torch.tensor(np.asarray(ensemble.support_X_num, dtype=np.float32), device=dev, dtype=torch.float32)
    tau = float(max(getattr(ensemble, "support_tau", 1.0), 1e-9))

    solutions: List[Dict[str, object]] = []

    for combo in combos:
        xcat_np = ensemble.catenc.onehot_for_combo(ensemble.cat_cols, combo).astype(np.float32)
        xcat = torch.tensor(xcat_np, device=dev, dtype=torch.float32)

        for r in range(int(cfg.inv.n_restarts)):
            u = torch.tensor(rng.normal(size=(1, d_num)).astype(np.float32), device=dev, requires_grad=True)
            opt = torch.optim.Adam([u], lr=float(cfg.inv.lr))

            for _step in range(int(cfg.inv.steps)):
                x = torch.tanh(u)  # [-1,1]

                # goal fit + uncertainty
                fit = 0.0
                unc = 0.0
                for tconf in cfg.targets:
                    tgt = tconf.name
                    mu, _ale_var, _epi_var, total_var = _torch_ensemble_stats_for_target(ensemble.models[tgt], x, xcat)
                    if tgt in goals:
                        goal = torch.tensor(float(goals[tgt]), device=dev, dtype=torch.float32)
                        scale = torch.sqrt(total_var + 1e-6).detach()
                        fit = fit + float(tconf.weight) * ((mu - goal) / scale) ** 2
                    unc = unc + float(tconf.weight) * total_var

                # support penalty (min distance to training in coded space)
                if S.numel() > 0:
                    d = torch.cdist(x, S).min(dim=1).values
                    d_scaled = d / tau
                    supp = (d_scaled ** 2)
                else:
                    supp = 0.0

                obj = fit.mean() + float(cfg.inv.uncertainty_weight) * unc.mean() + float(getattr(cfg.inv, "support_weight", 0.05)) * (supp.mean() if isinstance(supp, torch.Tensor) else supp)

                opt.zero_grad(set_to_none=True)
                obj.backward()
                opt.step()

            with torch.no_grad():
                x = torch.tanh(u)
                x_np = x.detach().cpu().numpy()
                df_x = ensemble.coder.inverse_transform(x_np, ensemble.num_cols)
                for c in ensemble.cat_cols:
                    df_x[c] = combo.get(c, ensemble.catenc.levels[c][1] if len(ensemble.catenc.levels[c]) > 1 else ensemble.catenc.levels[c][0])

                pred = ensemble.predict_df(df_x)
                row = pred.iloc[0].to_dict()

                # goal distance (dimensionless, using predicted std)
                dist = 0.0
                for t, g in goals.items():
                    mu = float(row.get(f"{t}_mean"))
                    sd = float(max(row.get(f"{t}_std"), 1e-9))
                    dist += ((mu - float(g)) / sd) ** 2
                row["inverse_goal_chi2"] = float(dist)
                row["cat_combo"] = ",".join(f"{k}={v}" for k, v in combo.items()) if combo else ""
                solutions.append(row)

    sol_df = pd.DataFrame(solutions)
    if sol_df.empty:
        return sol_df

    # probability-of-hit scoring
    p_all = np.ones((len(sol_df),), dtype=float)
    for t, g in goals.items():
        p_t = _prob_hit(
            sol_df[f"{t}_mean"].to_numpy(dtype=float),
            sol_df[f"{t}_std"].to_numpy(dtype=float),
            float(g),
            tol_abs=float(cfg.inv.tol_abs),
            tol_rel=float(cfg.inv.tol_rel),
        )
        sol_df[f"{t}_p_hit"] = p_t
        p_all *= p_t
    sol_df["p_hit_all"] = p_all

    # prioritize high p_hit then low chi2, then in-support
    if "support_d_scaled" in sol_df.columns:
        sol_df["support_d_scaled"] = sol_df["support_d_scaled"].astype(float)
    else:
        sol_df["support_d_scaled"] = 0.0

    sol_df = sol_df.sort_values(["p_hit_all", "inverse_goal_chi2", "support_d_scaled"], ascending=[False, True, True]).reset_index(drop=True)

    # optional clustering for readability
    if bool(cfg.inv.cluster_solutions) and len(sol_df) > int(n_solutions):
        try:
            from sklearn.cluster import KMeans

            reps: List[pd.DataFrame] = []
            for cat_key, gdf in sol_df.groupby("cat_combo", dropna=False):
                if len(gdf) <= int(n_solutions):
                    reps.append(gdf)
                    continue
                Xc = ensemble.coder.transform(gdf, ensemble.num_cols)
                k = min(int(cfg.inv.n_clusters), len(gdf))
                k = max(1, k)
                km = KMeans(n_clusters=k, n_init=10, random_state=int(random_state))
                labels = km.fit_predict(Xc)
                gdf = gdf.copy()
                gdf["inverse_regime"] = labels
                # pick best per cluster
                best_rows = []
                for lab in sorted(set(labels)):
                    sub = gdf[gdf["inverse_regime"] == lab]
                    sub = sub.sort_values(["p_hit_all", "inverse_goal_chi2", "support_d_scaled"], ascending=[False, True, True])
                    best_rows.append(sub.head(1))
                reps.append(pd.concat(best_rows, axis=0))

            sol_df = pd.concat(reps, axis=0, ignore_index=True)
            sol_df = sol_df.sort_values(["p_hit_all", "inverse_goal_chi2", "support_d_scaled"], ascending=[False, True, True]).reset_index(drop=True)
        except Exception:
            pass

    # final de-dup in physical space
    keep: List[int] = []
    seen: List[np.ndarray] = []
    X = sol_df[ensemble.num_cols].to_numpy(dtype=float)
    for i in range(len(sol_df)):
        x = X[i]
        if not seen:
            keep.append(i)
            seen.append(x)
        else:
            d = np.min(np.linalg.norm(np.array(seen) - x[None, :], axis=1))
            if d > 1e-9:
                keep.append(i)
                seen.append(x)
        if len(keep) >= int(n_solutions):
            break

    return sol_df.iloc[keep].reset_index(drop=True)
