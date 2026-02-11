from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import RunConfig
from ..nn.ensemble import ForwardEnsemble


def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Simple Latin Hypercube in [0,1]."""
    cut = np.linspace(0.0, 1.0, n + 1)
    u = rng.random((n, d))
    a = cut[:n]
    b = cut[1:]
    rd = u * (b - a)[:, None] + a[:, None]
    H = np.zeros_like(rd)
    for j in range(d):
        order = rng.permutation(n)
        H[:, j] = rd[order, j]
    return H


def pareto_ranks(objs: np.ndarray) -> np.ndarray:
    """Nondominated sorting for small pool sizes.

    objs: (N, M), larger is better for all objectives.
    returns rank array (0 is best front).
    """
    N = objs.shape[0]
    dominated_count = np.zeros(N, dtype=int)
    dominates: List[List[int]] = [[] for _ in range(N)]
    fronts: List[List[int]] = [[]]

    for p in range(N):
        for q in range(N):
            if p == q:
                continue
            if np.all(objs[p] >= objs[q]) and np.any(objs[p] > objs[q]):
                dominates[p].append(q)
            elif np.all(objs[q] >= objs[p]) and np.any(objs[q] > objs[p]):
                dominated_count[p] += 1
        if dominated_count[p] == 0:
            fronts[0].append(p)

    rank = np.full(N, fill_value=10**9, dtype=int)
    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            rank[p] = i
            for q in dominates[p]:
                dominated_count[q] -= 1
                if dominated_count[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    return rank


def _observed_objective(train_df: pd.DataFrame, cfg: RunConfig) -> np.ndarray:
    """Scalar objective based on *observed* targets in train_df."""
    obj = np.zeros((len(train_df),), dtype=float)
    for tconf in cfg.targets:
        tgt = tconf.name
        if tgt not in train_df.columns:
            continue
        y = train_df[tgt].astype(float).to_numpy()
        if tconf.direction == "max":
            obj += float(tconf.weight) * y
        else:
            obj += float(tconf.weight) * (-y)
    return obj


def propose_candidates(
    ensemble: ForwardEnsemble,
    train_df: pd.DataFrame,
    cfg: RunConfig,
    *,
    k: int = 200,
    pool_size: Optional[int] = None,
    dump_pool_only: bool = False,
    random_state: Optional[int] = None,
) -> pd.DataFrame:
    """Suggest experiments using a DOE-like exploration pool + acquisition scoring.

    v3 adds:
      - support penalty (discourage extreme extrapolation)
      - monitoring points (repeat + small perturbation around sentinels)

    Returns a DataFrame that includes process parameters + predicted mean/std + acquisition fields.
    """
    pool_size = int(pool_size or cfg.acq.pool_size)
    rng = np.random.default_rng(int(random_state if random_state is not None else cfg.acq.random_state))

    d_num = len(ensemble.num_cols)
    combos = ensemble.catenc.enumerate_combos(ensemble.cat_cols, max_combos=cfg.acq.max_cat_combos)
    n_combo = max(1, len(combos))
    n_per = int(np.ceil(pool_size / n_combo))

    rows = []
    for combo in combos:
        H = latin_hypercube(n_per, d_num, rng)
        X = 2.0 * H - 1.0  # [-1,1]
        df_num = ensemble.coder.inverse_transform(X, ensemble.num_cols)
        for c in ensemble.cat_cols:
            df_num[c] = combo.get(c, ensemble.catenc.levels[c][1] if len(ensemble.catenc.levels[c]) > 1 else ensemble.catenc.levels[c][0])
        rows.append(df_num)
    pool = pd.concat(rows, axis=0, ignore_index=True).iloc[:pool_size].copy()

    # Predict
    pred = ensemble.predict_df(pool)

    # Per-target acquisition objective
    obj_cols: List[str] = []
    for tconf in cfg.targets:
        tgt = tconf.name
        mean = pred[f"{tgt}_mean"].to_numpy(dtype=float)
        std = pred[f"{tgt}_std"].to_numpy(dtype=float)
        if tconf.direction == "max":
            obj = mean + float(cfg.acq.kappa) * std
        else:
            obj = -mean + float(cfg.acq.kappa) * std
        pred[f"{tgt}_acq_obj"] = obj
        obj_cols.append(f"{tgt}_acq_obj")

    # Aggregate uncertainty + info gain proxy
    unc = np.zeros(len(pred), dtype=float)
    ig = np.zeros(len(pred), dtype=float)
    for tconf in cfg.targets:
        tgt = tconf.name
        unc += pred[f"{tgt}_std"].to_numpy(dtype=float) * float(tconf.weight)
        epi2 = pred[f"{tgt}_epi_std"].to_numpy(dtype=float) ** 2
        ale2 = pred[f"{tgt}_ale_std"].to_numpy(dtype=float) ** 2
        ig += np.log1p(epi2 / (ale2 + float(cfg.acq.eps_info_gain))) * float(tconf.weight)
    pred["acq_uncertainty"] = unc
    pred["acq_info_gain"] = ig

    # Novelty: mean kNN distance to training set in coded numeric space
    X_train_coded = ensemble.coder.transform(train_df, ensemble.num_cols)
    X_pool_coded = ensemble.coder.transform(pred, ensemble.num_cols)

    if len(X_train_coded) > 0:
        D = np.sqrt(np.maximum(
            np.sum(X_pool_coded * X_pool_coded, axis=1, keepdims=True)
            + np.sum(X_train_coded * X_train_coded, axis=1, keepdims=True).T
            - 2.0 * (X_pool_coded @ X_train_coded.T),
            0.0,
        ))
        k_nov = max(1, min(int(cfg.acq.novelty_k), D.shape[1]))
        part = np.partition(D, kth=k_nov - 1, axis=1)[:, :k_nov]
        novelty = part.mean(axis=1)
    else:
        novelty = np.zeros((len(pred),), dtype=float)

    pred["acq_novelty"] = novelty

    # Support penalty (discourage extreme extrapolation unless necessary)
    support_pen = pred.get("support_d_scaled")
    if support_pen is None:
        support_pen_val = 0.0
    else:
        support_pen_val = support_pen.to_numpy(dtype=float)

    # Scalar score
    obj_scalar = pred[obj_cols].to_numpy(dtype=float).mean(axis=1) if obj_cols else 0.0
    score = (
        float(cfg.acq.weight_obj) * obj_scalar
        + float(cfg.acq.weight_uncertainty) * pred["acq_uncertainty"].to_numpy(dtype=float)
        + float(cfg.acq.weight_novelty) * pred["acq_novelty"].to_numpy(dtype=float)
        + float(cfg.acq.weight_info_gain) * pred["acq_info_gain"].to_numpy(dtype=float)
        - float(cfg.acq.weight_support_penalty) * support_pen_val
    )
    pred["acq_score"] = score

    # Pareto rank
    objs = pred[obj_cols].to_numpy(dtype=float) if obj_cols else pred[["acq_score"]].to_numpy(dtype=float)
    pred["pareto_rank"] = pareto_ranks(objs)

    if dump_pool_only:
        pred = pred.sort_values(["pareto_rank", "acq_score"], ascending=[True, False]).reset_index(drop=True)
        pred.insert(0, "candidate_type", "pool")
        return pred

    # Select with diversity constraint in coded numeric space
    pred = pred.sort_values(["pareto_rank", "acq_score"], ascending=[True, False]).reset_index(drop=True)
    selected_idx: List[int] = []
    X_sel: List[np.ndarray] = []
    min_dist = float(cfg.acq.diversity_min_dist)

    X_pool = ensemble.coder.transform(pred, ensemble.num_cols)
    for i in range(len(pred)):
        if len(selected_idx) >= int(k):
            break
        x = X_pool[i]
        if not X_sel:
            selected_idx.append(i)
            X_sel.append(x)
            continue
        d = np.min(np.linalg.norm(np.array(X_sel) - x[None, :], axis=1))
        if d >= min_dist:
            selected_idx.append(i)
            X_sel.append(x)

    out = pred.iloc[selected_idx].copy().reset_index(drop=True)
    out.insert(0, "candidate_type", "proposal")

    # -----------------
    # Monitoring points
    # -----------------
    frac = float(cfg.acq.monitor_frac)
    n_monitor = int(np.round(float(k) * frac))
    if n_monitor <= 0 or len(train_df) == 0:
        return out

    # Sentinel 1: closest to DOE origin in coded space (robust baseline)
    X_tr = ensemble.coder.transform(train_df, ensemble.num_cols)
    norms = np.linalg.norm(X_tr, axis=1)
    i_center = int(np.argmin(norms))

    # Sentinel 2: best observed objective (if targets present)
    obs_obj = _observed_objective(train_df, cfg)
    i_best = int(np.argmax(obs_obj))

    base_rows: List[pd.Series] = []
    for idx in [i_center, i_best]:
        try:
            base_rows.append(train_df.iloc[idx])
        except Exception:
            continue

    if not base_rows:
        return out

    n_repeat = max(1, n_monitor // 2)
    n_perturb = max(0, n_monitor - n_repeat)

    monitor_rows: List[pd.DataFrame] = []

    # repeats
    for r in range(n_repeat):
        base = base_rows[r % len(base_rows)].copy()
        df_r = pd.DataFrame([base.to_dict()])
        df_r["candidate_type"] = "monitor_repeat"
        df_r["monitor_base"] = "center" if (r % len(base_rows)) == 0 else "best"
        monitor_rows.append(df_r)

    # perturbations around center sentinel
    base = base_rows[0]
    x0 = ensemble.coder.transform(pd.DataFrame([base.to_dict()]), ensemble.num_cols)[0]
    for r in range(n_perturb):
        x = x0 + rng.normal(scale=float(cfg.acq.monitor_perturb_std), size=x0.shape)
        x = np.clip(x, -1.0, 1.0)
        df_p = ensemble.coder.inverse_transform(x[None, :], ensemble.num_cols)
        for c in ensemble.cat_cols:
            df_p[c] = str(base.get(c, ""))
        df_p["candidate_type"] = "monitor_perturb"
        df_p["monitor_base"] = "center"
        monitor_rows.append(df_p)

    monitor_df = pd.concat(monitor_rows, axis=0, ignore_index=True)

    # attach predictions to monitor points
    monitor_pred = ensemble.predict_df(monitor_df)
    # fill acquisition fields as NaN (not used for optimization)
    for col in ["acq_uncertainty", "acq_info_gain", "acq_novelty", "acq_score", "pareto_rank"]:
        if col not in monitor_pred.columns:
            monitor_pred[col] = np.nan
    for col in obj_cols:
        if col not in monitor_pred.columns:
            monitor_pred[col] = np.nan

    combined = pd.concat([out, monitor_pred], axis=0, ignore_index=True)
    return combined
