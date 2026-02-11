from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import math
import numpy as np

from ..config import RunConfig
from ..doe.analyzer import DoEAnalysis
from ..doe.spec import TrendSpec
from .trainer import train_target


@dataclass
class TuneResult:
    best_params: Dict[str, float]
    best_score: float


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _kfold_indices(n: int, k: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, val


def autotune_for_target(
    *,
    X_num: np.ndarray,
    X_cat: np.ndarray,
    y: np.ndarray,
    trend_spec: TrendSpec,
    doe: DoEAnalysis,
    cfg: RunConfig,
    random_state: int = 0,
) -> TuneResult:
    rng = np.random.default_rng(int(random_state))
    n_trials = int(cfg.tune.n_trials)
    k = max(2, int(cfg.tune.cv_folds))
    epochs = min(int(cfg.train.epochs), 200)

    best = float("inf")
    best_params: Dict[str, float] = {}

    for t in range(n_trials):
        lr = _loguniform(rng, 5e-4, 5e-3)
        wd = _loguniform(rng, 1e-6, 3e-3)
        dropout = float(rng.uniform(0.0, 0.15))
        df = float(cfg.model.student_t_df)
        if cfg.model.likelihood == "student_t" and cfg.tune.tune_student_t_df:
            df = _loguniform(rng, float(cfg.tune.df_min), float(cfg.tune.df_max))

        scores = []
        train_scores = []
        for fold, (tr_idx, va_idx) in enumerate(_kfold_indices(len(y), k, seed=int(cfg.train.seed + t))):
            # Train on fold split by slicing arrays; use internal val split = 0 so trainer doesn't split again.
            res = train_target(
                X_num=X_num[tr_idx],
                X_cat=X_cat[tr_idx],
                y=y[tr_idx],
                trend_spec=trend_spec,
                doe=doe,
                hidden_sizes=tuple(cfg.model.hidden_sizes),
                dropout=dropout,
                activation=str(cfg.model.activation),
                likelihood=str(cfg.model.likelihood),
                student_t_df=df,
                variance_param=str(cfg.model.variance_param),
                sigma_floor=float(cfg.model.sigma_floor),
                trend_update=str(cfg.model.trend_update),
                lambda_prior=float(cfg.model.lambda_prior),
                lambda_grad=float(cfg.model.lambda_grad),
                lambda_mono=float(cfg.model.lambda_mono),
                mono_confidence_power=float(cfg.model.mono_confidence_power),
                batch_size=int(cfg.train.batch_size),
                epochs=int(epochs),
                lr=lr,
                weight_decay=wd,
                early_stop_patience=max(10, int(cfg.train.early_stop_patience // 2)),
                val_split=0.15,  # small internal split for early stopping
                seed=int(cfg.train.seed + t + fold * 100),
                device=str(cfg.train.device),
            )
            scores.append(res.best_val)
            train_scores.append(res.history["train"][-1] if res.history["train"] else res.best_val)

        score = float(np.mean(scores))
        # overfit guard: penalize if train much lower than val
        train_m = float(np.mean(train_scores))
        gap = (score - train_m) / (abs(train_m) + 1e-9)
        if gap > float(cfg.train.overfit_gap_tol):
            score = score + float(cfg.train.overfit_penalty) * (gap - float(cfg.train.overfit_gap_tol))

        if score < best:
            best = score
            best_params = {"lr": lr, "weight_decay": wd, "dropout": dropout, "student_t_df": df}

    return TuneResult(best_params=best_params, best_score=best)
