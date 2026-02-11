from __future__ import annotations

"""Drift monitoring utilities (v3.1).

The intended workflow is:

1) Active learning proposes *sentinel* recipes (candidate_type=monitor_...) that
   are repeats of historical recipes and/or small perturbations.
2) When their experimental results return, `peo_nn update` computes z-scores
   vs the current champion model and updates a simple control chart state.

This module implements:
  - Shewhart z-rule (single-point outlier)
  - EWMA control chart (persistent drift)

The logic is deliberately simple and transparent; it is meant to be a *statistical
guardrail* for lab/tool drift rather than a complex time-series model.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


@dataclass
class DriftState:
    """Minimal persisted state for EWMA charts."""

    ewma_by_target: Dict[str, float]
    n_by_target: Dict[str, int]

    @classmethod
    def init(cls, targets: List[str]) -> "DriftState":
        return cls(ewma_by_target={t: 0.0 for t in targets}, n_by_target={t: 0 for t in targets})

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": 1,
            "ewma_by_target": {k: float(v) for k, v in self.ewma_by_target.items()},
            "n_by_target": {k: int(v) for k, v in self.n_by_target.items()},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "DriftState":
        eb = {k: float(v) for k, v in (d.get("ewma_by_target") or {}).items()}
        nb = {k: int(v) for k, v in (d.get("n_by_target") or {}).items()}
        return cls(ewma_by_target=eb, n_by_target=nb)


def update_control_charts(
    *,
    z_df: pd.DataFrame,
    targets: List[str],
    state: DriftState,
    ewma_lambda: float = 0.3,
    ewma_limit: float = 2.5,
    shewhart_z: float = 3.0,
) -> Tuple[DriftState, pd.DataFrame, Dict[str, object]]:
    """Update drift state from a sequence of z-scores.

    Parameters
    ----------
    z_df:
        DataFrame containing per-target z-score columns: "<t>_z".
        Rows are treated as time-ordered.

    Returns
    -------
    (new_state, points_df, report)
    """

    lam = float(np.clip(ewma_lambda, 0.01, 0.99))
    out = z_df.copy()

    any_shewhart = False
    any_ewma = False

    for t in targets:
        col = f"{t}_z"
        if col not in out.columns:
            continue
        z = out[col].to_numpy(dtype=float)

        # Shewhart flags
        shew = np.abs(z) > float(shewhart_z)
        out[f"{t}_shewhart"] = shew.astype(int)
        any_shewhart = bool(any_shewhart or np.any(shew))

        # EWMA update per row
        ew = float(state.ewma_by_target.get(t, 0.0))
        ew_list = []
        ew_flag = []
        n = int(state.n_by_target.get(t, 0))
        for zi in z:
            ew = lam * float(zi) + (1.0 - lam) * ew
            n += 1
            ew_list.append(ew)
            ew_flag.append(abs(ew) > float(ewma_limit))
        out[f"{t}_ewma"] = np.asarray(ew_list, dtype=float)
        out[f"{t}_ewma_flag"] = np.asarray(ew_flag, dtype=int)
        any_ewma = bool(any_ewma or np.any(out[f"{t}_ewma_flag"].to_numpy(dtype=int) > 0))

        state.ewma_by_target[t] = float(ew)
        state.n_by_target[t] = int(n)

    # Summary
    report: Dict[str, object] = {
        "n_points": int(len(out)),
        "any_shewhart": bool(any_shewhart),
        "any_ewma": bool(any_ewma),
        "ewma_lambda": float(lam),
        "ewma_limit": float(ewma_limit),
        "shewhart_z": float(shewhart_z),
    }

    # convenience aggregates
    if len(out) > 0:
        zmax = np.zeros((len(out),), dtype=float)
        for t in targets:
            col = f"{t}_z"
            if col in out.columns:
                zmax = np.maximum(zmax, np.abs(out[col].to_numpy(dtype=float)))
        out["z_max"] = zmax
        report["max_abs_z"] = float(np.max(zmax))

    return state, out, report
