from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ConformalScaler:
    """Simple global conformal scaling per target.

    For each target, compute standardized residual scores
        s = |y_true - mean| / std
    on a calibration set and take:
        q = quantile_{1-alpha}(s).

    A calibrated interval is:
        [mean - q*std, mean + q*std]
    """

    q_by_target: Dict[str, float]

    def interval(self, mean: np.ndarray, std: np.ndarray, *, target: str) -> tuple[np.ndarray, np.ndarray]:
        q = float(self.q_by_target.get(target, 1.0))
        return mean - q * std, mean + q * std


def fit_conformal(*, y_true: np.ndarray, mean: np.ndarray, std: np.ndarray, alpha: float = 0.1) -> float:
    """Fit a global conformal scaling factor q for one target."""

    std = np.maximum(std, 1e-9)
    s = np.abs(y_true - mean) / std
    q = float(np.quantile(s, 1.0 - alpha))
    return q


@dataclass
class SupportAwareConformalScaler:
    """Support-aware conformal scaling (v3.1).

    Motivation:
        Standard "global" conformal scaling assumes score stationarity.
        In process modeling we often have a *design support indicator*
        (e.g., kNN distance in coded space) that correlates strongly with
        extrapolation error. We exploit this by learning different q-factors
        as a function of the support distance.

    We bin samples by support distance d_scaled and fit a q-factor per bin:
        q_b = quantile_{interval}( |y-mean|/std | d_scaled in bin b )

    This yields intervals that widen automatically at the edge/out of support.

    Parameters
    - interval: desired coverage (e.g., 0.95)
    - bin_edges: upper edges for bins in terms of d_scaled.
      Example: [1.0, 2.0, 1e9] -> bins: (-inf,1], (1,2], (2,inf)
    - min_bin_n: if a bin has fewer samples, we fall back to the global q.
    - monotone: if True, enforce q to be nondecreasing with distance.
    """

    interval: float
    bin_edges: List[float]
    min_bin_n: int
    q_by_target_by_bin: Dict[str, List[float]]
    global_q_by_target: Dict[str, float]
    monotone: bool = True

    def _bin_index(self, d_scaled: np.ndarray) -> np.ndarray:
        edges = np.asarray(self.bin_edges, dtype=float)
        # np.digitize returns indices 0..len(edges) where 0 means <= edges[0]
        # with right=True -> bin i means (edges[i-1], edges[i]]
        idx = np.digitize(d_scaled, edges, right=True)
        idx = np.clip(idx, 0, len(edges) - 1)
        return idx

    def interval_for_target(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        d_scaled: np.ndarray,
        *,
        target: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_arr = self.q_for_target(d_scaled, target=target)
        return mean - q_arr * std, mean + q_arr * std

    def q_for_target(self, d_scaled: np.ndarray, *, target: str) -> np.ndarray:
        """Return the conformal scaling factor q(d) for each sample.

        This is used by the forward predictor to attach calibrated prediction
        intervals as:

            [mu - q(d)*sd, mu + q(d)*sd]

        If a target is missing from the scaler, we fall back to the global q.
        """

        ds = np.asarray(d_scaled, dtype=float).reshape(-1)
        q_bins = self.q_by_target_by_bin.get(target)
        if q_bins is None:
            q = float(self.global_q_by_target.get(target, 1.0))
            return np.full_like(ds, fill_value=q, dtype=float)

        idx = self._bin_index(ds)
        return np.asarray([float(q_bins[int(i)]) for i in idx], dtype=float)

    def to_dict(self) -> Dict[str, object]:
        return {
            "interval": float(self.interval),
            "bin_edges": [float(x) for x in self.bin_edges],
            "min_bin_n": int(self.min_bin_n),
            "q_by_target_by_bin": {k: [float(x) for x in v] for k, v in self.q_by_target_by_bin.items()},
            "global_q_by_target": {k: float(v) for k, v in self.global_q_by_target.items()},
            "monotone": bool(self.monotone),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "SupportAwareConformalScaler":
        return cls(
            interval=float(d.get("interval", 0.95)),
            bin_edges=[float(x) for x in (d.get("bin_edges") or [1.0, 2.0, 1e9])],
            min_bin_n=int(d.get("min_bin_n", 5)),
            q_by_target_by_bin={k: [float(x) for x in v] for k, v in (d.get("q_by_target_by_bin") or {}).items()},
            global_q_by_target={k: float(v) for k, v in (d.get("global_q_by_target") or {}).items()},
            monotone=bool(d.get("monotone", True)),
        )


def fit_support_aware_conformal(
    *,
    y_true_by_target: Dict[str, np.ndarray],
    mean_by_target: Dict[str, np.ndarray],
    std_by_target: Dict[str, np.ndarray],
    d_scaled: Optional[np.ndarray] = None,
    d_scaled_by_target: Optional[Dict[str, np.ndarray]] = None,
    interval: float = 0.95,
    bin_edges: Optional[List[float]] = None,
    min_bin_n: int = 5,
    monotone: bool = True,
) -> SupportAwareConformalScaler:
    """Fit a support-aware conformal scaler for multiple targets."""

    bin_edges = list(bin_edges or [1.0, 2.0, 1e9])
    edges = np.asarray(bin_edges, dtype=float)

    alpha = 1.0 - float(interval)

    if d_scaled_by_target is None and d_scaled is None:
        raise ValueError("Provide either d_scaled or d_scaled_by_target")

    d_scaled_global = None
    if d_scaled is not None:
        d_scaled_global = np.asarray(d_scaled, dtype=float).reshape(-1)

    q_by_target_by_bin: Dict[str, List[float]] = {}
    global_q: Dict[str, float] = {}

    for tgt, y_true in y_true_by_target.items():
        # Choose the distance scale for this target
        if d_scaled_by_target is not None and tgt in d_scaled_by_target:
            ds = np.asarray(d_scaled_by_target[tgt], dtype=float).reshape(-1)
        elif d_scaled_global is not None:
            ds = d_scaled_global
        else:
            raise ValueError(f"Missing d_scaled for target '{tgt}'")

        idx = np.digitize(ds, edges, right=True)
        idx = np.clip(idx, 0, len(edges) - 1)

        y = np.asarray(y_true, dtype=float).reshape(-1)
        mu = np.asarray(mean_by_target[tgt], dtype=float).reshape(-1)
        sd = np.maximum(np.asarray(std_by_target[tgt], dtype=float).reshape(-1), 1e-9)

        s = np.abs(y - mu) / sd
        gq = float(np.quantile(s, 1.0 - alpha))
        global_q[tgt] = gq

        q_bins: List[float] = []
        for b in range(len(edges)):
            mask = idx == b
            if int(mask.sum()) < int(min_bin_n):
                q_bins.append(gq)
            else:
                qb = float(np.quantile(s[mask], 1.0 - alpha))
                q_bins.append(qb)

        if monotone and q_bins:
            # Enforce nondecreasing with distance (cumulative max)
            for i in range(1, len(q_bins)):
                if q_bins[i] < q_bins[i - 1]:
                    q_bins[i] = q_bins[i - 1]

        q_by_target_by_bin[tgt] = q_bins

    return SupportAwareConformalScaler(
        interval=float(interval),
        bin_edges=[float(x) for x in bin_edges],
        min_bin_n=int(min_bin_n),
        q_by_target_by_bin=q_by_target_by_bin,
        global_q_by_target=global_q,
        monotone=bool(monotone),
    )
