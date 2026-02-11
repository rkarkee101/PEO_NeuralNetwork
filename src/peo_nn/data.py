from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


@dataclass
class RangeCoder:
    """Linear map between physical units and coded DOE space (typically [-1, 1])."""

    centers: Dict[str, float]
    half_ranges: Dict[str, float]
    clip: bool = True

    @classmethod
    def from_bounds(cls, bounds: Dict[str, Tuple[float, float]], *, clip: bool = True) -> "RangeCoder":
        centers: Dict[str, float] = {}
        half_ranges: Dict[str, float] = {}
        for k, (lo, hi) in bounds.items():
            lo_f = float(lo)
            hi_f = float(hi)
            centers[k] = 0.5 * (lo_f + hi_f)
            half_ranges[k] = 0.5 * (hi_f - lo_f) if hi_f != lo_f else 1.0
        return cls(centers=centers, half_ranges=half_ranges, clip=clip)

    @classmethod
    def from_data(cls, df: pd.DataFrame, num_cols: List[str], *, clip: bool = True) -> "RangeCoder":
        bounds: Dict[str, Tuple[float, float]] = {}
        for c in num_cols:
            lo = float(df[c].min())
            hi = float(df[c].max())
            if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
                # 1.0 span fallback
                base = float(df[c].iloc[0]) if len(df) else 0.0
                lo, hi = base, base + 1.0
            bounds[c] = (lo, hi)
        return cls.from_bounds(bounds, clip=clip)

    def transform(self, df: pd.DataFrame, num_cols: List[str]) -> np.ndarray:
        X = np.zeros((len(df), len(num_cols)), dtype=np.float32)
        for j, c in enumerate(num_cols):
            x = (df[c].astype(float).to_numpy() - self.centers[c]) / self.half_ranges[c]
            if self.clip:
                x = np.clip(x, -1.0, 1.0)
            X[:, j] = x.astype(np.float32)
        return X

    def inverse_transform(self, X_coded: np.ndarray, num_cols: List[str]) -> pd.DataFrame:
        out: Dict[str, np.ndarray] = {}
        for j, c in enumerate(num_cols):
            out[c] = (X_coded[:, j] * self.half_ranges[c] + self.centers[c]).astype(np.float64)
        return pd.DataFrame(out)


@dataclass
class CategoricalEncoder:
    """Stable one-hot encoding with an explicit unknown token."""

    levels: Dict[str, List[str]]
    unknown_token: str = "__UNK__"

    @classmethod
    def from_data(cls, df: pd.DataFrame, cat_cols: List[str], *, unknown_token: str = "__UNK__") -> "CategoricalEncoder":
        levels: Dict[str, List[str]] = {}
        for c in cat_cols:
            vals = df[c].astype(str).unique().tolist()
            vals = sorted(set(vals))
            if unknown_token not in vals:
                vals = [unknown_token] + vals
            else:
                # ensure unknown token is first for fast mapping
                vals = [unknown_token] + [v for v in vals if v != unknown_token]
            levels[c] = vals
        return cls(levels=levels, unknown_token=unknown_token)

    def transform(self, df: pd.DataFrame, cat_cols: List[str]) -> np.ndarray:
        if not cat_cols:
            return np.zeros((len(df), 0), dtype=np.float32)
        onehots: List[np.ndarray] = []
        for c in cat_cols:
            vals = df[c].astype(str).to_numpy()
            lvls = self.levels[c]
            # unknown maps to index 0
            idx = np.array([lvls.index(v) if v in lvls else 0 for v in vals], dtype=np.int64)
            oh = np.eye(len(lvls), dtype=np.float32)[idx]
            onehots.append(oh)
        return np.concatenate(onehots, axis=1)

    def unseen_mask(self, df: pd.DataFrame, cat_cols: List[str]) -> np.ndarray:
        """Returns boolean mask (N,) indicating any unseen categorical level."""
        if not cat_cols:
            return np.zeros((len(df),), dtype=bool)
        unseen = np.zeros((len(df),), dtype=bool)
        for c in cat_cols:
            vals = df[c].astype(str).to_numpy()
            lvls = set(self.levels.get(c, []))
            unseen = unseen | np.array([v not in lvls for v in vals], dtype=bool)
        return unseen

    def enumerate_combos(self, cat_cols: List[str], max_combos: Optional[int] = None) -> List[Dict[str, str]]:
        if not cat_cols:
            return [{}]
        combos: List[Dict[str, str]] = [{}]
        for c in cat_cols:
            lvls = [v for v in self.levels[c] if v != self.unknown_token]
            if not lvls:
                lvls = [self.unknown_token]
            new: List[Dict[str, str]] = []
            for base in combos:
                for lvl in lvls:
                    d = dict(base)
                    d[c] = lvl
                    new.append(d)
            combos = new
        if max_combos is not None and len(combos) > max_combos:
            combos = combos[:max_combos]
        return combos

    def onehot_for_combo(self, cat_cols: List[str], combo: Dict[str, str]) -> np.ndarray:
        if not cat_cols:
            return np.zeros((1, 0), dtype=np.float32)
        rows: List[np.ndarray] = []
        for c in cat_cols:
            lvls = self.levels[c]
            v = str(combo.get(c, lvls[1] if len(lvls) > 1 else lvls[0]))
            idx = lvls.index(v) if v in lvls else 0
            oh = np.eye(len(lvls), dtype=np.float32)[idx : idx + 1]
            rows.append(oh)
        return np.concatenate(rows, axis=1)


@dataclass
class DataBundle:
    df: pd.DataFrame
    num_cols: List[str]
    cat_cols: List[str]
    target_cols: List[str]
    coder: RangeCoder
    catenc: CategoricalEncoder

    def X_coded(self) -> np.ndarray:
        Xn = self.coder.transform(self.df, self.num_cols)
        Xc = self.catenc.transform(self.df, self.cat_cols)
        return np.concatenate([Xn, Xc], axis=1).astype(np.float32)

    def X_num_coded(self) -> np.ndarray:
        return self.coder.transform(self.df, self.num_cols).astype(np.float32)

    def X_cat_onehot(self) -> np.ndarray:
        return self.catenc.transform(self.df, self.cat_cols).astype(np.float32)

    def y(self, target: str) -> np.ndarray:
        return self.df[target].astype(np.float32).to_numpy()


def load_csv_data(
    path: str,
    *,
    targets: List[str],
    ignore_cols: Optional[List[str]] = None,
    categoricals: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df = pd.read_csv(path)
    return load_csv_data_from_df(df, targets=targets, ignore_cols=ignore_cols, categoricals=categoricals)


def load_csv_data_from_df(
    df: pd.DataFrame,
    *,
    targets: List[str],
    ignore_cols: Optional[List[str]] = None,
    categoricals: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    ignore_cols = list(ignore_cols or [])
    categoricals = list(categoricals or [])

    for t in targets:
        if t not in df.columns:
            raise ValueError(f"Target '{t}' not found in columns.")

    feature_cols = [c for c in df.columns if c not in targets and c not in ignore_cols]

    # force categoricals
    for c in categoricals:
        if c in df.columns:
            df[c] = df[c].astype(str)

    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c]) and c not in categoricals]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    for c in cat_cols:
        df[c] = df[c].astype(str)

    return df, num_cols, cat_cols
