"""Generate a synthetic (process-inspired) plasma etch DOE dataset.

This is NOT real tool physics. It is meant to be a realistic template:
- bounded recipes
- mixed numeric + categorical inputs
- multiple correlated targets
- heteroscedastic heavy-tailed noise

Usage:
  python examples/etching/generate.py --n 48 --out examples/etching/etching_data.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Bounds:
    rf_power_w: tuple[float, float] = (200.0, 900.0)
    bias_power_w: tuple[float, float] = (0.0, 350.0)
    pressure_mTorr: tuple[float, float] = (10.0, 120.0)
    cf4_sccm: tuple[float, float] = (10.0, 90.0)
    o2_sccm: tuple[float, float] = (0.0, 25.0)
    wafer_temp_C: tuple[float, float] = (10.0, 90.0)
    time_s: tuple[float, float] = (30.0, 240.0)


def _u(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    return rng.uniform(lo, hi, size=n)


def _code(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    # map to [-1, 1]
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def generate(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    b = Bounds()

    # Inputs
    rf = _u(rng, *b.rf_power_w, n)
    bias = _u(rng, *b.bias_power_w, n)
    p = _u(rng, *b.pressure_mTorr, n)
    cf4 = _u(rng, *b.cf4_sccm, n)
    o2 = _u(rng, *b.o2_sccm, n)
    T = _u(rng, *b.wafer_temp_C, n)
    t = _u(rng, *b.time_s, n)

    chemistry = rng.choice(["CF4/O2", "SF6/O2", "Cl2/BCl3"], size=n, replace=True)

    # coded variables (for building trend + nonlinear residual)
    x1 = _code(rf, *b.rf_power_w)
    x2 = _code(bias, *b.bias_power_w)
    x3 = _code(p, *b.pressure_mTorr)
    x4 = _code(cf4, *b.cf4_sccm)
    x5 = _code(o2, *b.o2_sccm)
    x6 = _code(T, *b.wafer_temp_C)
    x7 = _code(t, *b.time_s)

    # Chemistry effects (simple offsets)
    chem_shift_rate = np.where(chemistry == "CF4/O2", 0.0, np.where(chemistry == "SF6/O2", 15.0, -10.0))
    chem_shift_sel = np.where(chemistry == "CF4/O2", 0.0, np.where(chemistry == "SF6/O2", -0.3, 0.6))
    chem_shift_rough = np.where(chemistry == "CF4/O2", 0.0, np.where(chemistry == "SF6/O2", 0.15, 0.05))

    # ---- Targets (synthetic ground truth) ----
    # Etch rate (nm/min): increases with rf/bias, decreases with pressure, has saturation with time
    rate_trend = (
        120
        + 35 * x1
        + 18 * x2
        - 22 * x3
        + 10 * x4
        - 6 * x5
        + 8 * x6
        + 6 * (x1 * x3)
        - 5 * (x2 * x3)
        - 8 * (x3**2)
    )
    rate_nl = 10 * np.sin(np.pi * x1 * x4) + 6 * np.tanh(x2 - 0.5 * x3) + 12 * (1 - np.exp(-0.9 * (x7 + 1)))
    # heteroscedastic heavy-tailed noise
    rate_sigma = 3.0 + 4.0 * (0.5 + 0.5 * np.abs(x3)) + 2.0 * (0.5 + 0.5 * np.abs(x1))
    rate_noise = rng.standard_t(df=4, size=n) * rate_sigma
    etch_rate = np.maximum(5.0, rate_trend + rate_nl + chem_shift_rate + rate_noise)

    # Selectivity: improves with more O2 up to a point, worsens at high bias, chemistry-dependent
    sel_trend = 3.0 + 0.9 * x5 - 0.5 * x2 - 0.25 * x3 + 0.2 * x6 + 0.35 * (x5 * x6) - 0.25 * (x5**2)
    sel_nl = 0.25 * np.sin(np.pi * (x5 + x3)) + 0.15 * np.tanh(0.5 * x6 - x2)
    sel_sigma = 0.08 + 0.10 * (0.5 + 0.5 * np.abs(x2))
    selectivity = np.maximum(0.5, sel_trend + sel_nl + chem_shift_sel + rng.standard_t(df=5, size=n) * sel_sigma)

    # Roughness (nm): increases with bias and pressure, decreases with moderate temperature
    rough_trend = 1.2 + 0.45 * x2 + 0.25 * x3 - 0.35 * x6 + 0.15 * x5 + 0.2 * (x2 * x3) + 0.12 * (x3**2)
    rough_nl = 0.18 * np.sin(2 * np.pi * x2) + 0.10 * np.tanh(x3 + 0.3 * x2)
    rough_sigma = 0.05 + 0.08 * (0.5 + 0.5 * np.abs(x3))
    roughness = np.maximum(0.2, rough_trend + rough_nl + chem_shift_rough + rng.standard_t(df=4, size=n) * rough_sigma)

    # Uniformity (%): worse at high pressure and high flow, better at moderate bias
    uni_trend = 97.0 - 1.6 * x3 - 0.8 * x4 + 0.6 * (1 - x2**2) + 0.4 * x6 - 0.5 * (x3 * x4)
    uni_nl = -0.35 * np.sin(np.pi * x3 * x4) + 0.25 * np.tanh(0.6 * x6 - 0.4 * x3)
    uni_sigma = 0.12 + 0.18 * (0.5 + 0.5 * np.abs(x4))
    uniformity_pct = np.clip(uni_trend + uni_nl + rng.standard_t(df=6, size=n) * uni_sigma, 90.0, 99.5)

    df = pd.DataFrame(
        {
            "rf_power_w": rf,
            "bias_power_w": bias,
            "pressure_mTorr": p,
            "cf4_sccm": cf4,
            "o2_sccm": o2,
            "wafer_temp_C": T,
            "time_s": t,
            "chemistry": chemistry,
            "etch_rate_nm_min": etch_rate,
            "selectivity": selectivity,
            "roughness_nm": roughness,
            "uniformity_pct": uniformity_pct,
        }
    )
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(Path(__file__).with_name("etching_data.csv")))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.n, seed=args.seed)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
