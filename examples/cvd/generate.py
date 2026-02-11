"""Generate a synthetic (process-inspired) CVD DOE dataset.

This is NOT real tool physics. It is meant to be a realistic template:
- bounded recipes
- mixed numeric + categorical inputs
- multiple targets
- nonlinearities + interactions
- heteroscedastic heavy-tailed noise

Usage:
  python examples/cvd/generate.py --n 60 --out examples/cvd/cvd_data.csv
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Bounds:
    lo: float
    hi: float


BOUNDS: dict[str, Bounds] = {
    # typical low-temp PECVD-ish knobs
    "temp_C": Bounds(250.0, 450.0),
    "pressure_Torr": Bounds(0.3, 3.0),
    "rf_power_W": Bounds(50.0, 600.0),
    "precursor_flow_sccm": Bounds(5.0, 80.0),
    "carrier_flow_sccm": Bounds(100.0, 1500.0),
    "time_s": Bounds(20.0, 240.0),
}

PRECURSORS = ["TEOS", "SiH4"]


def _code(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def make_dataset(n: int = 60, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # sample inputs
    X = {}
    Xc = {}
    for k, b in BOUNDS.items():
        X[k] = rng.uniform(b.lo, b.hi, size=n)
        Xc[k] = _code(X[k], b.lo, b.hi)

    precursor = rng.choice(PRECURSORS, size=n)

    # shorthand
    t = X["temp_C"]
    p = X["pressure_Torr"]
    rf = X["rf_power_W"]
    f = X["precursor_flow_sccm"]
    c = X["carrier_flow_sccm"]
    tau = X["time_s"]

    # process-inspired latent terms
    # Arrhenius-ish activation for growth
    growth_base = 40.0 * np.exp(-(420.0 - t) / 90.0)
    # mass-transport / residence time coupling
    residence = (p * 10.0) / (c / 500.0 + 0.2)
    plasma = 0.7 + 0.6 * (rf / 600.0)
    precursor_eff = np.log1p(f) / np.log1p(80.0)

    # precursor categorical effect
    prec_shift = np.where(precursor == "TEOS", 1.0, 1.18)
    dens_shift = np.where(precursor == "TEOS", 1.0, 0.95)

    # targets
    # thickness in nm
    thickness = (
        prec_shift
        * growth_base
        * precursor_eff
        * plasma
        * (1.0 - np.exp(-residence / 2.0))
        * (tau / 60.0)
    )

    # refractive index proxy (quality) - improves with temp, worsens with too high pressure
    n_index = 1.42 + 0.18 * (t - 250.0) / 200.0 - 0.07 * (p - 0.3) / 2.7

    # stress magnitude proxy (absolute MPa) - tends to increase with rf and lower temp
    stress_abs = 60.0 + 120.0 * (rf / 600.0) + 80.0 * np.maximum(0.0, (350.0 - t) / 100.0)
    stress_abs *= dens_shift

    # heteroscedastic heavy-tailed noise
    df = 4.5
    sig_th = 0.04 * thickness + 6.0
    sig_n = 0.01 + 0.02 * (p / 3.0)
    sig_s = 0.06 * stress_abs + 8.0

    thickness = thickness + rng.standard_t(df, size=n) * sig_th
    n_index = n_index + rng.standard_t(df, size=n) * sig_n
    stress_abs = stress_abs + rng.standard_t(df, size=n) * sig_s

    df_out = pd.DataFrame({**X, "precursor": precursor})
    df_out["thickness_nm"] = thickness
    df_out["refractive_index"] = n_index
    df_out["stress_abs_MPa"] = stress_abs
    return df_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=str, default="examples/cvd/cvd_data.csv")
    args = ap.parse_args()

    df = make_dataset(n=args.n, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with shape {df.shape}")


if __name__ == "__main__":
    main()
