"""Generate a synthetic (process-inspired) PVD/sputter DOE dataset.

This is NOT real tool physics. It is meant to be a realistic template:
- bounded recipes
- mixed numeric + categorical inputs
- multiple correlated targets
- heteroscedastic heavy-tailed noise

Usage:
  python examples/pvd/generate.py --n 56 --out examples/pvd/pvd_data.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def _scale_to_bounds(u: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return lo + (hi - lo) * u


def _code(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def make_dataset(n: int, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Typical sputter knobs
    bounds = {
        "power_kW": (1.0, 6.0),
        "pressure_mTorr": (1.0, 12.0),
        "argon_sccm": (10.0, 80.0),
        "bias_V": (-120.0, 0.0),
        "distance_cm": (5.0, 18.0),
        "substrate_temp_C": (20.0, 250.0),
        "time_s": (30.0, 360.0),
    }

    u = rng.random((n, len(bounds)))
    cols = list(bounds.keys())

    X = {}
    for j, c in enumerate(cols):
        lo, hi = bounds[c]
        X[c] = _scale_to_bounds(u[:, j], lo, hi)

    material = rng.choice(["TiN", "Al", "W"], size=n, p=[0.4, 0.4, 0.2])

    # coded variables
    xc = {}
    for c in cols:
        lo, hi = bounds[c]
        xc[c] = _code(X[c], lo, hi)

    p = X["power_kW"]
    pr = X["pressure_mTorr"]
    ar = X["argon_sccm"]
    bias = X["bias_V"]
    d = X["distance_cm"]
    T = X["substrate_temp_C"]
    t = X["time_s"]

    # Deposition rate: increases with power, decreases with distance and pressure; weak temp effect.
    dep_rate = (
        60.0
        + 35.0 * xc["power_kW"]
        - 18.0 * xc["distance_cm"]
        - 10.0 * xc["pressure_mTorr"]
        + 6.0 * np.tanh(0.6 * xc["argon_sccm"])
        + 4.0 * np.sin(np.pi * xc["power_kW"] * xc["pressure_mTorr"])
    )

    mat_shift = np.where(material == "TiN", 8.0, np.where(material == "W", 4.0, -2.0))
    dep_rate = dep_rate + mat_shift

    # Thickness in nm
    thickness = dep_rate * (t / 60.0)

    # Resistivity decreases with thickness (percolation-ish) and improves with temp; depends on material.
    rho_base = np.where(material == "Al", 4.0, np.where(material == "TiN", 35.0, 18.0))
    resistivity = rho_base + 120.0 / np.sqrt(np.maximum(thickness, 5.0)) - 0.02 * (T - 20.0)
    resistivity += 0.03 * (pr - 1.0) + 0.01 * ar

    # Stress magnitude increases with pressure and bias magnitude; has a bowl vs temp.
    stress_abs = (
        150.0
        + 35.0 * xc["pressure_mTorr"]
        + 25.0 * _code(-bias, 0.0, 120.0)
        + 20.0 * (xc["substrate_temp_C"] ** 2)
        + 8.0 * np.sin(2 * np.pi * xc["distance_cm"])
    )

    # Heteroscedastic Student-t noise (thicker films tend to be more stable)
    df = 4.0
    s_thk = 0.03 * thickness + 10.0
    s_rho = 0.10 * resistivity + 0.5
    s_stress = 0.08 * stress_abs + 3.0

    thickness_obs = thickness + rng.standard_t(df, size=n) * s_thk
    resistivity_obs = resistivity + rng.standard_t(df, size=n) * s_rho
    stress_abs_obs = stress_abs + rng.standard_t(df, size=n) * s_stress

    df_out = pd.DataFrame({
        **X,
        "material": material,
        "thickness_nm": thickness_obs,
        "resistivity_uohm_cm": resistivity_obs,
        "stress_abs_MPa": stress_abs_obs,
    })

    return df_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=56)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", type=str, default="examples/pvd/pvd_data.csv")
    args = ap.parse_args()

    df = make_dataset(args.n, seed=args.seed)
    out = args.out
    df.to_csv(out, index=False)
    print(f"Wrote {out} with shape={df.shape}")


if __name__ == "__main__":
    main()
