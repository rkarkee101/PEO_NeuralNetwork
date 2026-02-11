"""Generate a synthetic sol-gel thin-film DOE dataset.

This is NOT physical ground truth; it is a process-inspired template showing:
- bounded recipes
- mixed numeric + categorical inputs
- multiple correlated targets
- nonlinearities + interactions
- heteroscedastic heavy-tailed noise

Use this as a starting point for your own sol-gel dataset format.

Usage:
  python examples/sol_gel/generate.py --n 54 --out examples/sol_gel/sol_gel_data.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def _code(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def make_dataset(n: int = 54, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Process knobs (typical sol-gel/spin coat + bake)
    bounds = {
        "precursor_conc_M": (0.05, 0.50),
        "h2o_to_alkoxide": (1.0, 10.0),
        "pH": (1.0, 5.0),
        "aging_time_h": (0.0, 24.0),
        "spin_rpm": (500.0, 4000.0),
        "spin_time_s": (20.0, 70.0),
        "bake_temp_C": (80.0, 450.0),
        "bake_time_min": (5.0, 90.0),
    }

    X = {}
    Xc = {}
    for k, (lo, hi) in bounds.items():
        X[k] = rng.uniform(lo, hi, size=n)
        Xc[k] = _code(X[k], lo, hi)

    solvent = rng.choice(["EtOH", "IPA", "2MeTHF"], size=n, p=[0.55, 0.30, 0.15])

    # shorthand
    c = X["precursor_conc_M"]
    r = X["h2o_to_alkoxide"]
    ph = X["pH"]
    age = X["aging_time_h"]
    rpm = X["spin_rpm"]
    st = X["spin_time_s"]
    T = X["bake_temp_C"]
    bt = X["bake_time_min"]

    # Thickness: increases with concentration, decreases with spin rpm, weakly increases with spin time.
    # Some solvent-dependent viscosity shift.
    visc = np.where(solvent == "EtOH", 1.0, np.where(solvent == "IPA", 1.12, 0.92))
    thickness = (
        180.0
        + 900.0 * (c * visc)  # strong
        - 0.06 * (rpm - 500.0)  # thinner at high rpm
        + 0.8 * (st - 20.0)
        + 40.0 * np.tanh(0.8 * Xc["precursor_conc_M"] * Xc["h2o_to_alkoxide"])
    )
    thickness = np.maximum(thickness, 20.0)

    # Porosity: driven by water ratio, pH, and thermal history (bake temp/time); aging can increase network formation.
    porosity = (
        18.0
        + 6.5 * Xc["h2o_to_alkoxide"]
        + 3.0 * np.tanh(0.7 * (Xc["pH"] - 0.2))
        + 2.0 * np.tanh(0.15 * (age - 6.0))
        - 8.0 * np.tanh(0.6 * Xc["bake_temp_C"])
        - 3.0 * np.tanh(0.4 * Xc["bake_time_min"])
        + 3.0 * np.sin(np.pi * Xc["h2o_to_alkoxide"] * Xc["pH"])
    )
    porosity = np.clip(porosity, 2.0, 55.0)

    # Average visible transmittance: decreases with thickness and porosity (scatter), improves with densification.
    dens = np.tanh(0.8 * Xc["bake_temp_C"]) + 0.4 * np.tanh(0.5 * Xc["bake_time_min"])
    transmittance = (
        92.0
        - 0.012 * thickness
        - 0.28 * porosity
        + 3.2 * dens
        + 1.5 * np.tanh(0.6 * (Xc["pH"] + 0.3))
    )
    # solvent microstructure shift
    transmittance += np.where(solvent == "2MeTHF", 2.0, 0.0)
    transmittance = np.clip(transmittance, 20.0, 99.5)

    # heavy-tailed heteroscedastic noise
    df = 4.0
    s_thk = 0.04 * thickness + 6.0
    s_por = 0.10 * porosity + 0.8
    s_tr = 0.06 * (100.0 - transmittance) + 0.6

    thickness_obs = thickness + rng.standard_t(df, size=n) * s_thk
    porosity_obs = porosity + rng.standard_t(df, size=n) * s_por
    trans_obs = transmittance + rng.standard_t(df, size=n) * s_tr

    return pd.DataFrame({
        **X,
        "solvent": solvent,
        "thickness_nm": thickness_obs,
        "porosity_pct": porosity_obs,
        "transmittance_pct": trans_obs,
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=54)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=str, default="examples/sol_gel/sol_gel_data.csv")
    args = ap.parse_args()

    df = make_dataset(args.n, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with shape={df.shape}")


if __name__ == "__main__":
    main()
