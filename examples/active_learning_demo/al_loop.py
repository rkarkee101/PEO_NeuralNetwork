"""End-to-end active-learning demo using the synthetic etch problem.

This script simulates a lab/tool loop:

1) generate a small initial dataset
2) train PEO_NN
3) suggest a batch (acquisition)
4) "run" those experiments via a synthetic ground-truth function
5) update the run with the new measurements
6) repeat

Usage (from repo root):

  python examples/active_learning_demo/al_loop.py \
    --config examples/etching/config_full.yaml \
    --out runs_al_demo \
    --iterations 3 \
    --init-n 24 \
    --batch 8

You can then open a chat on the latest run in `runs_al_demo/...`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from peo_nn.config import load_config
from peo_nn.pipeline import run_training, update_run
from peo_nn.active_learning.acquisition import propose_candidates


def _code(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def _simulate_etch(df_x: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Synthetic 'lab' for the etch example.

    IMPORTANT: This is NOT real physics; it's only for demo/testing.
    """
    rng = np.random.default_rng(seed)

    num_cols = [
        "rf_power_w",
        "bias_power_w",
        "pressure_mTorr",
        "cf4_sccm",
        "o2_sccm",
        "wafer_temp_C",
        "time_s",
    ]

    bounds = {
        "rf_power_w": (200.0, 800.0),
        "bias_power_w": (0.0, 300.0),
        "pressure_mTorr": (10.0, 100.0),
        "cf4_sccm": (10.0, 80.0),
        "o2_sccm": (0.0, 20.0),
        "wafer_temp_C": (10.0, 80.0),
        "time_s": (30.0, 180.0),
    }
    lo = np.array([bounds[c][0] for c in num_cols], dtype=float)
    hi = np.array([bounds[c][1] for c in num_cols], dtype=float)

    x = df_x[num_cols].to_numpy(dtype=float)
    xc = _code(x, lo, hi)

    # Chemistry effect
    chem = df_x.get("chemistry", pd.Series(["CF4_O2"] * len(df_x))).astype(str).to_numpy()
    chem_shift_rate = np.where(chem == "SF6_O2", 1.12, np.where(chem == "CL2_BCL3", 0.88, 1.0))
    chem_shift_sel = np.where(chem == "SF6_O2", 0.92, np.where(chem == "CL2_BCL3", 1.15, 1.0))

    # Feature aliases (coded)
    p_rf, p_bias, pres, cf4, o2, temp, t = [xc[:, i] for i in range(xc.shape[1])]

    # Targets (structured + nonlinear residual)
    etch_rate = (
        95.0
        + 55.0 * p_rf
        + 18.0 * p_bias
        - 22.0 * pres
        + 10.0 * cf4
        - 6.0 * o2
        + 14.0 * temp
        + 9.0 * p_rf * p_bias
        - 8.0 * pres * cf4
        + 12.0 * np.sin(np.pi * p_rf * pres)
        + 6.0 * np.tanh(temp + 0.5 * p_bias)
    )
    etch_rate = np.clip(etch_rate, 10.0, None) * chem_shift_rate

    selectivity = (
        2.8
        + 0.8 * o2
        - 0.6 * p_bias
        - 0.4 * pres
        + 0.5 * np.tanh(o2 - 0.5 * p_bias)
        + 0.3 * np.cos(np.pi * pres)
    )
    selectivity = np.clip(selectivity, 0.8, None) * chem_shift_sel

    roughness = (
        1.4
        + 0.45 * p_bias
        + 0.25 * pres
        - 0.35 * temp
        + 0.15 * np.sin(np.pi * cf4)
        + 0.12 * np.tanh(p_bias + pres)
    )
    roughness = np.clip(roughness, 0.2, None)

    uniformity = (
        97.0
        - 1.3 * np.abs(pres)
        - 1.0 * np.abs(p_rf)
        + 0.8 * temp
        - 0.6 * np.abs(o2)
        + 0.7 * np.cos(np.pi * p_rf * cf4)
    )
    uniformity = np.clip(uniformity, 90.0, 99.7)

    # Heteroscedastic heavy-tailed noise (df=4)
    df_t = 4.0
    def t_noise(scale: np.ndarray) -> np.ndarray:
        return rng.standard_t(df_t, size=len(scale)) * scale

    etch_rate = etch_rate + t_noise(3.0 + 6.0 * (p_bias > 0.4) + 2.0 * (pres > 0.3))
    selectivity = selectivity + t_noise(0.06 + 0.04 * (pres > 0.3))
    roughness = roughness + t_noise(0.05 + 0.08 * (p_bias > 0.3))
    uniformity = uniformity + t_noise(0.12 + 0.18 * (np.abs(p_rf) > 0.7))

    out = df_x.copy()
    out["etch_rate_nm_min"] = etch_rate
    out["selectivity"] = selectivity
    out["roughness_nm"] = roughness
    out["uniformity_pct"] = uniformity
    return out


def _sample_initial(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bounds = {
        "rf_power_w": (200.0, 800.0),
        "bias_power_w": (0.0, 300.0),
        "pressure_mTorr": (10.0, 100.0),
        "cf4_sccm": (10.0, 80.0),
        "o2_sccm": (0.0, 20.0),
        "wafer_temp_C": (10.0, 80.0),
        "time_s": (30.0, 180.0),
    }
    df = pd.DataFrame({
        k: rng.uniform(lo, hi, size=n) for k, (lo, hi) in bounds.items()
    })
    df["chemistry"] = rng.choice(["CF4_O2", "SF6_O2", "CL2_BCL3"], size=n)
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="runs_al_demo")
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--init-n", type=int, default=24)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Initial DOE
    df0_x = _sample_initial(args.init_n, seed=args.seed)
    df0 = _simulate_etch(df0_x, seed=args.seed)
    data_csv = out_dir / "etch_init.csv"
    df0.to_csv(data_csv, index=False)

    # 2) Train
    run_dir = run_training(str(data_csv), args.config, str(out_dir), run_name="al_demo_iter0")
    print(f"Initial run: {run_dir}")

    cfg = load_config(args.config)

    # 3) Iterate
    for it in range(1, args.iterations + 1):
        sugg = propose_candidates(
            run_dir,
            cfg.acquisition,
            cfg.targets,
            k=args.batch,
            pool_size=cfg.acquisition.pool_size,
            dump_pool_only=False,
        )

        # keep only feature columns for the 'lab'
        feature_cols = [c for c in sugg.columns if c in df0_x.columns]
        df_new_x = sugg[feature_cols].copy()
        df_new = _simulate_etch(df_new_x, seed=args.seed + 100 * it)

        new_csv = out_dir / f"etch_new_iter{it}.csv"
        df_new.to_csv(new_csv, index=False)

        run_dir = update_run(run_dir, str(new_csv), str(out_dir))
        print(f"Updated run (iter {it}): {run_dir}")

    print("Done. Tip: open chat with:\n  peo_nn chat --run-dir " + run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
