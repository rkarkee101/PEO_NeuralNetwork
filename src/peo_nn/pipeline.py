from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold

from .config import load_config, from_dict, RunConfig
from .data import load_csv_data, load_csv_data_from_df, RangeCoder, CategoricalEncoder, DataBundle
from .nn.ensemble import train_ensemble, ForwardEnsemble
from .utils import save_json, load_json
from .rag.store import build_run_docs, build_index, save_index
from .calibration.conformal import fit_support_aware_conformal, SupportAwareConformalScaler
from .drift.control_chart import DriftState, update_control_charts


def _write_rag_glossary(run_dir: Path) -> None:
    """Write a small, retrieval-friendly glossary into the run directory.

    This makes `peo_nn rag` and `peo_nn chat -> search ...` useful even without
    LLM summarization.
    """
    text = """# PEO_NN v3: output glossary (retrieval doc)

This file is generated automatically to support *retrieval-only* RAG.

## Forward prediction output columns

For each target `t`:

- `t_mean`: predictive mean
- `t_ale_std`: aleatoric std (noise / repeatability)
- `t_epi_std`: epistemic std (model uncertainty / ensemble spread)
- `t_extra_std`: extrapolation inflation term (v3 support-aware uncertainty)
- `t_std`: total predictive std (`sqrt(ale^2 + epi^2 + extra^2)`)
- `t_pi_lo`, `t_pi_hi`: predictive interval bounds (default uses support-aware conformal
  scaling if `calibration.enabled: true`; otherwise a normal approximation)
- `t_pi_scale`: the multiplier applied to `t_std` to create the interval
- `t_p05`, `t_p95`: backwards-compatible aliases for `t_pi_lo`/`t_pi_hi`

## Support / extrapolation diagnostics

- `support_d_scaled`: unitless distance to the training design support
  - `<= 1.0` typically means "in support"
  - `1–2` is "edge"
  - `> 2` is "out of support" (extrapolation)
- `support_status`: `in` | `edge` | `out`
- `support_has_unseen_cat`: 1 if any categorical level was unseen at training time

## Common CLI commands

Train a run:

    peo_nn run --data data.csv --config config.yaml --out runs --name demo

Forward prediction (CSV in -> CSV out):

    peo_nn predict --run-dir runs/<RUN_ID> --in recipes.csv --out preds.csv

Inverse design:

    peo_nn inverse --run-dir runs/<RUN_ID> --goals "t1=...,t2=..." -n 10 --out inverse.csv

Suggest next experiments:

    peo_nn suggest --run-dir runs/<RUN_ID> -k 12 --out suggestions.csv

Safe update with new rows:

    peo_nn update --run-dir runs/<RUN_ID> --new-data new_rows.csv --out runs --name update

Retrieval search:

    peo_nn rag --run-dir runs/<RUN_ID> --query "support_d_scaled"

Interactive retrieval + inverse + suggestions:

    peo_nn chat --run-dir runs/<RUN_ID>
"""
    try:
        (run_dir / "glossary.md").write_text(text, encoding="utf-8")
    except Exception:
        pass


def _write_rag_index(run_dir: Path) -> None:
    try:
        _write_rag_glossary(run_dir)
        docs = build_run_docs(run_dir)
        index = build_index(docs)
        save_index(run_dir / "rag_index.joblib", index)
    except Exception:
        # best-effort; training artifacts remain usable without RAG
        pass


def _fit_conformal_scaler_holdout(
    ens: ForwardEnsemble,
    df: pd.DataFrame,
    *,
    cfg: RunConfig,
    seed: int,
) -> SupportAwareConformalScaler | None:
    """Post-hoc holdout calibration using the already-trained ensemble.

    Note: the ensemble was trained on all df. This is not strictly split
    conformal, but it is cheap and works well in practice for tiny datasets.
    """

    if not (cfg.calibration and cfg.calibration.enabled):
        return None

    n = int(len(df))
    if n < 6:
        return None

    frac = float(cfg.calibration.calib_split)
    frac = float(np.clip(frac, 0.05, 0.5))
    n_cal = int(max(3, round(n * frac)))
    n_cal = min(n - 2, n_cal)
    if n_cal < 3:
        return None

    rng = np.random.default_rng(int(seed) + 991)
    idx = rng.choice(n, size=n_cal, replace=False)
    df_cal = df.iloc[idx].copy()

    # ensure categorical casting
    for c in ens.cat_cols:
        if c in df_cal.columns:
            df_cal[c] = df_cal[c].astype(str)

    X_num = ens.coder.transform(df_cal, ens.num_cols)
    X_cat = ens.catenc.transform(df_cal, ens.cat_cols)
    preds = ens.predict_arrays(X_num, X_cat, cat_unseen_mask=ens.catenc.unseen_mask(df_cal, ens.cat_cols))

    y_true_by_target: Dict[str, np.ndarray] = {}
    mean_by_target: Dict[str, np.ndarray] = {}
    std_by_target: Dict[str, np.ndarray] = {}
    d_scaled_by_target: Dict[str, np.ndarray] = {}

    for t in ens.target_cols:
        y = df_cal[t].astype(float).to_numpy(dtype=float)
        mu = np.asarray(preds[t]["mean"], dtype=float)
        sd = np.sqrt(np.maximum(np.asarray(preds[t]["total_var"], dtype=float), 0.0))
        ds = np.asarray(preds[t].get("support_d_scaled"), dtype=float)
        if len(y) != len(mu) or len(y) != len(sd):
            continue
        y_true_by_target[t] = y
        mean_by_target[t] = mu
        std_by_target[t] = np.maximum(sd, 1e-9)
        d_scaled_by_target[t] = ds

    if not y_true_by_target:
        return None

    return fit_support_aware_conformal(
        y_true_by_target=y_true_by_target,
        mean_by_target=mean_by_target,
        std_by_target=std_by_target,
        d_scaled_by_target=d_scaled_by_target,
        interval=float(cfg.calibration.interval),
        bin_edges=list(cfg.calibration.bin_edges),
        min_bin_n=int(cfg.calibration.min_bin_n),
        monotone=bool(cfg.calibration.monotone),
    )


def _fit_conformal_scaler_cv(
    bundle_full: DataBundle,
    *,
    cfg: RunConfig,
    hparams_override: Dict[str, Dict[str, object]] | None,
) -> SupportAwareConformalScaler | None:
    """Cross-fitted (out-of-fold) support-aware calibration.

    This is more expensive than holdout but produces a calibration set that is
    not trivially in-sample.
    """

    if not (cfg.calibration and cfg.calibration.enabled):
        return None

    n = int(len(bundle_full.df))
    if n < 8:
        return None

    k = int(getattr(cfg.calibration, "cv_folds", 3))
    k = int(np.clip(k, 2, min(6, n)))

    idx_all = np.arange(n)
    kf = KFold(n_splits=k, shuffle=True, random_state=int(cfg.train.seed) + 202)

    y_true_by_target: Dict[str, List[np.ndarray]] = {t: [] for t in bundle_full.target_cols}
    mean_by_target: Dict[str, List[np.ndarray]] = {t: [] for t in bundle_full.target_cols}
    std_by_target: Dict[str, List[np.ndarray]] = {t: [] for t in bundle_full.target_cols}
    d_scaled_by_target: Dict[str, List[np.ndarray]] = {t: [] for t in bundle_full.target_cols}

    # Build a fold cfg that avoids re-tuning (re-uses supplied hparams)
    cfg_fold = cfg

    for tr, te in kf.split(idx_all):
        df_tr = bundle_full.df.iloc[tr].copy()
        df_te = bundle_full.df.iloc[te].copy()
        # keep same coder/catenc so features are comparable
        bundle_tr = DataBundle(
            df=df_tr,
            num_cols=bundle_full.num_cols,
            cat_cols=bundle_full.cat_cols,
            target_cols=bundle_full.target_cols,
            coder=bundle_full.coder,
            catenc=bundle_full.catenc,
        )
        ens_fold = train_ensemble(bundle_tr, cfg_fold, verbose=False, hparams_override=hparams_override)

        for c in bundle_full.cat_cols:
            if c in df_te.columns:
                df_te[c] = df_te[c].astype(str)

        X_num = bundle_full.coder.transform(df_te, bundle_full.num_cols)
        X_cat = bundle_full.catenc.transform(df_te, bundle_full.cat_cols)
        preds = ens_fold.predict_arrays(X_num, X_cat, cat_unseen_mask=bundle_full.catenc.unseen_mask(df_te, bundle_full.cat_cols))

        for t in bundle_full.target_cols:
            y = df_te[t].astype(float).to_numpy(dtype=float)
            mu = np.asarray(preds[t]["mean"], dtype=float)
            sd = np.sqrt(np.maximum(np.asarray(preds[t]["total_var"], dtype=float), 0.0))
            ds = np.asarray(preds[t].get("support_d_scaled"), dtype=float)
            if len(y) != len(mu) or len(y) != len(sd):
                continue
            y_true_by_target[t].append(y)
            mean_by_target[t].append(mu)
            std_by_target[t].append(np.maximum(sd, 1e-9))
            d_scaled_by_target[t].append(ds)

    y_true_cat: Dict[str, np.ndarray] = {}
    mean_cat: Dict[str, np.ndarray] = {}
    std_cat: Dict[str, np.ndarray] = {}
    d_scaled_cat: Dict[str, np.ndarray] = {}
    for t in bundle_full.target_cols:
        if len(y_true_by_target[t]) == 0:
            continue
        y_true_cat[t] = np.concatenate(y_true_by_target[t], axis=0)
        mean_cat[t] = np.concatenate(mean_by_target[t], axis=0)
        std_cat[t] = np.concatenate(std_by_target[t], axis=0)
        d_scaled_cat[t] = np.concatenate(d_scaled_by_target[t], axis=0)

    if not y_true_cat:
        return None

    return fit_support_aware_conformal(
        y_true_by_target=y_true_cat,
        mean_by_target=mean_cat,
        std_by_target=std_cat,
        d_scaled_by_target=d_scaled_cat,
        interval=float(cfg.calibration.interval),
        bin_edges=list(cfg.calibration.bin_edges),
        min_bin_n=int(cfg.calibration.min_bin_n),
        monotone=bool(cfg.calibration.monotone),
    )


def run_training(
    *,
    data_csv: str,
    config_yaml: str,
    out_dir: str,
    name: str = "run",
) -> Path:
    cfg = load_config(config_yaml)
    if not cfg.targets:
        raise ValueError("Config must include at least one target in 'targets:'.")

    target_names = [t.name for t in cfg.targets]
    df, num_cols, cat_cols = load_csv_data(
        data_csv,
        targets=target_names,
        ignore_cols=cfg.data.ignore_cols,
        categoricals=cfg.data.categoricals,
    )

    coder = RangeCoder.from_data(df, num_cols, clip=bool(cfg.data.clip_coded))
    catenc = CategoricalEncoder.from_data(df, cat_cols, unknown_token=str(cfg.data.unknown_token))
    bundle = DataBundle(df=df, num_cols=num_cols, cat_cols=cat_cols, target_cols=target_names, coder=coder, catenc=catenc)

    ensemble = train_ensemble(bundle, cfg, verbose=True)

    # Optional prediction-interval calibration
    if cfg.calibration and cfg.calibration.enabled:
        try:
            method = str(getattr(cfg.calibration, "method", "holdout")).lower().strip()
            if method == "cv":
                scaler = _fit_conformal_scaler_cv(bundle, cfg=cfg, hparams_override=ensemble.hparams_by_target)
            else:
                scaler = _fit_conformal_scaler_holdout(ensemble, df, cfg=cfg, seed=int(cfg.train.seed))
            ensemble.conformal = scaler
        except Exception:
            ensemble.conformal = None

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = f"{pd.Timestamp.utcnow().strftime('%Y%m%d_%H%M%S')}_{name}"
    run_dir = out / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    ensemble.to_run_dir(run_dir)
    df.to_csv(run_dir / "train_data.csv", index=False)
    save_json(
        run_dir / "schema.json",
        {
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "targets": target_names,
            "ignore_cols": cfg.data.ignore_cols,
            "categoricals": cfg.data.categoricals,
        },
    )

    # Initialize drift state
    if cfg.drift and cfg.drift.enabled:
        try:
            st = DriftState.init(target_names)
            save_json(run_dir / "drift_state.json", st.to_dict())
        except Exception:
            pass

    _write_rag_index(run_dir)
    return run_dir


def load_run(run_dir: str | Path) -> ForwardEnsemble:
    return ForwardEnsemble.from_run_dir(run_dir)


def _gaussian_nll(y: np.ndarray, mu: np.ndarray, var: np.ndarray) -> float:
    var = np.maximum(var, 1e-12)
    return float(np.mean((y - mu) ** 2 / (2.0 * var) + 0.5 * np.log(var)))


def _eval_nll(ens: ForwardEnsemble, df: pd.DataFrame, target_names: List[str]) -> Dict[str, float]:
    # Evaluate per-target Gaussian NLL using total predictive variance.
    pred = ens.predict_df(df)
    out: Dict[str, float] = {}
    for t in target_names:
        y = df[t].astype(float).to_numpy()
        mu = pred[f"{t}_mean"].to_numpy(dtype=float)
        var = pred[f"{t}_std"].to_numpy(dtype=float) ** 2
        out[t] = _gaussian_nll(y, mu, var)
    out["_avg"] = float(np.mean([out[t] for t in target_names])) if target_names else float("nan")
    return out


def _quarantine_new_points(
    champion: ForwardEnsemble,
    df_new: pd.DataFrame,
    target_names: List[str],
    *,
    quarantine_z: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split new rows into accepted vs quarantined based on champion z-score residuals.

    Returns (df_ok, df_quarantine, z_df) where z_df contains per-target z.
    """
    pred = champion.predict_df(df_new)
    z_df = pd.DataFrame(index=df_new.index)
    z_max = np.zeros((len(df_new),), dtype=float)
    for t in target_names:
        y = df_new[t].astype(float).to_numpy()
        mu = pred[f"{t}_mean"].to_numpy(dtype=float)
        sd = np.maximum(pred[f"{t}_std"].to_numpy(dtype=float), 1e-9)
        z = (y - mu) / sd
        z_df[f"{t}_z" ] = z
        z_max = np.maximum(z_max, np.abs(z))
    z_df["z_max"] = z_max
    ok_mask = z_max <= float(quarantine_z)
    df_ok = df_new.loc[ok_mask].copy()
    df_quarantine = df_new.loc[~ok_mask].copy()
    return df_ok, df_quarantine, z_df


def _trend_only_update(
    champion: ForwardEnsemble,
    df_all: pd.DataFrame,
    *,
    cfg: RunConfig,
) -> ForwardEnsemble:
    """Bayesian trend-only update (residual network frozen)."""
    dev = champion.device()

    # Ensure categorical casting before encoding
    df_all = df_all.copy()
    for c in champion.cat_cols:
        df_all[c] = df_all[c].astype(str)

    X_num = champion.coder.transform(df_all, champion.num_cols)
    X_cat = champion.catenc.transform(df_all, champion.cat_cols)

    import torch

    xnum_t = torch.tensor(X_num, dtype=torch.float32, device=dev)
    xcat_t = torch.tensor(X_cat, dtype=torch.float32, device=dev)

    for tgt in champion.target_cols:
        y = torch.tensor(df_all[tgt].astype(float).to_numpy(dtype=np.float32), device=dev)
        for m in champion.models[tgt]:
            m.bayes_update_trend(xnum_t, xcat_t, y)

    # refresh support stats against new df_all
    champion.set_support_from_Xnum(X_num)
    champion.set_y_scale_from_df(df_all)
    return champion


def update_run(
    *,
    run_dir: str,
    new_data_csv: str,
    out_dir: str,
    name: str = "update",
) -> Path:
    run_dir = Path(run_dir)

    champion = ForwardEnsemble.from_run_dir(run_dir)
    meta = load_json(run_dir / "metadata.json")
    cfg = from_dict(meta["config"])

    schema = load_json(run_dir / "schema.json")
    target_names = list(schema["targets"])

    df_old = pd.read_csv(run_dir / "train_data.csv")
    df_new_raw = pd.read_csv(new_data_csv)

    # Ensure required targets exist in new data
    for t in target_names:
        if t not in df_new_raw.columns:
            raise ValueError(f"New data must include target column '{t}' for safe updates.")

    # quarantine step
    df_new_ok, df_new_quarantine, z_df = _quarantine_new_points(
        champion,
        df_new_raw,
        target_names,
        quarantine_z=float(cfg.update.quarantine_z),
    )

    mode = str(cfg.update.mode)
    if mode == "auto":
        mode = "trend_only" if len(df_new_ok) <= int(cfg.update.micro_max_new_points) else "full"

    report: Dict[str, object] = {
        "requested_mode": cfg.update.mode,
        "resolved_mode": mode,
        "n_old": int(len(df_old)),
        "n_new": int(len(df_new_raw)),
        "n_new_ok": int(len(df_new_ok)),
        "n_new_quarantine": int(len(df_new_quarantine)),
        "quarantine_z": float(cfg.update.quarantine_z),
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    new_run_id = f"{pd.Timestamp.utcnow().strftime('%Y%m%d_%H%M%S')}_{name}"
    new_run_dir = out / new_run_id
    new_run_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # Drift monitoring (sentinels)
    # -----------------------------
    drift_state = None
    drift_points = None
    drift_report = None
    if cfg.drift and cfg.drift.enabled:
        try:
            prev_state_p = run_dir / "drift_state.json"
            if prev_state_p.exists():
                drift_state = DriftState.from_dict(load_json(prev_state_p))
            else:
                drift_state = DriftState.init(target_names)

            monitor_col = str(cfg.drift.monitor_col)
            monitor_values = set([str(x) for x in (cfg.drift.monitor_values or [])])
            if monitor_col in df_new_raw.columns and len(monitor_values) > 0:
                msk = df_new_raw[monitor_col].astype(str).isin(monitor_values)
                z_mon = z_df.loc[msk].copy()
                if len(z_mon) > 0:
                    drift_state, drift_points, drift_report = update_control_charts(
                        z_df=z_mon,
                        targets=target_names,
                        state=drift_state,
                        ewma_lambda=float(cfg.drift.ewma_lambda),
                        ewma_limit=float(cfg.drift.ewma_limit),
                        shewhart_z=float(cfg.drift.shewhart_z),
                    )
                else:
                    drift_points = None
                    drift_report = {"n_points": 0, "any_shewhart": False, "any_ewma": False}
            else:
                drift_report = {"n_points": 0, "any_shewhart": False, "any_ewma": False, "reason": "no_monitor_rows"}
        except Exception:
            drift_report = {"error": "drift_update_failed"}

    if drift_report is not None:
        report["drift"] = drift_report

    if not cfg.update.enabled:
        mode = "full"
        report["resolved_mode"] = "full"

    if mode == "trend_only":
        df_all = pd.concat([df_old, df_new_ok], axis=0, ignore_index=True)
        updated = _trend_only_update(champion, df_all, cfg=cfg)

        # refresh PI calibration
        if cfg.calibration and cfg.calibration.enabled:
            try:
                method = str(getattr(cfg.calibration, "method", "holdout")).lower().strip()
                if method == "cv":
                    bundle_all = DataBundle(
                        df=df_all,
                        num_cols=updated.num_cols,
                        cat_cols=updated.cat_cols,
                        target_cols=updated.target_cols,
                        coder=updated.coder,
                        catenc=updated.catenc,
                    )
                    scaler = _fit_conformal_scaler_cv(bundle_all, cfg=cfg, hparams_override=updated.hparams_by_target)
                else:
                    scaler = _fit_conformal_scaler_holdout(updated, df_all, cfg=cfg, seed=int(cfg.train.seed))
                updated.conformal = scaler
            except Exception:
                updated.conformal = None

        updated.to_run_dir(new_run_dir)
        df_all.to_csv(new_run_dir / "train_data.csv", index=False)
        save_json(new_run_dir / "schema.json", schema)
        if len(df_new_quarantine) > 0:
            df_new_quarantine.to_csv(new_run_dir / "quarantine_new_data.csv", index=False)
        z_df.to_csv(new_run_dir / "new_data_zscores.csv", index=False)

        # persist drift monitoring artifacts
        if drift_state is not None:
            save_json(new_run_dir / "drift_state.json", drift_state.to_dict())
        if drift_report is not None:
            save_json(new_run_dir / "drift_report.json", drift_report)
        if drift_points is not None:
            drift_points.to_csv(new_run_dir / "drift_points.csv", index=False)

        report["decision"] = "accepted_trend_only"
        save_json(new_run_dir / "update_report.json", report)
        _write_rag_index(new_run_dir)
        return new_run_dir

    # FULL retrain challenger on df_old + df_new_ok
    df_all = pd.concat([df_old, df_new_ok], axis=0, ignore_index=True)

    df_all, num_cols, cat_cols = load_csv_data_from_df(
        df_all,
        targets=target_names,
        ignore_cols=cfg.data.ignore_cols,
        categoricals=cfg.data.categoricals,
    )

    coder = RangeCoder.from_data(df_all, num_cols, clip=bool(cfg.data.clip_coded))
    catenc = CategoricalEncoder.from_data(df_all, cat_cols, unknown_token=str(cfg.data.unknown_token))
    bundle = DataBundle(df=df_all, num_cols=num_cols, cat_cols=cat_cols, target_cols=target_names, coder=coder, catenc=catenc)
    challenger = train_ensemble(bundle, cfg, verbose=True)

    # champion vs challenger evaluation
    nll_old_champ = _eval_nll(champion, df_old, target_names)
    nll_old_chal = _eval_nll(challenger, df_old, target_names)

    report["nll_old_champion"] = nll_old_champ
    report["nll_old_challenger"] = nll_old_chal

    if len(df_new_ok) > 0:
        nll_new_champ = _eval_nll(champion, df_new_ok, target_names)
        nll_new_chal = _eval_nll(challenger, df_new_ok, target_names)
        report["nll_new_champion"] = nll_new_champ
        report["nll_new_challenger"] = nll_new_chal
    else:
        nll_new_champ = {"_avg": float("inf")}
        nll_new_chal = {"_avg": float("inf")}

    old_ok = nll_old_chal["_avg"] <= nll_old_champ["_avg"] * (1.0 + float(cfg.update.max_old_nll_increase_frac))
    new_improve = (nll_new_champ["_avg"] - nll_new_chal["_avg"]) >= float(cfg.update.min_new_nll_improve)

    report["accept_tests"] = {
        "old_ok": bool(old_ok),
        "new_improve": bool(new_improve),
        "max_old_nll_increase_frac": float(cfg.update.max_old_nll_increase_frac),
        "min_new_nll_improve": float(cfg.update.min_new_nll_improve),
    }

    if old_ok and new_improve:
        # accept challenger
        # refresh PI calibration
        if cfg.calibration and cfg.calibration.enabled:
            try:
                method = str(getattr(cfg.calibration, "method", "holdout")).lower().strip()
                if method == "cv":
                    scaler = _fit_conformal_scaler_cv(bundle, cfg=cfg, hparams_override=challenger.hparams_by_target)
                else:
                    scaler = _fit_conformal_scaler_holdout(challenger, df_all, cfg=cfg, seed=int(cfg.train.seed))
                challenger.conformal = scaler
            except Exception:
                challenger.conformal = None

        challenger.to_run_dir(new_run_dir)
        df_all.to_csv(new_run_dir / "train_data.csv", index=False)
        save_json(
            new_run_dir / "schema.json",
            {
                "num_cols": num_cols,
                "cat_cols": cat_cols,
                "targets": target_names,
                "ignore_cols": cfg.data.ignore_cols,
                "categoricals": cfg.data.categoricals,
            },
        )
        if len(df_new_quarantine) > 0:
            df_new_quarantine.to_csv(new_run_dir / "quarantine_new_data.csv", index=False)
        z_df.to_csv(new_run_dir / "new_data_zscores.csv", index=False)

        # persist drift monitoring artifacts
        if drift_state is not None:
            save_json(new_run_dir / "drift_state.json", drift_state.to_dict())
        if drift_report is not None:
            save_json(new_run_dir / "drift_report.json", drift_report)
        if drift_points is not None:
            drift_points.to_csv(new_run_dir / "drift_points.csv", index=False)

        report["decision"] = "accepted_full_retrain"
        save_json(new_run_dir / "update_report.json", report)
        _write_rag_index(new_run_dir)
        return new_run_dir

    # reject challenger: keep champion model, store new data as pending
    champion.to_run_dir(new_run_dir)
    df_old.to_csv(new_run_dir / "train_data.csv", index=False)
    save_json(new_run_dir / "schema.json", schema)
    df_new_ok.to_csv(new_run_dir / "pending_new_data.csv", index=False)
    if len(df_new_quarantine) > 0:
        df_new_quarantine.to_csv(new_run_dir / "quarantine_new_data.csv", index=False)
    z_df.to_csv(new_run_dir / "new_data_zscores.csv", index=False)

    # persist drift monitoring artifacts
    if drift_state is not None:
        save_json(new_run_dir / "drift_state.json", drift_state.to_dict())
    if drift_report is not None:
        save_json(new_run_dir / "drift_report.json", drift_report)
    if drift_points is not None:
        drift_points.to_csv(new_run_dir / "drift_points.csv", index=False)
    report["decision"] = "rejected_full_retrain_kept_champion"
    save_json(new_run_dir / "update_report.json", report)
    _write_rag_index(new_run_dir)
    return new_run_dir
