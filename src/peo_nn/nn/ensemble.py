from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import torch

from ..config import RunConfig, to_dict, from_dict
from ..data import RangeCoder, CategoricalEncoder, DataBundle
from ..doe.analyzer import DoEAnalysis, DoETerm, analyze_doe
from ..doe.spec import TrendSpec, TrendTerm, build_trend_spec, orthonormalize_phi
from ..utils import save_json, load_json, device_from_arg
from ..calibration.conformal import SupportAwareConformalScaler
from .trainer import train_target
from .model import DOETrendResidualNet
from .tuning import autotune_for_target
from .multitask import pretrain_shared_residual_trunk


def _doe_to_dict(doe: DoEAnalysis) -> Dict[str, Any]:
    return {
        "target": doe.target,
        "num_cols": doe.num_cols,
        "cat_cols": doe.cat_cols,
        "terms": [vars(t) for t in doe.terms],
        "trend_terms": doe.trend_terms,
        "cov": doe.cov.tolist(),
        "df_resid": doe.df_resid,
    }


def _doe_from_dict(d: Dict[str, Any]) -> DoEAnalysis:
    terms = [DoETerm(**t) for t in d["terms"]]
    return DoEAnalysis(
        target=d["target"],
        num_cols=list(d["num_cols"]),
        cat_cols=list(d.get("cat_cols") or []),
        terms=terms,
        trend_terms=list(d["trend_terms"]),
        cov=np.asarray(d["cov"], dtype=np.float64),
        df_resid=float(d.get("df_resid", 0.0)),
    )


def _trend_to_dict(spec: TrendSpec) -> Dict[str, Any]:
    return {
        "num_cols": spec.num_cols,
        "terms": [vars(t) for t in spec.terms],
        "beta_prior": spec.beta_prior.tolist(),
        "precision_prior": spec.precision_prior.tolist(),
        "phi_transform": None if spec.phi_transform is None else spec.phi_transform.tolist(),
    }


def _trend_from_dict(d: Dict[str, Any]) -> TrendSpec:
    terms = [TrendTerm(**t) for t in d["terms"]]
    phi_transform = d.get("phi_transform")
    return TrendSpec(
        num_cols=list(d["num_cols"]),
        terms=terms,
        beta_prior=np.asarray(d["beta_prior"], dtype=np.float32),
        precision_prior=np.asarray(d["precision_prior"], dtype=np.float32),
        phi_transform=None if phi_transform is None else np.asarray(phi_transform, dtype=np.float32),
    )


def _pairwise_l2(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Returns (N,M) Euclidean distances."""
    # (x-y)^2 = x^2 + y^2 -2xy
    X2 = np.sum(X * X, axis=1, keepdims=True)
    Y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    D2 = np.maximum(X2 + Y2 - 2.0 * (X @ Y.T), 0.0)
    return np.sqrt(D2)


@dataclass
class ForwardEnsemble:
    cfg: RunConfig
    num_cols: List[str]
    cat_cols: List[str]
    target_cols: List[str]
    coder: RangeCoder
    catenc: CategoricalEncoder
    doe_by_target: Dict[str, DoEAnalysis]
    trend_by_target: Dict[str, TrendSpec]
    models: Dict[str, List[DOETrendResidualNet]]
    hparams_by_target: Dict[str, Dict[str, Any]]

    # v3: support + scaling
    support_X_num: np.ndarray
    support_tau: float
    leverage_tau_by_target: Dict[str, float]
    y_scale_by_target: Dict[str, float]

    # Optional calibration layer for prediction intervals
    conformal: Optional[SupportAwareConformalScaler] = None

    def device(self) -> torch.device:
        return device_from_arg(self.cfg.train.device)

    # -----------------
    # Support utilities
    # -----------------

    def set_support_from_Xnum(self, X_num: np.ndarray) -> None:
        X_num = np.asarray(X_num, dtype=np.float32)
        self.support_X_num = X_num
        self.support_tau = float(_compute_knn_tau(X_num, k=int(self.cfg.support.knn_k), tau_scale=float(self.cfg.support.tau_scale)))
        if not np.isfinite(self.support_tau) or self.support_tau <= 0:
            self.support_tau = 1.0

    def set_y_scale_from_df(self, df: pd.DataFrame) -> None:
        scales: Dict[str, float] = {}
        for tgt in self.target_cols:
            if tgt in df.columns:
                s = float(np.nanstd(df[tgt].astype(float).to_numpy(dtype=float)))
                scales[tgt] = s if np.isfinite(s) and s > 0 else 1.0
            else:
                scales[tgt] = 1.0
        self.y_scale_by_target = scales

    def _knn_distance(self, X_num: np.ndarray) -> np.ndarray:
        if self.support_X_num is None or len(self.support_X_num) == 0:
            return np.zeros((len(X_num),), dtype=np.float32)
        k = max(1, int(self.cfg.support.knn_k))
        D = _pairwise_l2(np.asarray(X_num, dtype=np.float32), np.asarray(self.support_X_num, dtype=np.float32))
        if k == 1:
            return D.min(axis=1).astype(np.float32)
        k = min(k, D.shape[1])
        part = np.partition(D, kth=k - 1, axis=1)[:, :k]
        return part.mean(axis=1).astype(np.float32)

    def _leverage_scaled(self, X_num: np.ndarray, tgt: str) -> np.ndarray:
        if tgt not in self.trend_by_target:
            return np.zeros((len(X_num),), dtype=np.float32)
        tau = float(self.leverage_tau_by_target.get(tgt, 1.0))
        if tau <= 0 or not np.isfinite(tau):
            tau = 1.0
        trend = self.trend_by_target[tgt]
        Phi_train = trend.build_phi_numpy(self.support_X_num)
        # ridge for stability
        lam = float(self.cfg.doe.alpha_ridge) + 1e-9
        A = Phi_train.T @ Phi_train + lam * np.eye(Phi_train.shape[1])
        try:
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            Ainv = np.linalg.pinv(A)
        Phi = trend.build_phi_numpy(np.asarray(X_num, dtype=np.float32))
        h = np.sum(Phi * (Phi @ Ainv), axis=1)
        h = np.maximum(h, 0.0)
        d = np.sqrt(h)
        return (d / tau).astype(np.float32)

    def _support_distance_scaled_for_target(self, X_num: np.ndarray, tgt: str) -> np.ndarray:
        method = str(self.cfg.support.method)
        d_knn = self._knn_distance(X_num) / float(max(self.support_tau, 1e-9))
        if method == "knn":
            return d_knn.astype(np.float32)
        d_lev = self._leverage_scaled(X_num, tgt)
        if method == "leverage":
            return d_lev.astype(np.float32)
        # hybrid
        return np.maximum(d_knn, d_lev).astype(np.float32)

    def _gate_alpha(self, d_scaled: np.ndarray) -> np.ndarray:
        d_scaled = np.maximum(np.asarray(d_scaled, dtype=np.float32), 0.0)
        p = float(self.cfg.support.gate_power)
        if str(self.cfg.support.gate_kind) == "rational":
            return (1.0 / (1.0 + d_scaled ** p)).astype(np.float32)
        # exp
        return np.exp(-(d_scaled ** p)).astype(np.float32)

    def _support_status(self, d_scaled: np.ndarray) -> np.ndarray:
        d_scaled = np.asarray(d_scaled, dtype=np.float32)
        s_in = float(self.cfg.support.in_support_thresh)
        s_edge = float(self.cfg.support.edge_support_thresh)
        out = np.full((len(d_scaled),), "out", dtype=object)
        out[d_scaled <= s_edge] = "edge"
        out[d_scaled <= s_in] = "in"
        return out

    # -----------------
    # Prediction
    # -----------------

    def predict_arrays(self, X_num: np.ndarray, X_cat: np.ndarray, *, cat_unseen_mask: Optional[np.ndarray] = None) -> Dict[str, Dict[str, np.ndarray]]:
        dev = self.device()
        xnum = torch.tensor(np.asarray(X_num, dtype=np.float32), dtype=torch.float32, device=dev)
        xcat = torch.tensor(np.asarray(X_cat, dtype=np.float32), dtype=torch.float32, device=dev)

        # base kNN support distance (for reporting)
        d_knn_raw = self._knn_distance(X_num)
        d_knn_scaled = d_knn_raw / float(max(self.support_tau, 1e-9))

        # penalize unseen categoricals (user-provided)
        if cat_unseen_mask is not None and len(cat_unseen_mask) == len(d_knn_scaled):
            penalty = float(self.cfg.support.cat_unseen_penalty)
            d_knn_scaled = d_knn_scaled + penalty * cat_unseen_mask.astype(np.float32)

        out: Dict[str, Dict[str, np.ndarray]] = {}

        for tgt in self.target_cols:
            members = self.models[tgt]
            means = []
            ale_vars = []
            trend_vars = []

            d_scaled = self._support_distance_scaled_for_target(X_num, tgt)
            if cat_unseen_mask is not None and len(cat_unseen_mask) == len(d_scaled):
                penalty = float(self.cfg.support.cat_unseen_penalty)
                d_scaled = d_scaled + penalty * cat_unseen_mask.astype(np.float32)

            alpha = self._gate_alpha(d_scaled) if bool(self.cfg.support.enabled) else np.ones_like(d_scaled, dtype=np.float32)
            alpha_t = torch.tensor(alpha, dtype=torch.float32, device=dev)

            y_scale = float(self.y_scale_by_target.get(tgt, 1.0))
            extra_var = float(self.cfg.support.extra_var_gamma) * (d_scaled.astype(np.float32) ** 2) * (y_scale ** 2)
            extra_var_t = torch.tensor(extra_var, dtype=torch.float32, device=dev)

            for m in members:
                m.eval()
                mean, raw_var, Phi, trend, resid = m(xnum, xcat)
                mean_g = trend + alpha_t * resid
                means.append(mean_g.detach())
                ale_vars.append(m.predictive_aleatoric_var(raw_var).detach())
                tv = m.trend_epistemic_var(Phi)
                if tv is None:
                    trend_vars.append(torch.zeros_like(mean_g))
                else:
                    trend_vars.append(tv.detach())

            means_t = torch.stack(means, dim=0)
            ale_t = torch.stack(ale_vars, dim=0)
            trend_t = torch.stack(trend_vars, dim=0)

            mean = means_t.mean(dim=0)
            ale = ale_t.mean(dim=0)
            epi = means_t.var(dim=0, unbiased=False) + trend_t.mean(dim=0)
            total = ale + epi + extra_var_t

            out[tgt] = {
                "mean": mean.detach().cpu().numpy(),
                "ale_var": ale.detach().cpu().numpy(),
                "epi_var": epi.detach().cpu().numpy(),
                "extra_var": extra_var_t.detach().cpu().numpy(),
                "total_var": total.detach().cpu().numpy(),
                "support_d_scaled": d_scaled.astype(np.float32),
                "support_alpha": alpha.astype(np.float32),
                "support_status": self._support_status(d_scaled),
            }

        # attach global reporting fields using first target
        # (predict_df will emit these once)
        if self.target_cols:
            out["__support__"] = {
                "d_raw": d_knn_raw.astype(np.float32),
                "d_scaled": d_knn_scaled.astype(np.float32),
                "status": self._support_status(d_knn_scaled),
            }

        return out

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in self.cat_cols:
            df[c] = df[c].astype(str)

        cat_unseen_mask = self.catenc.unseen_mask(df, self.cat_cols)

        X_num = self.coder.transform(df, self.num_cols)
        X_cat = self.catenc.transform(df, self.cat_cols)
        preds = self.predict_arrays(X_num, X_cat, cat_unseen_mask=cat_unseen_mask)

        out = df.copy()

        # global support reporting
        sup = preds.get("__support__")
        if sup is not None:
            out["support_d_raw"] = sup["d_raw"]
            out["support_d_scaled"] = sup["d_scaled"]
            out["support_status"] = sup["status"]
            out["support_has_unseen_cat"] = cat_unseen_mask.astype(int)

        for tgt in self.target_cols:
            d = preds[tgt]
            out[f"{tgt}_mean"] = d["mean"]
            out[f"{tgt}_ale_std"] = np.sqrt(np.maximum(d["ale_var"], 0.0))
            out[f"{tgt}_epi_std"] = np.sqrt(np.maximum(d["epi_var"], 0.0))
            out[f"{tgt}_extra_std"] = np.sqrt(np.maximum(d["extra_var"], 0.0))
            out[f"{tgt}_std"] = np.sqrt(np.maximum(d["total_var"], 0.0))

            # Prediction intervals
            # - default: support-aware conformal scaling (if available)
            # - fallback: normal approx using configured coverage
            try:
                from scipy.stats import norm

                interval = float(self.cfg.calibration.interval) if bool(getattr(self.cfg, "calibration", None) and self.cfg.calibration.enabled) else 0.95
                interval = float(np.clip(interval, 0.5, 0.999))
                z = float(norm.ppf(0.5 + 0.5 * interval))
            except Exception:
                z = 1.96

            if self.conformal is not None and bool(getattr(self.cfg, "calibration", None) and self.cfg.calibration.enabled):
                q = self.conformal.q_for_target(d["support_d_scaled"], target=tgt)
                out[f"{tgt}_pi_scale"] = q
                out[f"{tgt}_pi_lo"] = out[f"{tgt}_mean"] - q * out[f"{tgt}_std"]
                out[f"{tgt}_pi_hi"] = out[f"{tgt}_mean"] + q * out[f"{tgt}_std"]
            else:
                out[f"{tgt}_pi_scale"] = z
                out[f"{tgt}_pi_lo"] = out[f"{tgt}_mean"] - z * out[f"{tgt}_std"]
                out[f"{tgt}_pi_hi"] = out[f"{tgt}_mean"] + z * out[f"{tgt}_std"]

            # Backwards-compatible aliases
            out[f"{tgt}_p05"] = out[f"{tgt}_pi_lo"]
            out[f"{tgt}_p95"] = out[f"{tgt}_pi_hi"]

        return out

    # -----------------
    # Serialization
    # -----------------

    def to_run_dir(self, run_dir: str | Path) -> None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

        # Optional prediction-interval calibration
        if self.conformal is not None:
            try:
                save_json(run_dir / "conformal.json", self.conformal.to_dict())
            except Exception:
                pass

        save_json(
            run_dir / "metadata.json",
            {
                "created_at": str(pd.Timestamp.utcnow()),
                "config": to_dict(self.cfg),
                "num_cols": self.num_cols,
                "cat_cols": self.cat_cols,
                "target_cols": self.target_cols,
                "hparams_by_target": self.hparams_by_target,
                "support_tau": float(self.support_tau),
                "leverage_tau_by_target": self.leverage_tau_by_target,
                "y_scale_by_target": self.y_scale_by_target,
            },
        )

        save_json(
            run_dir / "coder.json",
            {
                "centers": self.coder.centers,
                "half_ranges": self.coder.half_ranges,
                "clip": self.coder.clip,
                "levels": self.catenc.levels,
                "unknown_token": self.catenc.unknown_token,
            },
        )

        # support points in coded numeric space
        if self.support_X_num is not None:
            np.save(run_dir / "support_X_num.npy", np.asarray(self.support_X_num, dtype=np.float32))

        (run_dir / "targets").mkdir(exist_ok=True)
        (run_dir / "models").mkdir(exist_ok=True)
        for tgt in self.target_cols:
            tgt_dir = run_dir / "models" / tgt
            tgt_dir.mkdir(parents=True, exist_ok=True)
            save_json(run_dir / "targets" / f"doe_{tgt}.json", _doe_to_dict(self.doe_by_target[tgt]))
            save_json(run_dir / "targets" / f"trend_{tgt}.json", _trend_to_dict(self.trend_by_target[tgt]))
            for i, m in enumerate(self.models[tgt]):
                torch.save(m.state_dict(), tgt_dir / f"member_{i}.pt")

    @classmethod
    def from_run_dir(cls, run_dir: str | Path) -> "ForwardEnsemble":
        run_dir = Path(run_dir)
        meta = load_json(run_dir / "metadata.json")
        cfg = from_dict(meta["config"])
        num_cols = list(meta["num_cols"])
        cat_cols = list(meta["cat_cols"])
        target_cols = list(meta["target_cols"])
        hparams_by_target = meta.get("hparams_by_target") or {}

        coder_d = load_json(run_dir / "coder.json")
        coder = RangeCoder(centers=coder_d["centers"], half_ranges=coder_d["half_ranges"], clip=bool(coder_d.get("clip", True)))
        catenc = CategoricalEncoder(levels=coder_d.get("levels") or {}, unknown_token=str(coder_d.get("unknown_token", "__UNK__")))

        # support points
        support_path = run_dir / "support_X_num.npy"
        if support_path.exists():
            support_X_num = np.load(support_path)
        else:
            # best effort: derive from train_data.csv if present
            td = run_dir / "train_data.csv"
            if td.exists():
                df_train = pd.read_csv(td)
                support_X_num = coder.transform(df_train, num_cols)
            else:
                support_X_num = np.zeros((0, len(num_cols)), dtype=np.float32)

        support_tau = float(meta.get("support_tau", 1.0))
        leverage_tau_by_target = dict(meta.get("leverage_tau_by_target") or {})
        y_scale_by_target = dict(meta.get("y_scale_by_target") or {})

        doe_by_target: Dict[str, DoEAnalysis] = {}
        trend_by_target: Dict[str, TrendSpec] = {}
        models: Dict[str, List[DOETrendResidualNet]] = {}

        d_cat = sum(len(catenc.levels[c]) for c in cat_cols) if cat_cols else 0

        for tgt in target_cols:
            doe_by_target[tgt] = _doe_from_dict(load_json(run_dir / "targets" / f"doe_{tgt}.json"))
            trend_by_target[tgt] = _trend_from_dict(load_json(run_dir / "targets" / f"trend_{tgt}.json"))

            members: List[DOETrendResidualNet] = []
            tgt_dir = run_dir / "models" / tgt
            member_files = sorted([p for p in tgt_dir.glob("member_*.pt")])

            hp = hparams_by_target.get(tgt) or {}
            dropout = float(hp.get("dropout", cfg.model.dropout))
            student_t_df = float(hp.get("student_t_df", cfg.model.student_t_df))

            for p in member_files:
                sd = torch.load(p, map_location="cpu")

                # v3.1 compatibility note:
                # Some runs enable the DoE-informed hierarchical residual prior, which
                # adds an extra learnable parameter `log_resid_precision`.
                # If we instantiate a model without that parameter, strict loading
                # fails with "Unexpected key(s) ... log_resid_precision".
                # We therefore instantiate the module with the prior enabled if either
                # (a) the run config requests it or (b) the saved state dict contains it.
                resid_prior_enabled = bool(getattr(cfg.model, "resid_prior_enabled", False)) or (
                    isinstance(sd, dict) and ("log_resid_precision" in sd)
                )

                m = DOETrendResidualNet(
                    d_num=len(num_cols),
                    d_cat=d_cat,
                    trend_spec=trend_by_target[tgt],
                    hidden_sizes=tuple(cfg.model.hidden_sizes),
                    dropout=dropout,
                    activation=str(cfg.model.activation),
                    likelihood=str(cfg.model.likelihood),
                    student_t_df=student_t_df,
                    variance_param=str(cfg.model.variance_param),
                    sigma_floor=float(cfg.model.sigma_floor),
                    resid_prior_enabled=resid_prior_enabled,
                    resid_prior_gamma_a=float(getattr(cfg.model, "resid_prior_gamma_a", 2.0)),
                    resid_prior_gamma_b=float(getattr(cfg.model, "resid_prior_gamma_b", 1.0)),
                )
                # Use non-strict load for forward/backward compatibility across versions.
                m.load_state_dict(sd, strict=False)
                members.append(m.to(device_from_arg(cfg.train.device)))
            models[tgt] = members

        # Optional calibration
        conformal = None
        conf_path = run_dir / "conformal.json"
        if conf_path.exists():
            try:
                conformal = SupportAwareConformalScaler.from_dict(load_json(conf_path))
            except Exception:
                conformal = None

        ens = cls(
            cfg=cfg,
            num_cols=num_cols,
            cat_cols=cat_cols,
            target_cols=target_cols,
            coder=coder,
            catenc=catenc,
            doe_by_target=doe_by_target,
            trend_by_target=trend_by_target,
            models=models,
            hparams_by_target=hparams_by_target,
            support_X_num=support_X_num,
            support_tau=support_tau,
            leverage_tau_by_target=leverage_tau_by_target,
            y_scale_by_target=y_scale_by_target,
            conformal=conformal,
        )

        # fill missing scales if needed
        if not ens.y_scale_by_target:
            td = run_dir / "train_data.csv"
            if td.exists():
                ens.set_y_scale_from_df(pd.read_csv(td))
            else:
                ens.y_scale_by_target = {t: 1.0 for t in ens.target_cols}

        # fill missing tau values
        if not np.isfinite(ens.support_tau) or ens.support_tau <= 0:
            ens.support_tau = float(_compute_knn_tau(support_X_num, k=int(cfg.support.knn_k), tau_scale=float(cfg.support.tau_scale)))
            if not np.isfinite(ens.support_tau) or ens.support_tau <= 0:
                ens.support_tau = 1.0

        if not ens.leverage_tau_by_target:
            ens.leverage_tau_by_target = _compute_leverage_taus(ens)

        return ens


def _compute_knn_tau(X: np.ndarray, *, k: int, tau_scale: float) -> float:
    X = np.asarray(X, dtype=np.float32)
    n = len(X)
    if n <= 1:
        return 1.0
    k = max(1, int(k))
    k = min(k, n - 1)
    D = _pairwise_l2(X, X)
    # include self (0). the k-th neighbor excluding self is at index k
    kth = np.partition(D, kth=k, axis=1)[:, k]
    tau = float(np.median(kth))
    tau = tau * float(tau_scale)
    return tau if np.isfinite(tau) and tau > 0 else 1.0


def _compute_leverage_taus(ens: ForwardEnsemble) -> Dict[str, float]:
    taus: Dict[str, float] = {}
    X = np.asarray(ens.support_X_num, dtype=np.float32)
    if len(X) == 0:
        return {t: 1.0 for t in ens.target_cols}
    for tgt in ens.target_cols:
        trend = ens.trend_by_target[tgt]
        Phi = trend.build_phi_numpy(X)
        lam = float(ens.cfg.doe.alpha_ridge) + 1e-9
        A = Phi.T @ Phi + lam * np.eye(Phi.shape[1])
        try:
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            Ainv = np.linalg.pinv(A)
        h = np.sum(Phi * (Phi @ Ainv), axis=1)
        d = np.sqrt(np.maximum(h, 0.0))
        tau = float(np.median(d))
        tau = tau * float(ens.cfg.support.tau_scale)
        taus[tgt] = tau if np.isfinite(tau) and tau > 0 else 1.0
    return taus


def train_ensemble(
    bundle: DataBundle,
    cfg: RunConfig,
    *,
    verbose: bool = True,
    hparams_override: Optional[Dict[str, Dict[str, Any]]] = None,
) -> ForwardEnsemble:
    # DOE analysis per target and trend spec
    df_coded = bundle.df.copy()
    X_num = bundle.coder.transform(df_coded, bundle.num_cols)
    for j, c in enumerate(bundle.num_cols):
        df_coded[c] = X_num[:, j]
    for c in bundle.cat_cols:
        df_coded[c] = df_coded[c].astype(str)

    doe_by_target: Dict[str, DoEAnalysis] = {}
    trend_by_target: Dict[str, TrendSpec] = {}
    models: Dict[str, List[DOETrendResidualNet]] = {}
    hparams_by_target: Dict[str, Dict[str, Any]] = {}

    X_cat = bundle.catenc.transform(bundle.df, bundle.cat_cols)

    # Pass 1: DoE analysis + trend specs (needed for optional multitask warm-start)
    for tconf in cfg.targets:
        tgt = tconf.name
        doe = analyze_doe(
            df_coded,
            target=tgt,
            num_cols=bundle.num_cols,
            cat_cols=bundle.cat_cols,
            max_interactions=cfg.doe.max_interactions,
            max_quadratics=cfg.doe.max_quadratics,
            include_intercept=cfg.doe.include_intercept,
            alpha_ridge=cfg.doe.alpha_ridge,
        )
        doe_by_target[tgt] = doe

        term_map = {tt.name: tt for tt in doe.terms}
        beta = np.array([term_map[name].coef for name in doe.trend_terms], dtype=np.float32)
        cov = doe.cov
        trend = build_trend_spec(num_cols=bundle.num_cols, trend_terms=doe.trend_terms, beta=beta, cov=cov, alpha_ridge=cfg.doe.alpha_ridge)

        if cfg.model.orthonormalize_trend:
            Phi = trend.build_phi_numpy(X_num)
            T, beta_p, P_p = orthonormalize_phi(Phi, beta_prior=trend.beta_prior, precision_prior=trend.precision_prior)
            trend.phi_transform = T
            trend.beta_prior = beta_p
            trend.precision_prior = P_p

        trend_by_target[tgt] = trend

    # Optional: multi-target shared residual warm-start (tiny-data transfer)
    init_residual_body_state: Optional[dict] = None
    if bool(cfg.model.multitask_pretrain_enabled) and len(cfg.targets) >= 2:
        try:
            resid_by_target: Dict[str, np.ndarray] = {}
            for tconf in cfg.targets:
                tgt = tconf.name
                trend = trend_by_target[tgt]
                Phi = trend.build_phi_numpy(X_num)
                y_trend = Phi @ trend.beta_prior.astype(np.float32)
                resid_by_target[tgt] = (bundle.y(tgt).astype(np.float32) - y_trend.astype(np.float32))

            init_residual_body_state = pretrain_shared_residual_trunk(
                X_num=X_num,
                X_cat=X_cat,
                resid_by_target=resid_by_target,
                hidden_sizes=tuple(cfg.model.hidden_sizes),
                dropout=float(cfg.model.dropout),
                activation=str(cfg.model.activation),
                likelihood=str(cfg.model.likelihood),
                student_t_df=float(cfg.model.student_t_df),
                variance_param=str(cfg.model.variance_param),
                sigma_floor=float(cfg.model.sigma_floor),
                epochs=int(cfg.model.multitask_pretrain_epochs),
                lr=float(cfg.model.multitask_pretrain_lr),
                weight_decay=float(cfg.model.multitask_pretrain_weight_decay),
                noise_std=float(cfg.model.multitask_pretrain_noise_std),
                seed=int(cfg.train.seed),
                device=str(cfg.train.device),
            )
        except Exception:
            init_residual_body_state = None

    # Pass 2: train per target ensemble members (optionally using tuned hparams)
    for tconf in cfg.targets:
        tgt = tconf.name
        doe = doe_by_target[tgt]
        trend = trend_by_target[tgt]

        # Hyperparameters: override > tuned > defaults
        lr = float(cfg.train.lr)
        wd = float(cfg.train.weight_decay)
        dropout = float(cfg.model.dropout)
        df = float(cfg.model.student_t_df)

        if hparams_override is not None and tgt in hparams_override:
            hp = hparams_override[tgt] or {}
            lr = float(hp.get("lr", lr))
            wd = float(hp.get("weight_decay", wd))
            dropout = float(hp.get("dropout", dropout))
            df = float(hp.get("student_t_df", df))
        elif cfg.tune.enabled:
            tune_res = autotune_for_target(
                X_num=X_num,
                X_cat=X_cat,
                y=bundle.y(tgt),
                trend_spec=trend,
                doe=doe,
                cfg=cfg,
                random_state=int(cfg.train.seed),
            )
            lr = float(tune_res.best_params.get("lr", lr))
            wd = float(tune_res.best_params.get("weight_decay", wd))
            dropout = float(tune_res.best_params.get("dropout", dropout))
            df = float(tune_res.best_params.get("student_t_df", df))

        hparams_by_target[tgt] = {"dropout": dropout, "student_t_df": df, "lr": lr, "weight_decay": wd}

        members: List[DOETrendResidualNet] = []
        for m in range(cfg.ensemble.n_members):
            seed = cfg.train.seed + cfg.ensemble.member_seed_offset * m
            res = train_target(
                X_num=X_num,
                X_cat=X_cat,
                y=bundle.y(tgt),
                trend_spec=trend,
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
                lambda_alias=float(getattr(cfg.model, "lambda_alias", 0.0)),
                resid_prior_enabled=bool(getattr(cfg.model, "resid_prior_enabled", False)),
                lambda_resid_prior=float(getattr(cfg.model, "lambda_resid_prior", 0.0)),
                resid_prior_gamma_a=float(getattr(cfg.model, "resid_prior_gamma_a", 2.0)),
                resid_prior_gamma_b=float(getattr(cfg.model, "resid_prior_gamma_b", 1.0)),
                resid_prior_doe_power=float(getattr(cfg.model, "resid_prior_doe_power", 1.0)),
                init_residual_body_state=init_residual_body_state,
                batch_size=int(cfg.train.batch_size),
                epochs=int(cfg.train.epochs),
                lr=lr,
                weight_decay=wd,
                early_stop_patience=int(cfg.train.early_stop_patience),
                val_split=float(cfg.train.val_split),
                seed=int(seed),
                device=str(cfg.train.device),
            )
            members.append(res.model)
        models[tgt] = members

    # v3 support + scales
    support_tau = float(_compute_knn_tau(X_num, k=int(cfg.support.knn_k), tau_scale=float(cfg.support.tau_scale)))
    y_scale_by_target = {t: float(np.nanstd(bundle.df[t].astype(float).to_numpy(dtype=float))) if np.nanstd(bundle.df[t].astype(float).to_numpy(dtype=float)) > 0 else 1.0 for t in [tc.name for tc in cfg.targets]}

    ens = ForwardEnsemble(
        cfg=cfg,
        num_cols=bundle.num_cols,
        cat_cols=bundle.cat_cols,
        target_cols=[t.name for t in cfg.targets],
        coder=bundle.coder,
        catenc=bundle.catenc,
        doe_by_target=doe_by_target,
        trend_by_target=trend_by_target,
        models=models,
        hparams_by_target=hparams_by_target,
        support_X_num=np.asarray(X_num, dtype=np.float32),
        support_tau=support_tau,
        leverage_tau_by_target={},
        y_scale_by_target=y_scale_by_target,
    )

    ens.leverage_tau_by_target = _compute_leverage_taus(ens)

    # run-time sanity
    if not np.isfinite(ens.support_tau) or ens.support_tau <= 0:
        ens.support_tau = 1.0

    # place models to correct device
    dev = device_from_arg(cfg.train.device)
    for tgt in ens.target_cols:
        ens.models[tgt] = [m.to(dev) for m in ens.models[tgt]]

    return ens
