from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import List, Literal, Optional, Dict, Any
import yaml


Direction = Literal["min", "max"]
Likelihood = Literal["student_t", "gaussian"]
TrendUpdate = Literal["bayes", "none"]

SupportMethod = Literal["knn", "leverage", "hybrid"]
GateKind = Literal["exp", "rational"]
UpdateMode = Literal["auto", "trend_only", "full"]


def _as_int(x, default: int) -> int:
    if x is None:
        return int(default)
    if isinstance(x, bool):
        return int(x)
    try:
        return int(x)
    except Exception:
        return int(default)


def _as_float(x, default: float) -> float:
    if x is None:
        return float(default)
    try:
        return float(x)
    except Exception:
        return float(default)


def _as_bool(x, default: bool) -> bool:
    if x is None:
        return bool(default)
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        return x.strip().lower() in {"1", "true", "yes", "y", "on"}
    try:
        return bool(int(x))
    except Exception:
        return bool(default)


def _as_list_str(x, default: Optional[List[str]] = None) -> List[str]:
    if x is None:
        return list(default or [])
    if isinstance(x, (list, tuple)):
        return [str(v) for v in x]
    if isinstance(x, str):
        # allow comma-separated
        parts = [p.strip() for p in x.split(",") if p.strip()]
        return [str(p) for p in parts]
    return list(default or [])


@dataclass
class TargetConfig:
    """One optimization target."""

    name: str
    direction: Direction = "max"
    weight: float = 1.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TargetConfig":
        return cls(
            name=str(d["name"]),
            direction=str(d.get("direction", "max")),
            weight=_as_float(d.get("weight", 1.0), 1.0),
        )


@dataclass
class DataConfig:
    """Data ingestion controls for process datasets."""

    ignore_cols: List[str] = field(default_factory=list)
    categoricals: List[str] = field(default_factory=list)
    clip_coded: bool = True
    unknown_token: str = "__UNK__"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DataConfig":
        return cls(
            ignore_cols=_as_list_str(d.get("ignore_cols"), []),
            categoricals=_as_list_str(d.get("categoricals"), []),
            clip_coded=_as_bool(d.get("clip_coded", True), True),
            unknown_token=str(d.get("unknown_token", "__UNK__")),
        )


@dataclass
class DoeConfig:
    max_interactions: int = 10
    max_quadratics: int = 10
    include_intercept: bool = True
    alpha_ridge: float = 1e-6

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DoeConfig":
        return cls(
            max_interactions=_as_int(d.get("max_interactions", 10), 10),
            max_quadratics=_as_int(d.get("max_quadratics", 10), 10),
            include_intercept=_as_bool(d.get("include_intercept", True), True),
            alpha_ridge=_as_float(d.get("alpha_ridge", 1e-6), 1e-6),
        )


@dataclass
class SupportConfig:
    """Design support / extrapolation controls (v3)."""

    enabled: bool = True
    method: SupportMethod = "knn"
    knn_k: int = 1
    tau_scale: float = 1.0

    gate_kind: GateKind = "exp"
    gate_power: float = 2.0

    # Additional predictive variance outside support
    extra_var_gamma: float = 0.25

    # If user supplies unseen categorical levels at predict time
    cat_unseen_penalty: float = 2.0

    # Status thresholds in terms of d_scaled
    in_support_thresh: float = 1.0
    edge_support_thresh: float = 2.0

    # If True, apply residual gating during training as well (default: inference-only)
    apply_during_training: bool = False

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SupportConfig":
        return cls(
            enabled=_as_bool(d.get("enabled", True), True),
            method=str(d.get("method", "knn")),
            knn_k=max(1, _as_int(d.get("knn_k", 1), 1)),
            tau_scale=_as_float(d.get("tau_scale", 1.0), 1.0),
            gate_kind=str(d.get("gate_kind", "exp")),
            gate_power=_as_float(d.get("gate_power", 2.0), 2.0),
            extra_var_gamma=_as_float(d.get("extra_var_gamma", 0.25), 0.25),
            cat_unseen_penalty=_as_float(d.get("cat_unseen_penalty", 2.0), 2.0),
            in_support_thresh=_as_float(d.get("in_support_thresh", 1.0), 1.0),
            edge_support_thresh=_as_float(d.get("edge_support_thresh", 2.0), 2.0),
            apply_during_training=_as_bool(d.get("apply_during_training", False), False),
        )


@dataclass
class CalibrationConfig:
    """Prediction interval calibration (v3.1).

    Uses *support-aware conformal scaling* to convert model std-devs into
    empirical prediction intervals that maintain approximate coverage.

    Key ideas:
      - reserve a small calibration split (tiny-data friendly)
      - compute standardized residuals |y-μ|/σ
      - learn a quantile *per support-distance bin* so extrapolation gets wider
    """

    enabled: bool = True
    interval: float = 0.95

    # Calibration method:
    # - holdout: split conformal using a held-out calibration subset
    # - cv: cross-fitted conformal using K folds (uses all data; higher compute)
    # NOTE: v3.1 ships with a "publication" default of cross-fitted calibration.
    # If you want faster turnaround, set this to "holdout" in your YAML.
    method: str = "cv"

    # Holdout method: fraction of rows reserved for calibration.
    calib_split: float = 0.2

    # CV method: number of folds.
    cv_folds: int = 3
    min_bin_n: int = 5
    support_bin_edges: list[float] = field(default_factory=lambda: [1.0, 2.0, 1e9])
    monotone: bool = True

    @property
    def bin_edges(self) -> list[float]:
        """Backwards-compatible alias for `support_bin_edges`.

        Older drafts used `calibration.bin_edges`. The canonical key is now
        `calibration.support_bin_edges`.
        """

        return list(self.support_bin_edges)

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationConfig":
        # Accept both keys for backwards compatibility.
        edges = d.get("support_bin_edges")
        if edges is None:
            edges = d.get("bin_edges")
        return cls(
            enabled=_as_bool(d.get("enabled", True), True),
            interval=_as_float(d.get("interval", 0.95), 0.95),
            method=str(d.get("method", "cv")),
            calib_split=_as_float(d.get("calib_split", 0.2), 0.2),
            cv_folds=_as_int(d.get("cv_folds", 3), 3),
            min_bin_n=_as_int(d.get("min_bin_n", 5), 5),
            support_bin_edges=[float(x) for x in (edges or [1.0, 2.0, 1e9])],
            monotone=_as_bool(d.get("monotone", True), True),
        )


@dataclass
class DriftConfig:
    """Tool drift monitoring from sentinel repeat measurements (v3.1)."""

    enabled: bool = True
    monitor_col: str = "candidate_type"
    monitor_values: list[str] = field(default_factory=lambda: ["monitor_repeat", "monitor_perturb"])

    # Shewhart-style flag if |z| exceeds this
    shewhart_z: float = 3.0

    # EWMA chart on z-scores
    ewma_lambda: float = 0.25
    ewma_limit: float = 2.5

    max_history: int = 200

    @classmethod
    def from_dict(cls, d: dict) -> "DriftConfig":
        return cls(
            enabled=_as_bool(d.get("enabled", True), True),
            monitor_col=str(d.get("monitor_col", "candidate_type")),
            monitor_values=_as_list_str(d.get("monitor_values"), ["monitor_repeat", "monitor_perturb"]),
            shewhart_z=_as_float(d.get("shewhart_z", 3.0), 3.0),
            ewma_lambda=_as_float(d.get("ewma_lambda", 0.25), 0.25),
            ewma_limit=_as_float(d.get("ewma_limit", 2.5), 2.5),
            max_history=_as_int(d.get("max_history", 200), 200),
        )


@dataclass
class ModelConfig:
    hidden_sizes: List[int] = field(default_factory=lambda: [128, 128])
    dropout: float = 0.05
    activation: str = "relu"
    likelihood: Likelihood = "student_t"
    student_t_df: float = 4.0
    variance_param: str = "softplus"
    sigma_floor: float = 1e-3
    trend_update: TrendUpdate = "bayes"
    orthonormalize_trend: bool = True

    lambda_prior: float = 0.01
    lambda_grad: float = 0.05
    lambda_mono: float = 0.02
    mono_confidence_power: float = 1.0

    # v3.1: alias/confounding-aware DoE regularization (Mahalanobis effect matching)
    lambda_alias: float = 0.0

    # v3.1: DoE-informed hierarchical Bayesian prior for residual network input weights
    resid_prior_enabled: bool = False
    lambda_resid_prior: float = 0.0
    resid_prior_gamma_a: float = 2.0
    resid_prior_gamma_b: float = 1.0
    resid_prior_doe_power: float = 1.0

    # v3.1: multi-target residual pretraining (shared trunk + per-target heads)
    multitask_pretrain_enabled: bool = False
    multitask_pretrain_epochs: int = 120
    multitask_pretrain_lr: float = 1e-3
    multitask_pretrain_weight_decay: float = 5e-4
    multitask_pretrain_noise_std: float = 0.01

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        hs = d.get("hidden_sizes", [128, 128])
        if isinstance(hs, tuple):
            hs = list(hs)
        if isinstance(hs, str):
            hs = [int(x.strip()) for x in hs.split(",") if x.strip()]
        hs = [int(x) for x in (hs or [128, 128])]
        return cls(
            hidden_sizes=hs,
            dropout=_as_float(d.get("dropout", 0.05), 0.05),
            activation=str(d.get("activation", "relu")),
            likelihood=str(d.get("likelihood", "student_t")),
            student_t_df=_as_float(d.get("student_t_df", 4.0), 4.0),
            variance_param=str(d.get("variance_param", "softplus")),
            sigma_floor=_as_float(d.get("sigma_floor", 1e-3), 1e-3),
            trend_update=str(d.get("trend_update", "bayes")),
            orthonormalize_trend=_as_bool(d.get("orthonormalize_trend", True), True),
            lambda_prior=_as_float(d.get("lambda_prior", 0.01), 0.01),
            lambda_grad=_as_float(d.get("lambda_grad", 0.05), 0.05),
            lambda_mono=_as_float(d.get("lambda_mono", 0.02), 0.02),
            mono_confidence_power=_as_float(d.get("mono_confidence_power", 1.0), 1.0),
            lambda_alias=_as_float(d.get("lambda_alias", 0.0), 0.0),
            resid_prior_enabled=_as_bool(d.get("resid_prior_enabled", False), False),
            lambda_resid_prior=_as_float(d.get("lambda_resid_prior", 0.0), 0.0),
            resid_prior_gamma_a=_as_float(d.get("resid_prior_gamma_a", 2.0), 2.0),
            resid_prior_gamma_b=_as_float(d.get("resid_prior_gamma_b", 1.0), 1.0),
            resid_prior_doe_power=_as_float(d.get("resid_prior_doe_power", 1.0), 1.0),
            multitask_pretrain_enabled=_as_bool(d.get("multitask_pretrain_enabled", False), False),
            multitask_pretrain_epochs=_as_int(d.get("multitask_pretrain_epochs", 120), 120),
            multitask_pretrain_lr=_as_float(d.get("multitask_pretrain_lr", 1e-3), 1e-3),
            multitask_pretrain_weight_decay=_as_float(d.get("multitask_pretrain_weight_decay", 5e-4), 5e-4),
            multitask_pretrain_noise_std=_as_float(d.get("multitask_pretrain_noise_std", 0.01), 0.01),
        )


@dataclass
class TrainConfig:
    batch_size: int = 32
    epochs: int = 300
    lr: float = 2e-3
    weight_decay: float = 5e-4
    early_stop_patience: int = 40
    val_split: float = 0.2
    seed: int = 0
    device: str = "auto"

    # legacy knobs (kept for compatibility)
    overfit_gap_tol: float = 0.3
    overfit_penalty: float = 3.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        return cls(
            batch_size=_as_int(d.get("batch_size", 32), 32),
            epochs=_as_int(d.get("epochs", 300), 300),
            lr=_as_float(d.get("lr", 2e-3), 2e-3),
            weight_decay=_as_float(d.get("weight_decay", 5e-4), 5e-4),
            early_stop_patience=_as_int(d.get("early_stop_patience", 40), 40),
            val_split=_as_float(d.get("val_split", 0.2), 0.2),
            seed=_as_int(d.get("seed", 0), 0),
            device=str(d.get("device", "auto")),
            overfit_gap_tol=_as_float(d.get("overfit_gap_tol", 0.3), 0.3),
            overfit_penalty=_as_float(d.get("overfit_penalty", 3.0), 3.0),
        )


@dataclass
class EnsembleConfig:
    n_members: int = 5
    member_seed_offset: int = 17

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EnsembleConfig":
        return cls(
            n_members=_as_int(d.get("n_members", 5), 5),
            member_seed_offset=_as_int(d.get("member_seed_offset", 17), 17),
        )


@dataclass
class TuneConfig:
    enabled: bool = False
    n_trials: int = 20
    cv_folds: int = 3
    tune_student_t_df: bool = True
    df_min: float = 2.2
    df_max: float = 80.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TuneConfig":
        return cls(
            enabled=_as_bool(d.get("enabled", False), False),
            n_trials=_as_int(d.get("n_trials", 20), 20),
            cv_folds=_as_int(d.get("cv_folds", 3), 3),
            tune_student_t_df=_as_bool(d.get("tune_student_t_df", True), True),
            df_min=_as_float(d.get("df_min", 2.2), 2.2),
            df_max=_as_float(d.get("df_max", 80.0), 80.0),
        )


@dataclass
class AcqConfig:
    pool_size: int = 5000
    kappa: float = 1.0
    novelty_k: int = 5
    diversity_min_dist: float = 0.12

    weight_obj: float = 1.0
    weight_uncertainty: float = 0.4
    weight_novelty: float = 0.2
    weight_info_gain: float = 0.2

    # v3: discourage extreme extrapolation unless explicitly needed
    weight_support_penalty: float = 0.25

    # v3: monitoring / sentinels
    monitor_frac: float = 0.1
    monitor_perturb_std: float = 0.05

    random_state: int = 0
    eps_info_gain: float = 1e-6
    max_cat_combos: Optional[int] = None

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AcqConfig":
        return cls(
            pool_size=_as_int(d.get("pool_size", 5000), 5000),
            kappa=_as_float(d.get("kappa", 1.0), 1.0),
            novelty_k=_as_int(d.get("novelty_k", 5), 5),
            diversity_min_dist=_as_float(d.get("diversity_min_dist", 0.12), 0.12),
            weight_obj=_as_float(d.get("weight_obj", 1.0), 1.0),
            weight_uncertainty=_as_float(d.get("weight_uncertainty", 0.4), 0.4),
            weight_novelty=_as_float(d.get("weight_novelty", 0.2), 0.2),
            weight_info_gain=_as_float(d.get("weight_info_gain", 0.2), 0.2),
            weight_support_penalty=_as_float(d.get("weight_support_penalty", 0.25), 0.25),
            monitor_frac=_as_float(d.get("monitor_frac", 0.1), 0.1),
            monitor_perturb_std=_as_float(d.get("monitor_perturb_std", 0.05), 0.05),
            random_state=_as_int(d.get("random_state", 0), 0),
            eps_info_gain=_as_float(d.get("eps_info_gain", 1e-6), 1e-6),
            max_cat_combos=None if d.get("max_cat_combos", None) is None else _as_int(d.get("max_cat_combos"), 10),
        )


@dataclass
class InvConfig:
    lr: float = 0.05
    steps: int = 250
    n_restarts: int = 24
    uncertainty_weight: float = 0.08
    max_cat_combos: Optional[int] = None

    # v3: inverse readability
    cluster_solutions: bool = True
    n_clusters: int = 6

    # v3: probability-of-hit scoring
    tol_rel: float = 0.05
    tol_abs: float = 0.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "InvConfig":
        return cls(
            lr=_as_float(d.get("lr", 0.05), 0.05),
            steps=_as_int(d.get("steps", 250), 250),
            n_restarts=_as_int(d.get("n_restarts", 24), 24),
            uncertainty_weight=_as_float(d.get("uncertainty_weight", 0.08), 0.08),
            max_cat_combos=None if d.get("max_cat_combos", None) is None else _as_int(d.get("max_cat_combos"), 10),
            cluster_solutions=_as_bool(d.get("cluster_solutions", True), True),
            n_clusters=max(1, _as_int(d.get("n_clusters", 6), 6)),
            tol_rel=_as_float(d.get("tol_rel", 0.05), 0.05),
            tol_abs=_as_float(d.get("tol_abs", 0.0), 0.0),
        )


@dataclass
class UpdateConfig:
    """Safe update policy (v3)."""

    enabled: bool = True
    mode: UpdateMode = "auto"  # auto chooses trend-only for tiny updates
    micro_max_new_points: int = 3

    # quarantine new points if |z| exceeds this threshold for any target
    quarantine_z: float = 6.0

    # challenger acceptance tests
    max_old_nll_increase_frac: float = 0.05
    min_new_nll_improve: float = 0.0

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "UpdateConfig":
        return cls(
            enabled=_as_bool(d.get("enabled", True), True),
            mode=str(d.get("mode", "auto")),
            micro_max_new_points=_as_int(d.get("micro_max_new_points", 3), 3),
            quarantine_z=_as_float(d.get("quarantine_z", 6.0), 6.0),
            max_old_nll_increase_frac=_as_float(d.get("max_old_nll_increase_frac", 0.05), 0.05),
            min_new_nll_improve=_as_float(d.get("min_new_nll_improve", 0.0), 0.0),
        )


@dataclass
class RunConfig:
    targets: List[TargetConfig]

    # v3
    data: DataConfig = field(default_factory=DataConfig)
    support: SupportConfig = field(default_factory=SupportConfig)
    update: UpdateConfig = field(default_factory=UpdateConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)

    doe: DoeConfig = field(default_factory=DoeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    tune: TuneConfig = field(default_factory=TuneConfig)
    acq: AcqConfig = field(default_factory=AcqConfig)
    inv: InvConfig = field(default_factory=InvConfig)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunConfig":
        targets = [TargetConfig.from_dict(x) for x in (d.get("targets") or [])]
        return cls(
            targets=targets,
            data=DataConfig.from_dict(d.get("data") or {}),
            support=SupportConfig.from_dict(d.get("support") or {}),
            update=UpdateConfig.from_dict(d.get("update") or {}),
            calibration=CalibrationConfig.from_dict(d.get("calibration") or {}),
            drift=DriftConfig.from_dict(d.get("drift") or {}),
            doe=DoeConfig.from_dict(d.get("doe") or {}),
            model=ModelConfig.from_dict(d.get("model") or {}),
            train=TrainConfig.from_dict(d.get("train") or {}),
            ensemble=EnsembleConfig.from_dict(d.get("ensemble") or {}),
            tune=TuneConfig.from_dict(d.get("tune") or {}),
            acq=AcqConfig.from_dict(d.get("acq") or {}),
            inv=InvConfig.from_dict(d.get("inv") or {}),
        )


def load_config(path: str) -> RunConfig:
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    if d is None:
        d = {}
    return RunConfig.from_dict(d)


def to_dict(cfg: RunConfig) -> Dict[str, Any]:
    return asdict(cfg)


def from_dict(d: Dict[str, Any]) -> RunConfig:
    return RunConfig.from_dict(d)
