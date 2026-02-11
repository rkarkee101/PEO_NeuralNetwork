# Config reference (YAML) — PEO_NN v3.2

A PEO_NN run is controlled by a single YAML file (see `examples/**/config_full.yaml`).
This document explains **what each key does**, **how to choose values in small-data settings**, and
(when meaningful) **what “low vs high” values imply**.

> Source of truth for available keys: `src/peo_nn/config.py`.

---

## How to think about tuning in the small-data regime

Most process datasets in this workflow are *tiny* (single digits to a few dozens). In that regime:

- Prefer **robust likelihoods** (Student-t) and **strong structural bias** (DoE priors / effect matching).
- Prefer **calibration** (support-aware conformal) over trusting raw Gaussian intervals.
- Prefer **safe updates** (trend-only micro-updates or champion–challenger) over incremental fine-tuning.
- Treat predictions **outside the design support** as usable-but-high-uncertainty (do not hide extrapolation).

Two common operating profiles:

- **Publication-grade (rigorous)**
  - `calibration.method: cv`
  - `tune.enabled: true` (if you have compute)
  - drift monitoring on
- **Lab iteration (fast)**
  - `calibration.method: holdout`
  - `tune.enabled: false` (use sensible defaults)
  - smaller ensembles

---

## Top-level sections

A typical config contains:

- `targets` — which output properties you model/optimize
- `data` — how CSV columns are interpreted
- `doe` — trend library selection (effects/interactions/quadratics)
- `model` — residual net + likelihood + DoE regularizers
- `train`, `ensemble` — training settings
- `support` — extrapolation diagnostics + residual gating + extra variance
- `calibration` — prediction interval calibration (conformal)
- `acq` — active learning scoring
- `inv` — inverse design optimizer settings
- `drift` — sentinel/control chart parameters
- `update` — safe online update rules
- `tune` — hyperparameter tuning (Optuna)

---

## `targets`

Each target is one measured property column in your CSV.

```yaml
targets:
  - name: etch_rate_nm_min
    direction: max
    weight: 1.0
  - name: roughness_nm
    direction: min
    weight: 0.7
```

### Keys
- `name` (str): CSV column name.
- `direction` (`max` or `min`): used in acquisition scoring (maximize or minimize this property).
- `weight` (float): relative importance in multi-objective scoring.

### Guidance
- If you only care about accurate forward prediction (not optimization), `direction` is not critical.
- Weights are **relative**; only ratios matter.

---

## `data`

Controls how CSV columns become model inputs.

```yaml
data:
  ignore_cols: [run_id, operator, timestamp]
  categoricals: [tool, chemistry]
  clip_coded: false
  unknown_token: "__UNK__"
```

### Keys
- `ignore_cols`: dropped columns (metadata you don't want as features).
- `categoricals`: columns forced to categorical encoding (one-hot/embedding).
- `clip_coded` (bool): whether numeric inputs are clipped to coded `[-1, 1]` at transform time.
- `unknown_token`: token used when an unseen category appears during prediction.

### Low vs high / pitfalls
- `clip_coded: true`
  - **Pros:** prevents extreme extrapolation from numeric scaling issues.
  - **Cons:** blocks extrapolation behavior (you may *want* extrapolation with large uncertainty).
- `clip_coded: false` (recommended for extrapolation-safe behavior)
  - allows predictions beyond training bounds; uncertainty should increase via `support`.

---

## `doe`

Controls the **trend library** used for the interpretable DoE/RSM component.

```yaml
doe:
  max_interactions: 10
  max_quadratics: 10
  include_intercept: true
  alpha_ridge: 1.0e-6
```

### Keys
- `max_interactions`: cap on number of interaction terms (screened selection up to this count).
- `max_quadratics`: cap on number of quadratic terms.
- `include_intercept`: include constant term.
- `alpha_ridge`: ridge regularization for trend fitting (numerical stability).

### Guidance
- In tiny data, keep the trend library **small**; too many terms causes unstable DoE coefficients.
- If you run fractional factorials or highly aliased designs, consider enabling:
  - `model.lambda_alias > 0`

### Low vs high
- `alpha_ridge`
  - low (~1e-8 to 1e-6): close to OLS (more variance)
  - high (~1e-3 to 1e-1): stronger shrinkage (more bias, less variance)

---

## `support` (extrapolation controls)

Support metrics estimate how far a query is from the training design region.
They are used for:

- `support_d_scaled`: a unitless distance measure
- `support_status`: `in | edge | out`
- residual gating (`support_alpha` internally)
- extra variance inflation (`t_extra_std`)

```yaml
support:
  enabled: true
  method: hybrid         # knn | leverage | hybrid
  knn_k: 1
  tau_scale: 1.0
  gate_kind: exp         # exp | rational
  gate_power: 2.0
  extra_var_gamma: 0.25
  cat_unseen_penalty: 2.0
  in_support_thresh: 1.0
  edge_support_thresh: 2.0
  apply_during_training: false
```

### Keys
- `enabled`: enable support distance + gating + inflation.
- `method`:
  - `knn`: kNN distance in coded input space
  - `leverage`: leverage distance in trend space
  - `hybrid`: combination (recommended)
- `knn_k`: number of neighbors in kNN distance.
- `tau_scale`: rescales the normalization constant τ used to compute `d_scaled`.
- `gate_kind`: gating function family.
- `gate_power`: how sharply residual turns off out-of-support.
- `extra_var_gamma`: how aggressively uncertainty inflates with distance.
- `cat_unseen_penalty`: adds a penalty to support distance when unseen categoricals occur.
- `in_support_thresh`, `edge_support_thresh`: thresholds in `d_scaled`.
- `apply_during_training`: if true, apply residual gating while training (more conservative).

### Low vs high
- `knn_k`
  - low (1): very local; sensitive to nearest training point
  - higher (3–10): smoother support estimate but less sharp boundary
- `tau_scale`
  - lower: makes distances look larger → more conservative
  - higher: makes distances look smaller → more permissive
- `gate_power`
  - low (1): slow decay → more residual extrapolation (risk)
  - high (3–5): fast decay → trend dominates out-of-support (safer)
- `extra_var_gamma`
  - low: narrower intervals out-of-support (risk of overconfidence)
  - high: wider intervals out-of-support (safer)

### Recommended defaults
- If your users frequently ask for targets far beyond training, prefer:
  - `gate_power: 2–3`
  - `extra_var_gamma: 0.25–1.0`

---

## `calibration` (prediction interval calibration — v3.1)

PEO_NN can learn **support-aware conformal scaling** to transform model std-devs into empirical
prediction intervals with approximate coverage.

```yaml
calibration:
  enabled: true
  interval: 0.95
  method: cv              # holdout | cv
  calib_split: 0.2
  cv_folds: 3
  support_bin_edges: [1.0, 2.0, 4.0, 1e9]
  min_bin_n: 5
  monotone: true
```

### Keys
- `enabled`: turn calibration on/off.
- `interval`: coverage target (e.g., 0.90 or 0.95).
- `method`:
  - `holdout`: reserve a calibration split (fast)
  - `cv`: cross-fitted calibration (publication-grade)
- `calib_split`: holdout fraction.
- `cv_folds`: K for CV calibration.
- `support_bin_edges`: edges in terms of `support_d_scaled` defining support regions.
  - bins are: `(-inf,edge1]`, `(edge1,edge2]`, ...
- `min_bin_n`: if a bin has fewer points, the bin’s scale falls back to a global scale.
- `monotone`: enforce nondecreasing scale with distance (recommended).

### Low vs high
- `interval`
  - higher (0.95): wider intervals, fewer misses
  - lower (0.90): narrower intervals
- `cv_folds`
  - higher: more compute and smaller folds; too high can be unstable when n is tiny
  - typical: 3

### Recommendation
- For publication-grade calibration: `method: cv`.
- For rapid iteration: `method: holdout` with `calib_split: 0.2`.

---

## `drift` (sentinel repeats + control charts — v3.1)

When active learning proposes sentinel points (repeat/perturb), `peo_nn update` computes
z-score residuals and updates Shewhart + EWMA charts.

```yaml
drift:
  enabled: true
  monitor_col: candidate_type
  monitor_values: [monitor_repeat, monitor_perturb]
  shewhart_z: 3.0
  ewma_lambda: 0.25
  ewma_limit: 2.5
  max_history: 200
```

### Keys
- `enabled`: enable drift tracking.
- `monitor_col`: column that marks sentinel experiments.
- `monitor_values`: values that are considered sentinels.
- `shewhart_z`: flag if |z| exceeds this threshold.
- `ewma_lambda`: EWMA smoothing.
- `ewma_limit`: EWMA control limit multiplier.
- `max_history`: how many sentinel points to retain.

### Low vs high
- `shewhart_z`
  - lower (2–2.5): more sensitive, more false alarms
  - higher (3–4): less sensitive
- `ewma_lambda`
  - low (0.1): slow detector (persistent drift)
  - high (0.3–0.5): faster detector

---

## `model`

Defines the trend-residual model, likelihood, and DoE-informed regularization.

```yaml
model:
  hidden_sizes: [128, 128]
  dropout: 0.05
  activation: relu
  likelihood: student_t
  student_t_df: 4.0
  variance_param: softplus
  sigma_floor: 1.0e-3
  trend_update: bayes        # bayes | none
  orthonormalize_trend: true

  # DoE regularization
  lambda_prior: 0.01
  lambda_grad: 0.05
  lambda_mono: 0.02
  mono_confidence_power: 1.0

  # v3.1
  lambda_alias: 0.02

  resid_prior_enabled: true
  lambda_resid_prior: 0.01
  resid_prior_gamma_a: 2.0
  resid_prior_gamma_b: 1.0
  resid_prior_doe_power: 1.0

  multitask_pretrain_enabled: true
  multitask_pretrain_epochs: 120
  multitask_pretrain_lr: 0.001
  multitask_pretrain_weight_decay: 5.0e-4
  multitask_pretrain_noise_std: 0.01
```

### Capacity knobs
- `hidden_sizes`: residual MLP widths.
  - **Small data:** start with `[64,64]` or `[128,128]`.
- `dropout`:
  - low (0–0.05): better fit, higher overfit risk
  - medium (0.1): stronger regularization
- `activation`: `relu`, `tanh`, `gelu`.

### Likelihood knobs
- `likelihood: student_t` is recommended in small n.
- `student_t_df` (degrees of freedom):
  - low (2–6): heavy tails, robust to outliers
  - high (>20): close to Gaussian
- `sigma_floor`: prevents near-zero variance.

### DoE anchoring knobs
- `trend_update: bayes` performs analytic Bayesian trend updates (recommended).
- `lambda_prior`: strength of the DoE prior on trend coefficients.
  - low: trend can drift away from DoE fit
  - high: trend stays closer to DoE fit (more stable)
- `lambda_grad`: strength of effect/derivative matching.
  - low: residual can override DoE
  - high: stronger DoE structure (can help tiny data; can hurt if DoE fit is noisy)
- `lambda_mono` / `mono_confidence_power`: soft monotonicity penalty.

### Aliasing/confounding
- `lambda_alias`: covariance-aware effect matching (recommended for fractional designs).
  - 0: disable
  - 0.01–0.1: typical range

### Hierarchical residual prior (v3.1)
- `resid_prior_enabled`: adds a learnable precision parameter and ARD-style penalty on residual input weights.
- `lambda_resid_prior`: strength of the residual prior.
  - low: residual freer (risk of overfit)
  - high: residual shrinks (risk of underfit)
- `resid_prior_gamma_a`, `resid_prior_gamma_b`: hyperprior shape/rate for precision.
  - increasing `b` typically increases shrinkage.
- `resid_prior_doe_power`: how strongly DoE effect magnitudes scale input shrinkage.
  - 0: uniform weights
  - 1: linear in inverse-effect magnitude
  - >1: amplifies the contrast (more aggressive shrinkage on weak factors)

### Multi-target warm-start (v3.1)
- `multitask_pretrain_enabled`: pretrain shared trunk on DoE residuals across targets.
- `multitask_pretrain_epochs`: more epochs = stronger warm-start, more compute.
- `multitask_pretrain_noise_std`: small input noise helps generalization.

---

## `train`

```yaml
train:
  batch_size: 32
  epochs: 300
  lr: 0.002
  weight_decay: 5.0e-4
  early_stop_patience: 40
  val_split: 0.2
  seed: 0
  device: auto            # auto | cpu | cuda
  overfit_gap_tol: 0.3
  overfit_penalty: 3.0
```

### Keys
- `batch_size`: effective batch size (auto-limited to dataset size).
- `epochs`: max epochs (early stopping usually ends earlier).
- `lr`: learning rate.
- `weight_decay`: regularization.
- `early_stop_patience`: patience on validation loss.
- `val_split`: fraction reserved for validation.
- `device`: `auto` chooses CUDA if available.

### Low vs high
- `val_split`
  - lower: more training data, less reliable early stop
  - higher: more reliable early stop, fewer training samples
- `early_stop_patience`
  - lower: safer (stops quickly), may underfit
  - higher: more training, may overfit if other regularizers are weak

### About `overfit_gap_tol` / `overfit_penalty`
These are legacy knobs retained for compatibility. The main overfit protection is:

- early stopping
- dropout / weight decay
- DoE priors + regularizers
- hierarchical residual prior
- safe update policy

---

## `ensemble`

```yaml
ensemble:
  n_members: 5
  member_seed_offset: 17
```

- `n_members`: more members → better epistemic uncertainty but more compute.
  - small-data default: 5
  - fast iteration: 3
  - rigorous uncertainty: 7–10

---

## `tune` (Optuna hyperparameter tuning)

> Requires: `pip install -e ".[tune]"`

```yaml
tune:
  enabled: true
  n_trials: 25
  cv_folds: 3
  tune_student_t_df: true
  df_min: 2.2
  df_max: 80.0
```

### Guidance
- With tiny data, CV folds should be small (3 is typical).
- Use tuning when you can afford compute; otherwise prefer conservative defaults.

---

## `acq` (active learning)

```yaml
acq:
  pool_size: 5000
  kappa: 1.0
  novelty_k: 5
  diversity_min_dist: 0.12
  weight_obj: 1.0
  weight_uncertainty: 0.4
  weight_novelty: 0.2
  weight_info_gain: 0.2
  weight_support_penalty: 0.25
  monitor_frac: 0.1
  monitor_perturb_std: 0.05
  random_state: 0
  eps_info_gain: 1.0e-6
  max_cat_combos: null
```

### Key interpretations
- `kappa`: exploit vs explore
  - low: exploit (optimize objective)
  - high: explore (uncertainty seeking)
- `monitor_frac`: fraction of suggested batch reserved for sentinels.
  - higher: better drift tracking, fewer new explorations
- `diversity_min_dist`: enforces spread among suggestions.

---

## `inv` (inverse design)

```yaml
inv:
  lr: 0.05
  steps: 250
  n_restarts: 24
  uncertainty_weight: 0.08
  max_cat_combos: null
  cluster_solutions: true
  n_clusters: 6
  tol_rel: 0.05
  tol_abs: 0.0
```

### Key interpretations
- `n_restarts`: more restarts → better global search (more compute).
- `uncertainty_weight`: penalizes uncertain solutions.
  - low: aggressive inverse design (may pick uncertain recipes)
  - high: prefers safer, high-confidence recipes
- `tol_rel` / `tol_abs`: tolerance band used for probability-of-hit.

---

## `update` (safe online updates)

```yaml
update:
  enabled: true
  mode: auto               # auto | trend_only | full
  micro_max_new_points: 3
  quarantine_z: 6.0
  max_old_nll_increase_frac: 0.05
  min_new_nll_improve: 0.0
```

### Modes
- `trend_only`: 
  - updates the Bayesian DoE trend posterior without retraining residual net.
  - recommended for **1–3 new experiments** or noisy measurement conditions.
- `full`:
  - trains a challenger model on (old + new) and accepts only if it passes tests.
  - recommended for larger updates.
- `auto`: chooses trend-only if `new_points <= micro_max_new_points`.

### Key interpretations
- `quarantine_z`
  - lower: quarantine more new points (conservative)
  - higher: quarantine fewer (risk: accept outliers)
- `max_old_nll_increase_frac`
  - lower: stricter preservation of old performance
  - higher: allow more regression to fit new region
- `min_new_nll_improve`
  - higher: only accept updates that clearly improve new fit

---

## Cross-cutting “how do I…” recipes

### How do I enable auto hyperparameter tuning?
1) Install tuning extras: `pip install -e ".[tune]"`
2) Set in YAML:

```yaml
tune:
  enabled: true
  n_trials: 25
  cv_folds: 3
```

### How do I do “fine-tuning” / incremental learning?
Use `peo_nn update` rather than continuing SGD training:

- small new batch: `update.mode: trend_only`
- larger batch: `update.mode: full` (champion–challenger)

This approach is intentionally conservative in tiny data to prevent catastrophic overfit.

### How do I make uncertainty larger outside training?
Increase:
- `support.extra_var_gamma`
- optionally `support.gate_power`

And keep `calibration.enabled: true`.

