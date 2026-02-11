# Publishable novelty framing (v3.1)

This note is meant as a **paper-ready framing** of the v3.1 ideas implemented in this repo.
It is not a claim of novelty in the literature; it is a structured way to position and
validate the contributions once you have experimental results.

---

## Problem setting

We consider **process modeling under tiny data** (typical early-stage DoE):

- tens of experiments (often < 30–60)
- mixed continuous + categorical knobs
- multiple targets (thickness, stress, etch rate, uniformity, etc.)
- the model must support:
  - **forward prediction** with uncertainty
  - **inverse design** (recipes for target properties)
  - **active learning** for next experiments
  - **safe updating** as new experiments arrive
  - **drift monitoring** over time

The core failure modes in this regime are:

1) overfitting to tiny data
2) misleading confidence under extrapolation
3) tool drift / distribution shift (different chamber condition, sensor drift)
4) inverse design returning many near-duplicate, hard-to-interpret solutions

---

## Core architectural choice

**DoE trend + residual network** per target:

\[
\hat{y}(x) = f_{\text{trend}}(x) + f_{\text{resid}}(x)
\]

- `f_trend`: DoE-coded polynomial library (main effects, interactions, quadratics)
- `f_resid`: small MLP correction

This ensures the model behaves like a classical response surface when data are scarce,
while retaining nonlinearity when evidence supports it.

---

## v3.1 contributions (candidate publishable methods)

### 1) Support-aware extrapolation control (trend-dominant outside support)

We compute a **design support distance** `d_scaled(x)` (kNN / leverage / hybrid) and use it to:

- **gate** the residual MLP contribution (reduce hallucination outside support)
- **inflate uncertainty** with an explicit extra variance term

This yields meaningful predictions beyond the DoE box without pretending high confidence.

**Implementation:** `support.*` config, residual gating inside `PEONet.forward`, and `extra_var_gamma`.

### 2) Support-aware conformal prediction intervals

Instead of relying on normal approximations, we calibrate intervals via
**distance-conditioned conformal scaling**:

- compute standardized residual scores \(|y-\mu|/\sigma\)
- bin by `d_scaled`
- learn `q(d)` quantiles per bin

So edge/out-of-support intervals widen **empirically**, not by assumption.

**Implementation:** `calibration.*` config and `calibration/conformal.py`.

### 3) DoE-informed hierarchical Bayesian priors for residual networks

We regularize residual-net input weights with **DoE-effect-weighted shrinkage**:

- strong DoE effects \(\Rightarrow\) weaker shrinkage on the corresponding input connections
- weak/uncertain DoE effects \(\Rightarrow\) stronger shrinkage
- a Gamma hyperprior on the residual precision acts as a lightweight hierarchical Bayes layer

This is specifically designed for few-shot DoE where the residual net is the primary
source of overfitting.

**Implementation:** `model.resid_prior_*` and `resid_prior_loss(...)`.

### 4) DoE-structured alias/confounding-aware regularization

Fractional designs (or sparse exploratory designs) imply **aliasing** between effects.
We infer an **alias covariance** from the trend basis and penalize residual-net Jacobians
that violate the DoE effect geometry.

This is a practical way to make the neural residual respect DoE structure.

**Implementation:** `model.lambda_alias` and `alias_aware_effect_matching_loss(...)`.

### 5) Multi-target transfer with a shared residual trunk warm-start

When multiple targets are measured for the same experiments, we pretrain a shared
residual trunk across all targets, then fine-tune per-target ensembles.

This improves sample efficiency without coupling targets at inference time.

**Implementation:** `model.multitask_pretrain_*` and `nn/multitask.py`.

### 6) Sentinel repeats + statistical process control for drift

Active learning proposals include **monitor points**:

- exact repeats of prior recipes
- small perturbations around repeats

Update-time we compute z-scores and run Shewhart + EWMA charts to flag drift.

This turns the surrogate into a tool-health monitor.

**Implementation:** `acq.monitor_*` and `drift/control_chart.py`.

---

## Suggested paper structure

1) **Motivation**: tiny-data process modeling needs more than a predictor (inverse + AL + update + drift)
2) **Related work**: DoE response surfaces, BO/AL, ensembles, conformal, physics-informed nets
3) **Method**:
   - DoE trend + residual decomposition
   - support distance + residual gating + uncertainty inflation
   - support-aware conformal intervals
   - DoE-informed hierarchical priors
   - alias-aware regularization
   - multi-target warm-start
   - update policy + drift charts
4) **Experiments**:
   - synthetic benchmarks with controlled ground truth
   - one or more real process datasets (PVD/CVD/etch/sol-gel)
   - ablations and robustness tests
5) **Discussion**: interpretability, limits, recommended workflows

---

## Validation checklist (what reviewers will ask)

- **Calibration**: empirical coverage vs distance to support
- **Extrapolation**: error vs `d_scaled` and whether uncertainty grows appropriately
- **Ablations**: remove each v3.1 piece and show degradation
- **Sample-efficiency**: learning curves (N=10, 15, 20, ...)
- **Active learning utility**: improvement per lab run and diversity of proposed points
- **Update safety**: show cases where naive retraining regresses but champion/challenger prevents it
- **Drift detection**: simulate or measure tool drift and show control-chart triggers

