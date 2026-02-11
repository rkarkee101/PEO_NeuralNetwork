# PEO_NN v3 theory and design notes

This document explains the **DoE-informed neural network** design implemented in this repository and the **v3 additions** for robustness under **tiny data** and **extrapolation**.

The goal is a single surrogate that can:

1) **Forward predict** targets from process parameters
2) **Inverse design** (suggest process parameters for desired targets)
3) Power an **active learning** loop (suggest next experiments)
4) Perform **safe online updates** as new experiments arrive
5) Provide a **RAG-able artifact trail** so users can audit what the model learned

---

## 1) Notation

- Dataset: \(\mathcal{D}=\{(x^{(n)}, y^{(n)})\}_{n=1}^N\)
- Inputs (process parameters): \(x\in\mathbb{R}^{d}\) with optional categoricals
- Targets (properties): \(y\in\mathbb{R}\) per target, trained independently but scored jointly for acquisition

### 1.1 Coded space (DoE convention)

For each numeric knob \(x_i\) with observed bounds \([x_i^{\min}, x_i^{\max}]\), we define a coded variable:

\[
\tilde{x}_i = 2\frac{x_i - c_i}{r_i},\quad c_i = \frac{x_i^{\max}+x_i^{\min}}{2},\quad r_i = x_i^{\max}-x_i^{\min}.
\]

So \(\tilde{x}_i\approx[-1,1]\) for the training span. All DoE trend terms are defined in coded space.

Categoricals are encoded as one-hot vectors.

---

## 2) Model architecture: DoE trend + residual network

For each target \(y\), the model is:

\[
\hat{y}(\tilde{x}) = f_{\text{trend}}(\tilde{x}) + f_{\text{resid}}(\tilde{x})
\]

### 2.1 DoE-informed trend library

We build a polynomial basis \(\Phi(\tilde{x})\) using:

- main effects \(\tilde{x}_i\)
- selected two-factor interactions \(\tilde{x}_i\tilde{x}_j\)
- selected quadratics \(\tilde{x}_i^2\)

Selection is guided by a DoE-style regression with caps (`doe.max_interactions`, `doe.max_quadratics`) and ridge stabilization (`doe.alpha_ridge`).

The trend prediction is linear in the basis:

\[
 f_{\text{trend}}(\tilde{x}) = \Phi(\tilde{x})^\top \beta
\]

### 2.2 Residual network

A small MLP predicts a correction (nonlinear residual):

\[
 f_{\text{resid}}(\tilde{x}) = r_\theta(\tilde{x}).
\]

This allows the model to behave like a classical DoE response surface *when data are scarce*, while still capturing nonlinear structure when data support it.

### 2.3 Heteroscedastic likelihood

The network also outputs an input-dependent variance \(\sigma^2(\tilde{x})\) (aleatoric). Two likelihoods are supported:

- **Student-t** (default): robust to outliers with degrees-of-freedom `model.student_t_df`
- **Gaussian**: standard NLL

---

## 3) Uncertainty decomposition (deep ensembles)

We train an ensemble of \(M\) independently-initialized models per target.

At prediction time:

- **Predictive mean**: \(\mu = \frac{1}{M}\sum_m \mu_m\)
- **Aleatoric variance**: \(\sigma^2_{ale}=\frac{1}{M}\sum_m \sigma^2_{m}(\tilde{x})\)
- **Epistemic variance (ensemble spread)**: \(\sigma^2_{ens}=\text{Var}_m[\mu_m]\)
- **Trend epistemic variance**: a closed-form Bayesian variance from the trend posterior (optional)

Total (in-support) variance:

\[
\sigma^2_{base}=\sigma^2_{ale}+\sigma^2_{epi}.
\]

The public API emits standard deviations:

- `<target>_ale_std`, `<target>_epi_std`
- `<target>_std` (total)

---

## 4) v3 novelty: design support awareness (extrapolation-aware inference)

Small-data surrogates fail most often in two cases:

1) **Extrapolation** (queries far outside the DoE box)
2) **Distribution shift / drift** (tool changes, sensor drift, operator changes)

v3 introduces an explicit **design support signal** and uses it to *modulate predictions and uncertainty*.

### 4.1 Support distance in coded space

Let \(\tilde{X}_{train}\) be the coded training inputs.

We define a support distance \(d(\tilde{x})\) using one of:

- `support.method=knn`: \(d\) is the kNN distance in coded space
- `support.method=leverage`: \(d\) is a leverage-like distance in trend feature space
- `support.method=hybrid`: a combination of both

We scale it by a robust calibration constant \(\tau\) (median neighbor distance / leverage scale):

\[
 d_{scaled}(\tilde{x}) = \frac{d(\tilde{x})}{\tau}.
\]

This gives a dimensionless out-of-support indicator.

The model reports:

- `support_d_scaled` (global)
- `support_status`:
  - `in` if \(d_{scaled}\le\texttt{support.in_support_thresh}\)
  - `edge` if between `in_support_thresh` and `edge_support_thresh`
  - `out` otherwise

### 4.2 Residual gating

Outside support, the residual network is the most likely to hallucinate. v3 gates the residual contribution:

\[
\hat{y}(\tilde{x}) = f_{\text{trend}}(\tilde{x}) + \alpha(d_{scaled})\, f_{\text{resid}}(\tilde{x})
\]

where \(\alpha\in(0,1]\) decays with distance.

Two gates are provided:

- `support.gate_kind=exp`: \(\alpha=\exp(-d_{scaled}^{p})\)
- `support.gate_kind=rational`: \(\alpha=(1+d_{scaled}^{p})^{-1}\)

This preserves a sensible **DoE trend extrapolation** while damping high-frequency residual behavior when the model is unsupported.

### 4.3 Automatic uncertainty inflation (extra variance)

Even with residual gating, extrapolation should yield wider error bars. v3 adds an explicit extra variance term:

\[
\sigma^2_{extra}(\tilde{x}) = \gamma\, d_{scaled}(\tilde{x})^2\, s_y^2
\]

- \(\gamma\) is `support.extra_var_gamma`
- \(s_y\) is a robust scale of the target (estimated from training data)

Reported as:

- `<target>_extra_std`
- `<target>_std` includes this term

This is the mechanism that makes it possible to answer: “If training data mostly cover 80–95% transmittance, what happens if the user asks 50%?” The model can still output a mean (trend-driven extrapolation), but with appropriately inflated uncertainty.

---

## 5) Inverse design (targets -> recipes)

Inverse design is formulated as an optimization in coded space:

\[
\min_{\tilde{x}} \; \mathcal{L}_{goal}(\tilde{x}) + \lambda_u\, \mathcal{L}_{unc}(\tilde{x}) + \lambda_s\, \mathcal{L}_{support}(\tilde{x}).
\]

### 5.1 Goal fit normalized by uncertainty

For a specified goal \(y^*\), v3 uses a dimensionless mismatch:

\[
\mathcal{L}_{goal} = \sum_t w_t \left(\frac{\mu_t(\tilde{x})-y^*_t}{\sigma_t(\tilde{x})}\right)^2.
\]

This discourages “overconfident” solutions and naturally downranks regions with high uncertainty.

### 5.2 Probability-of-hit ranking

After generating candidate solutions, v3 ranks them using a probability-of-hit within a tolerance band around each goal:

- Relative tolerance: `inv.tol_rel`
- Absolute tolerance: `inv.tol_abs`

The combined score `p_hit_all` is the product across specified goals.

### 5.3 Readability via clustering

Inverse solutions often contain many near-duplicates. If enabled (`inv.cluster_solutions=true`), v3 clusters the solution set (per categorical combo) and reports **representatives** to avoid overwhelming users.

---

## 6) Active learning (next experiments)

Active learning proposes a batch of recipes by scoring a sampled pool in coded space.

The acquisition combines:

- **multiobjective objective score** (`targets[].direction`, `targets[].weight`)
- **uncertainty** (prefer high \(\sigma\) regions)
- **novelty** (avoid collapsing into known regions)
- **information gain proxy** (favor epistemic over aleatoric)
- **diversity** (minimum distance constraint)

### 6.1 Sentinel monitoring points (drift detection)

If `acq.monitor_frac > 0`, each suggested batch includes “monitor” points:

- `monitor_repeat`: exact repeats of previously-run recipes
- `monitor_perturb`: small perturbations around repeat points

These are intended to estimate **repeatability error bars** and detect **tool drift**.

---

## 7) Safe online updates (v3)

Online updating is risky with tiny data: it is easy to overfit to a few new points. v3 provides a *safe-by-default* update policy:

1) **Quarantine**: rows with large z-score residuals under the current champion are separated (`update.quarantine_z`)
2) **Micro updates**: for very small batches (`update.micro_max_new_points`), optionally perform a fast **trend-only Bayesian update**
3) **Champion/challenger**: otherwise train a challenger and accept it only if:
   - old-data NLL does not degrade beyond `update.max_old_nll_increase_frac`
   - new-data NLL improves by at least `update.min_new_nll_improve`

This yields a conservative “do no harm” update strategy.

### 7.1 Publishable v3.1 novelty additions (implemented)

This repository includes several **new, composable methods** designed for
process modeling with **tiny data** and **extrapolation**. These can be framed
as publishable contributions once validated experimentally:

1) **DoE-informed hierarchical priors for the residual network**

   - We treat the residual network input weights as having Gaussian priors whose
     strength is modulated by DoE effect magnitudes.
   - Intuition: if DoE says a knob is strong, allow the residual net to use it;
     if DoE says it is weak/uncertain, shrink those input connections.
   - Code: `model.resid_prior_enabled`, `model.resid_prior_gamma_{a,b}`, and
     the regularizer `resid_prior_loss(...)`.

2) **DoE-structured regularization (alias / confounding aware constraints)**

   - For fractional designs, effect estimates can be aliased/confounded.
   - We optionally penalize residual-net Jacobians that violate the DoE alias
     structure inferred from the trend library.
   - Code: `model.lambda_alias` and `alias_aware_effect_matching_loss(...)`.

3) **Support-aware conformalized prediction intervals**

   - Normal intervals are often miscalibrated under tiny data and extrapolation.
   - We learn a *distance-conditioned* conformal scaling factor `q(d)` that
     inflates intervals as points move out-of-support.
   - Code: `calibration.enabled`, `calibration.method` (`holdout` or `cv`), and
     `calibration.support_bin_edges`.

4) **Multi-target transfer via a shared residual trunk warm-start**

   - When multiple properties are measured for the same experiments, we
     pretrain a *shared residual representation* across targets, then fine-tune
     per-target models.
   - This provides cross-property transfer without coupling targets at
     inference time.
   - Code: `model.multitask_pretrain_enabled` and
     `pretrain_shared_residual_trunk(...)`.

5) **Sentinel repeats + control-chart drift monitoring**

   - Active learning emits `candidate_type=monitor_*` recipes to periodically
     repeat/perturb known conditions.
   - Updates compute per-target z-scores and maintain a Shewhart + EWMA chart to
     detect tool drift.
   - Code: `drift.enabled`, `drift.monitor_col`, `drift.monitor_values`, and
     artifacts `drift_state.json` / `drift_report.json`.

---

## 8) Output column glossary (forward / inverse / suggestions)

For each target `t`:

- `t_mean`: predictive mean
- `t_ale_std`: aleatoric std (noise / repeatability)
- `t_epi_std`: epistemic std (model uncertainty)
- `t_extra_std`: extrapolation inflation term (v3)
- `t_std`: total predictive std (quadrature)
- `t_pi_lo`, `t_pi_hi`: predictive interval bounds (support-aware conformal if enabled)
- `t_pi_scale`: multiplier applied to `t_std` to form the interval
- `t_p05`, `t_p95`: backwards-compatible aliases for `t_pi_lo`/`t_pi_hi`

Support diagnostics:

- `support_d_scaled`: dimensionless distance to design support
- `support_status`: `in` | `edge` | `out`
- `support_has_unseen_cat`: 1 if any categorical level was unseen at training time

Inverse-specific:

- `p_hit_all`: combined probability-of-hit across specified goals
- `inverse_goal_chi2`: dimensionless mismatch \(\sum ((\mu-y^*)/\sigma)^2\)
- `cat_combo`: categorical assignment used for this row

Active learning specific:

- `acq_score`: acquisition score
- `pareto_rank`: multiobjective rank (lower is better)
- `candidate_type`: `proposal` | `monitor_repeat` | `monitor_perturb` (and `pool` when using `--dump-pool-only`)

---

## 9) Practical notes for extrapolation

PEO_NN v3 does **not** forbid extrapolation. It instead:

- makes extrapolation explicit (`support_status`)
- damps the residual network outside support
- inflates uncertainty to avoid false confidence

If you want the model to extrapolate *better*, the most reliable path is still experimental:

- add boundary points
- add a few exploratory points past the boundary
- use active learning + monitoring to expand support safely

