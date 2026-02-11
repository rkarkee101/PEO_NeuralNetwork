# PEO_NN v3.2 — DoE-informed surrogate + inverse design + active learning (small-data)

PEO_NN is a workflow for **small-data process modeling** (often **5–50 experiments**) that merges:

- **DoE/RSM structure** (interpretable main effects/interactions/quadratics)
- **Trend + residual neural surrogate** (flexibility without losing interpretability)
- **Calibrated uncertainty** (ensembles + support-aware conformal prediction intervals)
- **Inverse recipe design** (targets → process parameters)
- **Active learning** (next-experiment suggestions) + **sentinel repeats** for drift
- **Safe online updates** (champion–challenger acceptance + outlier quarantine)
- **Retrieval-only RAG “chat”** over run artifacts (**no LLM required**)

> If you are operating in a CPU-only environment, PEO_NN runs fine on CPU.

---

## Table of contents

- [Installation (Conda)](#installation-conda)
- [Quickstart](#quickstart)
- [Core CLI commands](#core-cli-commands)
- [Outputs: what you get](#outputs-what-you-get)
- [Configuration guide](#configuration-guide)
- [Examples](#examples)
- [Docs](#docs)

---

## Installation (Conda)

PEO_NN supports **Windows** and **Linux** (and macOS). Python **3.11** is recommended.

### 1) Create and activate a conda env

#### Windows (PowerShell)
```powershell
conda create -n peo_nn python=3.11 -y
conda activate peo_nn
```

#### Linux/macOS (bash)
```bash
conda create -n peo_nn python=3.11 -y
conda activate peo_nn
```

### 2) Install PyTorch (CPU or GPU)

#### Option A — CPU-only (recommended for CPU machines)
```bash
conda install -y -c pytorch -c conda-forge pytorch cpuonly
```

#### Option B — GPU (NVIDIA)
You need a compatible NVIDIA driver. Install the CUDA runtime build via conda:

```bash
# Example: CUDA 12.1 runtime build
conda install -y -c pytorch -c nvidia pytorch pytorch-cuda=12.1
```

If you are unsure which CUDA runtime to pick, use the official PyTorch installer selector.

### 3) Install PEO_NN

From the project folder:

```bash
pip install -e .
```

Optional extras:

- hyperparameter tuning (Optuna):
  ```bash
  pip install -e ".[tune]"
  ```
- plotting utilities (matplotlib):
  ```bash
  pip install -e ".[viz]"
  ```

### 4) Verify
```bash
peo_nn --help
python -c "import torch; print('torch', torch.__version__, 'cuda?', torch.cuda.is_available())"
```

### (Optional) Environment YAMLs
This repo includes:

- `environment-cpu.yml`
- `environment-gpu.yml`

You can install via:
```bash
conda env create -f environment-cpu.yml
conda activate peo_nn
pip install -e .
```

---

## Quickstart

### Train

#### Linux/macOS
```bash
peo_nn run --data examples/quickstart/sample_data.csv \
           --config examples/quickstart/config_full.yaml \
           --out runs --name demo
```

#### Windows PowerShell
```powershell
peo_nn run --data examples/quickstart/sample_data.csv `
           --config examples/quickstart/config_full.yaml `
           --out runs --name demo
```

This creates a run directory:

```
runs/<RUN_ID>_demo/
  schema.json
  metadata.json
  train_data.csv
  members/...
  conformal.json          (if calibration.enabled)
  drift_state.json        (if drift.enabled)
  rag_index.joblib
  glossary.md
```

### Retrieval-only “chat” (no LLM)
```bash
peo_nn chat --run-dir "runs/<RUN_ID>_demo"
```

### Predict (CSV in → CSV out)
```bash
peo_nn predict --run-dir "runs/<RUN_ID>_demo" --in recipes.csv --out preds.csv
```

---

## Core CLI commands

### 1) Train a model (`peo_nn run`)
```bash
peo_nn run --data <data.csv> --config <config.yaml> --out runs --name myrun
```

### 2) Predict (`peo_nn predict`)
```bash
peo_nn predict --run-dir runs/<RUN_ID> --in recipes.csv --out preds.csv
```

Useful option:
- `--compact` outputs only the most important columns (inputs + mean/std/PI + support)

```bash
peo_nn predict --run-dir runs/<RUN_ID> --in recipes.csv --out preds.csv --compact
```

### 3) Active learning suggestions (`peo_nn suggest`)
```bash
peo_nn suggest --run-dir runs/<RUN_ID> -k 16 --out suggestions.csv
```

Notes:
- Suggestions include a mix of **proposal** points and (optionally) **monitor/sentinel** repeats/perturbations.

### 4) Inverse design (`peo_nn inverse`)
```bash
peo_nn inverse --run-dir runs/<RUN_ID> --goals "thickness_nm=12,resistance_ohm=60" -n 10 --out inverse.csv
```

### 5) Safe model update with new experiments (`peo_nn update`)
After you execute suggested experiments and obtain new measured rows:

```bash
peo_nn update --run-dir runs/<RUN_ID> --new-data new_rows.csv --out runs --name update1
```

Update behavior (controlled by `update.mode`):
- `trend_only`: updates only the DoE trend posterior (fast + safest for 1–3 rows)
- `full`: trains a challenger model (old+new) and accepts only if it does not regress
- `auto` (default): uses `trend_only` for tiny batches and `full` otherwise

### 6) Retrieval-only RAG search (`peo_nn rag`)
```bash
peo_nn rag --run-dir runs/<RUN_ID> --query "conformal" -k 5
```

---

## Outputs: what you get

### Forward prediction outputs (per target `t`)
PEO_NN writes:

- `t_mean`: predicted mean
- `t_ale_std`: aleatoric std (noise / repeatability)
- `t_epi_std`: epistemic std (ensemble disagreement + trend posterior variance)
- `t_extra_std`: extrapolation inflation (distance-to-support)
- `t_std`: total predictive std
- `t_pi_lo`, `t_pi_hi`: calibrated prediction interval bounds
- `t_pi_scale`: conformal scaling factor applied to std

### Support / extrapolation diagnostics
- `support_d_scaled`: scaled kNN/leverage support distance (≈1 in support; >2 out-of-support)
- `support_status`: `in | edge | out`
- `support_has_unseen_cat`: indicates unseen categorical levels mapped to `__UNK__`

Practical interpretation:
- If you query far outside training (e.g., training has transmittance 80–95% but you request 50%), PEO_NN still predicts, but:
  - `support_status` tends toward `out`
  - `t_extra_std` increases
  - conformal intervals widen

---

## Configuration guide

### Do docs explain config files and tuning knobs?
**Yes.** Start here:

- `docs/CONFIG_REFERENCE.md` — **full key-by-key reference** with recommended ranges and “low vs high” interpretations
- `docs/GETTING_STARTED.md` — quick workflows + common pitfalls
- `docs/V3_THEORY.md` — full theory/methods
- `docs/ACTIVE_LEARNING_GUIDE.md` — AL + sentinel repeats
- `docs/PROCESS_EXAMPLES.md` — PVD/CVD/Etch/Sol-gel walkthroughs

### Fine-tuning / continuing learning
PEO_NN’s supported and recommended form of “fine-tuning” is via **safe updates**:

- For 1–3 new experiments: `update.mode: trend_only` (fast, low-risk)
- For larger batches: `update.mode: full` (champion–challenger retrain + accept/reject)

This avoids brittle weight warm-starting that often destabilizes tiny-data runs.

### Auto hyperparameter tuning
To enable tuning:

1) install Optuna extra
```bash
pip install -e ".[tune]"
```

2) set in YAML
```yaml
tune:
  enabled: true
  n_trials: 25
  cv_folds: 3
  tune_student_t_df: true
  df_min: 2.2
  df_max: 60.0
```

Tuning uses CV and includes an overfit-gap penalty for small data.

### Overfit protections (what to turn up/down)
Key knobs (see docs for details):

- `model.likelihood: student_t` + `student_t_df` (robust small-n)
- `model.lambda_prior`, `model.lambda_grad`, `model.lambda_alias` (DoE anchoring)
- `model.resid_prior_enabled` + `model.lambda_resid_prior` (hierarchical shrinkage)
- `model.dropout`, `train.weight_decay`, `train.early_stop_patience`
- `support.*` (extrapolation gating + variance inflation)
- `calibration.method: cv` (publication default) for calibrated prediction intervals

---

## Examples

Process-inspired examples are included:

- `examples/quickstart/`
- `examples/pvd/`
- `examples/cvd/`
- `examples/etching/`
- `examples/sol_gel/`

Each contains:
- a synthetic dataset CSV
- `config_full.yaml`
- a short README

---

## Docs

- `docs/GETTING_STARTED.md`
- `docs/CONFIG_REFERENCE.md`
- `docs/V3_THEORY.md`
- `docs/PUBLISHABLE_NOVELTY.md`
- `docs/ACTIVE_LEARNING_GUIDE.md`
- `docs/PROCESS_EXAMPLES.md`
- `docs/CHAT_GUIDE.md`

---

## License

MIT
