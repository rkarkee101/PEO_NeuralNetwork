# Getting started (PEO_NN v3)

PEO_NN is a small-data surrogate modeling workflow for process engineering. It supports:

- **Forward prediction with uncertainty** (mean + uncertainty decomposition)
- **Inverse design** (recipes for desired target values)
- **Active learning** (next-experiment suggestions)
- **Safe online updates** (append new experiments with quarantine + accept/reject tests)
- **RAG-assisted chat** over run artifacts

---

## 1) Install

From the repo root:

```bash
python -m venv .venv
source .venv/bin/activate

pip install -U pip
pip install -e .
```

Optional extras:

```bash
pip install -e ".[tune]"    # Optuna hyperparameter tuning
pip install -e ".[viz]"     # matplotlib plotting helpers
```

---

## 2) Train on the bundled quickstart

```bash
peo_nn run \
  --data examples/quickstart/sample_data.csv \
  --config examples/quickstart/config_full.yaml \
  --out runs --name demo
```

This creates a timestamped run directory under `runs/`.

---

## 3) Forward prediction (CSV in -> CSV out)

Prepare a CSV that contains **feature columns only** (targets can be present; they will be ignored).

```bash
peo_nn predict --run-dir runs/<RUN_ID> --in recipes.csv --out preds.csv
```

If you prefer a smaller output (fewer columns), add:

```bash
peo_nn predict --run-dir runs/<RUN_ID> --in recipes.csv --out preds.csv --compact
```

Each target produces:

- `<target>_mean`
- `<target>_std` (total)
- `<target>_ale_std`, `<target>_epi_std`, `<target>_extra_std`
- `<target>_pi_lo`, `<target>_pi_hi` (prediction interval; support-aware conformal if enabled)
- `<target>_p05`, `<target>_p95` (backwards-compatible aliases)

And global support diagnostics:

- `support_d_scaled` and `support_status` (`in`, `edge`, `out`)

---

## 4) Inverse design (targets -> recipes)

```bash
peo_nn inverse \
  --run-dir runs/<RUN_ID> \
  --goals "thickness_nm=12,resistance_ohm=60" \
  -n 10 --out inverse.csv
```

You can also write a reduced set of columns:

```bash
peo_nn inverse --run-dir runs/<RUN_ID> --goals "thickness_nm=12" -n 10 --out inverse.csv --compact
```

The inverse solver reports forward predictions + uncertainty, plus ranking columns like:

- `p_hit_all` (probability-of-hit across all specified goals)
- `inverse_goal_chi2` (dimensionless goal mismatch)

---

## 5) Active learning suggestions

```bash
peo_nn suggest --run-dir runs/<RUN_ID> -k 16 --out suggestions.csv
```

Reduced output:

```bash
peo_nn suggest --run-dir runs/<RUN_ID> -k 16 --out suggestions.csv --compact
```

If monitoring is enabled (see `acq.monitor_frac`), the output may include:

- `candidate_type = monitor_repeat` (sentinel repeats)
- `candidate_type = monitor_perturb` (near-sentinel perturbations)

---

## 6) Safe updates after new experiments

After running suggested experiments and measuring targets, append them via:

```bash
peo_nn update --run-dir runs/<RUN_ID> --new-data new_rows.csv --out runs --name iter2
```

The update pipeline:

1) **Quarantines outliers** based on champion z-scores (`update.quarantine_z`)
2) Chooses **trend-only** update for tiny batches (optional)
3) Otherwise trains a **challenger** and runs accept/reject tests:
   - do not degrade old-data NLL beyond a tolerance
   - improve new-data NLL by at least a threshold

Artifacts are written to the new run directory:

- `update_report.json`
- `new_data_zscores.csv`
- `pending_new_data.csv` and/or `quarantine_new_data.csv` (if applicable)

---

## 7) What gets created in a run directory

Typical contents:

- `metadata.json` (config + schema + support calibration)
- `coder.json` (numeric coding) + categorical levels
- `schema.json` (feature/target column listing)
- `train_data.csv`
- `support_X_num.npy` (coded numeric support points)
- `targets/`:
  - `doe_<target>.json` (DoE analysis summary)
  - `trend_<target>.json` (trend basis spec)
- `models/<target>/member_<i>.pt` (ensemble members)
- `rag_index.joblib` (optional; used by `peo_nn rag` / `peo_nn chat`)

---

## Next docs

- Chat & RAG: `docs/CHAT_GUIDE.md`
- Active learning: `docs/ACTIVE_LEARNING_GUIDE.md`
- Config schema: `docs/CONFIG_REFERENCE.md`
- Process templates: `docs/PROCESS_EXAMPLES.md`
- Theory (v3): `docs/V3_THEORY.md`
