# Active learning guide

PEO_NN supports an iterative loop:

1. Train on an initial DOE dataset
2. Suggest a batch of new experiments
3. Run those experiments in the lab/tool
4. Append the new rows to your dataset
5. Update/retrain the run
6. Repeat

The key commands are `peo_nn suggest` and `peo_nn update`.

---

## 1) Train an initial model

```bash
peo_nn run \
  --data ...
```

This produces a run directory `runs/<RUN_ID>`.

## 2) Suggest new experiments

### Propose k candidates (selected batch)

```bash
peo_nn suggest --run-dir runs/<RUN_ID> -k 16 --out suggestions.csv
```

The output CSV includes the proposed recipe parameters (decoded in physical units) plus predicted means/stds for each target.

### Dump the full scored candidate pool

This is useful for debugging and paper figures:

```bash
peo_nn suggest --run-dir runs/<RUN_ID> --pool-size 5000 --dump-pool-only --out pool_scored.csv
```

This writes *all* sampled candidates along with:

- per-target `*_mean`, `*_std`, `*_ale_std`, `*_epi_std`, `*_extra_std`
- global support diagnostics (`support_d_scaled`, `support_status`)
- Pareto rank
- novelty/diversity scores
- acquisition score

If monitoring is enabled (`acq.monitor_frac > 0`), you will also see:

- `candidate_type = monitor_repeat` (exact repeats of prior recipes)
- `candidate_type = monitor_perturb` (small perturbations around repeats)

These are intended for **drift detection**: if repeats shift beyond expected error bars, the tool/lab may be drifting.

## 3) Run the experiments

Run the suggested recipes in your tool/lab. Measure the targets. Create a CSV `new_data.csv` containing **the same columns** as the original training dataset (features + targets).

Recommended: keep the same column order, but PEO_NN matches by column name.

## 4) Update the run with new data

```bash
peo_nn update \
  --run-dir runs/<RUN_ID> \
  --new-data new_data.csv \
  --out runs \
  --name demo_iter2
```

This creates a new run directory (a new version) and updates models using the concatenated dataset.

In v3, `peo_nn update` is **safe-by-default**:

1) **Outlier quarantine**: new rows with extreme z-scores are placed into `quarantine_new_data.csv`
2) **Trend-only update for tiny batches** (optional): for 1–3 new points, the trend coefficients can be updated without re-training the residual network
3) Otherwise, a **champion/challenger** test decides whether to accept a full retrain

See `update_report.json` and `new_data_zscores.csv` in the new run directory.

## 5) Iterate

Repeat steps 2–4.

---

## Practical tips

### A) Keep bounds stable

PEO_NN uses min/max bounds from the training data for coded scaling. If you plan to expand beyond the initial DOE box, make that explicit:

- include a few boundary points in the initial DOE
- or start with wider bounds in the initial dataset

### B) Watch for infeasible goal requests

If you ask for targets far outside observed values, inverse design will return boundary solutions. The correct response is to run active learning to explore toward that region.

### C) Batch size

For small DOEs, batch sizes of 4–16 are typical. For each iteration, you get more benefit from *diverse* points than from many near-duplicates.

### D) Objective direction

Your YAML config sets target directions:

- `max` for etch rate, thickness, uniformity
- `min` for roughness, resistivity, stress magnitude

### E) Student-t likelihood

By default, PEO_NN trains with Student-t likelihood (robust for small DOE/outliers). The degrees-of-freedom (df) is tuned by autotune. You can switch to Gaussian:

```yaml
model:
  likelihood: gaussian
```
