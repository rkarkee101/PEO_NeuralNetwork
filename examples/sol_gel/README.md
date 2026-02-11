# Sol-gel thin film example (synthetic)

This example is **synthetic** but process-inspired.

Targets:
- **transmittance_pct** (maximize)
- **thickness_nm** (maximize or treat as a constraint in inverse goals)
- **porosity_pct** (minimize)

It includes a categorical `solvent` knob to demo categorical handling.

## Generate data

```bash
python examples/sol_gel/generate.py --n 54 --out examples/sol_gel/sol_gel_data.csv
```

## Train

```bash
peo_nn run --data examples/sol_gel/sol_gel_data.csv \
  --config examples/sol_gel/config_full.yaml \
  --out runs --name sol_gel_demo
```

## Forward prediction

```bash
peo_nn predict --run-dir runs/sol_gel_demo_* --in recipes.csv --out preds.csv
```

## Suggest next experiments

```bash
peo_nn suggest --run-dir runs/sol_gel_demo_* -k 12 --out suggestions.csv
```

## Inverse design (example)

Try to hit a low porosity and a target transmittance:

```bash
peo_nn inverse --run-dir runs/sol_gel_demo_* \
  --goals "transmittance_pct=90,porosity_pct=10" \
  -n 12 --out inverse_candidates.csv
```
