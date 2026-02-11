# PVD / sputter example (synthetic)

This example is **synthetic** but process-inspired.

Targets:
- **thickness_nm** (maximize)
- **resistivity_uohm_cm** (minimize)
- **stress_abs_MPa** (minimize)

It includes a categorical `material` knob to demo categorical handling.

## Generate data

```bash
python examples/pvd/generate.py --n 56 --out examples/pvd/pvd_data.csv
```

## Train

```bash
peo_nn run --data examples/pvd/pvd_data.csv \
  --config examples/pvd/config_full.yaml \
  --out runs --name pvd_demo
```

## Suggest the next experiments

```bash
peo_nn suggest --run-dir runs/pvd_demo_* -k 12 --out suggestions.csv
```

## Inverse design

```bash
peo_nn inverse --run-dir runs/pvd_demo_* --goals "thickness_nm=250,resistivity_uohm_cm=35" -n 20 --out inverse_candidates.csv
```
