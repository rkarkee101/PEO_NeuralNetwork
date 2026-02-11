# CVD example (synthetic)

This example is **synthetic** but process-inspired.

Targets:
- **thickness_nm** (maximize)
- **refractive_index** (maximize)
- **stress_abs_MPa** (minimize)

It also includes a categorical `precursor` knob to demo categorical handling.

## Generate data

```bash
python examples/cvd/generate.py --n 60 --out examples/cvd/cvd_data.csv
```

## Train

```bash
peo_nn run --data examples/cvd/cvd_data.csv \
  --config examples/cvd/config_full.yaml \
  --out runs --name cvd_demo
```

## Suggest next experiments

```bash
peo_nn suggest --run-dir runs/cvd_demo_* -k 12 --out suggestions.csv
```

## Inverse design (hit a thickness + good index)

```bash
peo_nn inverse --run-dir runs/cvd_demo_* \
  --goals "thickness_nm=1200,refractive_index=1.46" \
  -n 10 --out inverse_solutions.csv
```
