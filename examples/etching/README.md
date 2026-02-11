# Plasma etching example (synthetic)

This example is **synthetic** but process-inspired. It is meant to demonstrate:

- bounded recipe inputs
- a categorical chemistry knob
- 4 correlated targets
- Student-t likelihood (robust on small DOE)
- active learning and inverse design

## 1) Generate data

```bash
python examples/etching/generate.py --n 48 --out examples/etching/etching_data.csv
```

## 2) Train

```bash
peo_nn run \
  --data examples/etching/etching_data.csv \
  --config examples/etching/config_full.yaml \
  --out runs --name etch_demo
```

## 3) Suggest next experiments (active learning)

```bash
peo_nn suggest --run-dir runs/<RUN_ID> -k 8 --out suggestions.csv
```

The output CSV contains the suggested input settings plus predicted targets and uncertainty decomposition.

## 4) Update with new measurements

Create a CSV (`new_data.csv`) with the **same columns** as the original dataset (features + targets), then:

```bash
peo_nn update \
  --run-dir runs/<RUN_ID> \
  --new-data new_data.csv \
  --out runs --name etch_demo_update
```

## 5) Inverse design

```bash
peo_nn inverse \
  --run-dir runs/<RUN_ID> \
  --goals "etch_rate_nm_min=520,selectivity=7.0,roughness_nm=1.2" \
  -n 10 --out inverse_solutions.csv
```

Or interactively:

```bash
peo_nn chat --run-dir runs/<RUN_ID>
```
