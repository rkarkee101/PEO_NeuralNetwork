# Process examples (PVD / CVD / Etch)

The `examples/` directory contains **synthetic** but process-inspired datasets and configs that mimic typical DOE use cases.

These examples are meant to:

- show how to structure your CSV (features + targets)
- show realistic bounded parameter ranges
- demonstrate multi-objective optimization (max/min targets)
- demonstrate active learning and inverse design

## A note on synthetic data

These datasets are generated from a process-inspired ground-truth function with:

- a polynomial DOE trend term (main/interaction/quadratic effects)
- a nonlinear residual
- heteroscedastic Student-t noise (outliers)

This is a controlled benchmark; it is not intended to be physically accurate.

## Quickstart example (already in repo)

```bash
peo_nn run \
  --data examples/quickstart/sample_data.csv \
  --config examples/quickstart/config_full.yaml \
  --out runs --name quickstart
```

---

## 1) Etching example

Files:

- `examples/etching/etching_data.csv`
- `examples/etching/config_full.yaml`
- `examples/etching/generate.py`

Train:

```bash
peo_nn run \
  --data examples/etching/etching_data.csv \
  --config examples/etching/config_full.yaml \
  --out runs --name etch
```

Forward prediction (use an input CSV that contains **only** feature columns):

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv("examples/etching/etching_data.csv")
targets = ["etch_rate_nm_min", "selectivity", "roughness_nm", "uniformity_pct"]
X = df.drop(columns=[c for c in targets if c in df.columns])
X.head(10).to_csv("etch_recipes.csv", index=False)
print("Wrote etch_recipes.csv")
PY

peo_nn predict --run-dir runs/<RUN_ID> --in etch_recipes.csv --out etch_pred.csv
```

Chat:

```bash
peo_nn chat --run-dir runs/<RUN_ID>
```

Inside chat, try:

```
etch_rate_nm_min=200
roughness_nm=1.5
inverse 10
suggest 8
exit
```

Safe update (demo):

```bash
# In the real lab: append newly measured rows.
# For this synthetic demo, just take a few rows as "new".
tail -n 6 examples/etching/etching_data.csv > etch_new_rows.csv
peo_nn update --run-dir runs/<RUN_ID> --new-data etch_new_rows.csv --out runs --name etch_iter2
```

---

## 2) CVD example

Files:

- `examples/cvd/cvd_data.csv`
- `examples/cvd/config_full.yaml`
- `examples/cvd/generate.py`

Train:

```bash
peo_nn run \
  --data examples/cvd/cvd_data.csv \
  --config examples/cvd/config_full.yaml \
  --out runs --name cvd
```

Inverse (example goals):

```bash
peo_nn inverse --run-dir runs/<RUN_ID> \
  --goals "thickness_nm=200,refractive_index=1.9" -n 12 --out cvd_inverse.csv
```

---

## 3) PVD example

Files:

- `examples/pvd/pvd_data.csv`
- `examples/pvd/config_full.yaml`
- `examples/pvd/generate.py`

Train:

```bash
peo_nn run \
  --data examples/pvd/pvd_data.csv \
  --config examples/pvd/config_full.yaml \
  --out runs --name pvd
```

Suggestions (active learning):

```bash
peo_nn suggest --run-dir runs/<RUN_ID> -k 16 --out pvd_suggestions.csv
```

---

## 4) Sol-gel example

Files:

- `examples/sol_gel/sol_gel_data.csv`
- `examples/sol_gel/config_full.yaml`
- `examples/sol_gel/generate.py`

Train:

```bash
peo_nn run \
  --data examples/sol_gel/sol_gel_data.csv \
  --config examples/sol_gel/config_full.yaml \
  --out runs --name sol_gel
```

Forward + inverse (example):

```bash
python - <<'PY'
import pandas as pd
df = pd.read_csv("examples/sol_gel/sol_gel_data.csv")
targets = ["transmittance_pct", "thickness_nm", "porosity_pct"]
X = df.drop(columns=[c for c in targets if c in df.columns])
X.head(10).to_csv("sol_gel_recipes.csv", index=False)
print("Wrote sol_gel_recipes.csv")
PY

peo_nn predict --run-dir runs/<RUN_ID> --in sol_gel_recipes.csv --out sol_gel_pred.csv

peo_nn inverse --run-dir runs/<RUN_ID> \
  --goals "transmittance_pct=92,porosity_pct=5" -n 12 --out sol_gel_inverse.csv
```

---

## 5) Active learning demo (synthetic loop)

`examples/active_learning_demo/al_loop.py` simulates an end-to-end active-learning loop on a synthetic ground truth:

```bash
python examples/active_learning_demo/al_loop.py --out-dir runs/al_demo
```

It will:

1) generate an initial DOE dataset
2) train PEO_NN
3) iterate: suggest → evaluate synthetic ground truth → update
