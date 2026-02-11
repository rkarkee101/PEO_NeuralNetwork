# Active learning demo (synthetic)

This demo simulates a full active-learning loop using the **etching** synthetic problem:

- start with a small initial DOE
- train `PEO_NN`
- propose a batch with `suggest`
- evaluate those points with a synthetic ground truth
- `update` the run
- repeat

## Run the demo loop

From repo root:

```bash
python examples/active_learning_demo/al_loop.py \
  --config examples/etching/config_full.yaml \
  --out runs_al_demo \
  --iterations 3 \
  --init-n 24 \
  --batch 8
```

At the end, it prints the latest run directory. You can then:

```bash
peo_nn chat --run-dir runs_al_demo/<LATEST_RUN_DIR>
```

