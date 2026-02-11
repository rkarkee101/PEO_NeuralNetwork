# Chat guide (peo_nn chat)

`peo_nn chat` is a lightweight interactive loop for a **trained run**. It lets you:

- set target goals (e.g., `thickness_nm=12`)
- run **inverse design** (`inverse <n>`) for the current goals
- run **active learning suggestions** (`suggest <k>`) to propose next experiments
- run retrieval over run artifacts (`search <query>`) via a small local RAG index

## Start chat

```bash
peo_nn chat --run-dir runs/<RUN_ID>
```

You should see:

```text
PEO_NN v3.1 chat (type 'help' for commands)
peo_nn>
```

## Help

Type:

```text
help
```

You will see the supported commands:

- `<target>=<value>`
- `goals`
- `suggest <k>`
- `inverse <n>`
- `search <query>`
- `exit`

## Setting goals

Set one or more target goals:

```text
thickness_nm=120
roughness_nm=0.8
```

Show the current goals:

```text
goals
```

## Inverse design (recipes for goals)

Run inverse design for the current goals:

```text
inverse 10
```

This returns up to `n` diverse solutions inside bounds.

Notes:

- If your requested goal is far outside the observed target range in the training data, the inverse is extrapolating and will typically return boundary solutions. In that case, use **active learning** to expand coverage.
- Categorical variables are handled by enumeration of category combinations (Option A). Numeric variables are optimized by gradient-based search.

## Active learning suggestions (next experiments)

Ask for `k` next-experiment proposals:

```text
suggest 8
```

These suggestions are driven by the acquisition configuration in your YAML (objective direction, uncertainty weight, novelty weight, info-gain weight, pool size, etc.).

## Search (local RAG)

Search retrieves run artifacts (config, DoE effects table, bounds/coder summary, etc.).

```text
search monotonic
search DOE
search student-t
```

The first search will build a local index from run artifacts (saved as `rag_index.joblib` in the run directory).

If you add new notes/markdown files into the run directory and want to refresh retrieval, run:

```bash
peo_nn rag_build --run-dir runs/<RUN_ID>
```

## Exit

```text
exit
```
