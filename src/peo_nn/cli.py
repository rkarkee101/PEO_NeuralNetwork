from __future__ import annotations

from pathlib import Path
from typing import Dict
import typer
from rich.console import Console

from .pipeline import run_training, load_run, update_run
from .active_learning.acquisition import propose_candidates
from .inverse.gradient import gradient_inverse
from .rag.store import load_index, build_run_docs, build_index, save_index

app = typer.Typer(add_completion=False, help="PEO_NN v3 CLI")
console = Console()


def _parse_goals(s: str) -> Dict[str, float]:
    goals: Dict[str, float] = {}
    if not s:
        return goals
    parts = [p.strip() for p in s.replace(";", ",").split(",") if p.strip()]
    for p in parts:
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        goals[k.strip()] = float(v.strip())
    return goals


@app.command()
def run(
    data: str = typer.Option(..., "--data", help="CSV file containing features + targets"),
    config: str = typer.Option(..., "--config", help="YAML config file"),
    out: str = typer.Option("runs", "--out", help="Output directory"),
    name: str = typer.Option("run", "--name", help="Run name suffix"),
):
    run_dir = run_training(data_csv=data, config_yaml=config, out_dir=out, name=name)
    console.print(f"[green]Saved run:[/green] {run_dir}")


@app.command()
def update(
    run_dir: str = typer.Option(..., "--run-dir", help="Existing run directory"),
    new_data: str = typer.Option(..., "--new-data", help="New CSV rows to append"),
    out: str = typer.Option("runs", "--out", help="Output directory"),
    name: str = typer.Option("update", "--name", help="Run name suffix"),
):
    new_run = update_run(run_dir=run_dir, new_data_csv=new_data, out_dir=out, name=name)
    console.print(f"[green]Saved updated run:[/green] {new_run}")


@app.command()
def suggest(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory"),
    k: int = typer.Option(200, "-k", help="Number of suggestions to return"),
    pool_size: int = typer.Option(5000, "--pool-size", help="Candidate pool size"),
    dump_pool_only: bool = typer.Option(False, "--dump-pool-only", help="Only dump scored pool (no selection)"),
    out: str = typer.Option("suggestions.csv", "--out", help="Output CSV"),
    compact: bool = typer.Option(False, "--compact", help="Write a reduced set of columns (readability)"),
):
    ens = load_run(run_dir)
    df_train = __import__("pandas").read_csv(Path(run_dir) / "train_data.csv")
    cand = propose_candidates(ens, df_train, ens.cfg, k=k, pool_size=pool_size, dump_pool_only=dump_pool_only)
    if compact:
        base_cols = [c for c in (ens.num_cols + ens.cat_cols) if c in cand.columns]
        extra = ["candidate_type", "acq_score", "pareto_rank", "support_d_scaled", "support_status", "support_has_unseen_cat"]
        cols = base_cols + [c for c in extra if c in cand.columns]
        for tgt in ens.target_cols:
            for suf in ["_mean", "_std", "_pi_lo", "_pi_hi"]:
                c = f"{tgt}{suf}"
                if c in cand.columns:
                    cols.append(c)
        # De-dup while preserving order
        seen = set()
        cols2 = []
        for c in cols:
            if c not in seen:
                seen.add(c)
                cols2.append(c)
        cand = cand[cols2]

    cand.to_csv(out, index=False)
    console.print(f"[green]Wrote:[/green] {out}")
    console.print(cand.head(min(10, len(cand))).to_string(index=False))


@app.command()
def predict(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory"),
    inp: str = typer.Option(..., "--in", help="Input CSV with feature columns"),
    out: str = typer.Option("predictions.csv", "--out", help="Output CSV with appended predictions"),
    interval: float = typer.Option(0.95, "--interval", help="Prediction interval (e.g., 0.95). Set <=0 to skip."),
    compact: bool = typer.Option(False, "--compact", help="Write a reduced set of columns (readability)"),
):
    """Forward prediction (CSV in -> CSV out).

    The output includes per-target mean, uncertainty decomposition (ale/epi/extra),
    total std, and support diagnostics (support_d_scaled, support_status).

    Notes
    - Default interval bounds are included as <target>_pi_lo/<target>_pi_hi.
      (<target>_p05/<target>_p95 are kept as backwards-compatible aliases.)
    - If calibration is enabled in the run config, the default interval uses a
      support-aware conformal scaling; otherwise it falls back to a normal approximation.
    - If --interval is provided and differs from the run's default interval,
      additional bounds are added as <target>_lo_<interval>/<target>_hi_<interval>
      using a normal approximation.
    """

    ens = load_run(run_dir)
    df = __import__("pandas").read_csv(inp)

    # Ensure categoricals are strings
    for c in ens.cat_cols:
        if c in df.columns:
            df[c] = df[c].astype(str)

    pred = ens.predict_df(df)

    default_interval = 0.95
    if getattr(ens, "cfg", None) is not None and getattr(ens.cfg, "calibration", None) is not None:
        try:
            default_interval = float(getattr(ens.cfg.calibration, "interval", 0.95))
        except Exception:
            default_interval = 0.95

    if interval and interval > 0 and abs(interval - default_interval) > 1e-9:
        from scipy.stats import norm

        z = float(norm.ppf(0.5 + float(interval) / 2.0))
        for tgt in ens.target_cols:
            mu = pred[f"{tgt}_mean"].to_numpy(dtype=float)
            sd = pred[f"{tgt}_std"].to_numpy(dtype=float)
            pred[f"{tgt}_lo_{interval:.2f}"] = mu - z * sd
            pred[f"{tgt}_hi_{interval:.2f}"] = mu + z * sd

    if compact:
        base_cols = [c for c in df.columns if c in pred.columns]
        extra = ["support_d_scaled", "support_status", "support_has_unseen_cat"]
        cols = base_cols + [c for c in extra if c in pred.columns]
        for tgt in ens.target_cols:
            for suf in ["_mean", "_std", "_pi_lo", "_pi_hi"]:
                c = f"{tgt}{suf}"
                if c in pred.columns:
                    cols.append(c)
        seen = set()
        cols2 = []
        for c in cols:
            if c not in seen:
                seen.add(c)
                cols2.append(c)
        pred = pred[cols2]

    pred.to_csv(out, index=False)
    console.print(f"[green]Wrote:[/green] {out}")
    console.print(pred.head(min(10, len(pred))).to_string(index=False))


@app.command()
def inverse(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory"),
    goals: str = typer.Option("", "--goals", help="Comma-separated target goals like 'thickness_nm=12,resistance_ohm=60'"),
    n: int = typer.Option(8, "-n", help="Number of solutions"),
    out: str = typer.Option("inverse.csv", "--out", help="Output CSV"),
    compact: bool = typer.Option(False, "--compact", help="Write a reduced set of columns (readability)"),
):
    ens = load_run(run_dir)
    g = _parse_goals(goals)
    sol = gradient_inverse(ens, ens.cfg, g, n_solutions=n, random_state=int(ens.cfg.train.seed))
    if compact:
        base_cols = [c for c in (ens.num_cols + ens.cat_cols) if c in sol.columns]
        extra = [
            "cat_combo",
            "p_hit_all",
            "inverse_goal_chi2",
            "support_d_scaled",
            "support_status",
            "support_has_unseen_cat",
        ]
        cols = base_cols + [c for c in extra if c in sol.columns]
        for tgt in ens.target_cols:
            for suf in ["_mean", "_std", "_pi_lo", "_pi_hi"]:
                c = f"{tgt}{suf}"
                if c in sol.columns:
                    cols.append(c)
        seen = set()
        cols2 = []
        for c in cols:
            if c not in seen:
                seen.add(c)
                cols2.append(c)
        sol = sol[cols2]

    sol.to_csv(out, index=False)
    console.print(f"[green]Wrote:[/green] {out}")
    console.print(sol.head(min(10, len(sol))).to_string(index=False))


@app.command()
def rag(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory"),
    query: str = typer.Option(..., "--query", help="Search query"),
    k: int = typer.Option(5, "-k", help="Top-k results"),
):
    idx_path = Path(run_dir) / "rag_index.joblib"
    if idx_path.exists():
        index = load_index(idx_path)
    else:
        docs = build_run_docs(run_dir)
        index = build_index(docs)
        # persist for future interactive sessions
        try:
            save_index(idx_path, index)
        except Exception:
            pass
    hits = index.query(query, top_k=k)
    if not hits:
        console.print("[yellow]No hits.[/yellow]")
        raise typer.Exit(code=0)
    for doc, score in hits:
        console.print(f"[bold]{doc.title}[/bold]  score={score:.3f}")
        # show a short snippet
        text = doc.text.strip().replace("\n", " ")
        console.print(text[:400] + ("..." if len(text) > 400 else ""))
        console.print("-" * 60)


@app.command()
def rag_build(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory"),
):
    """(Re)build and persist the retrieval index for a run directory."""
    idx_path = Path(run_dir) / "rag_index.joblib"
    docs = build_run_docs(run_dir)
    index = build_index(docs)
    save_index(idx_path, index)
    console.print(f"[green]Wrote:[/green] {idx_path}")


@app.command()
def chat(
    run_dir: str = typer.Option(..., "--run-dir", help="Run directory"),
):
    ens = load_run(run_dir)
    df_train = __import__("pandas").read_csv(Path(run_dir) / "train_data.csv")
    idx_path = Path(run_dir) / "rag_index.joblib"
    index = None
    if idx_path.exists():
        try:
            index = load_index(idx_path)
        except Exception:
            index = None

    console.print("[bold]PEO_NN v3.1 chat[/bold] (type 'help' for commands)")
    goals: Dict[str, float] = {}
    while True:
        try:
            line = input("peo_nn> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line in {"exit", "quit"}:
            break
        if line == "help":
            console.print("Commands:")
            console.print("  <target>=<value>          set goal (e.g. thickness_nm=12)")
            console.print("  goals                     show goals")
            console.print("  suggest <k>               propose k candidates")
            console.print("  inverse <n>               gradient inverse design for current goals")
            console.print("  search <query>            retrieve run docs (RAG)")
            console.print("  exit                      quit")
            continue
        if line == "goals":
            console.print(goals)
            continue
        if line.startswith("suggest"):
            parts = line.split(maxsplit=1)
            k = int(parts[1]) if len(parts) > 1 else 8
            cand = propose_candidates(ens, df_train, ens.cfg, k=k, pool_size=ens.cfg.acq.pool_size)
            console.print(cand.to_string(index=False))
            continue
        if line.startswith("inverse"):
            parts = line.split(maxsplit=1)
            n = int(parts[1]) if len(parts) > 1 else 8
            sol = gradient_inverse(ens, ens.cfg, goals, n_solutions=n, random_state=int(ens.cfg.train.seed))
            console.print(sol.to_string(index=False))
            continue
        if line.startswith("search"):
            q = line[len("search"):].strip()
            if not q:
                console.print("[yellow]Provide a query.[/yellow]")
                continue
            if index is None:
                docs = build_run_docs(run_dir)
                index = build_index(docs)
                try:
                    save_index(idx_path, index)
                except Exception:
                    pass
            hits = index.query(q, top_k=5)
            if not hits:
                console.print("[yellow]No hits.[/yellow]")
                continue
            for doc, score in hits:
                console.print(f"[bold]{doc.title}[/bold]  score={score:.3f}")
                text = doc.text.strip().replace("\n", " ")
                console.print(text[:250] + ("..." if len(text) > 250 else ""))
                console.print("-" * 40)
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                goals[k.strip()] = float(v.strip())
                console.print(f"Set {k.strip()}={goals[k.strip()]}")
            except ValueError:
                console.print("[red]Could not parse number.[/red]")
            continue
        console.print("[red]Unrecognized command.[/red]")


if __name__ == "__main__":
    app()
