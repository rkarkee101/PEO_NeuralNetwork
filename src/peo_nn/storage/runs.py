from __future__ import annotations

"""Run-directory layout and IO helpers.

This module is a lightweight convenience wrapper around the v2 run directory
layout produced by :func:`peo_nn.pipeline.run_training`.

The canonical artifact writer/reader remains:

* :meth:`peo_nn.nn.ensemble.ForwardEnsemble.to_run_dir`
* :meth:`peo_nn.nn.ensemble.ForwardEnsemble.from_run_dir`

But users coming from v1 often expect a dedicated "storage" namespace.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..utils import load_json
from ..nn.ensemble import ForwardEnsemble


def ensure_dir(p: str | Path) -> Path:
    """Create directory *p* (including parents) if needed and return as Path."""

    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(frozen=True)
class RunPaths:
    """Typed view of a PEO_NN run directory.

    This is intentionally small and conservative: only paths that exist in the
    shipped v2 layout are included.
    """

    run_dir: Path

    @property
    def metadata_json(self) -> Path:
        return self.run_dir / "metadata.json"

    @property
    def coder_json(self) -> Path:
        return self.run_dir / "coder.json"

    @property
    def schema_json(self) -> Path:
        return self.run_dir / "schema.json"

    @property
    def train_csv(self) -> Path:
        return self.run_dir / "train_data.csv"

    @property
    def models_dir(self) -> Path:
        return self.run_dir / "models"

    @property
    def targets_dir(self) -> Path:
        return self.run_dir / "targets"

    @property
    def rag_index(self) -> Path:
        return self.run_dir / "rag_index.joblib"


def list_runs(root: str | Path, *, pattern: str = "*") -> List[Path]:
    """Return run directories under *root*.

    Runs are directories containing a ``metadata.json`` file.
    """

    root = Path(root)
    if not root.exists():
        return []
    runs = []
    for p in sorted(root.glob(pattern)):
        if p.is_dir() and (p / "metadata.json").exists():
            runs.append(p)
    # Sort newest first (by mtime)
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs


def load_metadata(run_dir: str | Path) -> Dict[str, Any]:
    """Load ``metadata.json``."""

    return load_json(Path(run_dir) / "metadata.json")


def load_schema(run_dir: str | Path) -> Dict[str, Any]:
    """Load ``schema.json`` if present."""

    p = Path(run_dir) / "schema.json"
    if not p.exists():
        return {}
    return load_json(p)


def load_train_data(run_dir: str | Path) -> pd.DataFrame:
    """Load ``train_data.csv``."""

    return pd.read_csv(Path(run_dir) / "train_data.csv")


def load_ensemble(run_dir: str | Path) -> ForwardEnsemble:
    """Load a trained ensemble from *run_dir*."""

    return ForwardEnsemble.from_run_dir(run_dir)
