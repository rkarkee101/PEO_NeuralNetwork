"""Run-directory storage helpers.

PEO_NN v1 exposed a small :mod:`peo_nn.storage` module that centralized the
run-directory layout and common IO patterns.

PEO_NN v2 keeps the same *concept* (a run directory is the unit of training,
inference, inverse design, and active learning), but most IO is handled by
``ForwardEnsemble.to_run_dir`` / ``ForwardEnsemble.from_run_dir`` and
``peo_nn.pipeline``.

This package exists for **API compatibility and convenience**. It provides:

* A typed view of the run directory layout (:class:`~peo_nn.storage.runs.RunPaths`).
* Safe helpers to read/write the common artifacts.
* Small utilities to list runs under a root directory.

The functions are intentionally thin wrappers around v2's canonical code.
"""

from .runs import (  # noqa: F401
    RunPaths,
    list_runs,
    ensure_dir,
    load_metadata,
    load_schema,
    load_train_data,
    load_ensemble,
)
