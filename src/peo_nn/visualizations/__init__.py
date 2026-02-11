"""Optional plotting helpers.

This subpackage is optional and requires matplotlib. Install with:

  pip install "peo-nn[viz]"

(or install matplotlib directly).
"""

from __future__ import annotations

from typing import Any, Callable


def _lazy(fn_name: str) -> Callable[..., Any]:
    from . import plots  # local import
    return getattr(plots, fn_name)


def parity_plot(*args: Any, **kwargs: Any):
    return _lazy("parity_plot")(*args, **kwargs)


def residual_plot(*args: Any, **kwargs: Any):
    return _lazy("residual_plot")(*args, **kwargs)


def interval_coverage_plot(*args: Any, **kwargs: Any):
    return _lazy("interval_coverage_plot")(*args, **kwargs)


def acquisition_scatter(*args: Any, **kwargs: Any):
    return _lazy("acquisition_scatter")(*args, **kwargs)


__all__ = [
    "parity_plot",
    "residual_plot",
    "interval_coverage_plot",
    "acquisition_scatter",
]
