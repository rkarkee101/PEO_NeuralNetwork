"""Matplotlib-based plotting helpers.

This module is intentionally lightweight and keeps matplotlib as an optional
dependency. Functions import matplotlib lazily.

These plots are useful for:
- forward model evaluation (parity/residual)
- uncertainty calibration (interval coverage)
- active learning debugging (acquisition scatter)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union, Any

import numpy as np


ArrayLike = Union[Sequence[float], np.ndarray]


def _mpl():
    import matplotlib.pyplot as plt  # type: ignore

    return plt


def parity_plot(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    title: str = "Parity plot",
    xlabel: str = "True",
    ylabel: str = "Predicted",
    lims: Optional[Tuple[float, float]] = None,
    alpha: float = 0.7,
    s: float = 18.0,
    savepath: Optional[str] = None,
    show: bool = False,
):
    """Parity plot y_pred vs y_true with y=x reference line."""

    plt = _mpl()
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()

    if lims is None:
        lo = float(np.nanmin([yt.min(), yp.min()]))
        hi = float(np.nanmax([yt.max(), yp.max()]))
        pad = 0.03 * (hi - lo + 1e-12)
        lims = (lo - pad, hi + pad)

    fig, ax = plt.subplots()
    ax.scatter(yt, yp, alpha=alpha, s=s)
    ax.plot([lims[0], lims[1]], [lims[0], lims[1]])
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.7)

    if savepath:
        fig.tight_layout()
        fig.savefig(savepath, dpi=200)
    if show:
        plt.show()
    return fig, ax


def residual_plot(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    title: str = "Residuals",
    xlabel: str = "Predicted",
    ylabel: str = "Residual (true - pred)",
    alpha: float = 0.7,
    s: float = 18.0,
    savepath: Optional[str] = None,
    show: bool = False,
):
    """Residual plot: residual vs prediction."""

    plt = _mpl()
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    r = yt - yp

    fig, ax = plt.subplots()
    ax.scatter(yp, r, alpha=alpha, s=s)
    ax.axhline(0.0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.7)

    if savepath:
        fig.tight_layout()
        fig.savefig(savepath, dpi=200)
    if show:
        plt.show()
    return fig, ax


def interval_coverage_plot(
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    *,
    title: str = "Prediction interval coverage",
    xlabel: str = "Sample index",
    ylabel: str = "y",
    savepath: Optional[str] = None,
    show: bool = False,
):
    """Plot prediction intervals and observed y.

    This is useful to visually assess calibration.
    """

    plt = _mpl()
    yt = np.asarray(y_true, dtype=float).ravel()
    lo = np.asarray(lower, dtype=float).ravel()
    hi = np.asarray(upper, dtype=float).ravel()
    x = np.arange(len(yt))

    fig, ax = plt.subplots()
    ax.fill_between(x, lo, hi, alpha=0.25)
    ax.plot(x, yt, marker="o", linestyle="", markersize=3)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.7)

    if savepath:
        fig.tight_layout()
        fig.savefig(savepath, dpi=200)
    if show:
        plt.show()
    return fig, ax


def acquisition_scatter(
    x: ArrayLike,
    y: ArrayLike,
    score: ArrayLike,
    *,
    title: str = "Acquisition scatter",
    xlabel: str = "x",
    ylabel: str = "y",
    savepath: Optional[str] = None,
    show: bool = False,
):
    """Scatter plot colored by acquisition score.

    Parameters
    - x, y: coordinates (e.g., two selected recipe knobs)
    - score: acquisition score (higher is better)
    """

    plt = _mpl()
    xx = np.asarray(x, dtype=float).ravel()
    yy = np.asarray(y, dtype=float).ravel()
    sc = np.asarray(score, dtype=float).ravel()

    fig, ax = plt.subplots()
    pts = ax.scatter(xx, yy, c=sc, s=20, alpha=0.85)
    fig.colorbar(pts, ax=ax, label="acq_score")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.7)

    if savepath:
        fig.tight_layout()
        fig.savefig(savepath, dpi=200)
    if show:
        plt.show()
    return fig, ax
