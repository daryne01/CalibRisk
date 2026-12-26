"""Uncertainty propagation.

* linear_propagate: exact first two moments for y = w^T x + b (Thompson 2024, Theorem 1;
  GUM law of propagation is exact for linear models).
* lpu_first_order: GUM law of propagation of uncertainty with a numerical Jacobian.
* monte_carlo: JCGM 101:2008 propagation of distributions with the adaptive procedure of 7.9.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


def linear_propagate(w, mu, cov, b: float = 0.0) -> tuple[float, float]:
    """Return (mean, standard deviation) of y = w^T x + b with E[x]=mu, Cov[x]=cov."""
    w = np.asarray(w, float)
    mu = np.asarray(mu, float)
    cov = np.atleast_2d(np.asarray(cov, float))
    mean = float(w @ mu + b)
    var = float(w @ cov @ w)
    return mean, math.sqrt(max(var, 0.0))


def covariance_from(u, R=None) -> np.ndarray:
    u = np.asarray(u, float)
    R = np.eye(u.size) if R is None else np.asarray(R, float)
    if R.shape != (u.size, u.size):
        raise ValueError("correlation matrix shape mismatch")
    if not np.allclose(R, R.T):
        raise ValueError("correlation matrix must be symmetric")
    if np.any(np.linalg.eigvalsh(R) < -1e-10):
        raise ValueError("correlation matrix must be positive semi-definite")
    return np.outer(u, u) * R


def numerical_jacobian(f: Callable, x, rel_step: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, float)
    J = np.empty(x.size)
    for i in range(x.size):
        h = rel_step * max(1.0, abs(x[i]))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        J[i] = (f(xp[None, :])[0] - f(xm[None, :])[0]) / (2 * h)
    return J


def lpu_first_order(f: Callable, x, cov) -> tuple[float, float, np.ndarray]:
    """GUM law of propagation (first order). f maps (M, n) -> (M,)."""
    x = np.asarray(x, float)
    J = numerical_jacobian(f, x)
    y = float(f(x[None, :])[0])
    var = float(J @ np.atleast_2d(cov) @ J)
    return y, math.sqrt(max(var, 0.0)), J


# ---- samplers ----------------------------------------------------------------------------
def gaussian_sampler(mu, cov) -> Callable[[np.random.Generator, int], np.ndarray]:
    mu = np.asarray(mu, float)
    cov = np.atleast_2d(np.asarray(cov, float))

    def sample(rng: np.random.Generator, m: int) -> np.ndarray:
        return rng.multivariate_normal(mu, cov, size=m, method="eigh")

    return sample


def independent_sampler(specs: list[tuple[str, float, float]]) -> Callable[[np.random.Generator, int], np.ndarray]:
    """specs: list of (kind, centre, parameter); kind in {'normal' (param = sd),
    'rectangular' (param = half-width), 'triangular' (symmetric, param = half-width)}."""

    def sample(rng: np.random.Generator, m: int) -> np.ndarray:
        cols = []
        for kind, c, p in specs:
            if kind == "normal":
                cols.append(rng.normal(c, p, m))
            elif kind == "rectangular":
                cols.append(rng.uniform(c - p, c + p, m))
            elif kind == "triangular":
                cols.append(rng.triangular(c - p, c, c + p, m))
            else:
                raise ValueError(f"unknown distribution '{kind}'")
        return np.column_stack(cols)

    return sample


# ---- JCGM 101 Monte Carlo ----------------------------------------------------------------
@dataclass
class MCResult:
    mean: float
    std: float
    interval: tuple[float, float]
    coverage_probability: float
    n_trials: int
    converged: bool
    tolerance: float | None
    seconds: float


def _numerical_tolerance(u: float, ndig: int) -> float:
    """JCGM 101 7.9.2: express u as c x 10^l with c having ndig significant digits; delta = 0.5 x 10^l."""
    if u <= 0 or not math.isfinite(u):
        return 0.0
    l = math.floor(math.log10(u)) - ndig + 1
    return 0.5 * 10.0 ** l


def monte_carlo(
    f: Callable[[np.ndarray], np.ndarray],
    sampler: Callable[[np.random.Generator, int], np.ndarray],
    rng: np.random.Generator,
    p: float = 0.9545,
    adaptive: bool = True,
    ndig: int = 2,
    n_trials: int | None = None,
    max_trials: int = 5_000_000,
) -> MCResult:
    """Propagation of distributions (JCGM 101:2008). Interval is probabilistically symmetric.

    Adaptive mode follows 7.9.4: batches of M = max(ceil(100/(1-p)), 1e4) trials; stop when twice
    the standard deviation of the batch means of y, u(y), y_low and y_high are all <= delta.
    """
    t0 = time.perf_counter()
    q_lo, q_hi = (1 - p) / 2, (1 + p) / 2
    if not adaptive:
        m = n_trials or 10 ** 6
        y = np.asarray(f(sampler(rng, m)), float)
        lo, hi = np.quantile(y, [q_lo, q_hi])
        return MCResult(float(y.mean()), float(y.std(ddof=1)), (float(lo), float(hi)), p, m, True, None,
                        time.perf_counter() - t0)

    M = max(math.ceil(100 / (1 - p)), 10_000)
    ys, stats_ = [], []
    converged, delta = False, None
    while True:
        y = np.asarray(f(sampler(rng, M)), float)
        ys.append(y)
        lo, hi = np.quantile(y, [q_lo, q_hi])
        stats_.append((y.mean(), y.std(ddof=1), lo, hi))
        h = len(stats_)
        if h >= 2:
            arr = np.array(stats_)
            s = arr.std(axis=0, ddof=1) / math.sqrt(h)
            yall = np.concatenate(ys)
            delta = _numerical_tolerance(float(yall.std(ddof=1)), ndig)
            if np.all(2 * s <= delta):
                converged = True
                break
        if h * M >= max_trials:
            break
    yall = np.concatenate(ys)
    lo, hi = np.quantile(yall, [q_lo, q_hi])
    return MCResult(float(yall.mean()), float(yall.std(ddof=1)), (float(lo), float(hi)), p, yall.size,
                    converged, delta, time.perf_counter() - t0)
