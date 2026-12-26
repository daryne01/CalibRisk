"""Pre-registered statistics (protocol v1.0 section 9).

- Paired differences over seeds: mean, with a 95 % percentile bootstrap CI (10 000 resamples of
  seeds, fixed RNG seed 20261226).
- Two-sided percentile-bootstrap p-value on the bootstrap distribution of the mean:
  p = min(1, 2 min(Pr*(mean <= 0), Pr*(mean >= 0))). This is an approximation (not an exact test);
  p = 0 (no resample on the other side of 0) is reported as p < 1e-4.
- Multiplicity: Holm step-down on those p-values. "Holm-adjusted CI excludes 0" is operationalised
  as Holm-adjusted p < 0.05; unadjusted 95 % CIs are always reported alongside.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr

N_BOOT = 10_000
BOOT_SEED = 20261226


def bootstrap_mean(d, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, (n, d.size))
    boots = d[idx].mean(axis=1)
    p = min(1.0, 2 * min(np.mean(boots <= 0), np.mean(boots >= 0)))
    return {"mean": float(d.mean()), "median": float(np.median(d)), "ci_lo": float(np.quantile(boots, 0.025)),
            "ci_hi": float(np.quantile(boots, 0.975)), "p_boot": float(p), "n": int(d.size),
            "q1": float(np.quantile(d, 0.25)), "q3": float(np.quantile(d, 0.75)),
            "worst_decile": float(np.quantile(d, 0.9))}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    keys = sorted(pvals, key=pvals.get)
    m = len(keys)
    adj, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def bootstrap_stat_by_group(groups: list, stat, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Cluster bootstrap: resample groups (seeds) with replacement, recompute stat(list_of_groups)."""
    rng = np.random.default_rng(seed)
    point = stat(groups)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        v = stat([groups[i] for i in pick])
        if np.isfinite(v):
            vals.append(v)
    vals = np.asarray(vals)
    return {"estimate": float(point), "ci_lo": float(np.quantile(vals, 0.025)),
            "ci_hi": float(np.quantile(vals, 0.975)), "n_groups": len(groups), "n_valid_boot": int(vals.size)}


def spearman(x, y) -> float:
    r = spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else np.nan


def kendall(x, y) -> float:
    return float(kendalltau(x, y).statistic)
