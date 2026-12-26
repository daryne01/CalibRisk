"""Change detection on readings and identifiability of instrument drift.

A shift in a single instrument's readings cannot, on its own, be attributed to the instrument:
the process may have changed. Drift is identifiable only with
  (a) a reference comparison (verification or check), or
  (b) a redundant instrument measuring the same measurand (the difference x1 - x2 cancels the
      process and leaves b1 - b2 + noise).
`assess_identifiability` returns INSUFFICIENT_EVIDENCE when neither is available and a change is
detected or the drift uncertainty is large. It never attributes a single-sensor change to drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def ewma(x: np.ndarray, lam: float = 0.1) -> np.ndarray:
    out = np.empty_like(np.asarray(x, float))
    s = np.nan
    for i, v in enumerate(np.asarray(x, float)):
        if np.isnan(v):
            out[i] = s
            continue
        s = v if np.isnan(s) else lam * v + (1 - lam) * s
        out[i] = s
    return out


@dataclass
class CusumResult:
    alarm_index: int | None
    direction: int  # +1 / -1 / 0
    g_pos: np.ndarray
    g_neg: np.ndarray


def cusum(x: np.ndarray, target: float, sigma: float, k: float = 0.5, h: float = 5.0) -> CusumResult:
    """Two-sided tabular CUSUM on standardised deviations (k, h in units of sigma).
    NaNs are skipped (the statistic is carried)."""
    x = np.asarray(x, float)
    gp = np.zeros(x.size)
    gn = np.zeros(x.size)
    p = n = 0.0
    alarm, direction = None, 0
    for i, v in enumerate(x):
        if not np.isnan(v):
            z = (v - target) / sigma
            p = max(0.0, p + z - k)
            n = max(0.0, n - z - k)
        gp[i], gn[i] = p, n
        if alarm is None and (p > h or n > h):
            alarm, direction = i, (1 if p > h else -1)
    return CusumResult(alarm, direction, gp, gn)


class RedundancyMonitor:
    """CUSUM on the difference of two redundant instruments' readings, re-anchored after each
    adjustment/replacement of either instrument. Baseline mean and noise sd are estimated from the
    first `window` valid differences after the anchor (sd floored at the stated value). Causal:
    uses only readings up to the current day. The difference is recomputed in full each day
    (O(t)); acceptable for daily data over a few years."""

    def __init__(self, a: str, b: str, sigma_diff: float, window: int = 56, k: float = 0.5, h: float = 8.0):
        self.a, self.b, self.sigma, self.window, self.k, self.h = a, b, sigma_diff, window, k, h
        self.anchor_day = 0
        self.alarm_day: int | None = None

    def reanchor(self, day: int) -> None:
        self.anchor_day, self.alarm_day = day, None

    def update(self, day: int, obs) -> bool:
        if self.alarm_day is not None:
            return False
        xa, xb = obs.readings(self.a), obs.readings(self.b)
        d = (xa - xb)[self.anchor_day:]
        if np.sum(~np.isnan(d)) < self.window:
            return False
        first = d[: self.window]
        first = first[~np.isnan(first)]
        base = float(np.mean(first))
        # stated repeatability ignores quantisation and unit-specific noise: use the anchor
        # window's empirical sd when larger
        sigma = max(self.sigma, float(np.std(first, ddof=1)))
        # daily differences are autocorrelated (quantisation of a slowly varying shared measurand):
        # inflate the scale by the AR(1) long-run factor sqrt((1+rho)/(1-rho))
        c = first - base
        rho = float(np.clip(np.sum(c[1:] * c[:-1]) / max(np.sum(c * c), 1e-300), 0.0, 0.9))
        sigma *= np.sqrt((1 + rho) / (1 - rho))
        r = cusum(d[self.window:], base, sigma, self.k, self.h)
        if r.alarm_index is not None:
            self.alarm_day = day
            return True
        return False


IDENT_REFERENCE = "REFERENCE_ANCHORED"
IDENT_REDUNDANT = "REDUNDANCY_AVAILABLE"
IDENT_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


def assess_identifiability(day: int, last_reference_day: int | None, has_redundant_partner: bool,
                           drift_sd: float, mpe: float, single_sensor_change: bool,
                           max_age_days: int = 90, sd_frac: float = 0.3) -> dict:
    """Return a status and a plain-language reason. `single_sensor_change` is a change detected on
    this instrument's readings alone; it is reported but never attributed to drift."""
    age = None if last_reference_day is None else day - last_reference_day
    if age is not None and age <= max_age_days and drift_sd <= sd_frac * mpe:
        status, why = IDENT_REFERENCE, f"reference comparison {age} d ago; drift sd {drift_sd:.3g}"
    elif has_redundant_partner:
        status, why = IDENT_REDUNDANT, "redundant instrument allows drift/process separation"
    else:
        status = IDENT_INSUFFICIENT
        why = ("no recent reference comparison and no redundant instrument: a change in readings "
               "cannot be attributed to the instrument rather than to the process")
    if single_sensor_change and status != IDENT_REFERENCE:
        why += "; change detected in readings (cause not identifiable from readings alone)"
    return {"status": status, "reason": why, "days_since_reference": age}
