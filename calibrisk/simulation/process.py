"""Synthetic anaerobic-digestion-INSPIRED latent process.

This is a smooth, documented surrogate for demonstrating measurement-to-prediction effects.
It is NOT a validated mechanistic AD model (it is not ADM1 and has no biochemical state).

Daily latent variables (t in days, from -pre_days to horizon-1):
    T_amb  ambient temperature [degC]: 10 + 8 sin(2 pi (t-110)/365) + AR(1)
    Q_feed feed flow [m3/d]:           100 + 10 sin(2 pi t/365 + 1) + AR(1), clipped >= 50
    VS     feed volatile solids [kg/m3] (unmeasured): 40 + AR(1)
    T_dig  digester temperature [degC]: set-point (37, or 37+step after a genuine process change)
           + 0.02 (T_amb - 10) + AR(1)
    pH     digester pH:                 7.30 - 0.15 (OLR - 2) + AR(1),  OLR = Q_feed*VS/2000 [kg VS m-3 d-1]
Target (downstream quantity to be predicted):
    y = Q_feed * VS * B0 * (1 + 0.03 (T_dig - 37)) * logistic((pH - 6.9)/0.08) * (1 + e),
    B0 = 0.30 Nm3 CH4 / kg VS, e ~ N(0, 0.02^2)          [Nm3 CH4 / d]
"""

from __future__ import annotations

import numpy as np

B0 = 0.30
DIGESTER_VOLUME = 2000.0


def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    out = np.empty(n)
    innov_sd = sd * np.sqrt(1 - phi ** 2)
    out[0] = rng.normal(0, sd)
    e = rng.normal(0, innov_sd, n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


def methane_function(Q_feed, VS, T_dig, pH):
    eta_T = 1.0 + 0.03 * (T_dig - 37.0)
    eta_pH = 1.0 / (1.0 + np.exp(-(pH - 6.9) / 0.08))
    return Q_feed * VS * B0 * eta_T * eta_pH


def generate_process(rng: np.random.Generator, pre_days: int, horizon_days: int,
                     process_change: bool = False, change_day: int = 365,
                     change_size: float = -2.0) -> dict[str, np.ndarray]:
    n = pre_days + horizon_days
    t = np.arange(-pre_days, horizon_days, dtype=float)
    T_amb = 10 + 8 * np.sin(2 * np.pi * (t - 110) / 365) + _ar1(rng, n, 0.7, 2.0)
    Q_feed = np.clip(100 + 10 * np.sin(2 * np.pi * t / 365 + 1) + _ar1(rng, n, 0.8, 5.0), 50, None)
    VS = np.clip(40 + _ar1(rng, n, 0.9, 2.0), 20, None)
    setpoint = np.full(n, 37.0)
    if process_change:
        setpoint[t >= change_day] += change_size
    T_dig = setpoint + 0.02 * (T_amb - 10) + _ar1(rng, n, 0.8, 0.25)
    OLR = Q_feed * VS / DIGESTER_VOLUME
    pH = 7.30 - 0.15 * (OLR - 2.0) + _ar1(rng, n, 0.85, 0.04)
    y = methane_function(Q_feed, VS, T_dig, pH) * (1 + rng.normal(0, 0.02, n))
    return {"t": t, "T_amb": T_amb, "Q_feed": Q_feed, "VS": VS, "T_dig": T_dig, "pH": pH,
            "setpoint": setpoint, "y": y}
