"""Time-dependent uncertainty arising from instrument degradation since the last event.

For a drift model b(t_c + tau) = b(t_c) + beta * tau + W(tau), with beta ~ N(m_beta, s_beta^2)
(uncertain drift rate) and W a Wiener process with diffusion q (units^2 per day), the
predictive mean and variance of the bias change are

    E[delta]   = m_beta * tau
    Var[delta] = s_beta^2 * tau^2 + q * tau

The variance term replaces any fixed "drift allowance": it must not be added on top of a
drift posterior from the Kalman estimator (double counting).
"""

from __future__ import annotations

import numpy as np


def drift_moments(tau, m_beta: float, s_beta: float, q: float):
    tau = np.asarray(tau, float)
    if np.any(tau < 0):
        raise ValueError("tau must be non-negative")
    mean = m_beta * tau
    var = (s_beta ** 2) * tau ** 2 + q * tau
    return mean, np.sqrt(var)


def prob_exceed_symmetric(mean, sd, limit: float):
    """P(|E| > limit) for E ~ N(mean, sd^2). sd == 0 handled as a point mass."""
    from scipy.stats import norm

    mean = np.asarray(mean, float)
    sd = np.asarray(sd, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = norm.sf((limit - mean) / sd) + norm.cdf((-limit - mean) / sd)
    point = (np.abs(mean) > limit).astype(float)
    return np.where(sd > 0, p, point)
