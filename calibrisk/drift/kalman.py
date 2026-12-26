"""Module D: drift estimation from reference comparisons (as-found / as-left / checks).

State x = [b, beta]: instrument bias [Q] and drift rate [Q/day], local-linear-trend model

    b(t+d)    = b(t) + beta(t) d + w_b,   Var(w_b) = q_b d
    beta(t+d) = beta(t) + w_beta,          Var(w_beta) = q_beta d

Observations are reference comparisons z = b(t_measured) + v with Var(v) = u_ref^2 + sigma^2 / n.
A physical adjustment at t_a is a known control input b <- b - E_AF (plus unknown imprecision,
variance u_adj^2). A replacement re-initialises the state with the population prior.

Priors use only *public* information: the stated stability (typical |drift rate|), the stated
repeatability and the stated reference uncertainty. The drift sign is unknown a priori (mean 0).

Limitations (documented, L-15): the as-left check shares the reference error of the as-found
comparison; the filter treats them as independent, so it is somewhat over-confident after an
adjustment. Abrupt shifts, the quadratic drift component and the ambient cross-sensitivity are not
modelled explicitly; they appear as model error.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..uncertainty.time_dependent import prob_exceed_symmetric


@dataclass
class _Event:
    day: int
    seq: int
    kind: str  # obs | adjust | replace
    value: float = 0.0
    var: float = 0.0


@dataclass
class DriftKalman:
    mpe: float
    repeatability: float
    n_repeat: int
    u_ref: float
    stated_drift_per_day: float
    u_adj: float = 0.0
    rate_sd_factor: float = 1.5  # prior sd of beta = factor x stated stability
    rw_frac: float = 0.3  # random-walk sd reaches rw_frac x MPE after MPE/stability days
    rate_q_frac: float = 0.05  # beta random walk: sd grows by rate_q_frac x prior sd per 30 d
    start_day: int = 0
    _events: list[_Event] = field(default_factory=list)
    _seq: int = 0

    def __post_init__(self):
        stab = max(self.stated_drift_per_day, 1e-12)
        ttm = self.mpe / stab
        self.s_beta = self.rate_sd_factor * stab
        self.q_b = (self.rw_frac * self.mpe) ** 2 / ttm
        self.q_beta = (self.rate_q_frac * self.s_beta) ** 2 / 30.0
        self._refit()

    # ------------------------------------------------------------------ priors
    def _prior(self):
        v0 = self.u_ref ** 2 + self.repeatability ** 2 / max(self.n_repeat, 1)  # day-0 calibration
        return np.zeros(2), np.diag([v0, self.s_beta ** 2])

    def obs_var(self, u_reference: float, n: int | None = None) -> float:
        return u_reference ** 2 + self.repeatability ** 2 / max(n or self.n_repeat, 1)

    # ------------------------------------------------------------------ recording
    def _add(self, day, kind, value=0.0, var=0.0):
        self._events.append(_Event(int(day), self._seq, kind, float(value), float(var)))
        self._seq += 1

    def add_result(self, res) -> None:
        """Ingest a VerificationResult (public). Re-fits from scratch, which handles results that
        arrive out of measurement order because of reference delay."""
        self._add(res.day_measured, "obs", res.as_found, self.obs_var(res.u_reference, res.n_repeat))
        if res.outcome == "adjust":
            self._add(res.day_available, "adjust", res.as_found, self.u_adj ** 2)
            if res.as_left is not None:
                self._add(res.day_available, "obs", res.as_left, self.obs_var(res.u_reference, res.n_repeat))
        elif res.outcome == "replace":
            self._add(res.day_available + 1, "replace")
            if res.as_left is not None:
                self._add(res.day_available + 1, "obs", res.as_left, self.obs_var(res.u_reference, res.n_repeat))
        self._refit()

    # ------------------------------------------------------------------ filtering
    def _propagate(self, m, P, d):
        if d <= 0:
            return m, P
        F = np.array([[1.0, d], [0.0, 1.0]])
        Q = np.array([[self.q_b * d + self.q_beta * d ** 3 / 3, self.q_beta * d ** 2 / 2],
                      [self.q_beta * d ** 2 / 2, self.q_beta * d]])
        return F @ m, F @ P @ F.T + Q

    def _refit(self):
        m, P = self._prior()
        t = self.start_day
        self.n_obs = 0
        for e in sorted(self._events, key=lambda e: (e.day, e.seq)):
            m, P = self._propagate(m, P, e.day - t)
            t = max(t, e.day)
            if e.kind == "obs":
                S = P[0, 0] + e.var
                K = P[:, 0] / S
                m = m + K * (e.value - m[0])
                P = P - np.outer(K, P[0, :])
                self.n_obs += 1
            elif e.kind == "adjust":
                m = m.copy()
                m[0] -= e.value
                P = P.copy()
                P[0, 0] += e.var
            elif e.kind == "replace":
                m, P = self._prior()
        self.m, self.P, self.t = m, 0.5 * (P + P.T), t

    # ------------------------------------------------------------------ forecasting
    def forecast(self, days) -> tuple[np.ndarray, np.ndarray]:
        """Mean and standard deviation of b at the given (future) days, no intervention."""
        tau = np.maximum(np.asarray(days, float) - self.t, 0.0)
        mean = self.m[0] + self.m[1] * tau
        var = (self.P[0, 0] + 2 * self.P[0, 1] * tau + self.P[1, 1] * tau ** 2 + self.q_b * tau
               + self.q_beta * tau ** 3 / 3)
        return mean, np.sqrt(np.maximum(var, 0.0))

    def state_at(self, day: int):
        return self._propagate(self.m, self.P, day - self.t)

    def instrument_risk(self, days) -> np.ndarray:
        """R_inst(d) = Pr(|b(d)| > MPE | data) under the Gaussian state model."""
        mean, sd = self.forecast(days)
        return np.array([prob_exceed_symmetric(m, s, self.mpe) for m, s in zip(mean, sd)])

    def crossing_time(self, frac: float = 1.0) -> float:
        """Point forecast (TTD, ablation B) of the first day |m_b + m_beta tau| reaches frac x MPE."""
        b, beta = self.m
        lim = frac * self.mpe
        if abs(b) >= lim:
            return float(self.t)
        if abs(beta) < 1e-15:
            return np.inf
        tau = (np.sign(beta) * lim - b) / beta
        return float(self.t + tau) if tau >= 0 else np.inf
