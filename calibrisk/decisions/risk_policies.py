"""Policies 4-6, ablation D and the oracle (protocol v0.1 section 4; problem_formulation.md section 6).

| Spec      | Protocol # / ablation | Uses                                                        |
|-----------|-----------------------|-------------------------------------------------------------|
| ttd       | 4 / B                 | Kalman point forecast of crossing time only                 |
| rinst     | 5 / C                 | R_inst over a look-ahead (uncertainty-aware)                |
| swh       | D                     | R_inst x heuristic |s_i| weight, no propagation to output   |
| eloss     | 6 / E                 | explicit expected loss: C_inst R_inst + C_pred R_pred        |
| oracle    | O                     | TRUE e_sys (privileged, undeployable)                        |

All honour the maximum review interval and never request a second verification while one is
pending. Every Action carries a plain-language reason: recommendations are for human review.
"""

from __future__ import annotations

import numpy as np

from ..drift.change import RedundancyMonitor
from ..drift.kalman import DriftKalman
from ..simulation.simulator import Action, ObservationView, VerificationResult
from .base import Policy
from .risk import model_sensitivity, prob_abs_exceeds, quadrature_normal


class _KalmanPolicy(Policy):
    """Shared machinery: one DriftKalman per instrument, pending guard, max interval,
    optional redundancy trigger."""

    uses_model = False

    def __init__(self, horizon_days: float = 30.0, redundancy_trigger: bool = False, kalman_kw: dict | None = None):
        self.h = int(horizon_days)
        self.redundancy_trigger = redundancy_trigger
        self.kalman_kw = kalman_kw or {}

    def reset(self, instruments, training, cfg):
        super().reset(instruments, training, cfg)
        self.site = {"theta_adj": cfg.adjust_threshold_frac, "u_adj_frac": cfg.u_adj_frac,
                     "downtime": cfg.adjustment_downtime_days}
        self.filters = {i.id: DriftKalman(mpe=i.mpe, repeatability=i.repeatability, n_repeat=i.n_repeat,
                                          u_ref=i.u_ref, stated_drift_per_day=i.stated_drift_per_day,
                                          u_adj=cfg.u_adj_frac * i.mpe, **self.kalman_kw)
                        for i in instruments}
        self.pending: dict[str, int] = {}
        self.monitors = []
        if self.redundancy_trigger:
            groups: dict[str, list] = {}
            for i in instruments:
                groups.setdefault(i.measurand, []).append(i)
            for g in groups.values():
                if len(g) >= 2:
                    a, b = g[0], g[1]
                    sd = float(np.hypot(a.repeatability, b.repeatability)) or 0.1 * a.mpe
                    self.monitors.append(RedundancyMonitor(a.id, b.id, sd))

    def on_result(self, res: VerificationResult) -> None:
        super().on_result(res)
        self.filters[res.instrument_id].add_result(res)
        if res.kind == "verify":
            self.pending.pop(res.instrument_id, None)
            for m in self.monitors:
                if res.instrument_id in (m.a, m.b) and res.outcome in ("adjust", "replace"):
                    m.reanchor(res.day_available + 1)

    def _lead(self, iid: str) -> int:
        return int(self.instruments[iid].ref_delay_days)

    def _window(self, day: int, iid: str) -> np.ndarray:
        s = day + self._lead(iid)
        return np.arange(s, s + max(self.h, 1))

    def trigger(self, day: int, obs: ObservationView) -> dict[str, str]:  # iid -> reason
        raise NotImplementedError

    def decide(self, day: int, obs: ObservationView) -> list[Action]:
        reasons = {iid: f"maximum review interval ({self.instruments[iid].max_review_interval_days:g} d) reached"
                   for iid in self._max_interval_due(day)}
        for m in self.monitors:
            if m.update(day, obs):
                for iid in (m.a, m.b):
                    reasons.setdefault(iid, f"redundancy CUSUM alarm on {m.a}-{m.b} difference")
        # instruments whose decision is already fixed (reason set, or verification pending):
        # their trigger result would be discarded, so triggers may skip them (exact speed-up)
        self._skip = set(reasons) | set(self.pending)
        for iid, why in self.trigger(day, obs).items():
            reasons.setdefault(iid, why)
        out = []
        for iid, why in reasons.items():
            if iid in self.pending:
                continue
            self.pending[iid] = day
            out.append(Action(iid, "verify", why))
        return out


class TTDPolicy(_KalmanPolicy):
    """Policy 4 / ablation B: verify when the point-forecast crossing time is within margin."""

    name = "ttd"

    def __init__(self, margin_days: float = 14.0, frac: float = 1.0, **kw):
        super().__init__(**kw)
        self.margin, self.frac = margin_days, frac

    def trigger(self, day, obs):
        out = {}
        for iid, kf in self.filters.items():
            tc = kf.crossing_time(self.frac)
            if tc - day <= self.margin + self._lead(iid):
                out[iid] = f"predicted crossing of {self.frac:g} x MPE on day {tc:.0f} (point forecast)"
        return out


class InstrumentRiskPolicy(_KalmanPolicy):
    """Policy 5 / ablation C: verify when max_d R_inst(d) over the look-ahead exceeds p*."""

    name = "rinst"

    def __init__(self, p_star: float = 0.1, horizon_days: float = 30.0, **kw):
        super().__init__(horizon_days=horizon_days, **kw)
        self.p_star = p_star

    def _threshold(self, iid: str) -> float:
        return self.p_star

    def trigger(self, day, obs):
        out = {}
        for iid, kf in self.filters.items():
            m, sd = kf.forecast(self._window(day, iid))
            r = float(prob_abs_exceeds(m, sd, kf.mpe).max())
            thr = self._threshold(iid)
            if r > thr:
                out[iid] = f"instrument risk Pr(|e|>MPE) = {r:.2f} > {thr:.2f} within {self.h} d"
        return out


class SensitivityWeightedPolicy(InstrumentRiskPolicy):
    """Ablation D: R_inst with a heuristic weight w_i = |s_i| MPE_i / mean_j(|s_j| MPE_j);
    threshold p*/max(w_i, w_min). No propagation of uncertainty to the downstream output."""

    name = "swh"
    uses_model = True

    def __init__(self, model, p_star: float = 0.1, horizon_days: float = 30.0, w_min: float = 0.25, **kw):
        super().__init__(p_star=p_star, horizon_days=horizon_days, **kw)
        self.model, self.w_min = model, w_min

    def reset(self, instruments, training, cfg):
        super().reset(instruments, training, cfg)
        s = model_sensitivity(self.model, training, instruments)
        raw = {i.id: abs(s[i.id]) * i.mpe for i in instruments}
        inputs = [v for i, v in raw.items() if self.instruments[i].model_input]
        mean = float(np.mean(inputs)) if inputs and np.mean(inputs) > 0 else 1.0
        self.weight = {i: v / mean for i, v in raw.items()}

    def _threshold(self, iid):
        return min(self.p_star / max(self.weight[iid], self.w_min), 0.99)


class ExpectedLossPolicy(_KalmanPolicy):
    """Policy 6 / ablation E (proposed). For each instrument i and day t, over the window
    W = [t + delay_i, t + delay_i + h):

      L(wait)   = C_inst w_crit,i sum_W R_inst_i(d) + C_pred sum_W R_pred(d)
      L(verify) = C_ver + Pr(adjust)(C_adj + C_down T_down)
                  + C_inst w_crit,i sum_W R_inst_i^post(d) + C_pred sum_W R_pred^post_i(d)

    The post-verification state is computed by Gauss-normal quadrature over the as-found result
    E_AF ~ N(m_b(t), P_bb(t) + u_obs^2): Kalman update with E_AF, then the site rule (adjust if
    |E_AF| > theta x MPE: b <- b - E_AF, variance + u_adj^2).

    Verify now if L(verify now) < L(wait) AND L(verify now) <= L(verify in D days), where the
    deferred option incurs the waiting loss for D days and then the post-verification loss. The
    second condition stops the look-ahead rule from verifying earlier than necessary (a verification
    that passes changes nothing physically; by the tower property it cannot lower expected loss).

    pred_cost_scale = 0 sets C_pred = 0 (built-in sanity case: reduces to a cost-calibrated
    instrument-risk policy that ignores the downstream model entirely).
    """

    name = "eloss"
    uses_model = True

    def __init__(self, model, horizon_days: float = 30.0, pred_cost_scale: float = 1.0, inst_cost_scale: float = 1.0,
                 n_quad: int = 32, defer_days: int = 7, **kw):
        super().__init__(horizon_days=horizon_days, **kw)
        self.model, self.pred_scale, self.inst_scale = model, pred_cost_scale, inst_cost_scale
        self.defer = int(defer_days)
        self.z = quadrature_normal(n_quad)

    def reset(self, instruments, training, cfg):
        super().reset(instruments, training, cfg)
        c = cfg.costs
        self.C = {"ver": c.verification, "adj": c.adjustment, "down": c.downtime_per_day,
                  "inst": c.inst_violation_per_day * self.inst_scale, "pred": c.pred_violation_per_day * self.pred_scale}
        self.w_crit = {i.id: c.criticality_weight[i.criticality] for i in instruments}
        self.tau = cfg.downstream_tolerance
        self.s = (model_sensitivity(self.model, training, instruments) if self.C["pred"] > 0
                  else {i.id: 0.0 for i in instruments})
        self.last_eval: dict[str, dict] = {}

    def _post_curves(self, kf: DriftKalman, day: int, window: np.ndarray, u_obs2: float):
        """Return (p_adj, mean[K, W], var[K, W]) of b over the window after verifying at `day`."""
        m, P = kf.state_at(day)
        S = P[0, 0] + u_obs2
        af = m[0] + np.sqrt(S) * self.z  # K quadrature points of the as-found result
        K = P[:, 0] / S
        m_post = m[None, :] + np.outer(af - m[0], K)  # (K, 2)
        P_post = P - np.outer(K, P[0, :])
        thr = self.site["theta_adj"] * kf.mpe
        adj = np.abs(af) > thr
        mb = m_post[:, 0] - np.where(adj, af, 0.0)
        vb0 = P_post[0, 0] + np.where(adj, kf.u_adj ** 2, 0.0)
        tau = (window - day).astype(float)[None, :]
        mean = mb[:, None] + m_post[:, 1][:, None] * tau
        var = (vb0[:, None] + 2 * P_post[0, 1] * tau + P_post[1, 1] * tau ** 2 + kf.q_b * tau
               + kf.q_beta * tau ** 3 / 3)
        return float(adj.mean()), mean, var

    def _branch_losses(self, iid, day_ver, days, S_mean, S_var, mw, vw, grid0):
        """Expected (inst, pred) losses summed over `days` if instrument iid is verified on day_ver."""
        kf, info = self.filters[iid], self.instruments[iid]
        if days.size == 0:
            return 0.0, 0.0, 0.0
        p_adj, mp, vp = self._post_curves(kf, day_ver, days, kf.obs_var(info.u_ref, info.n_repeat))
        inst = self.C["inst"] * self.w_crit[iid] * prob_abs_exceeds(mp, np.sqrt(vp), kf.mpe).mean(axis=0).sum()
        pred = 0.0
        si = self.s[iid]
        if self.C["pred"] > 0 and si != 0.0:
            idx = days - grid0
            rest_m = S_mean[idx] - si * mw[iid][idx]
            rest_v = S_var[idx] - si ** 2 * vw[iid][idx]
            pred = self.C["pred"] * prob_abs_exceeds(rest_m[None, :] + si * mp,
                                                     np.sqrt(np.maximum(rest_v[None, :] + si ** 2 * vp, 0)),
                                                     self.tau).mean(axis=0).sum()
        return p_adj, inst, pred

    def _wait_losses(self, iid, days, S_mean, S_var, mw, vw, grid0):
        idx = days - grid0
        kf = self.filters[iid]
        inst = self.C["inst"] * self.w_crit[iid] * prob_abs_exceeds(mw[iid][idx], np.sqrt(vw[iid][idx]), kf.mpe).sum()
        pred = 0.0
        if self.C["pred"] > 0 and self.s[iid] != 0.0:
            pred = self.C["pred"] * prob_abs_exceeds(S_mean[idx], np.sqrt(S_var[idx]), self.tau).sum()
        return inst, pred

    def _ver_cost(self, p_adj):
        return self.C["ver"] + p_adj * (self.C["adj"] + self.C["down"] * self.site["downtime"])

    def trigger(self, day, obs):
        out = {}
        ids = list(self.filters)
        lead_max = max(self._lead(i) for i in ids)
        grid = np.arange(day, day + lead_max + self.h)
        mw, vw = {}, {}
        for iid in ids:
            mu, sd = self.filters[iid].forecast(grid)
            mw[iid], vw[iid] = mu, sd ** 2
        S_mean = sum(self.s[i] * mw[i] for i in ids)
        S_var = sum(self.s[i] ** 2 * vw[i] for i in ids)
        args = (S_mean, S_var, mw, vw, day)
        D = self.defer
        skip = getattr(self, "_skip", set())
        for iid in ids:
            if iid in skip:
                continue
            W = self._window(day, iid)
            wi, wp = self._wait_losses(iid, W, *args)
            L_wait = wi + wp
            p_now, ni, np_ = self._branch_losses(iid, day, W, *args)
            L_now = self._ver_cost(p_now) + ni + np_
            # defer: wait D days, then verify (window split at the deferred arrival). Only needed
            # when verifying now beats waiting (exact short-circuit; L_defer = nan otherwise).
            if not L_now < L_wait:
                L_defer = np.nan
            elif D > 0:
                di, dp = self._wait_losses(iid, W[:D], *args)
                p_d, li, lp = self._branch_losses(iid, day + D, W[D:], *args)
                L_defer = di + dp + self._ver_cost(p_d) + li + lp
            else:
                L_defer = np.inf
            self.last_eval[iid] = {"day": day, "L_wait": float(L_wait), "L_verify_now": float(L_now),
                                   "L_defer": float(L_defer), "p_adjust": p_now}
            if L_now < L_wait and L_now <= L_defer:
                out[iid] = (f"expected loss over next {self.h} d: verify now {L_now:.2f} < no verification "
                            f"{L_wait:.2f} and < verify in {D} d {L_defer:.2f} (Pr(adjust) {p_now:.2f})")
        return out


class OraclePolicy(Policy):
    """Undeployable reference (protocol 'O'). Sees the TRUE systematic error of the installed unit
    over the window (no-intervention path) and applies the same expected-loss comparison with
    realised indicators instead of probabilities. A verification only helps if the site rule will
    adjust (|e_sys(t)| > theta x MPE), so the oracle never verifies otherwise. It is myopic
    (one window), so it is a strong reference, not a proven optimum."""

    name = "oracle"
    privileged = True
    uses_model = True

    def __init__(self, model, horizon_days: float = 30.0, respect_max_interval: bool = True):
        self.model, self.h, self.respect_max = model, int(horizon_days), respect_max_interval

    def reset(self, instruments, training, cfg):
        super().reset(instruments, training, cfg)
        c = cfg.costs
        self.C = c
        self.w_crit = {i.id: c.criticality_weight[i.criticality] for i in instruments}
        self.theta = cfg.adjust_threshold_frac
        self.tau = cfg.downstream_tolerance
        self.s = model_sensitivity(self.model, training, instruments)
        self.pending: dict[str, int] = {}
        self.truth = None

    def attach_truth(self, truth) -> None:
        self.truth = truth

    def on_result(self, res):
        super().on_result(res)
        if res.kind == "verify":
            self.pending.pop(res.instrument_id, None)

    def decide(self, day, obs):
        if self.truth is None:
            raise RuntimeError("oracle requires privileged truth access")
        ids = list(self.instruments)
        lead_max = max(int(self.instruments[i].ref_delay_days) for i in ids)
        grid = np.arange(day, day + lead_max + self.h)
        e = {i: self.truth.e_sys(i, grid) for i in ids}
        S = sum(self.s[i] * e[i] for i in ids)
        out = []
        due = set(self._max_interval_due(day)) if self.respect_max else set()
        for iid in ids:
            if iid in self.pending:
                continue
            info = self.instruments[iid]
            idx = np.arange(info.ref_delay_days, info.ref_delay_days + self.h)
            reason = None
            if iid in due:
                reason = "maximum review interval reached"
            elif abs(e[iid][0]) > self.theta * info.mpe:
                post = e[iid][idx] - e[iid][0]
                L_wait = (self.C.inst_violation_per_day * self.w_crit[iid] * np.sum(np.abs(e[iid][idx]) > info.mpe)
                          + self.C.pred_violation_per_day * np.sum(np.abs(S[idx]) > self.tau))
                S_post = S[idx] - self.s[iid] * e[iid][idx] + self.s[iid] * post
                L_ver = (self.C.verification + self.C.adjustment + self.C.downtime_per_day
                         + self.C.inst_violation_per_day * self.w_crit[iid] * np.sum(np.abs(post) > info.mpe)
                         + self.C.pred_violation_per_day * np.sum(np.abs(S_post) > self.tau))
                if L_ver < L_wait:
                    reason = f"ORACLE (true e_sys): wait {L_wait:.2f} > verify {L_ver:.2f}"
            if reason:
                self.pending[iid] = day
                out.append(Action(iid, "verify", reason))
        return out
