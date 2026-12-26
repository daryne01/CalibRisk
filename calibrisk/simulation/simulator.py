"""Closed-loop measurement and intervention simulator (Module B).

Design (research/problem_formulation.md, research/protocol_v0.1.md section 8):

* Common random numbers. Every random draw is keyed by (seed, purpose, instrument, index), so
  the exogenous world (process, noise, drift innovations, reference errors, adjustment
  residuals, replacement units) is identical across policies. Policies differ only in their
  interventions.
* Information sets. Ground truth (latent measurands, true bias, true errors) lives in
  ``GroundTruth`` and is never passed to a policy. Policies see an ``ObservationView``: causal
  readings, reference results after their arrival day, and laboratory labels after their delay.
* Verification is not adjustment. A verification measures the as-found error against an
  uncertain (and possibly biased) reference. A physical adjustment (if the site rule requires it)
  changes the instrument with imprecision u_adj and is followed by an as-left check. Replacement
  installs a new unit with fresh drift characteristics. Recalibration never sets the bias to
  exactly zero.

Each day t, in order:
  1. Readings for day t are produced from the current instrument state.
  2. The policy is asked for actions on day t (it sees data up to and including day t).
  3. Requested verifications and intermediate checks are measured at day t.
  4. Results arriving on day t are released to the policy and the site outcome rule is applied.
     Changes take effect from day t+1.
"""

from __future__ import annotations

import math
import time
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .config import InstrumentSpec, ScenarioConfig
from .process import generate_process

if TYPE_CHECKING:  # pragma: no cover
    from ..decisions.base import Policy

Z0_AMB = 20.0  # reference ambient temperature for cross-sensitivity (degC)


def _key(x) -> int:
    if isinstance(x, (int, np.integer)):
        return int(x) & 0xFFFFFFFF
    return zlib.crc32(str(x).encode())


def rng_for(seed: int, *keys) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([_key(seed)] + [_key(k) for k in keys]))


def quantise(v, r: float):
    return np.round(np.asarray(v) / r) * r


# ------------------------------------------------------------------------------ unit draws
@dataclass
class UnitDraw:
    o0: float
    beta: float  # unit/day
    nonlinear_frac: float
    ttm: float
    rw: np.ndarray  # random-walk path indexed by age (days)
    t_abrupt: float
    abrupt: float
    t_stuck: float

    def drift(self, age: int) -> float:
        a = float(age)
        lin = self.beta * ((1 - self.nonlinear_frac) * a + self.nonlinear_frac * a * a / self.ttm)
        rw = self.rw[min(age, self.rw.size - 1)]
        shift = self.abrupt if a >= self.t_abrupt else 0.0
        return lin + rw + shift


def draw_unit(seed: int, spec: InstrumentSpec, gen: int, heterogeneity: float, horizon: int) -> UnitDraw:
    rng = rng_for(seed, "unit", spec.id, gen)
    mpe = spec.mpe
    z, sgn = rng.normal(), rng.choice([-1.0, 1.0])
    ttm = spec.time_to_mpe_median_days
    beta = sgn * (mpe / ttm) * math.exp(heterogeneity * z)
    dt = spec.drift_type
    nl = spec.nonlinear_frac if dt == "nonlinear" else 0.0
    rw_frac = {"random_walk": 1.0, "mixed": spec.rw_frac_at_median}.get(dt, 0.0)
    if dt == "random_walk":
        beta = 0.0
    q = (rw_frac * mpe) ** 2 / ttm * math.exp(2 * heterogeneity * z) if rw_frac > 0 else 0.0
    rw = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, math.sqrt(q), horizon + 1))]) if q > 0 else np.zeros(horizon + 2)
    p_ab = spec.p_abrupt_per_year / 365.0
    t_ab = rng.exponential(1 / p_ab) if p_ab > 0 else math.inf
    abrupt = rng.choice([-1.0, 1.0]) * spec.abrupt_size_frac * mpe
    p_st = spec.p_stuck_per_year / 365.0
    t_st = rng.exponential(1 / p_st) if p_st > 0 else math.inf
    o0 = rng.normal(0.0, spec.u_install_frac * mpe)
    return UnitDraw(o0, beta, nl, ttm, rw, t_ab, abrupt, t_st)


# ------------------------------------------------------------------------------ public data types
@dataclass(frozen=True)
class Action:
    instrument_id: str
    kind: str  # "verify" | "check"
    reason: str = ""


@dataclass(frozen=True)
class VerificationResult:
    """What the site (and the decision engine) learns from a reference comparison."""

    instrument_id: str
    kind: str
    day_measured: int
    day_available: int
    as_found: float  # mean indication - reference value
    u_reference: float  # stated standard uncertainty of the reference (instrument units)
    n_repeat: int
    outcome: str  # pass | adjust | replace | check
    as_left: float | None = None


@dataclass(frozen=True)
class LabelObservation:
    day_sampled: int
    day_available: int
    value: float
    u: float


@dataclass(frozen=True)
class InstrumentInfo:
    """Public, decision-relevant metadata (no drift parameters, no truth)."""

    id: str
    quantity: str
    unit: str
    mpe: float
    resolution: float
    criticality: str
    max_review_interval_days: float
    model_input: str | None
    reference_group: str
    u_ref: float
    u_check: float
    ref_delay_days: int
    n_repeat: int
    min_check_spacing_days: int
    measurand: str = ""  # which plant quantity it measures (identifies redundant instruments)
    repeatability: float = 0.0  # stated repeatability standard deviation (instrument units)
    stated_drift_per_day: float = 0.0  # stated stability: |drift rate| typical of the population


class ObservationView:
    """Causal, read-only window on what the plant knows at the current day."""

    def __init__(self, sim: "Simulator"):
        self._sim = sim

    @property
    def day(self) -> int:
        return self._sim._day

    @property
    def instruments(self) -> list[InstrumentInfo]:
        return self._sim.infos

    def readings(self, instrument_id: str, window: int | None = None) -> np.ndarray:
        j = self._sim.index[instrument_id]
        hi = self._sim._day + 1
        lo = 0 if window is None else max(0, hi - window)
        arr = self._sim._obs[j, lo:hi].view()
        arr.flags.writeable = False
        return arr

    def training_features(self) -> pd.DataFrame:
        return self._sim.training_frame.copy()

    def results(self, instrument_id: str | None = None) -> list[VerificationResult]:
        return [r for r in self._sim._released if instrument_id is None or r.instrument_id == instrument_id]

    def labels(self) -> list[LabelObservation]:
        d = self._sim._day
        return [l for l in self._sim._labels if l.day_available <= d]

    def last_reference_day(self, instrument_id: str) -> int | None:
        return self._sim._state[instrument_id].last_ref_day


# ------------------------------------------------------------------------------ ground truth
@dataclass
class GroundTruth:
    """Evaluator-only arrays, shape (n_instruments, horizon)."""

    latent: np.ndarray  # measurand Y_i(t)
    bias: np.ndarray  # b_i(t)
    e_sys: np.ndarray  # systematic error of reading = bias + kappa (T_amb - Z0)
    healthy_reading: np.ndarray  # x°: reading the instrument would give in training-time condition
    y_true: np.ndarray  # downstream target (horizon,)
    process: dict[str, np.ndarray]
    unit_generation: np.ndarray


@dataclass
class _InstState:
    gen: int = 0
    install_day: int = 0
    adj_total: float = 0.0
    unit: UnitDraw | None = None
    last_ref_day: int | None = None
    stuck_value: float | None = None
    n_adj: int = 0
    downtime_until: int = -1


@dataclass
class SimulationResult:
    scenario: str
    config_hash: str
    seed: int
    policy: str
    events: pd.DataFrame
    observed: np.ndarray  # (n_inst, horizon) readings seen by the plant (NaN = missing)
    truth: GroundTruth
    instrument_ids: list[str]
    training_frame: pd.DataFrame
    deployment_inputs_observed: pd.DataFrame
    deployment_inputs_healthy: pd.DataFrame
    labels: list[LabelObservation]
    rejected_actions: int
    runtime_s: float
    policy_runtime_s: float
    meta: dict = field(default_factory=dict)


class _TruthAccess:
    """Ground-truth accessor handed ONLY to policies with privileged=True (the oracle).
    e_sys(iid, days) is the true systematic error of the *currently installed* unit on the given
    days assuming no further intervention."""

    def __init__(self, sim: "Simulator"):
        self._sim = sim

    def e_sys(self, instrument_id: str, days) -> np.ndarray:
        sim = self._sim
        j = sim.index[instrument_id]
        s = sim.specs[j]
        days = np.clip(np.asarray(days, int), max(0, sim._state[instrument_id].install_day), sim.H - 1)
        return np.array([sim._bias(j, int(d)) + sim._env(s, int(d)) for d in days])


# ------------------------------------------------------------------------------ simulator
class Simulator:
    def __init__(self, cfg: ScenarioConfig, seed: int):
        self.cfg = cfg
        self.seed = int(seed)
        self.specs = cfg.instruments
        self.index = {s.id: j for j, s in enumerate(self.specs)}
        self.infos = [
            InstrumentInfo(
                id=s.id, quantity=s.quantity, unit=s.unit, mpe=s.mpe, resolution=s.resolution,
                criticality=s.criticality, max_review_interval_days=s.max_review_interval_days,
                model_input=s.model_input, reference_group=s.reference_group,
                u_ref=s.u_ref_frac * s.mpe, u_check=s.u_check_frac * s.mpe,
                ref_delay_days=s.ref_delay_days, n_repeat=s.n_repeat,
                min_check_spacing_days=s.min_check_spacing_days,
                measurand=s.latent, repeatability=s.sigma0,
                stated_drift_per_day=cfg.stability_spec_factor * s.mpe / s.time_to_mpe_median_days,
            )
            for s in self.specs
        ]
        H, P = cfg.horizon_days, cfg.pre_days
        self.H, self.P = H, P
        proc = generate_process(rng_for(seed, "process"), P, H, cfg.process_change,
                                cfg.process_change_day, cfg.process_change_size)
        self.proc_full = proc
        self.proc = {k: v[P:] for k, v in proc.items()}  # deployment part
        n = len(self.specs)
        # instrument-level daily noise and dropout masks (CRN, independent of unit generation)
        self._eps = np.empty((n, P + H))
        self._drop = np.zeros((n, P + H), bool)
        for j, s in enumerate(self.specs):
            r = rng_for(seed, "noise", s.id)
            self._eps[j] = r.normal(0, 1, P + H)
            if s.p_dropout_per_day > 0:
                self._drop[j] = rng_for(seed, "dropout", s.id).random(P + H) < s.p_dropout_per_day
        self.training_frame = self._make_training_frame()
        self._labels = self._make_labels()

    # ---- helpers -------------------------------------------------------------------------
    def _latent(self, spec: InstrumentSpec, full: bool = False) -> np.ndarray:
        src = self.proc_full if full else self.proc
        return src[spec.latent]

    def _env(self, spec: InstrumentSpec, t: int) -> float:
        return spec.kappa_amb * (self.proc["T_amb"][t] - Z0_AMB)

    def _sigma(self, spec: InstrumentSpec, age: int) -> float:
        return spec.sigma0 * (1 + spec.noise_growth_per_year * age / 365.0)

    def _make_training_frame(self) -> pd.DataFrame:
        """Pre-deployment period: instruments well maintained (no drift), daily labelled campaign."""
        P = self.P
        cols = {}
        for j, s in enumerate(self.specs):
            if not s.model_input:
                continue
            Y = self._latent(s, full=True)[:P]
            env = s.kappa_amb * (self.proc_full["T_amb"][:P] - Z0_AMB)
            cols[s.model_input] = quantise(Y + env + s.sigma0 * self._eps[j, :P], s.resolution)
        df = pd.DataFrame(cols)
        r = rng_for(self.seed, "train_labels")
        y = self.proc_full["y"][:P]
        df["y"] = y * (1 + r.normal(0, self.cfg.label_u_rel, P))
        df["day"] = np.arange(-P, 0)
        return df

    def _make_labels(self) -> list[LabelObservation]:
        r = rng_for(self.seed, "labels")
        out = []
        y = self.proc["y"]
        for d in range(0, self.H, self.cfg.label_interval_days):
            noise = r.normal(0, self.cfg.label_u_rel)
            out.append(LabelObservation(d, d + self.cfg.label_delay_days, float(y[d] * (1 + noise)),
                                        float(abs(y[d]) * self.cfg.label_u_rel)))
        return out

    def _bias(self, j: int, t: int) -> float:
        st = self._state[self.specs[j].id]
        return st.unit.o0 + st.unit.drift(t - st.install_day) - st.adj_total

    def _install(self, j: int, day: int, gen: int) -> None:
        s = self.specs[j]
        st = self._state[s.id]
        st.gen, st.install_day, st.adj_total = gen, day, 0.0
        st.unit = draw_unit(self.seed, s, gen, self.cfg.heterogeneity, self.H)
        st.stuck_value = None

    def _indication(self, j: int, t: int, eps: float) -> float:
        """Raw indication for one reading (no missing-data logic)."""
        s = self.specs[j]
        st = self._state[s.id]
        age = t - st.install_day
        if age >= st.unit.t_stuck:
            if st.stuck_value is None:
                st.stuck_value = float(quantise(self._latent(s)[t] + self._bias(j, t) + self._env(s, t), s.resolution))
            return st.stuck_value
        v = self._latent(s)[t] + self._bias(j, t) + self._env(s, t) + self._sigma(s, age) * eps
        return float(quantise(v, s.resolution))

    # ---- reference comparison ------------------------------------------------------------
    def _reference_error(self, spec: InstrumentSpec, t: int, kind: str) -> tuple[float, float]:
        u = (spec.u_ref_frac if kind == "verify" else spec.u_check_frac) * spec.mpe
        if self.cfg.correlated_reference and spec.reference_group:
            r = rng_for(self.seed, "refgrp", spec.reference_group, kind, t)
            z = r.normal()
            nu = z * u  # shared standardised error across the group on the same day
        else:
            nu = rng_for(self.seed, "ref", spec.id, kind, t).normal(0, u)
        bias = spec.ref_bias_frac * spec.mpe if kind == "verify" else 0.0
        return nu + bias, u

    def _measure_error(self, j: int, t: int, kind: str, ref_err: float, tag: str) -> float:
        s = self.specs[j]
        r = rng_for(self.seed, "rep", s.id, kind, tag, t)
        vals = [self._indication(j, t, e) for e in r.normal(0, 1, s.n_repeat)]
        R = self._latent(s)[t] + ref_err
        return float(np.mean(vals) - R)

    # ---- main loop -----------------------------------------------------------------------
    def run(self, policy: "Policy") -> SimulationResult:
        t0 = time.perf_counter()
        H, n = self.H, len(self.specs)
        self._state = {s.id: _InstState() for s in self.specs}
        for j in range(n):
            self._install(j, 0, 0)
        self._obs = np.full((n, H), np.nan)
        self._released: list[VerificationResult] = []
        pending: list[tuple[int, dict]] = []
        bias = np.empty((n, H))
        gen = np.empty((n, H), int)
        events = []
        rejected = 0
        self._day = 0
        view = ObservationView(self)
        policy.reset(self.infos, self.training_frame.copy(), self.cfg)
        if getattr(policy, "privileged", False):
            # Oracle only: explicit, labelled access to ground truth (undeployable reference).
            policy.attach_truth(_TruthAccess(self))
        tp = 0.0
        P = self.P
        for t in range(H):
            self._day = t
            # 1. readings
            for j, s in enumerate(self.specs):
                st = self._state[s.id]
                bias[j, t] = self._bias(j, t)
                gen[j, t] = st.gen
                if self._drop[j, P + t] or t <= st.downtime_until:
                    continue
                self._obs[j, t] = self._indication(j, t, self._eps[j, P + t])
            # 2. policy decisions
            tq = time.perf_counter()
            actions = policy.decide(t, view)
            tp += time.perf_counter() - tq
            # 3. measurements
            for a in actions:
                if a.instrument_id not in self.index or a.kind not in {"verify", "check"}:
                    raise ValueError(f"invalid action {a}")
                j = self.index[a.instrument_id]
                s = self.specs[j]
                st = self._state[s.id]
                if st.last_ref_day is not None and t - st.last_ref_day < s.min_check_spacing_days:
                    rejected += 1
                    continue
                st.last_ref_day = t
                ref_err, u = self._reference_error(s, t, a.kind)
                af = self._measure_error(j, t, a.kind, ref_err, "af")
                delay = s.ref_delay_days if a.kind == "verify" else 0
                pending.append((t + delay, dict(j=j, kind=a.kind, day_measured=t, as_found=af, u=u,
                                                ref_err=ref_err, reason=a.reason,
                                                true_e_sys=bias[j, t] + self._env(s, t))))
            # 4. arrivals and site outcome rule
            due = [p for p in pending if p[0] == t]
            pending = [p for p in pending if p[0] != t]
            for _, p in due:
                j, s = p["j"], self.specs[p["j"]]
                st = self._state[s.id]
                af, kind = p["as_found"], p["kind"]
                outcome, al = "check", None
                cost_adj = cost_repl = 0.0
                if kind == "verify":
                    mpe = s.mpe
                    age = t - st.install_day
                    if abs(af) > self.cfg.replace_threshold_frac * mpe or age >= s.life_days:
                        outcome = "replace"
                        self._install(j, t + 1, st.gen + 1)
                        st.downtime_until = max(st.downtime_until, t + math.ceil(self.cfg.adjustment_downtime_days))
                        cost_repl = 1.0
                    elif abs(af) > self.cfg.adjust_threshold_frac * mpe:
                        outcome = "adjust"
                        omega = rng_for(self.seed, "adj", s.id, st.n_adj).normal(0, self.cfg.u_adj_frac * mpe)
                        st.n_adj += 1
                        st.adj_total += af + omega
                        st.downtime_until = max(st.downtime_until, t + math.ceil(self.cfg.adjustment_downtime_days))
                        cost_adj = 1.0
                    else:
                        outcome = "pass"
                    if outcome in {"adjust", "replace"}:
                        # As-left check against the same working standard: it shares the reference
                        # error of the as-found comparison, so it cannot reveal that error.
                        t_al = t + 1 if outcome == "replace" else t
                        if t_al < H:
                            tag = "al" if outcome == "adjust" else "al_new"
                            al = self._measure_error(j, t_al, "verify", p["ref_err"], tag)
                res = VerificationResult(s.id, kind, p["day_measured"], t, af, p["u"], s.n_repeat, outcome, al)
                self._released.append(res)
                tq = time.perf_counter()
                policy.on_result(res)
                tp += time.perf_counter() - tq
                true_after = self._bias(j, min(t + 1, H - 1)) + self._env(s, min(t + 1, H - 1))
                events.append(dict(instrument_id=s.id, kind=kind, outcome=outcome, reason=p["reason"],
                                   day_measured=p["day_measured"], day_available=t, as_found=af, as_left=al,
                                   u_reference=p["u"], true_e_sys_at_measure=p["true_e_sys"],
                                   true_e_sys_after=true_after, mpe=s.mpe,
                                   adjustment=cost_adj, replacement=cost_repl))
        truth = self._ground_truth(bias, gen)
        res = SimulationResult(
            scenario=self.cfg.name, config_hash=self.cfg.hash(), seed=self.seed, policy=policy.name,
            events=pd.DataFrame(events, columns=[
                "instrument_id", "kind", "outcome", "reason", "day_measured", "day_available", "as_found",
                "as_left", "u_reference", "true_e_sys_at_measure", "true_e_sys_after", "mpe",
                "adjustment", "replacement"]),
            observed=self._obs.copy(), truth=truth, instrument_ids=[s.id for s in self.specs],
            training_frame=self.training_frame.copy(),
            deployment_inputs_observed=self._inputs_frame(self._obs),
            deployment_inputs_healthy=self._inputs_frame(truth.healthy_reading),
            labels=list(self._labels), rejected_actions=rejected,
            runtime_s=time.perf_counter() - t0, policy_runtime_s=tp,
            meta={"pending_at_end": len(pending)},
        )
        return res

    def _inputs_frame(self, arr: np.ndarray) -> pd.DataFrame:
        cols = {s.model_input: arr[j] for j, s in enumerate(self.specs) if s.model_input}
        df = pd.DataFrame(cols)
        df["day"] = np.arange(self.H)
        return df

    def _ground_truth(self, bias: np.ndarray, gen: np.ndarray) -> GroundTruth:
        n, H, P = len(self.specs), self.H, self.P
        latent = np.vstack([self._latent(s) for s in self.specs])
        env = np.vstack([s.kappa_amb * (self.proc["T_amb"] - Z0_AMB) for s in self.specs])
        healthy = np.vstack([
            quantise(latent[j] + env[j] + s.sigma0 * self._eps[j, P:], s.resolution)
            for j, s in enumerate(self.specs)
        ])
        return GroundTruth(latent=latent, bias=bias, e_sys=bias + env, healthy_reading=healthy,
                           y_true=self.proc["y"].copy(), process=self.proc, unit_generation=gen)


def simulate(cfg: ScenarioConfig, seed: int, policy: "Policy") -> SimulationResult:
    return Simulator(cfg, seed).run(policy)
