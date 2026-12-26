from pathlib import Path

import numpy as np
import pytest

from calibrisk.drift import (IDENT_INSUFFICIENT, IDENT_REDUNDANT, IDENT_REFERENCE, DriftKalman, RedundancyMonitor,
                             assess_identifiability, cusum, ewma)
from calibrisk.simulation import Simulator, load_scenario
from calibrisk.simulation.simulator import VerificationResult

CFG = Path(__file__).resolve().parents[1] / "configs" / "scenario_ad_default.yaml"


def _kf(**kw):
    base = dict(mpe=1.0, repeatability=0.05, n_repeat=4, u_ref=0.05, stated_drift_per_day=1 / 200)
    base.update(kw)
    return DriftKalman(**base)


def _res(day, af, outcome="pass", avail=None, al=None, kind="verify", u=0.05):
    return VerificationResult("X", kind, day, day if avail is None else avail, af, u, 4, outcome, al)


def test_kalman_learns_linear_rate():
    kf = _kf(rw_frac=0.0, rate_q_frac=0.0)
    beta = 0.004
    for d in range(30, 301, 30):
        kf.add_result(_res(d, beta * d))
    assert kf.m[1] == pytest.approx(beta, rel=0.05)
    mean, sd = kf.forecast([400])
    assert mean[0] == pytest.approx(1.6, rel=0.05)


def test_forecast_uncertainty_grows_with_horizon():
    kf = _kf()
    _, sd = kf.forecast([0, 30, 90, 365])
    assert np.all(np.diff(sd) > 0)


def test_adjustment_is_a_control_input_and_as_left_is_observed():
    kf = _kf()
    kf.add_result(_res(100, 0.7, outcome="adjust", al=0.02))
    assert abs(kf.m[0]) < 0.1  # bias estimate moved from ~0.7 to near the as-left value
    kf2 = _kf()
    kf2.add_result(_res(100, 0.7, outcome="pass"))
    assert kf2.m[0] == pytest.approx(0.7, abs=0.1)
    assert kf.m[1] == pytest.approx(kf2.m[1], rel=0.05)  # learned drift rate survives the adjustment


def test_replacement_resets_to_prior():
    kf = _kf()
    kf.add_result(_res(100, 0.7))
    kf.add_result(_res(150, 1.2, outcome="replace", al=0.0))
    assert abs(kf.m[1]) < 1e-3 and kf.P[1, 1] > 0.5 * kf.s_beta ** 2


def test_out_of_order_arrival_equals_in_order():
    a, b = _kf(), _kf()
    r1 = _res(100, 0.3, avail=114)  # delayed verification
    r2 = _res(105, 0.33, kind="check", u=0.3)  # check measured later, available first
    a.add_result(r2); a.add_result(r1)
    b.add_result(r1); b.add_result(r2)
    np.testing.assert_allclose(a.m, b.m)
    np.testing.assert_allclose(a.P, b.P)


def test_filter_intervals_are_calibrated_when_model_is_correct():
    """Generate data from the filter's own prior model; the 95 % predictive interval at a
    future day must cover the truth about 95 % of the time."""
    rng = np.random.default_rng(0)
    kf0 = _kf()
    hits = 0
    N = 400
    for _ in range(N):
        kf = _kf()
        b = rng.normal(0, np.sqrt(kf._prior()[1][0, 0]))
        beta = rng.normal(0, kf0.s_beta)
        t, path = 0, {}
        for d in range(1, 241):
            beta += rng.normal(0, np.sqrt(kf.q_beta))
            b += beta + rng.normal(0, np.sqrt(kf.q_b))
            path[d] = b
        for d in (60, 120, 180):
            kf.add_result(_res(d, path[d] + rng.normal(0, np.sqrt(kf.obs_var(0.05)))))
        m, sd = kf.forecast([240])
        hits += abs(path[240] - m[0]) <= 1.96 * sd[0]
    assert hits / N == pytest.approx(0.95, abs=0.03)


def test_ttd_crossing_time():
    kf = _kf(rw_frac=0.0, rate_q_frac=0.0)
    for d in (50, 100, 150):
        kf.add_result(_res(d, 0.002 * d))
    assert kf.crossing_time(1.0) == pytest.approx(500, rel=0.05)


def test_cusum_detects_step_and_not_noise():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 400)
    assert cusum(x, 0.0, 1.0).alarm_index is None
    x[200:] += 1.5
    r = cusum(x, 0.0, 1.0)
    assert r.alarm_index is not None and 200 <= r.alarm_index < 230 and r.direction == 1
    e = ewma(np.array([0.0, np.nan, 1.0]), 0.5)
    assert e[1] == 0.0 and e[2] == 0.5


def test_identifiability_statuses():
    a = assess_identifiability(100, None, False, 0.5, 1.0, single_sensor_change=True)
    assert a["status"] == IDENT_INSUFFICIENT and "cannot be attributed" in a["reason"]
    assert assess_identifiability(100, None, True, 0.5, 1.0, False)["status"] == IDENT_REDUNDANT
    assert assess_identifiability(100, 80, False, 0.1, 1.0, False)["status"] == IDENT_REFERENCE


class _View:
    def __init__(self, obs, ids, day):
        self._o, self._ids, self.day = obs, ids, day

    def readings(self, iid):
        return self._o[self._ids.index(iid), : self.day + 1]


def _monitor_run(cfg, seed):
    from calibrisk.decisions import NeverPolicy
    sim = Simulator(cfg, seed)
    res = sim.run(NeverPolicy())
    ids = res.instrument_ids
    a, b = cfg.instrument("TT-101"), cfg.instrument("TT-102")
    mon = RedundancyMonitor("TT-101", "TT-102", float(np.hypot(a.sigma0, b.sigma0)))
    for t in range(cfg.horizon_days):
        if mon.update(t, _View(res.observed, ids, t)):
            return t
    return None


def test_redundancy_separates_process_change_from_drift():
    """A process step (digester setpoint -2 degC on day 365) moves both sensors: the pair-difference
    monitor's alarms must be IDENTICAL with and without the step (invariance), its false-alarm
    rate without drift must be modest, and drift in one sensor must be detected."""
    import dataclasses
    cfg = load_scenario(CFG)
    no_drift = [dataclasses.replace(s, time_to_mpe_median_days=1e9, p_abrupt_per_year=0.0, rw_frac_at_median=0.0,
                                    kappa_amb=0.0)
                for s in cfg.instruments]
    with_step = dataclasses.replace(cfg, instruments=no_drift, process_change=True)
    without = dataclasses.replace(with_step, process_change=False)
    seeds = range(20)
    a1 = [_monitor_run(with_step, s) for s in seeds]
    a0 = [_monitor_run(without, s) for s in seeds]
    assert a1 == a0  # the process change has no effect on the difference monitor
    assert sum(a is not None for a in a0) <= 5  # false alarms over 730 days (observed 3/20, seeds 0-19)
    drifting = [dataclasses.replace(s, time_to_mpe_median_days=200, drift_type="linear", kappa_amb=0.0)
                if s.id == "TT-101" else s for s in no_drift]
    hits = [_monitor_run(dataclasses.replace(with_step, instruments=drifting), s) for s in range(10)]
    assert sum(h is not None for h in hits) >= 9
