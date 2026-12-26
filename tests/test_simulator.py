import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest

from calibrisk.decisions import FixedIntervalPolicy, IntermediateCheckPolicy, NeverPolicy
from calibrisk.decisions.base import Policy
from calibrisk.simulation.config import InstrumentSpec, ScenarioConfig, load_scenario
from calibrisk.simulation.simulator import (
    Action, GroundTruth, ObservationView, Simulator, draw_unit, simulate,
)

CFG = Path(__file__).resolve().parents[1] / "configs" / "scenario_ad_default.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_scenario(CFG)


class Recorder(Policy):
    """Wraps a policy and records every action and every visible reading length."""

    def __init__(self, inner):
        self.inner, self.name, self.log, self.lengths = inner, inner.name, [], []

    def reset(self, instruments, training, cfg):
        self.inner.reset(instruments, training, cfg)

    def decide(self, day, obs):
        self.lengths.append(len(obs.readings(obs.instruments[0].id)))
        acts = self.inner.decide(day, obs)
        self.log += [(day, a.instrument_id, a.kind) for a in acts]
        return acts

    def on_result(self, res):
        self.inner.on_result(res)


def test_determinism(cfg):
    a = simulate(cfg, 7, FixedIntervalPolicy(60))
    b = simulate(cfg, 7, FixedIntervalPolicy(60))
    assert a.events.equals(b.events)
    np.testing.assert_array_equal(a.observed, b.observed)


def test_common_random_numbers_across_policies(cfg):
    a = simulate(cfg, 3, NeverPolicy())
    b = simulate(cfg, 3, FixedIntervalPolicy(60))
    np.testing.assert_array_equal(a.truth.latent, b.truth.latent)
    np.testing.assert_array_equal(a.truth.y_true, b.truth.y_true)
    # identical world until the first intervention takes effect
    first = int(b.events.day_available.min())
    np.testing.assert_array_equal(a.observed[:, : first + 1], b.observed[:, : first + 1])
    np.testing.assert_array_equal(a.truth.bias[:, : first + 1], b.truth.bias[:, : first + 1])


def test_causality_future_truth_cannot_change_past_decisions(cfg):
    """Leakage test: perturbing the latent process after day T* must not change any decision
    or observation before T*."""
    T = 200

    def run(perturb):
        sim = Simulator(cfg, 11)
        if perturb:
            for k in ["T_dig", "pH", "Q_feed"]:
                sim.proc[k][T:] += 3.0
        rec = Recorder(IntermediateCheckPolicy(14, g=0.5))
        res = sim.run(rec)
        return rec, res

    r0, s0 = run(False)
    r1, s1 = run(True)
    assert [x for x in r0.log if x[0] < T] == [x for x in r1.log if x[0] < T]
    np.testing.assert_array_equal(s0.observed[:, :T], s1.observed[:, :T])
    assert [x for x in r0.log] != [x for x in r1.log] or not np.array_equal(s0.observed, s1.observed)


def test_policy_sees_only_causal_data_and_no_ground_truth(cfg):
    rec = Recorder(FixedIntervalPolicy(90))
    simulate(cfg, 1, rec)
    assert rec.lengths == list(range(1, cfg.horizon_days + 1))
    # the view and the policy API expose no GroundTruth-typed object
    for name, member in inspect.getmembers(ObservationView):
        if isinstance(member, property):
            assert "GroundTruth" not in str(inspect.signature(member.fget).return_annotation)
    for meth in ["reset", "decide", "on_result"]:
        sig = inspect.signature(getattr(Policy, meth))
        assert "GroundTruth" not in str(sig)


def test_readings_view_is_read_only(cfg):
    class Tamper(Policy):
        name = "tamper"

        def decide(self, day, obs):
            if day == 5:
                obs.readings("TT-101")[0] = 999.0
            return []

    with pytest.raises(ValueError):
        simulate(cfg, 0, Tamper())


def _single(**kw) -> ScenarioConfig:
    base = dict(id="X", quantity="temperature", unit="degC", mpe=1.0, resolution=1e-6, sigma0=0.05,
                range_min=0, range_max=100, latent="T_dig", model_input=None, time_to_mpe_median_days=1e9,
                drift_type="linear", u_install_frac=3.0, u_ref_frac=0.1, n_repeat=4, max_review_interval_days=1e9)
    base.update(kw)
    return ScenarioConfig(name="single", instruments=[InstrumentSpec(**base)], horizon_days=5, pre_days=10,
                          heterogeneity=0.0, replace_threshold_frac=1e9, adjust_threshold_frac=0.0,
                          u_adj_frac=0.05, adjustment_downtime_days=0)


class VerifyOnDay1(Policy):
    name = "verify_day1"

    def decide(self, day, obs):
        return [Action("X", "verify")] if day == 1 else []


def test_adjustment_does_not_remove_bias_exactly_residual_matches_budget():
    """After an adjustment, the residual systematic error is NOT zero. Its spread across worlds
    must equal sqrt(u_ref^2 + u_adj^2 + sigma^2/n) (the as-left uncertainty budget)."""
    cfg = _single()
    res = [simulate(cfg, s, VerifyOnDay1()) for s in range(600)]
    resid = np.array([r.events.true_e_sys_after.iloc[0] for r in res])
    before = np.array([r.events.true_e_sys_at_measure.iloc[0] for r in res])
    assert np.all(np.array([r.events.outcome.iloc[0] for r in res]) == "adjust")
    assert np.std(before) > 1.0  # large initial offsets were present
    expected = np.sqrt(0.1 ** 2 + 0.05 ** 2 + 0.05 ** 2 / 4)
    assert np.std(resid) == pytest.approx(expected, rel=0.12)
    assert np.all(resid != 0.0)


def test_reference_bias_is_transferred_into_the_instrument():
    cfg = _single(ref_bias_frac=0.3)
    resid = np.array([simulate(cfg, s, VerifyOnDay1()).events.true_e_sys_after.iloc[0] for s in range(300)])
    assert np.mean(resid) == pytest.approx(0.3, abs=0.03)


def test_verification_without_adjustment_leaves_instrument_unchanged():
    cfg = _single(u_install_frac=0.01)
    cfg.adjust_threshold_frac = 10.0  # everything passes
    a = simulate(cfg, 5, VerifyOnDay1())
    b = simulate(cfg, 5, NeverPolicy())
    assert a.events.outcome.iloc[0] == "pass"
    np.testing.assert_array_equal(a.truth.bias, b.truth.bias)


def test_as_left_cannot_reveal_reference_error():
    cfg = _single(ref_bias_frac=0.3)
    r = simulate(cfg, 2, VerifyOnDay1())
    ev = r.events.iloc[0]
    # as-left is measured against the same biased standard: it reads near 0 although the
    # true residual is near +0.3 MPE
    assert abs(ev.as_left) < 0.2 and ev.true_e_sys_after > 0.1


def test_reference_delay_and_replacement():
    cfg = _single(ref_delay_days=2)
    cfg.replace_threshold_frac = 0.5
    r = simulate(cfg, 0, VerifyOnDay1())
    ev = r.events.iloc[0]
    assert ev.day_available == ev.day_measured + 2
    assert ev.outcome == "replace"
    assert r.truth.unit_generation[0, -1] == 1


def test_stuck_sensor_is_constant(cfg):
    spec = dataclasses.replace(cfg.instruments[3], p_stuck_per_year=1e6)  # stuck almost immediately
    c = dataclasses.replace(cfg, instruments=[spec])
    r = simulate(c, 0, NeverPolicy())
    obs = r.observed[0, 5:]
    obs = obs[np.isfinite(obs)]
    assert np.unique(obs).size == 1


def test_zero_heterogeneity_gives_identical_drift_rates(cfg):
    spec = cfg.instruments[0]
    rates = {abs(draw_unit(0, spec, g, 0.0, 100).beta) for g in range(5)}
    assert len({round(r, 12) for r in rates}) == 1
    rates_h = {abs(draw_unit(0, spec, g, 1.0, 100).beta) for g in range(5)}
    assert len(rates_h) == 5


def test_correlated_reference_errors_shared_within_group(cfg):
    c = dataclasses.replace(cfg, correlated_reference=True)
    sim = Simulator(c, 0)
    e1, _ = sim._reference_error(c.instrument("TT-101"), 10, "verify")
    e2, _ = sim._reference_error(c.instrument("TT-102"), 10, "verify")
    assert e1 == e2  # same working standard, same day, same u
    sim2 = Simulator(cfg, 0)
    f1, _ = sim2._reference_error(cfg.instrument("TT-101"), 10, "verify")
    f2, _ = sim2._reference_error(cfg.instrument("TT-102"), 10, "verify")
    assert f1 != f2


def test_training_period_is_strictly_before_deployment(cfg):
    sim = Simulator(cfg, 0)
    assert sim.training_frame.day.max() < 0
    labels = sim._labels
    assert all(l.day_available >= l.day_sampled for l in labels)
