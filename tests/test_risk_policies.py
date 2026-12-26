import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from calibrisk.decisions import (ExpectedLossPolicy, InstrumentRiskPolicy, OraclePolicy, SensitivityWeightedPolicy,
                                 TTDPolicy)
from calibrisk.decisions.base import Policy
from calibrisk.decisions.risk import model_sensitivity, prob_abs_exceeds
from calibrisk.experiment import _check_seeds, make_policy, policy_needs_model, run_grid
from calibrisk.prediction import DownstreamModel
from calibrisk.simulation import Simulator, load_scenario, simulate
from calibrisk.tuning import GRID_POINTS, GRIDS, select

CFG = Path(__file__).resolve().parents[1] / "configs" / "scenario_ad_default.yaml"


@pytest.fixture(scope="module")
def setup():
    cfg = load_scenario(CFG)
    sim = Simulator(cfg, 0)
    feats = [s.model_input for s in cfg.instruments if s.model_input]
    ridge = DownstreamModel.fit(sim.training_frame, feats, "ridge")
    gbm = DownstreamModel.fit(sim.training_frame, feats, "gbm")
    return cfg, sim, ridge, gbm


def test_prob_abs_exceeds():
    assert prob_abs_exceeds(0.0, 1.0, 1.959964) == pytest.approx(0.05, abs=1e-6)
    assert prob_abs_exceeds(0.3, 0.2, 0.5) == pytest.approx(norm.sf(1) + norm.cdf(-4))


def test_model_sensitivity(setup):
    cfg, sim, ridge, gbm = setup
    s = model_sensitivity(ridge, sim.training_frame, sim.infos)
    w = dict(zip(ridge.features, ridge.linear_weights))
    assert s["AT-201"] == pytest.approx(w["pH"]) and s["TT-102"] == 0.0
    sg = model_sensitivity(gbm, sim.training_frame, sim.infos)
    assert np.isfinite(list(sg.values())).all() and sg["TT-102"] == 0.0


def test_simulator_reuse_matches_fresh_run(setup):
    cfg, sim, ridge, _ = setup
    a = sim.run(make_policy("rinst:0.1:30"))
    sim.run(make_policy("fixed:30"))
    b = sim.run(make_policy("rinst:0.1:30"))
    c = simulate(cfg, 0, make_policy("rinst:0.1:30"))
    assert a.events.equals(b.events) and a.events.equals(c.events)


@pytest.mark.parametrize("spec", ["ttd:30", "rinst:0.1:30", "swh:0.1:30", "eloss:30", "eloss:30:0", "oracle:30",
                                  "rinst:0.1:30:red"])
def test_all_policies_respect_max_interval_and_give_reasons(setup, spec):
    cfg, sim, ridge, _ = setup
    res = sim.run(make_policy(spec, ridge))
    for iid in res.instrument_ids:
        v = res.events[(res.events.instrument_id == iid) & (res.events.kind == "verify")]
        avail = [0] + sorted(v.day_available)
        mx = cfg.instrument(iid).max_review_interval_days
        # gap between a result and the next request is bounded by the max interval
        req = sorted(v.day_measured)
        last = 0
        for d in req:
            assert d - last <= mx
            last = res.events.loc[(res.events.instrument_id == iid) & (res.events.day_measured == d), "day_available"].iloc[0]
    assert res.events.reason.str.len().min() > 0
    assert res.rejected_actions == 0


def test_lower_risk_threshold_means_more_verifications(setup):
    cfg, sim, _, _ = setup
    n = [len(sim.run(InstrumentRiskPolicy(p, 30)).events) for p in (0.5, 0.2, 0.05)]
    assert n[0] <= n[1] <= n[2] and n[0] < n[2]


def test_cpred_zero_ignores_the_downstream_model(setup):
    """Circularity safeguard: with C_pred = 0 the proposed rule must not depend on the model."""
    cfg, sim, ridge, gbm = setup
    a = sim.run(ExpectedLossPolicy(ridge, 60, pred_cost_scale=0.0))
    b = sim.run(ExpectedLossPolicy(gbm, 60, pred_cost_scale=0.0))
    assert a.events.equals(b.events)
    assert not policy_needs_model("eloss:60:0") and policy_needs_model("eloss:60")
    c = sim.run(ExpectedLossPolicy(ridge, 60, pred_cost_scale=1.0))
    assert not a.events.equals(c.events)  # and the downstream term does change decisions


def test_expected_loss_never_verifies_when_verification_cannot_help(setup):
    """If the site rule can never adjust (theta huge), a verification changes nothing physically;
    by the tower property it cannot reduce expected loss, so only max-interval verifications occur."""
    cfg, _, ridge, _ = setup
    c2 = dataclasses.replace(cfg, adjust_threshold_frac=1e6, replace_threshold_frac=1e7)
    res = Simulator(c2, 0).run(ExpectedLossPolicy(ridge, 90))
    assert len(res.events) > 0
    assert res.events.reason.str.startswith("maximum review interval").all()


def test_sensitivity_weighting_lowers_threshold_for_sensitive_inputs(setup):
    cfg, sim, ridge, _ = setup
    p = SensitivityWeightedPolicy(ridge, 0.1, 30)
    p.reset(sim.infos, sim.training_frame, cfg)
    assert p._threshold("TT-102") == pytest.approx(min(0.1 / 0.25, 0.99))  # non-input: floor weight
    w = {i: p.weight[i] for i in ("TT-101", "AT-201", "FT-301", "TT-401")}
    assert np.mean(list(w.values())) == pytest.approx(1.0)
    assert p._threshold("TT-401") > p._threshold(max(w, key=w.get))


def test_truth_is_only_given_to_privileged_policies(setup):
    cfg, sim, ridge, _ = setup

    class Snoop(Policy):
        name = "snoop"
        got = False

        def attach_truth(self, t):
            Snoop.got = True

        def decide(self, day, obs):
            return []

    sim.run(Snoop())
    assert Snoop.got is False
    o = OraclePolicy(ridge, 30)
    sim.run(o)
    assert o.truth is not None


def test_oracle_only_verifies_when_an_adjustment_will_follow(setup):
    cfg, sim, ridge, _ = setup
    res = sim.run(OraclePolicy(ridge, 30, respect_max_interval=False))
    ev = res.events
    assert len(ev) > 0
    assert (np.abs(ev.true_e_sys_at_measure) > cfg.adjust_threshold_frac * ev.mpe).all()


def test_ttd_uses_point_forecast_only(setup):
    cfg, sim, _, _ = setup
    p = TTDPolicy(margin_days=30)
    p.reset(sim.infos, sim.training_frame, cfg)
    assert p.trigger(10, None) == {}  # prior drift mean 0: no forecast crossing yet


def test_tuning_grids_have_equal_budget_and_selection_works():
    assert all(len(v) == GRID_POINTS for v in GRIDS.values())
    df = pd.DataFrame({"policy_spec": ["fixed:30", "fixed:30", "fixed:60", "fixed:60"], "model": "ridge",
                       "cost_total": [10, 12, 8, 9], "mpe_violation_days": [0, 0, 50, 60], "n_verify": [5, 5, 3, 3],
                       "seed": [0, 1, 0, 1]})
    assert select(df).policy_spec.iloc[0] == "fixed:60"
    assert select(df, mpe_budget_days=10).policy_spec.iloc[0] == "fixed:30"


def test_test_seeds_are_locked(tmp_path):
    with pytest.raises(PermissionError):
        _check_seeds([1000], "dev")
    with pytest.raises(PermissionError):  # no lock file -> refused
        run_grid(CFG, [1000], ["fixed:90"], ["ridge"], seed_set="test", out_dir=tmp_path,
                 lock_file=tmp_path / "absent.json")
    with pytest.raises(PermissionError):  # outside the pre-registered test range
        _check_seeds([1200], "test", tmp_path / "absent.json")


def test_lock_detects_any_change(tmp_path):
    import json
    from calibrisk import lock
    lf = tmp_path / "lock.json"
    man = lock.current_manifest()
    k = next(iter(man))
    lf.write_text(json.dumps({"files": man}), encoding="utf-8")
    assert lock.verify_lock(lf) == (True, [])
    bad = dict(man)
    bad[k] = "0" * 64
    lf.write_text(json.dumps({"files": bad}), encoding="utf-8")
    ok, problems = lock.verify_lock(lf)
    assert not ok and problems == [f"changed: {k}"]


def test_runner_shares_one_simulation_for_model_independent_policies(tmp_path):
    df, _ = run_grid(CFG, [0], ["fixed:90", "eloss:30"], ["ridge", "gbm"], out_dir=tmp_path, n_jobs=1,
                     register=False)
    f = df[df.policy_spec == "fixed:90"]
    assert f.n_verify.nunique() == 1 and set(f.decision_model) == {"none"}
    e = df[df.policy_spec == "eloss:30"]
    assert set(e.decision_model) == {"ridge", "gbm"} and (e.model == e.decision_model).all()
