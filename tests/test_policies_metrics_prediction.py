from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibrisk.decisions import FixedIntervalPolicy, IntermediateCheckPolicy, StaircasePolicy
from calibrisk.decisions.costs import total_cost
from calibrisk.evaluation.metrics import _episodes, evaluate, measurement_metrics
from calibrisk.prediction.models import DownstreamModel, bias_injection_impact, finite_difference_sensitivity
from calibrisk.simulation.config import CostModel, apply_overrides, load_scenario, scenario_from_dict
from calibrisk.simulation.simulator import VerificationResult, simulate

CFG = Path(__file__).resolve().parents[1] / "configs" / "scenario_ad_default.yaml"


@pytest.fixture(scope="module")
def cfg():
    return load_scenario(CFG)


# ---------------------------------------------------------------- policies
def test_fixed_interval_schedule_is_exact(cfg):
    r = simulate(cfg, 0, FixedIntervalPolicy(100))
    days = sorted(r.events[r.events.instrument_id == "FT-301"].day_measured)
    assert days == list(range(100, cfg.horizon_days, 100))


def test_fixed_interval_capped_by_max_review(cfg):
    r = simulate(cfg, 0, FixedIntervalPolicy(10_000))
    ph = r.events[r.events.instrument_id == "AT-201"]
    assert ph.day_measured.min() == cfg.instrument("AT-201").max_review_interval_days


def test_staircase_extends_and_shortens(cfg):
    p = StaircasePolicy(100, p=0.5, extend=1.5, shorten=0.5, min_interval_days=10)
    sim_infos = __import__("calibrisk.simulation.simulator", fromlist=["Simulator"]).Simulator(cfg, 0).infos
    p.reset(sim_infos, pd.DataFrame(), cfg)
    mpe = cfg.instrument("FT-301").mpe
    p.on_result(VerificationResult("FT-301", "verify", 100, 100, 0.1 * mpe, 0.1, 5, "pass"))
    assert p.interval["FT-301"] == pytest.approx(150)
    p.on_result(VerificationResult("FT-301", "verify", 250, 250, 0.9 * mpe, 0.1, 5, "adjust", 0.0))
    assert p.interval["FT-301"] == pytest.approx(75)
    for _ in range(10):
        p.on_result(VerificationResult("FT-301", "verify", 300, 300, 0.9 * mpe, 0.1, 5, "adjust", 0.0))
    assert p.interval["FT-301"] == pytest.approx(10)  # floor
    for _ in range(20):
        p.on_result(VerificationResult("FT-301", "verify", 300, 300, 0.0, 0.1, 5, "pass"))
    assert p.interval["FT-301"] == pytest.approx(cfg.instrument("FT-301").max_review_interval_days)


def test_intermediate_check_respects_max_review_interval(cfg):
    r = simulate(cfg, 4, IntermediateCheckPolicy(30, g=10.0))  # checks never escalate
    for iid in r.instrument_ids:
        v = sorted(r.events[(r.events.instrument_id == iid) & (r.events.kind == "verify")].day_measured)
        gaps = np.diff([0] + v)
        assert np.all(gaps <= cfg.instrument(iid).max_review_interval_days)
    assert (r.events.kind == "check").sum() > 0


# ---------------------------------------------------------------- costs & metrics
def test_cost_arithmetic():
    ev = pd.DataFrame({"kind": ["verify", "verify", "check"], "outcome": ["adjust", "replace", "check"]})
    c = CostModel(verification=2, intermediate_check=0.5, adjustment=1, replacement=10, downtime_per_day=3,
                  inst_violation_per_day=0.1, pred_violation_per_day=0.2)
    out = total_cost(ev, {"A": 10, "B": 5}, {"A": "high", "B": "low"}, pred_violation_days=20,
                     downtime_days=2, costs=c)
    expected = 2 * 2 + 0.5 + 1 + 10 + 3 * 2 + 0.1 * (2.0 * 10 + 0.5 * 5) + 0.2 * 20
    assert out["cost_total"] == pytest.approx(expected)


def test_episode_detection():
    m = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert _episodes(m) == [(1, 3), (5, 6), (7, 10)]
    assert _episodes(np.zeros(4, bool)) == []


def test_measurement_metrics_definitions(cfg):
    r = simulate(cfg, 2, FixedIntervalPolicy(60))
    mm = measurement_metrics(r, cfg)
    for _, row in mm.iterrows():
        iid = row.instrument_id
        mpe = cfg.instrument(iid).mpe
        j = r.instrument_ids.index(iid)
        assert row.mpe_violation_days == int((np.abs(r.truth.e_sys[j]) > mpe).sum())
        ver = r.events[(r.events.instrument_id == iid) & (r.events.kind == "verify")]
        assert row.n_unnecessary_verify == int((np.abs(ver.true_e_sys_at_measure) < 0.5 * mpe).sum())
        assert row.n_missed_episodes <= row.n_episodes


# ---------------------------------------------------------------- downstream model
@pytest.fixture(scope="module")
def trained(cfg):
    r = simulate(cfg, 0, FixedIntervalPolicy(90))
    feats = [s.model_input for s in cfg.instruments if s.model_input]
    return r, feats


def test_ridge_weights_reproduce_predictions_and_bias_propagation(trained):
    r, feats = trained
    m = DownstreamModel.fit(r.training_frame, feats, "ridge")
    X = r.deployment_inputs_healthy[feats].to_numpy(float)
    w = m.linear_weights
    pred = m.predict(X)
    b0 = pred[0] - X[0] @ w
    np.testing.assert_allclose(pred, X @ w + b0, rtol=1e-10, atol=1e-8)
    # analytical: constant bias d on input i shifts every prediction by exactly w_i * d
    out = bias_injection_impact(m, X, r.truth.y_true, "Q_feed", 2.0)
    assert out["mean_abs_delta_pred"] == pytest.approx(abs(w[feats.index("Q_feed")] * 2.0), rel=1e-9)
    sens = finite_difference_sensitivity(m, X[:50], {f: 0.1 for f in feats})
    np.testing.assert_allclose(sens.mean_derivative, w, rtol=1e-6)


def test_models_fit_on_training_period_only(trained, cfg):
    r, feats = trained
    assert r.training_frame.day.max() < 0
    m = DownstreamModel.fit(r.training_frame, feats, "gbm")
    ev = evaluate(r, cfg, m)
    s = ev["summary"]
    assert np.isfinite(s["pred_rmse"]) and s["pred_rmse_healthy"] > 0
    assert 0 <= s["pred_violation_days"] <= cfg.horizon_days


def test_imputation_is_causal(trained):
    r, feats = trained
    m = DownstreamModel.fit(r.training_frame, feats, "ridge")
    df = pd.DataFrame({f: [1.0, np.nan, 3.0] for f in feats})
    X = m.impute(df)
    assert np.all(X[1] == 1.0)  # carried forward, not interpolated from the future


def test_config_overrides_and_hash(cfg):
    import yaml
    d = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    d2 = apply_overrides(d, {"heterogeneity": 1.0, "instruments.*.u_ref_frac": 0.5,
                             "instruments.AT-201.ref_delay_days": 14, "costs.verification": 3.0})
    c2 = scenario_from_dict(d2)
    assert c2.heterogeneity == 1.0 and all(s.u_ref_frac == 0.5 for s in c2.instruments)
    assert c2.instrument("AT-201").ref_delay_days == 14 and c2.instrument("TT-101").ref_delay_days == 0
    assert c2.costs.verification == 3.0
    assert c2.hash() != cfg.hash() and load_scenario(CFG).hash() == cfg.hash()
