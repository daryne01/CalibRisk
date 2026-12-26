"""Tests for app/core.py — the logic behind the Streamlit app."""

from datetime import datetime, timezone

import pytest

from app import core

AS_OF = datetime(2026, 12, 26, tzinfo=timezone.utc)


def test_sample_register_loads_and_is_marked_synthetic():
    insts, issues = core.load_sample_register()
    assert issues == [] and len(insts) == 3
    assert all(i.provenance == "SYNTHETIC" for i in insts)
    assert set(core.register_frame(insts).instrument_id) == {"TT-101", "AT-201", "FT-301"}


def test_upload_rejects_unknown_extension():
    with pytest.raises(ValueError):
        core.load_register_bytes(b"{}", "register.txt")


def test_upload_reports_invalid_json_structure():
    insts, issues = core.load_register_bytes(b'{"not_instruments": []}', "r.json")
    assert insts == [] and issues


def test_review_without_history_is_insufficient_evidence():
    insts, _ = core.load_sample_register()
    ft = next(i for i in insts if i.instrument_id == "FT-301")
    r = core.review_instrument(ft, AS_OF)
    assert r["status"] == "INSUFFICIENT_EVIDENCE" and r["kalman"] is None
    assert "no last calibration date" in r["recommendation"]


def test_review_estimates_drift_and_risk_is_a_probability():
    insts, _ = core.load_sample_register()
    tt = next(i for i in insts if i.instrument_id == "TT-101")
    r = core.review_instrument(tt, AS_OF)
    assert r["status"] == "ESTIMATED" and r["n_obs"] == 3
    assert 0.0 <= r["r_inst_now"] <= r["r_inst_horizon"] <= 1.0
    # after the adjustment (as-left +0.03) the history drifts upward: estimate must be positive
    assert r["bias_now"] > 0.03
    curve = core.drift_curve(r)
    assert (curve.hi >= curve.lo).all() and len(curve) > 30


def test_risk_threshold_and_interval_drive_the_recommendation():
    insts, _ = core.load_sample_register()
    tt = next(i for i in insts if i.instrument_id == "TT-101")
    lax = core.review_instrument(tt, AS_OF, core.ReviewAssumptions(p_star=0.99))
    assert lax["recommendation"].startswith("No verification indicated")
    late = core.review_instrument(tt, datetime(2027, 6, 10, tzinfo=timezone.utc), core.ReviewAssumptions(p_star=0.99))
    assert "maximum review interval reached" in late["recommendation"]


def test_review_date_before_last_record_is_refused():
    insts, _ = core.load_sample_register()
    tt = next(i for i in insts if i.instrument_id == "TT-101")
    with pytest.raises(ValueError):
        core.review_instrument(tt, datetime(2026, 1, 1, tzinfo=timezone.utc))


def test_budget_combines_in_quadrature_and_needs_stated_uncertainty():
    insts, _ = core.load_sample_register()
    tt = next(i for i in insts if i.instrument_id == "TT-101")
    b = core.budget_for(tt, u_in_use=0.04)
    expected = (0.06 ** 2 + (0.1 / 12 ** 0.5) ** 2 + 0.04 ** 2) ** 0.5
    assert b.combined_standard_uncertainty() == pytest.approx(expected)
    ft = next(i for i in insts if i.instrument_id == "FT-301")
    assert core.budget_for(ft) is None  # nothing is assumed in place of a missing uncertainty


def test_app_refuses_test_seeds():
    with pytest.raises(PermissionError):
        core.run_simulation(1000, "fixed:60")
    with pytest.raises(PermissionError):
        core.compare_policies([5, 1001], ["fixed:60"])


def test_simulation_matches_experiment_runner():
    from calibrisk.experiment import _run_seed
    run = core.run_simulation(4, "rinst:0.05:14", "ridge", horizon_days=120)
    rows, _ = _run_seed(core.scenario(120), 4, ["rinst:0.05:14"], ["ridge"])
    assert run["eval"]["summary"]["cost_total"] == pytest.approx(rows[0]["cost_total"])
    traj, ev = core.trajectory_frame(run, "TT-101")
    assert len(traj) == 120 and set(ev.instrument_id) <= {"TT-101"}


def test_phase4_results_are_read_not_recomputed():
    if not core.phase4_available():
        pytest.skip("no Phase 4 results in this checkout")
    v = core.phase4_verdicts()
    assert "H4 Proposed rule reduces combined cost" in set(v.hypothesis)
    assert set(core.phase4_h4_descriptive().model) == {"ridge", "gbm"}
