"""Testable logic behind the CalibRisk Streamlit app (no Streamlit import here).

Everything the app shows comes from these functions, which call the `calibrisk` package without
modifying it. The app produces RECOMMENDATIONS FOR HUMAN REVIEW. It does not act on equipment, it
does not establish metrological traceability, and a record being stored here says nothing about the
validity of a calibration certificate.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from calibrisk.drift import DriftKalman
from calibrisk.metrology.register import Instrument, load_instruments_csv, load_register_json
from calibrisk.uncertainty.budget import Component, UncertaintyBudget, u_from_expanded, u_resolution

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_REGISTER = ROOT / "datasets" / "synthetic_sample_register.json"
DEFAULT_CONFIG = ROOT / "configs" / "scenario_ad_default.yaml"
PHASE4 = ROOT / "results" / "phase4"

DISCLAIMER = (
    "Recommendations are for human review only. CalibRisk does not act on equipment, does not "
    "establish metrological traceability and does not certify conformity (e.g. ISO/IEC 17025). "
    "Simulation results are synthetic and are not evidence of performance on a real plant."
)


# =========================================================================== register
def load_register_bytes(data: bytes, filename: str) -> tuple[list[Instrument], list]:
    """Validate an uploaded register (JSON with history, or an instrument CSV)."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".json", ".csv"}:
        raise ValueError("register must be a .json or .csv file")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / f"upload{suffix}"
        p.write_bytes(data)
        return load_register_json(p) if suffix == ".json" else load_instruments_csv(p)


def load_sample_register() -> tuple[list[Instrument], list]:
    return load_register_json(SAMPLE_REGISTER)


def register_frame(insts: list[Instrument]) -> pd.DataFrame:
    rows = []
    for i in insts:
        rows.append({
            "instrument_id": i.instrument_id, "quantity": i.quantity, "unit": i.unit, "MPE (±)": i.mpe,
            "resolution": i.resolution, "criticality": i.criticality, "provenance": i.provenance,
            "last calibration": i.last_calibration.date().isoformat() if i.last_calibration else "—",
            "max interval (d)": i.max_review_interval_days, "records": len(i.history),
            "information gaps": len(i.missing_information()),
        })
    return pd.DataFrame(rows)


def history_frame(inst: Instrument) -> pd.DataFrame:
    return pd.DataFrame([{
        "timestamp": r.timestamp.date().isoformat(), "event": r.event_type, "as-found error": r.as_found_error,
        "as-left error": r.as_left_error, "u(reference)": r.reference_standard_uncertainty,
        "provenance": r.provenance, "traceability claim (user-asserted, not verified)": r.traceability_claim or "",
    } for r in inst.history])


# =========================================================================== drift review
@dataclass
class ReviewAssumptions:
    """User-visible assumptions; none of them is read from a certificate."""

    stability_mpe_per_year: float = 1.0  # assumed typical |drift| = this x MPE per year
    repeatability: float | None = None  # default: resolution / sqrt(12)
    horizon_days: int = 30
    p_star: float = 0.05


class RegisterKalman(DriftKalman):
    """DriftKalman with a prior suited to register data whose pre-history is unknown: at the first
    record the bias is only assumed to lie within the MPE (sd = MPE/2), not to be freshly calibrated."""

    def _prior(self):
        return np.zeros(2), np.diag([(0.5 * self.mpe) ** 2, self.s_beta ** 2])


@dataclass(frozen=True)
class _Result:  # duck-typed VerificationResult for DriftKalman.add_result
    day_measured: int
    day_available: int
    as_found: float
    u_reference: float
    n_repeat: int
    outcome: str
    as_left: float | None = None


def _u_cal(inst: Instrument) -> float | None:
    if inst.standard_uncertainty is not None:
        return inst.standard_uncertainty
    if inst.expanded_uncertainty is not None and inst.coverage_factor:
        return u_from_expanded(inst.expanded_uncertainty, inst.coverage_factor)
    return None


def review_instrument(inst: Instrument, as_of: datetime, a: ReviewAssumptions | None = None) -> dict:
    """Drift estimate, R_inst = P(|bias| > MPE) and an interval check, for human review."""
    a = a or ReviewAssumptions()
    as_of = as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    out = {"instrument_id": inst.instrument_id, "unit": inst.unit, "mpe": inst.mpe, "reasons": [],
           "assumptions": a, "kalman": None, "t0": None}
    if inst.last_calibration is not None:
        since = (as_of - inst.last_calibration).days
        out["days_since_calibration"] = since
        out["interval_due_in_days"] = inst.max_review_interval_days - since
        if since >= inst.max_review_interval_days:
            out["reasons"].append(f"maximum review interval reached ({since} d ≥ {inst.max_review_interval_days:g} d)")
    else:
        out["days_since_calibration"] = None
        out["reasons"].append("no last calibration date recorded")

    obs = [r for r in inst.history if r.as_found_error is not None]
    u_default = _u_cal(inst)
    if not obs:
        out["status"] = "INSUFFICIENT_EVIDENCE"
        out["recommendation"] = "; ".join(["Review: no as-found results, so drift cannot be estimated"]
                                          + out["reasons"])
        return out
    rep = a.repeatability if a.repeatability is not None else u_resolution(inst.resolution)
    kf = RegisterKalman(mpe=inst.mpe, repeatability=rep, n_repeat=1,
                        u_ref=u_default if u_default is not None else inst.mpe / 4,
                        stated_drift_per_day=a.stability_mpe_per_year * inst.mpe / 365.0,
                        u_adj=0.05 * inst.mpe)
    t0 = obs[0].timestamp
    missing_u = 0
    for r in inst.history:
        if r.as_found_error is None:
            continue
        u = r.reference_standard_uncertainty if r.reference_standard_uncertainty is not None else u_default
        if u is None:
            u, missing_u = inst.mpe / 4, missing_u + 1
        day = (r.timestamp - t0).days
        outcome = ("replace" if r.event_type == "replacement" else
                   "adjust" if r.adjusted else "pass")
        kf.add_result(_Result(day, day, float(r.as_found_error), float(u), 1, outcome, r.as_left_error))
    d_now = (as_of - t0).days
    if d_now < kf.t:
        raise ValueError("review date precedes the last record")
    days = np.arange(d_now, d_now + a.horizon_days + 1)
    mean, sd = kf.forecast(days)
    risk = kf.instrument_risk(days)
    out.update(status="ESTIMATED", kalman=kf, t0=t0, d_now=d_now, bias_now=float(mean[0]), sd_now=float(sd[0]),
               r_inst_now=float(risk[0]), r_inst_horizon=float(risk.max()), n_obs=len(obs),
               missing_reference_u=missing_u)
    if risk.max() > a.p_star:
        out["reasons"].append(f"P(|bias| > MPE) within {a.horizon_days} d = {risk.max():.2f} > {a.p_star:.2f}")
    out["recommendation"] = ("Review: verification suggested — " + "; ".join(out["reasons"])
                             if out["reasons"] else "No verification indicated by these criteria")
    return out


def review_frame(reviews: list[dict]) -> pd.DataFrame:
    rows = []
    for r in reviews:
        rows.append({
            "instrument_id": r["instrument_id"], "status": r["status"],
            "bias estimate": None if r["kalman"] is None else round(r["bias_now"], 4),
            "sd": None if r["kalman"] is None else round(r["sd_now"], 4),
            "MPE": r["mpe"], "unit": r["unit"],
            "R_inst now": None if r["kalman"] is None else round(r["r_inst_now"], 3),
            "R_inst max over horizon": None if r["kalman"] is None else round(r["r_inst_horizon"], 3),
            "days since calibration": r["days_since_calibration"],
            "recommendation (human review)": r["recommendation"],
        })
    return pd.DataFrame(rows)


def drift_curve(review: dict) -> pd.DataFrame:
    """Forecast mean ± 2 sd from the last record to the end of the review horizon (no intervention)."""
    kf = review["kalman"]
    days = np.arange(int(kf.t), review["d_now"] + review["assumptions"].horizon_days + 1)
    mean, sd = kf.forecast(days)
    dates = [review["t0"] + pd.Timedelta(days=int(d)) for d in days]
    return pd.DataFrame({"date": dates, "mean": mean, "lo": mean - 2 * sd, "hi": mean + 2 * sd})


# =========================================================================== uncertainty
def budget_for(inst: Instrument, u_in_use: float = 0.0, u_drift: float = 0.0) -> UncertaintyBudget | None:
    """GUM budget of a corrected reading from the register's stated values plus user inputs."""
    u_cal = _u_cal(inst)
    if u_cal is None:
        return None
    b = UncertaintyBudget("corrected reading", inst.unit)
    b.add(Component("calibration (as stated in register)", u_cal, source="register field; not verified",
                    covers=frozenset({"calibration"})))
    b.add(Component("resolution", u_resolution(inst.resolution), distribution="rectangular",
                    covers=frozenset({"resolution"})))
    if u_in_use > 0:
        b.add(Component("in-use repeatability (user input)", u_in_use, evaluation="A",
                        covers=frozenset({"in_use_repeatability"})))
    if u_drift > 0:
        b.add(Component("drift since last record (model estimate)", u_drift, distribution="model posterior",
                        covers=frozenset({"drift"})))
    return b


def budget_frame(b: UncertaintyBudget) -> pd.DataFrame:
    return pd.DataFrame(b.table())


# =========================================================================== simulation
def scenario(horizon_days: int | None = None, overrides: dict | None = None):
    from calibrisk.simulation import load_scenario
    ov = dict(overrides or {})
    if horizon_days:
        ov["horizon_days"] = int(horizon_days)
    return load_scenario(DEFAULT_CONFIG, ov or None)


def run_simulation(seed: int, spec: str, model_kind: str = "ridge", horizon_days: int = 365,
                   overrides: dict | None = None) -> dict:
    """One closed-loop run, fitted and evaluated exactly as in the experiments (run_grid)."""
    from calibrisk.evaluation import evaluate
    from calibrisk.experiment import make_policy, policy_needs_model
    from calibrisk.prediction import DownstreamModel
    from calibrisk.simulation import Simulator
    if seed >= 1000:
        raise PermissionError("seeds ≥ 1000 are the locked test set; the app uses development seeds only")
    cfg = scenario(horizon_days, overrides)
    sim = Simulator(cfg, seed)
    feats = [s.model_input for s in cfg.instruments if s.model_input]
    model = DownstreamModel.fit(sim.training_frame, feats, model_kind, random_state=seed)
    res = sim.run(make_policy(spec, model if policy_needs_model(spec) else None))
    ev = evaluate(res, cfg, model)
    return {"cfg": cfg, "result": res, "eval": ev, "model": model}


def trajectory_frame(run: dict, instrument_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    res = run["result"]
    j = res.instrument_ids.index(instrument_id)
    traj = pd.DataFrame({"day": np.arange(res.truth.e_sys.shape[1]), "true systematic error": res.truth.e_sys[j]})
    ev = res.events[res.events.instrument_id == instrument_id].copy()
    return traj, ev


def compare_policies(seeds: list[int], specs: list[str], model_kind: str = "ridge",
                     horizon_days: int = 365) -> pd.DataFrame:
    from calibrisk.experiment import _run_seed
    if any(s >= 1000 for s in seeds):
        raise PermissionError("seeds ≥ 1000 are the locked test set; the app uses development seeds only")
    cfg = scenario(horizon_days)
    rows = []
    for s in seeds:
        r, _ = _run_seed(cfg, s, specs, [model_kind])
        rows += [x | {"seed": s} for x in r]
    return pd.DataFrame(rows)


# =========================================================================== phase 4 results
def phase4_available() -> bool:
    return (PHASE4 / "verdicts.json").exists()


def phase4_verdicts() -> pd.DataFrame:
    v = json.loads((PHASE4 / "verdicts.json").read_text(encoding="utf-8"))
    labels = {"h1": "H1 Fixed intervals under heterogeneous degradation",
              "h2": "H2 Same drift, different downstream impact",
              "h3": "H3 Complementarity of instrument and downstream risk",
              "h4": "H4 Proposed rule reduces combined cost",
              "h5": "H5 Dependence on reference quality"}
    rows = [{"hypothesis": labels[k], "verdict": v[k]} for k in labels if k in v]
    if "h4cost" in v:
        rows.insert(4, {"hypothesis": "H4 robustness to cost ratio",
                        "verdict": "ROBUST" if v["h4cost"]["robust"] else "NOT ROBUST"})
    return pd.DataFrame(rows)


def phase4_h4_descriptive() -> pd.DataFrame:
    return pd.read_csv(PHASE4 / "h4" / "h4_descriptive.csv")


def phase4_json(name: str) -> dict:
    return json.loads((PHASE4 / name / f"{name}_result.json").read_text(encoding="utf-8"))


def fmt(x: float | None, nd: int = 3) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}g}"
