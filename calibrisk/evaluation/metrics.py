"""Evaluation metrics (evaluator side: these functions read GroundTruth).

Definitions (also in docs/metrics_definitions.md):

* MPE-violation day: day with |e_sys_i(t)| > MPE_i, where e_sys = bias + environmental effect
  (the systematic error of the reading; random error excluded).
* Exceedance episode: maximal run of consecutive MPE-violation days.
* Detection delay of an episode: days from episode start to the measurement day of the first
  verification that leads to an adjustment or replacement within the episode. Episodes with no
  such intervention before they end are 'undetected' (counted as missed).
* Unnecessary verification: verification whose true |e_sys| at measurement < theta_u x MPE
  (theta_u = 0.5, hypotheses.md H1).
* Unnecessary adjustment (false reject): adjustment while true |e_sys| <= adjust threshold x MPE.
* Missed adjustment (false accept): verification with outcome 'pass' while true |e_sys| > MPE.
* Downstream violation day: day with |f(x_observed) - f(x_healthy)| > tau.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..decisions.costs import total_cost
from ..prediction.models import DownstreamModel
from ..simulation.config import ScenarioConfig
from ..simulation.simulator import SimulationResult


def _episodes(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs of True runs."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def measurement_metrics(res: SimulationResult, cfg: ScenarioConfig, theta_u: float = 0.5) -> pd.DataFrame:
    rows = []
    ev = res.events
    for j, iid in enumerate(res.instrument_ids):
        s = cfg.instrument(iid)
        e = res.truth.e_sys[j]
        obs = res.observed[j]
        total_err = obs - res.truth.latent[j]
        ok = np.isfinite(total_err)
        viol = np.abs(e) > s.mpe
        eps = _episodes(viol)
        e_i = ev[ev.instrument_id == iid]
        interventions = e_i[e_i.outcome.isin(["adjust", "replace"])]
        delays, missed = [], 0
        for a, b in eps:
            hit = interventions[(interventions.day_measured >= a) & (interventions.day_measured < b)]
            if len(hit):
                delays.append(int(hit.day_measured.min()) - a)
            else:
                missed += 1
        ver = e_i[e_i.kind == "verify"]
        rows.append({
            "instrument_id": iid,
            "mae_total": float(np.mean(np.abs(total_err[ok]))) if ok.any() else np.nan,
            "rmse_total": float(np.sqrt(np.mean(total_err[ok] ** 2))) if ok.any() else np.nan,
            "mean_e_sys": float(e.mean()),
            "rmse_e_sys": float(np.sqrt(np.mean(e ** 2))),
            "mpe_violation_days": int(viol.sum()),
            "n_episodes": len(eps),
            "n_missed_episodes": missed,
            "mean_detection_delay": float(np.mean(delays)) if delays else np.nan,
            "n_verify": int(len(ver)),
            "n_check": int((e_i.kind == "check").sum()),
            "n_adjust": int((e_i.outcome == "adjust").sum()),
            "n_replace": int((e_i.outcome == "replace").sum()),
            "n_unnecessary_verify": int((np.abs(ver.true_e_sys_at_measure) < theta_u * s.mpe).sum()),
            "n_false_reject_adjust": int(((ver.outcome == "adjust") &
                                          (np.abs(ver.true_e_sys_at_measure) <= cfg.adjust_threshold_frac * s.mpe)).sum()),
            "n_false_accept": int(((ver.outcome == "pass") & (np.abs(ver.true_e_sys_at_measure) > s.mpe)).sum()),
            "missing_fraction": float(1 - ok.mean()),
        })
    return pd.DataFrame(rows)


def downstream_metrics(res: SimulationResult, model: DownstreamModel, tau: float) -> dict[str, float]:
    X_obs = model.impute(res.deployment_inputs_observed)
    X_h = res.deployment_inputs_healthy[model.features].to_numpy(float)
    y = res.truth.y_true
    p_obs, p_h = model.predict(X_obs), model.predict(X_h)
    dy = p_obs - p_h
    err = p_obs - y
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "pred_mae": float(np.mean(np.abs(err))),
        "pred_rmse": float(np.sqrt(np.mean(err ** 2))),
        "pred_r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else np.nan,
        "pred_rmse_healthy": float(np.sqrt(np.mean((p_h - y) ** 2))),
        "measurement_induced_rmse": float(np.sqrt(np.mean(dy ** 2))),
        "pred_violation_days": int(np.sum(np.abs(dy) > tau)),
    }


def evaluate(res: SimulationResult, cfg: ScenarioConfig, model: DownstreamModel) -> dict:
    mm = measurement_metrics(res, cfg)
    dm = downstream_metrics(res, model, cfg.downstream_tolerance)
    n_down = int(res.events.outcome.isin(["adjust", "replace"]).sum()) * cfg.adjustment_downtime_days if len(res.events) else 0.0
    crit = {s.id: s.criticality for s in cfg.instruments}
    costs = total_cost(res.events, dict(zip(mm.instrument_id, mm.mpe_violation_days)), crit,
                       dm["pred_violation_days"], n_down, cfg.costs)
    summary = {
        "scenario": res.scenario, "config_hash": res.config_hash, "seed": res.seed, "policy": res.policy,
        "model": model.kind,
        "mpe_violation_days": int(mm.mpe_violation_days.sum()),
        "n_episodes": int(mm.n_episodes.sum()), "n_missed_episodes": int(mm.n_missed_episodes.sum()),
        "mean_detection_delay": float(np.nanmean(mm.mean_detection_delay)) if mm.mean_detection_delay.notna().any() else np.nan,
        "n_verify": int(mm.n_verify.sum()), "n_check": int(mm.n_check.sum()),
        "n_adjust": int(mm.n_adjust.sum()), "n_replace": int(mm.n_replace.sum()),
        "n_unnecessary_verify": int(mm.n_unnecessary_verify.sum()),
        "n_false_reject_adjust": int(mm.n_false_reject_adjust.sum()),
        "n_false_accept": int(mm.n_false_accept.sum()),
        "rmse_e_sys_mean": float(mm.rmse_e_sys.mean()),
        "downtime_days": float(n_down), "rejected_actions": res.rejected_actions,
        "sim_runtime_s": res.runtime_s, "policy_runtime_s": res.policy_runtime_s,
        **dm, **costs,
    }
    return {"summary": summary, "per_instrument": mm}
