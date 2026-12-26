"""Total-cost accounting (hypotheses.md, H4). Costs are user-stated relative units; nothing here
implies real economic savings."""

from __future__ import annotations

import numpy as np

from ..simulation.config import CostModel


def total_cost(events, inst_violation_days: dict[str, float], criticality: dict[str, str],
               pred_violation_days: float, downtime_days: float, costs: CostModel) -> dict[str, float]:
    n_ver = int((events["kind"] == "verify").sum()) if len(events) else 0
    n_chk = int((events["kind"] == "check").sum()) if len(events) else 0
    n_adj = int((events["outcome"] == "adjust").sum()) if len(events) else 0
    n_rep = int((events["outcome"] == "replace").sum()) if len(events) else 0
    c_inst = sum(costs.inst_violation_per_day * costs.criticality_weight[criticality[i]] * d
                 for i, d in inst_violation_days.items())
    parts = {
        "cost_verification": costs.verification * n_ver,
        "cost_check": costs.intermediate_check * n_chk,
        "cost_adjustment": costs.adjustment * n_adj,
        "cost_replacement": costs.replacement * n_rep,
        "cost_downtime": costs.downtime_per_day * downtime_days,
        "cost_inst_violation": float(c_inst),
        "cost_pred_violation": costs.pred_violation_per_day * pred_violation_days,
    }
    parts["cost_total"] = float(np.sum(list(parts.values())))
    return parts
