"""Equal-budget grid tuning on development seeds (protocol v0.1 section 5).

Every policy family receives the same number of grid points (GRID_POINTS). The selection objective
is the median total cost J over the tuning seeds, per downstream model; ties are broken by fewer
MPE-violation days, then fewer verifications. An optional MPE budget excludes grid points whose
median MPE-violation days exceed it.

Tuning seeds and evaluation seeds must be disjoint; both must be development seeds (< 1000).
"""

from __future__ import annotations

import pandas as pd

GRID_POINTS = 6

GRIDS: dict[str, list[str]] = {
    "fixed": [f"fixed:{t}" for t in (30, 45, 60, 90, 120, 180)],
    "staircase": [f"staircase:{t}" for t in (30, 45, 60, 90, 120, 180)],
    "icheck": [f"icheck:{tc}:{g}" for tc in (7, 14, 30) for g in (0.5, 0.7)],
    "ttd": [f"ttd:{m}" for m in (0, 14, 30, 60, 90, 180)],
    "rinst": [f"rinst:{p}:{h}" for p in (0.05, 0.2) for h in (14, 30, 90)],
    "swh": [f"swh:{p}:{h}" for p in (0.05, 0.2) for h in (14, 30, 90)],
    "eloss_inst": [f"eloss:{h}:0" for h in (14, 30, 60, 90, 120, 180)],  # C_pred = 0 sanity case
    "eloss": [f"eloss:{h}" for h in (14, 30, 60, 90, 120, 180)],
    "oracle": [f"oracle:{h}" for h in (14, 30, 60, 90, 120, 180)],
}
assert all(len(v) == GRID_POINTS for v in GRIDS.values()), "unequal tuning budgets"

FAMILY_OF = {spec: fam for fam, specs in GRIDS.items() for spec in specs}


def select(df: pd.DataFrame, mpe_budget_days: float | None = None) -> pd.DataFrame:
    """Best spec per (family, model) from a tuning-run summary frame."""
    d = df.assign(family=df.policy_spec.map(FAMILY_OF))
    agg = (d.groupby(["family", "model", "policy_spec"])
           .agg(cost_median=("cost_total", "median"), mpe_viol_median=("mpe_violation_days", "median"),
                n_verify_median=("n_verify", "median"), n_seeds=("seed", "nunique")).reset_index())
    if mpe_budget_days is not None:
        agg["feasible"] = agg.mpe_viol_median <= mpe_budget_days
        any_ok = agg.groupby(["family", "model"]).feasible.transform("any")
        agg = agg[agg.feasible | ~any_ok]  # a family with no feasible point keeps all (flagged)
    agg = agg.sort_values(["family", "model", "cost_median", "mpe_viol_median", "n_verify_median"])
    return agg.groupby(["family", "model"]).head(1).reset_index(drop=True)


def tune(config, seeds, models=("ridge", "gbm"), families=None, overrides=None, mpe_budget_days=None,
         label="tuning", n_jobs=-1, **run_kw):
    from .experiment import run_grid

    fams = families or list(GRIDS)
    specs = [s for f in fams for s in GRIDS[f]]
    df, out = run_grid(config, list(seeds), specs, list(models), overrides, label=label, n_jobs=n_jobs, **run_kw)
    best = select(df, mpe_budget_days)
    best.to_csv(out / "tuning_selection.csv", index=False)
    return best, df, out
