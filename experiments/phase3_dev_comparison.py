"""Phase 3 development comparison (PRELIMINARY; protocol v0.1 not frozen; not hypothesis evidence).

1. Equal-budget tuning (6 grid points per family) on development seeds 0-19, per downstream model.
2. Selected specs re-run on DISJOINT development seeds 20-49 (tuning seeds are not reused).
3. Paired comparison against the proposed policy (eloss) on the evaluation seeds: median paired
   difference in total cost with a percentile bootstrap 95 % CI (2000 resamples, fixed RNG seed).
   No Holm correction or hypothesis decision here: that belongs to the frozen protocol on test seeds.

Run:  python experiments/phase3_dev_comparison.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibrisk.experiment import run_grid  # noqa: E402
from calibrisk.tuning import tune  # noqa: E402

CONFIG = ROOT / "configs" / "scenario_ad_default.yaml"
TUNE_SEEDS = list(range(0, 20))
EVAL_SEEDS = list(range(20, 50))
MODELS = ["ridge", "gbm"]


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 12345):
    d = a - b
    rng = np.random.default_rng(seed)
    boots = np.median(rng.choice(d, (n, d.size), replace=True), axis=1)
    return float(np.median(d)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main():
    best, _, tune_dir = tune(CONFIG, TUNE_SEEDS, MODELS, label="Phase-3 equal-budget tuning (dev seeds 0-19)")
    print(best.to_string(index=False))
    rows = []
    for mk in MODELS:
        specs = list(best[best.model == mk].policy_spec) + ["never"]
        df, out = run_grid(CONFIG, EVAL_SEEDS, specs, [mk],
                           label=f"Phase-3 evaluation of tuned specs, {mk} (dev seeds 20-49)")
        fam = dict(zip(best[best.model == mk].policy_spec, best[best.model == mk].family))
        df["family"] = df.policy_spec.map(fam).fillna("never")
        rows.append(df)
        (out / "selection_used.json").write_text(json.dumps(fam, indent=2), encoding="utf-8")
    ev = pd.concat(rows)
    out_dir = ROOT / "results" / "phase3_dev_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out_dir / "evaluation_summary.csv", index=False)
    best.to_csv(out_dir / "tuning_selection.csv", index=False)

    metrics = ["cost_total", "mpe_violation_days", "pred_violation_days", "measurement_induced_rmse", "n_verify",
               "n_adjust", "n_unnecessary_verify", "n_missed_episodes", "policy_runtime_s"]
    table = (ev.groupby(["model", "family"])[metrics].median().round(2)
             .join(ev.groupby(["model", "family"]).policy_spec.first()))
    table.to_csv(out_dir / "median_table.csv")
    print(table.to_string())

    comp = []
    for mk in MODELS:
        e = ev[ev.model == mk]
        ref = e[e.family == "eloss"].set_index("seed").cost_total
        for fam in sorted(set(e.family) - {"eloss"}):
            other = e[e.family == fam].set_index("seed").cost_total.reindex(ref.index)
            med, lo, hi = paired_bootstrap(ref.to_numpy(), other.to_numpy())
            comp.append({"model": mk, "comparator": fam, "median_cost_diff_eloss_minus_comparator": med,
                         "ci95_lo": lo, "ci95_hi": hi, "n_seeds": int(ref.size),
                         "eloss_better_in_share_of_seeds": float(np.mean(ref.to_numpy() < other.to_numpy()))})
    comp = pd.DataFrame(comp).round(3)
    comp.to_csv(out_dir / "paired_cost_vs_eloss.csv", index=False)
    print(comp.to_string(index=False))
    (out_dir / "README.md").write_text(
        "# Phase 3 development comparison\n\nPRELIMINARY. Development seeds only (tuning 0-19, evaluation 20-49). "
        "Protocol v0.1 not frozen. Not evidence for or against H1-H5.\n\n"
        f"Tuning run: `{tune_dir.relative_to(ROOT).as_posix()}`. Files: tuning_selection.csv, evaluation_summary.csv, "
        "median_table.csv, paired_cost_vs_eloss.csv (negative difference = eloss cheaper).\n", encoding="utf-8")


if __name__ == "__main__":
    main()
