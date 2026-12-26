"""Command-line interface.

    python -m calibrisk validate-register datasets/synthetic_sample_register.json
    python -m calibrisk simulate --config configs/scenario_ad_default.yaml --seed 0 --policy fixed:90
    python -m calibrisk tune --config configs/scenario_ad_default.yaml --seeds 0-19
    python -m calibrisk bench --config configs/scenario_ad_default.yaml --seeds 0-19 \
        --policies never fixed:90 staircase:90 icheck:14 --models ridge gbm --label smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="calibrisk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate-register", help="validate a JSON register or instrument CSV")
    v.add_argument("path")
    v.add_argument("--records", help="calibration-records CSV (with an instrument CSV)")

    s = sub.add_parser("simulate", help="run one closed-loop simulation")
    s.add_argument("--config", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--policy", default="fixed:90")
    s.add_argument("--model", default="ridge")
    s.add_argument("--events-out")

    b = sub.add_parser("bench", help="run a grid on development seeds")
    b.add_argument("--config", required=True)
    b.add_argument("--seeds", default="0-19")
    b.add_argument("--policies", nargs="+", default=["never", "fixed:90", "staircase:90", "icheck:14"])
    b.add_argument("--models", nargs="+", default=["ridge"])
    b.add_argument("--set", nargs="*", default=[], help="overrides key=value (value parsed as JSON)")
    b.add_argument("--label", default="")

    tu = sub.add_parser("tune", help="equal-budget grid tuning on development seeds")
    tu.add_argument("--config", required=True)
    tu.add_argument("--seeds", default="0-19")
    tu.add_argument("--models", nargs="+", default=["ridge", "gbm"])
    tu.add_argument("--families", nargs="*")
    tu.add_argument("--mpe-budget", type=float)
    tu.add_argument("--label", default="tuning")

    a = ap.parse_args(argv)
    if a.cmd == "validate-register":
        from .metrology.register import load_instruments_csv, load_records_csv, load_register_json
        if a.path.lower().endswith(".json"):
            insts, issues = load_register_json(a.path)
        else:
            insts, issues = load_instruments_csv(a.path)
            if a.records:
                _, more = load_records_csv(a.records, insts)
                issues += more
        print(f"{len(insts)} valid instrument(s); {len(issues)} issue(s)")
        for i in issues:
            print("  -", i)
        for inst in insts:
            for gap in inst.missing_information():
                print(f"  [missing] {inst.instrument_id}: {gap}")
        return 1 if issues else 0
    if a.cmd == "simulate":
        from .evaluation import evaluate
        from .experiment import make_policy, policy_needs_model
        from .prediction import DownstreamModel
        from .simulation import Simulator, load_scenario
        cfg = load_scenario(a.config)
        sim = Simulator(cfg, a.seed)
        feats = [x.model_input for x in cfg.instruments if x.model_input]
        # fitted on the pre-deployment period exactly as in run_grid, so CLI and bench agree
        m = DownstreamModel.fit(sim.training_frame, feats, a.model, random_state=a.seed)
        res = sim.run(make_policy(a.policy, m if policy_needs_model(a.policy) else None))
        ev = evaluate(res, cfg, m)
        print("DATA: SYNTHETIC simulation")
        print(json.dumps(ev["summary"], indent=2, default=float))
        print(ev["per_instrument"].to_string(index=False))
        if a.events_out:
            res.events.to_csv(a.events_out, index=False)
        return 0
    if a.cmd == "bench":
        from .experiment import run_grid, summarise
        ov = {}
        for kv in a.set:
            k, val = kv.split("=", 1)
            ov[k] = json.loads(val)
        df, out = run_grid(a.config, _seeds(a.seeds), a.policies, a.models, ov, a.label)
        cols = ["cost_total", "mpe_violation_days", "pred_violation_days", "n_verify", "n_adjust",
                "n_unnecessary_verify", "n_missed_episodes"]
        print(summarise(df, cols).round(2).to_string())
        print(f"\nresults written to {out}")
        return 0
    if a.cmd == "tune":
        from .tuning import tune
        best, _, out = tune(a.config, _seeds(a.seeds), a.models, a.families, mpe_budget_days=a.mpe_budget, label=a.label)
        print(best.round(2).to_string(index=False))
        print(f"\nresults written to {out}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
