"""Reproducible experiment runner: every run writes results + metadata (config hash, seeds,
package versions, git state if any, timestamps) and appends to the experiment register.

Policy specifications (colon-separated; a trailing ':red' adds the redundancy CUSUM trigger to
Kalman-based policies):

    never | fixed:T | staircase:T | icheck:Tc[:g]
    ttd:margin               policy 4 / ablation B
    rinst:p:h                policy 5 / ablation C
    swh:p:h                  ablation D (needs model)
    eloss:h[:cpred[:defer]]  policy 6 / ablation E (needs model unless cpred = 0)
    oracle:h                 undeployable reference (needs model)
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .decisions import (ExpectedLossPolicy, FixedIntervalPolicy, InstrumentRiskPolicy, IntermediateCheckPolicy,
                        NeverPolicy, OraclePolicy, SensitivityWeightedPolicy, StaircasePolicy, TTDPolicy)
from .evaluation import evaluate
from .prediction import DownstreamModel
from .simulation import Simulator, load_scenario

ROOT = Path(__file__).resolve().parents[1]
TEST_SEED_MIN = 1000


def policy_needs_model(spec: str) -> bool:
    p = spec.split(":")
    if p[0] in ("swh", "oracle"):
        return True
    if p[0] == "eloss":
        nums = [x for x in p[1:] if x != "red"]
        return not (len(nums) >= 2 and float(nums[1]) == 0.0)
    return False


def make_policy(spec: str, model: DownstreamModel | None = None):
    parts = spec.split(":")
    red = parts[-1] == "red"
    if red:
        parts = parts[:-1]
    kind, a = parts[0], [float(x) for x in parts[1:]]
    kw = {"redundancy_trigger": True} if red else {}
    if red and kind not in ("ttd", "rinst", "swh", "eloss"):
        raise ValueError(f"':red' only applies to Kalman-based policies, not '{kind}'")
    if policy_needs_model(spec) and model is None:
        raise ValueError(f"policy '{spec}' needs a downstream model")
    if kind == "never":
        return NeverPolicy()
    if kind == "fixed":
        return FixedIntervalPolicy(a[0])
    if kind == "staircase":
        return StaircasePolicy(a[0])
    if kind == "icheck":
        return IntermediateCheckPolicy(a[0], g=a[1] if len(a) > 1 else 0.7)
    if kind == "ttd":
        return TTDPolicy(margin_days=a[0], **kw)
    if kind == "rinst":
        return InstrumentRiskPolicy(p_star=a[0], horizon_days=a[1], **kw)
    if kind == "swh":
        return SensitivityWeightedPolicy(model, p_star=a[0], horizon_days=a[1], **kw)
    if kind == "eloss":
        cp = a[1] if len(a) > 1 else 1.0
        defer = int(a[2]) if len(a) > 2 else 7
        return ExpectedLossPolicy(model, horizon_days=a[0], pred_cost_scale=cp, defer_days=defer, **kw)
    if kind == "oracle":
        return OraclePolicy(model, horizon_days=a[0])
    raise ValueError(f"unknown policy spec '{spec}'")


def environment_info() -> dict:
    import scipy
    import sklearn

    from . import __version__

    info = {"calibrisk": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__}
    try:
        info["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                            text=True, timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        info["git_commit"] = None
    return info


def _run_seed(cfg, seed: int, policies: list[str], models: list[str]):
    """All policies x models on one seed. Model-independent policies are simulated once and
    evaluated under each model; model-dependent ones are simulated once per model."""
    sim = Simulator(cfg, seed)
    feats = [s.model_input for s in cfg.instruments if s.model_input]
    fitted = {mk: DownstreamModel.fit(sim.training_frame, feats, mk, random_state=seed) for mk in models}
    rows, per_inst = [], []
    for spec in policies:
        if policy_needs_model(spec):
            runs = [(mk, sim.run(make_policy(spec, fitted[mk])), [mk]) for mk in models]
        else:
            runs = [(None, sim.run(make_policy(spec)), models)]
        for decided_with, res, eval_models in runs:
            for mk in eval_models:
                ev = evaluate(res, cfg, fitted[mk])
                rows.append(ev["summary"] | {"policy_spec": spec, "decision_model": decided_with or "none"})
                per_inst.append(ev["per_instrument"].assign(seed=seed, policy_spec=spec, model=mk))
    return rows, per_inst


def _cost_hint(spec: str) -> float:
    k = spec.split(":")
    if k[0] == "eloss":
        return 100.0 + float(k[1])
    return {"oracle": 10.0, "rinst": 5.0, "swh": 5.0}.get(k[0], 1.0)


TEST_SEEDS = range(1000, 1100)


def _check_seeds(seeds, seed_set, lock_file=None):
    """Development seeds (< 1000) always; test seeds only with seed_set='test' AND a valid protocol
    lock (every locked file byte-identical to the frozen manifest)."""
    test = [s for s in seeds if s >= TEST_SEED_MIN]
    if seed_set != "test":
        if test:
            raise PermissionError(f"Seeds >= {TEST_SEED_MIN} are reserved for the test set (use seed_set='test').")
        return
    if any(s not in TEST_SEEDS for s in seeds):
        raise PermissionError("seed_set='test' accepts only the pre-registered test seeds 1000-1099.")
    from .lock import verify_lock
    ok, problems = verify_lock(lock_file)
    if not ok:
        raise PermissionError("Test seeds are locked: " + "; ".join(problems[:5]))


def run_grid(config: str | Path, seeds: list[int], policies: list[str], models: list[str],
             overrides: dict | None = None, label: str = "", out_dir: str | Path | None = None,
             seed_set: str = "dev", n_jobs: int = -1, register: bool = True,
             lock_file=None) -> tuple[pd.DataFrame, Path]:
    _check_seeds(seeds, seed_set, lock_file)
    cfg = load_scenario(config, overrides)
    started = datetime.now(timezone.utc)
    exp_id = f"EXP-{started:%Y%m%d-%H%M%S}"
    out = Path(out_dir or ROOT / "results" / exp_id)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if n_jobs == 1:
        parts = [_run_seed(cfg, s, policies, models) for s in seeds]
    else:
        # one task per (seed, policy) for load balance; one BLAS/OpenMP thread per worker to avoid
        # oversubscription. Results are identical to the serial path (deterministic tasks).
        from joblib import Parallel, delayed, parallel_backend
        tasks = sorted(((s, p) for s in seeds for p in policies),
                       key=lambda sp: -_cost_hint(sp[1]))  # longest first
        with parallel_backend("loky", inner_max_num_threads=1):
            done = Parallel(n_jobs=n_jobs)(delayed(_run_seed)(cfg, s, [p], models) for s, p in tasks)
        order = {(s, p): i for i, (s, p) in enumerate(tasks)}
        parts = [done[order[(s, p)]] for s in seeds for p in policies]
    df = pd.DataFrame([r for rows, _ in parts for r in rows])
    df.to_csv(out / "summary.csv", index=False)
    pd.concat([p for _, pis in parts for p in pis]).to_csv(out / "per_instrument.csv", index=False)
    meta = {"experiment_id": exp_id, "label": label, "seed_set": seed_set, "seeds": list(seeds), "policies": policies,
            "models": models, "config_file": _rel(config), "config_hash": cfg.hash(), "overrides": overrides or {},
            "started_utc": started.isoformat(), "wall_seconds": time.perf_counter() - t0,
            "environment": environment_info(),
            "status": ("TEST SEEDS under protocol lock v1.0" if seed_set == "test"
                       else "development seeds; not hypothesis evidence")}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "scenario_resolved.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    if register:
        _register(meta, out)
    return df, out


def _rel(config) -> str:
    p = Path(config)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(config)


def _register(meta: dict, out: Path) -> None:
    reg = ROOT / "research" / "registers" / "experiment_register.md"
    try:
        rel = out.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return  # outputs outside the project (e.g. tests) are not registered
    proto = "v1.0 (frozen)" if meta["seed_set"] == "test" else "dev"
    line = (f"| {meta['experiment_id']} | {proto} | {meta['config_file']} ({meta['config_hash']}) | "
            f"{meta['seed_set']} {min(meta['seeds'])}-{max(meta['seeds'])} | ran | "
            f"{rel} | {meta['label']}; {meta['status']} |\n")
    text = reg.read_text(encoding="utf-8")
    text = text.replace("| — | — | — | — | — | — | — |\n", "")
    reg.write_text(text + line, encoding="utf-8")


def summarise(df: pd.DataFrame, metrics: list[str], by=("policy_spec", "model")) -> pd.DataFrame:
    g = df.groupby(list(by))[metrics]
    med = g.median().add_suffix("_median")
    q1 = g.quantile(0.25).add_suffix("_q1")
    q3 = g.quantile(0.75).add_suffix("_q3")
    return pd.concat([med, q1, q3], axis=1)
