"""Phase 4: pre-registered experiments for protocol v1.0 (research/protocol_v1.0.md).

This file is part of the protocol lock: its SHA-256 is recorded in research/protocol_lock.json, and
test seeds cannot be run if it (or any calibrisk module, config or frozen selection) has changed.

    python experiments/phase4_run.py <part> [--dry-run]

parts: h1 h2 h3 h4 h5 h4cost report all
--dry-run: development seeds only (few), output to a scratch folder, nothing registered. Used to
           check the code BEFORE the freeze; dry-run numbers are never reported as results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibrisk.analysis import bootstrap_mean, bootstrap_stat_by_group, holm, kendall, spearman  # noqa: E402
from calibrisk.experiment import make_policy, run_grid  # noqa: E402
from calibrisk.prediction import DownstreamModel  # noqa: E402
from calibrisk.prediction.models import bias_injection_impact  # noqa: E402
from calibrisk.simulation import Simulator, load_scenario  # noqa: E402
from calibrisk.tuning import GRIDS, select, tune  # noqa: E402

CONFIG = ROOT / "configs" / "scenario_ad_default.yaml"
FROZEN = json.loads((ROOT / "research" / "frozen_selection.json").read_text(encoding="utf-8"))
MODELS = ["ridge", "gbm"]
ALPHA = 0.05

# ----------------------------------------------------------------------------- seed plan (frozen)
PLAN = {
    "test_all": list(range(1000, 1100)),  # H1, H2, H4 primary
    "test_50": list(range(1000, 1050)),  # H4 cost-ratio robustness
    "test_30": list(range(1000, 1030)),  # H5
    "tune": list(range(0, 20)),  # H1 and cost-ratio re-tuning (development)
    "h3_train": list(range(20, 35)),  # H3 (development, as pre-registered in v0.1)
    "h3_test": list(range(35, 50)),
}
DRY = {"test_all": [20, 21, 22], "test_50": [20, 21], "test_30": [20, 21], "tune": [0, 1],
       "h3_train": [20, 21], "h3_test": [22, 23]}


class Ctx:
    def __init__(self, dry: bool):
        self.dry = dry
        self.seeds = DRY if dry else PLAN
        self.seed_set = "dev" if dry else "test"
        base = Path(__import__("tempfile").gettempdir()) / "calibrisk_dryrun" if dry else ROOT / "results" / "phase4"
        self.out = base
        self.out.mkdir(parents=True, exist_ok=True)

    def grid(self, seeds, specs, models, overrides=None, label="", sub="", test=True):
        kw = dict(register=not self.dry, label=label)
        if self.dry:
            kw["out_dir"] = self.out / "runs" / (sub or "x")
        seed_set = self.seed_set if test else "dev"
        return run_grid(CONFIG, seeds, specs, models, overrides, seed_set=seed_set, **kw)[0]

    def save(self, part, name, obj):
        d = self.out / part
        d.mkdir(parents=True, exist_ok=True)
        if isinstance(obj, pd.DataFrame):
            obj.to_csv(d / name, index=False)
        else:
            (d / name).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def verdict(support: bool, contradiction: bool) -> str:
    return "SUPPORTED" if support else ("CONTRADICTED" if contradiction else "INCONCLUSIVE")


def excl0_pos(b):
    return b["ci_lo"] > 0


def excl0_neg(b):
    return b["ci_hi"] < 0


# ----------------------------------------------------------------------------- H1
def run_h1(ctx: Ctx):
    sel_ov = {"heterogeneity": 0.0}
    tkw = {"register": not ctx.dry}
    if ctx.dry:
        tkw["out_dir"] = ctx.out / "runs" / "h1_tune"
    best, _, _ = tune(CONFIG, ctx.seeds["tune"], ["ridge"], ["fixed"], overrides=sel_ov,
                      label="H1 tuning of fixed interval at heterogeneity 0 (dev 0-19)", **tkw)
    spec = best.policy_spec.iloc[0]
    rows = []
    for het in (0.0, 0.5, 1.0):
        df = ctx.grid(ctx.seeds["test_all"], [spec], ["ridge"], {"heterogeneity": het},
                      label=f"H1 fixed interval {spec}, heterogeneity {het}", sub=f"h1_{het}")
        df["heterogeneity"] = het
        rows.append(df)
    df = pd.concat(rows)
    n_inst_years = 5 * 2.0
    df["unnecessary_frac"] = df.n_unnecessary_verify / df.n_verify.where(df.n_verify > 0)
    df["mpe_viol_per_inst_year"] = df.mpe_violation_days / n_inst_years
    piv = {m: df.pivot(index="seed", columns="heterogeneity", values=m)
           for m in ["unnecessary_frac", "mpe_viol_per_inst_year", "mean_detection_delay"]}
    res = {m: bootstrap_mean((p[1.0] - p[0.0]).to_numpy()) for m, p in piv.items()}
    res_half = {m: bootstrap_mean((p[0.5] - p[0.0]).to_numpy()) for m, p in piv.items()}
    a, b, c = res["unnecessary_frac"], res["mpe_viol_per_inst_year"], res["mean_detection_delay"]
    sup = excl0_pos(a) and (excl0_pos(b) or excl0_pos(c))
    contra = all(r["ci_lo"] <= 0 <= r["ci_hi"] or r["mean"] < 0 for r in (a, b, c)) and not sup
    out = {"fixed_spec": spec, "paired_het1_minus_het0": res, "paired_het05_minus_het0": res_half,
           "level_means": {m: p.mean().to_dict() for m, p in piv.items()}, "verdict": verdict(sup, contra)}
    ctx.save("h1", "h1_runs.csv", df)
    ctx.save("h1", "h1_result.json", out)
    return out


# ----------------------------------------------------------------------------- H2
def _h2_seed(seed, rhos):
    cfg = load_scenario(CONFIG)
    sim = Simulator(cfg, seed)
    res = sim.run(make_policy("never"))  # only to obtain policy-independent healthy inputs and truth
    feats = [s.model_input for s in cfg.instruments if s.model_input]
    mpe = {s.model_input: s.mpe for s in cfg.instruments if s.model_input}
    X = res.deployment_inputs_healthy[feats].to_numpy(float)
    y = res.truth.y_true
    rows = []
    for kind in ("ridge", "gbm", "rf"):
        m = DownstreamModel.fit(sim.training_frame, feats, kind, random_state=seed)
        w = m.linear_weights
        for f in feats:
            for rho in rhos:
                for sign in (1.0, -1.0):
                    r = bias_injection_impact(m, X, y, f, sign * rho * mpe[f])
                    rows.append({"seed": seed, "model": kind, "feature": f, "rho": rho, "sign": sign,
                                 "delta_rmse": r["delta_rmse"], "mean_abs_delta_pred": r["mean_abs_delta_pred"],
                                 "linear_prediction": (abs(w[feats.index(f)]) * rho * mpe[f]) if w is not None else np.nan})
    return rows


def run_h2(ctx: Ctx):
    from joblib import Parallel, delayed, parallel_backend
    from calibrisk.experiment import _check_seeds
    rhos = (0.5, 1.0, 2.0)
    _check_seeds(ctx.seeds["test_all"], ctx.seed_set)  # direct simulator use: enforce the lock first
    with parallel_backend("loky", inner_max_num_threads=1):
        parts = Parallel(n_jobs=-1)(delayed(_h2_seed)(s, rhos) for s in ctx.seeds["test_all"])
    df = pd.DataFrame([r for p in parts for r in p])
    pos = df[df.sign > 0]
    results = {}
    for (kind, rho), g in pos.groupby(["model", "rho"]):
        groups = [gg for _, gg in g.groupby("seed")]

        def ratio(gs, col="delta_rmse"):
            m = pd.concat(gs).groupby("feature")[col].mean()
            return float(m.max() / m.min()) if m.min() > 0 else np.inf

        r_rmse = bootstrap_stat_by_group(groups, ratio)
        r_abs = bootstrap_stat_by_group(groups, lambda gs: ratio(gs, "mean_abs_delta_pred"))
        means = g.groupby("feature").delta_rmse.mean()
        results[f"{kind}|rho={rho}"] = {"ratio_delta_rmse": r_rmse, "ratio_mean_abs_delta_pred": r_abs,
                                        "mean_delta_rmse_by_feature": means.to_dict()}
    at1 = pos[pos.rho == 1.0]
    rank = {k: g.groupby("feature").delta_rmse.mean() for k, g in at1.groupby("model")}
    feats = sorted(rank["ridge"].index)
    taus = {f"{a}-{b}": kendall(rank[a][feats], rank[b][feats]) for a, b in [("ridge", "gbm"), ("ridge", "rf"), ("gbm", "rf")]}
    lin = pos[pos.model == "ridge"]
    lin_err = float(np.max(np.abs(lin.mean_abs_delta_pred - lin.linear_prediction) / lin.linear_prediction))
    sup = any(results[f"{k}|rho=1.0"]["ratio_delta_rmse"]["estimate"] >= 2 and
              results[f"{k}|rho=1.0"]["ratio_delta_rmse"]["ci_lo"] > 1 for k in ("ridge", "gbm", "rf"))
    contra = all(results[f"{k}|rho=1.0"]["ratio_delta_rmse"]["ci_lo"] <= 1 for k in ("ridge", "gbm", "rf"))
    out = {"results": results, "kendall_tau_rank_rho1": taus, "ridge_linear_check_max_rel_error": lin_err,
           "verdict_synthetic_arm": verdict(sup, contra),
           "verdict": ("SUPPORTED (synthetic arm only; UCI arm not run)" if sup else verdict(sup, contra) + " (synthetic arm only)"),
           "note": "Pre-registered criterion requires both datasets; the UCI Air Quality arm was not run (dataset download not approved). H2 can therefore be at most partially supported."}
    ctx.save("h2", "h2_injections.csv", df)
    ctx.save("h2", "h2_result.json", out)
    return out


# ----------------------------------------------------------------------------- H3
def _h3_seed(seed, spec, models, h=30, step=7):
    from calibrisk.decisions.risk import model_sensitivity, prob_abs_exceeds
    from calibrisk.drift import DriftKalman
    from calibrisk.simulation.simulator import VerificationResult

    cfg = load_scenario(CONFIG)
    sim = Simulator(cfg, seed)
    res = sim.run(make_policy(spec))
    feats = [s.model_input for s in cfg.instruments if s.model_input]
    infos = {i.id: i for i in sim.infos}
    ev = res.events.sort_values(["day_available", "day_measured"]).reset_index(drop=True)
    rows = []
    for kind in models:
        model = DownstreamModel.fit(sim.training_frame, feats, kind, random_state=seed)
        s = model_sensitivity(model, sim.training_frame, sim.infos)
        Xo = res.deployment_inputs_observed
        Xh = res.deployment_inputs_healthy
        base = model.predict(Xh[feats])
        dy = model.predict(Xo[feats]) - base
        viol = np.abs(dy) > cfg.downstream_tolerance
        viol_wo = {}
        for i in infos.values():
            if i.model_input:
                X1 = Xo[feats].copy()
                X1[i.model_input] = Xh[i.model_input]
                viol_wo[i.id] = np.abs(model.predict(X1) - base) > cfg.downstream_tolerance
        for t in range(step, cfg.horizon_days - h, step):
            filt = {iid: DriftKalman(mpe=i.mpe, repeatability=i.repeatability, n_repeat=i.n_repeat, u_ref=i.u_ref,
                                     stated_drift_per_day=i.stated_drift_per_day, u_adj=cfg.u_adj_frac * i.mpe)
                    for iid, i in infos.items()}
            for r in ev[ev.day_available <= t].itertuples():
                filt[r.instrument_id].add_result(VerificationResult(
                    r.instrument_id, r.kind, int(r.day_measured), int(r.day_available), float(r.as_found),
                    float(r.u_reference), infos[r.instrument_id].n_repeat, r.outcome,
                    None if pd.isna(r.as_left) else float(r.as_left)))
            W = np.arange(t, t + h)
            mom = {iid: f.forecast(W) for iid, f in filt.items()}
            S_m = sum(s[i] * mom[i][0] for i in infos)
            S_v = sum(s[i] ** 2 * mom[i][1] ** 2 for i in infos)
            r_all = prob_abs_exceeds(S_m, np.sqrt(S_v), cfg.downstream_tolerance).max()
            for iid, i in infos.items():
                if not i.model_input:
                    continue
                m_, sd_ = mom[iid]
                r_inst = float(prob_abs_exceeds(m_, sd_, i.mpe).max())
                rest = prob_abs_exceeds(S_m - s[iid] * m_, np.sqrt(np.maximum(S_v - s[iid] ** 2 * sd_ ** 2, 1e-300)),
                                        cfg.downstream_tolerance).max()
                target = bool(np.any(viol[W] & ~viol_wo[iid][W]))
                rows.append({"seed": seed, "model": kind, "instrument_id": iid, "epoch": t, "r_inst": r_inst,
                             "r_pred_attrib": float(r_all - rest), "target": int(target)})
    return rows


def run_h3(ctx: Ctx):
    from joblib import Parallel, delayed, parallel_backend
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    spec = FROZEN["tuned"]["ridge"]["rinst"]  # trajectory-generating policy (pre-registered)
    seeds = ctx.seeds["h3_train"] + ctx.seeds["h3_test"]
    with parallel_backend("loky", inner_max_num_threads=1):
        parts = Parallel(n_jobs=-1)(delayed(_h3_seed)(s, spec, MODELS) for s in seeds)
    df = pd.DataFrame([r for p in parts for r in p])
    out = {"trajectory_policy": spec, "by_model": {}}
    verdicts = []
    for kind, g in df.groupby("model"):
        tr = g[g.seed.isin(ctx.seeds["h3_train"])]
        te = g[g.seed.isin(ctx.seeds["h3_test"])].copy()
        m1 = make_pipeline(StandardScaler(), LogisticRegression()).fit(tr[["r_inst"]], tr.target)
        m2 = make_pipeline(StandardScaler(), LogisticRegression()).fit(tr[["r_inst", "r_pred_attrib"]], tr.target)
        te["p1"] = m1.predict_proba(te[["r_inst"]])[:, 1]
        te["p2"] = m2.predict_proba(te[["r_inst", "r_pred_attrib"]])[:, 1]
        groups = [gg for _, gg in te.groupby("seed")]

        def gain(gs):
            d = pd.concat(gs)
            if d.target.nunique() < 2:
                return np.nan
            return roc_auc_score(d.target, d.p2) - roc_auc_score(d.target, d.p1)

        bg = bootstrap_stat_by_group(groups, gain)
        bs = bootstrap_stat_by_group(groups, lambda gs: spearman(pd.concat(gs).r_inst, pd.concat(gs).r_pred_attrib))
        auc1 = roc_auc_score(te.target, te.p1) if te.target.nunique() > 1 else np.nan
        auc2 = roc_auc_score(te.target, te.p2) if te.target.nunique() > 1 else np.nan
        sup = bg["ci_lo"] > 0 and bs["estimate"] < 0.8
        contra = (bg["ci_lo"] <= 0 <= bg["ci_hi"]) or bs["estimate"] >= 0.9
        v = verdict(sup, contra and not sup)
        verdicts.append(v)
        out["by_model"][kind] = {"auroc_inst_only": auc1, "auroc_inst_plus_pred": auc2, "auroc_gain": bg,
                                 "logloss_inst_only": float(log_loss(te.target, te.p1, labels=[0, 1])),
                                 "logloss_inst_plus_pred": float(log_loss(te.target, te.p2, labels=[0, 1])),
                                 "spearman_scores": bs, "positive_rate_test": float(te.target.mean()),
                                 "n_test_rows": int(len(te)), "verdict": v}
    out["verdict"] = ("SUPPORTED" if all(v == "SUPPORTED" for v in verdicts)
                      else "PARTIALLY SUPPORTED" if "SUPPORTED" in verdicts
                      else "CONTRADICTED" if all(v == "CONTRADICTED" for v in verdicts) else "INCONCLUSIVE")
    out["note"] = "Control condition (homogeneous sensitivities) not run: deviation DV-03."
    ctx.save("h3", "h3_scores.csv", df)
    ctx.save("h3", "h3_result.json", out)
    return out


# ----------------------------------------------------------------------------- H4
def _h4_analyse(df: pd.DataFrame, fam_of: dict, best: str, baselines: list[str]):
    df = df.assign(family=df.policy_spec.map(fam_of))
    piv = df.pivot(index="seed", columns="family", values="cost_total")
    mpe = df.pivot(index="seed", columns="family", values="mpe_violation_days")
    comps = {f: bootstrap_mean((piv["eloss"] - piv[f]).to_numpy()) for f in baselines + ["swh"] if f in piv}
    adj = holm({k: v["p_boot"] for k, v in comps.items()})
    for k in comps:
        comps[k]["p_holm"] = adj[k]
    extra = {f: bootstrap_mean((piv["eloss"] - piv[f]).to_numpy()) for f in ("eloss_inst", "oracle", "never") if f in piv}
    b = comps[best]
    mpe_ok = mpe["eloss"].mean() <= 1.10 * mpe[best].mean()
    sup = b["mean"] < 0 and b["p_holm"] < ALPHA and mpe_ok
    contra = b["ci_lo"] <= 0 <= b["ci_hi"] or b["mean"] > 0
    e_beats_d = comps["swh"]["mean"] < 0 and comps["swh"]["p_holm"] < ALPHA
    metrics = ["cost_total", "mpe_violation_days", "pred_violation_days", "measurement_induced_rmse", "n_verify",
               "n_adjust", "n_unnecessary_verify", "n_missed_episodes", "mean_detection_delay", "policy_runtime_s"]
    desc = df.groupby("family")[metrics].agg(["mean", "median", lambda x: x.quantile(0.25),
                                              lambda x: x.quantile(0.75), lambda x: x.quantile(0.9)])
    desc.columns = [f"{a}_{b if isinstance(b, str) else ''}" for a, b in desc.columns]
    desc.columns = [c.replace("<lambda_0>", "q1").replace("<lambda_1>", "q3").replace("<lambda_2>", "p90")
                    for c in desc.columns]
    return {"best_baseline": best, "comparisons_eloss_minus": comps, "other_contrasts": extra,
            "mpe_condition": {"eloss_mean": float(mpe["eloss"].mean()), "best_mean": float(mpe[best].mean()),
                              "ok": bool(mpe_ok)},
            "E_beats_D": bool(e_beats_d), "verdict": verdict(sup, contra and not sup)}, desc.reset_index()


def run_h4(ctx: Ctx):
    out, descs = {}, []
    for mk in MODELS:
        tuned = FROZEN["tuned"][mk]
        specs = list(dict.fromkeys(tuned.values())) + ["never"]
        df = ctx.grid(ctx.seeds["test_all"], specs, [mk], label=f"H4 primary, {mk}", sub=f"h4_{mk}")
        fam_of = {v: k for k, v in tuned.items()} | {"never": "never"}
        res, desc = _h4_analyse(df, fam_of, FROZEN["best_baseline"][mk], FROZEN["baseline_families"])
        out[mk] = res
        descs.append(desc.assign(model=mk))
        ctx.save("h4", f"h4_runs_{mk}.csv", df)
    v = [out[m]["verdict"] for m in MODELS]
    out["verdict"] = ("SUPPORTED" if all(x == "SUPPORTED" for x in v) else
                      "PARTIALLY SUPPORTED" if "SUPPORTED" in v else
                      "CONTRADICTED" if all(x == "CONTRADICTED" for x in v) else "INCONCLUSIVE")
    out["method_success"] = bool(out["verdict"] == "SUPPORTED" and all(out[m]["E_beats_D"] for m in MODELS))
    ctx.save("h4", "h4_result.json", out)
    ctx.save("h4", "h4_descriptive.csv", pd.concat(descs))
    return out


def run_h4cost(ctx: Ctx):
    ratios = (0.0, 0.25, 4.0, 16.0)  # ratio 1 = primary analysis (restricted to the same 50 seeds)
    fams = FROZEN["baseline_families"] + ["swh", "eloss"]
    c_inst = load_scenario(CONFIG).costs.inst_violation_per_day
    cells = {}
    for r in ratios:
        ov = {"costs.pred_violation_per_day": r * c_inst}
        tkw = {"register": not ctx.dry}
        if ctx.dry:
            tkw["out_dir"] = ctx.out / "runs" / f"cost_tune_{r}"
        best_df, tdf, _ = tune(CONFIG, ctx.seeds["tune"], MODELS, fams, overrides=ov,
                               label=f"H4 cost-ratio {r}: re-tuning (dev 0-19)", **tkw)
        for mk in MODELS:
            b = best_df[best_df.model == mk]
            tuned = dict(zip(b.family, b.policy_spec))
            tm = tdf[(tdf.model == mk) & tdf.policy_spec.isin(tuned.values())].groupby("policy_spec").cost_total.mean()
            best = min(FROZEN["baseline_families"], key=lambda f: tm[tuned[f]])
            df = ctx.grid(ctx.seeds["test_50"], list(dict.fromkeys(tuned.values())), [mk], ov,
                          label=f"H4 cost-ratio {r}, {mk}", sub=f"cost_{r}_{mk}")
            fam_of = {v: k for k, v in tuned.items()}
            piv = df.assign(family=df.policy_spec.map(fam_of)).pivot(index="seed", columns="family", values="cost_total")
            cell = {"tuned": tuned, "best_baseline": best,
                    "eloss_minus_best": bootstrap_mean((piv["eloss"] - piv[best]).to_numpy()),
                    "eloss_minus_rinst": bootstrap_mean((piv["eloss"] - piv["rinst"]).to_numpy())}
            cells[f"{r}|{mk}"] = cell
            ctx.save("h4cost", f"runs_{r}_{mk}.csv", df)
    prim = json.loads((ctx.out / "h4" / "h4_result.json").read_text(encoding="utf-8"))
    for mk in MODELS:
        runs = pd.read_csv(ctx.out / "h4" / f"h4_runs_{mk}.csv")
        runs = runs[runs.seed.isin(ctx.seeds["test_50"])]
        tuned = FROZEN["tuned"][mk]
        best = FROZEN["best_baseline"][mk]
        piv = runs.assign(family=runs.policy_spec.map({v: k for k, v in tuned.items()})).pivot(
            index="seed", columns="family", values="cost_total")
        cells[f"1.0|{mk}"] = {"tuned": tuned, "best_baseline": best,
                              "eloss_minus_best": bootstrap_mean((piv["eloss"] - piv[best]).to_numpy()),
                              "source": "primary H4 runs restricted to test_50 seeds"}
    n_neg = sum(c["eloss_minus_best"]["mean"] < 0 for c in cells.values())
    zero = {mk: cells[f"0.0|{mk}"]["eloss_minus_rinst"] for mk in MODELS}
    out = {"cells": cells, "n_cells": len(cells), "n_cells_eloss_better_sign": int(n_neg),
           "robust": bool(n_neg >= 0.7 * len(cells)),
           "cpred0_sanity_eloss_minus_rinst": zero,
           "cpred0_sanity_no_improvement": {mk: bool(not (z["ci_hi"] < 0)) for mk, z in zero.items()},
           "primary_verdict": prim["verdict"]}
    ctx.save("h4cost", "h4cost_result.json", out)
    return out


# ----------------------------------------------------------------------------- H5
H5_CELLS = [  # (factor, rank, overrides); rank 0 is the default scenario
    ("default", 0, {}),
    ("u_ref", 0, {"instruments.*.u_ref_frac": 0.05}),
    ("u_ref", 1, {"instruments.*.u_ref_frac": 0.25}),
    ("u_ref", 2, {"instruments.*.u_ref_frac": 0.5}),
    ("ref_bias", 1, {"instruments.*.ref_bias_frac": 0.25}),
    ("spacing", 1, {"instruments.*.min_check_spacing_days": 7}),
    ("spacing", 2, {"instruments.*.min_check_spacing_days": 30}),
    ("spacing", 3, {"instruments.*.min_check_spacing_days": 90}),
    ("delay", 1, {"instruments.*.ref_delay_days": 14}),
]


def run_h5(ctx: Ctx):
    mk = "ridge"
    tuned = FROZEN["tuned"][mk]
    best = FROZEN["best_baseline"][mk]
    specs = [tuned["eloss"], tuned[best], tuned["fixed"]]
    rows = []
    for i, (factor, rank, ov) in enumerate(H5_CELLS):
        df = ctx.grid(ctx.seeds["test_30"], specs, [mk], ov, label=f"H5 {factor} rank {rank}", sub=f"h5_{i}")
        piv = df.pivot(index="seed", columns="policy_spec", values="cost_total")
        for seed, r in piv.iterrows():
            jb, je, jf = r[tuned[best]], r[tuned["eloss"]], r[tuned["fixed"]]
            rows.append({"cell": i, "factor": factor, "rank": rank, "overrides": json.dumps(ov), "seed": seed,
                         "J_eloss": je, "J_best": jb, "J_fixed": jf, "rel_advantage": (jb - je) / jb})
    d = pd.DataFrame(rows)
    pooled = []  # each factor's cells plus the default cell (rank 0) — except u_ref, which has its own rank 0
    for f in ("u_ref", "ref_bias", "spacing", "delay"):
        sub = d[d.factor == f]
        if f != "u_ref":
            sub = pd.concat([d[d.factor == "default"], sub])
        pooled.append(sub.assign(factor_group=f))
    P = pd.concat(pooled)
    groups = [g for _, g in P.groupby("seed")]
    overall = bootstrap_stat_by_group(groups, lambda gs: spearman(pd.concat(gs)["rank"], pd.concat(gs).rel_advantage))
    per_factor = {}
    for f, g in P.groupby("factor_group"):
        gg = [x for _, x in g.groupby("seed")]
        per_factor[f] = bootstrap_stat_by_group(gg, lambda gs: spearman(pd.concat(gs)["rank"], pd.concat(gs).rel_advantage))
    cell_means = d.groupby(["cell", "factor", "rank"])[["J_eloss", "J_best", "J_fixed", "rel_advantage"]].mean().reset_index()
    worse_than_fixed = cell_means[cell_means.J_eloss > cell_means.J_fixed][["factor", "rank"]].to_dict("records")
    sup = overall["ci_hi"] < 0
    contra = overall["ci_lo"] <= 0 <= overall["ci_hi"] or overall["estimate"] > 0
    out = {"model": mk, "specs": specs, "pooled_spearman": overall, "per_factor_spearman": per_factor,
           "cells_where_eloss_worse_than_fixed": worse_than_fixed, "verdict": verdict(sup, contra and not sup),
           "note": "One-factor-at-a-time grid around the default (deviation DV-04 from the full factorial in v0.1)."}
    ctx.save("h5", "h5_cells.csv", d)
    ctx.save("h5", "h5_cell_means.csv", cell_means)
    ctx.save("h5", "h5_result.json", out)
    return out


# ----------------------------------------------------------------------------- report
def run_report(ctx: Ctx):
    names = {"h1": "h1_result.json", "h2": "h2_result.json", "h3": "h3_result.json", "h4": "h4_result.json",
             "h4cost": "h4cost_result.json", "h5": "h5_result.json"}
    out = {}
    for k, f in names.items():
        p = ctx.out / k / f
        if p.exists():
            r = json.loads(p.read_text(encoding="utf-8"))
            out[k] = r.get("verdict", {"robust": r.get("robust"), "cpred0_no_improvement": r.get("cpred0_sanity_no_improvement")})
    ctx.save(".", "verdicts.json", out)
    print(json.dumps(out, indent=2))
    return out


PARTS = {"h1": run_h1, "h2": run_h2, "h3": run_h3, "h4": run_h4, "h5": run_h5, "h4cost": run_h4cost,
         "report": run_report}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=list(PARTS) + ["all"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    ctx = Ctx(a.dry_run)
    order = ["h1", "h2", "h3", "h4", "h5", "h4cost", "report"] if a.part == "all" else [a.part]
    for p in order:
        print(f"=== {p} ===", flush=True)
        r = PARTS[p](ctx)
        if p != "report":
            print(json.dumps(r.get("verdict") if isinstance(r, dict) else r, default=float), flush=True)


if __name__ == "__main__":
    main()
