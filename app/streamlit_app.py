"""CalibRisk — Streamlit app (Phase 5).

Run from the project folder:   python -m streamlit run app/streamlit_app.py

All logic lives in app/core.py and the calibrisk package; this file only lays out pages.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app import core  # noqa: E402
from calibrisk import __version__  # noqa: E402

st.set_page_config(page_title="CalibRisk", layout="wide")

POLICIES = {
    "fixed:60": "Fixed interval, 60 d",
    "staircase:60": "Staircase (ILAC-G24 method 1), start 60 d",
    "icheck:30:0.5": "Intermediate checks every 30 d (ILAC-G24 method 4)",
    "ttd:30": "Predicted time to MPE, margin 30 d (B)",
    "rinst:0.05:14": "Instrument risk P(|b|>MPE) > 0.05 within 14 d (C)",
    "swh:0.05:14": "Sensitivity-weighted heuristic (D)",
    "eloss:90": "Expected loss with downstream term, h = 90 d (E, proposed)",
    "eloss:60:0": "Expected loss without downstream term (C_pred = 0)",
    "oracle:30": "Oracle — uses ground truth, not deployable",
    "never": "No verification (diagnostic)",
}
SLOW = ("eloss",)

COLORS = {"truth": "#1f5fa8", "band": "rgba(31,95,168,0.18)", "mpe": "#b03a2e", "verify": "#2e7d32",
          "adjust": "#e07b00", "check": "#7f7f7f", "replace": "#6a1b9a"}


def footer():
    st.divider()
    st.caption(f"CalibRisk {__version__} · {core.DISCLAIMER}")


# ------------------------------------------------------------------ session register
def current_register():
    if "register" not in st.session_state:
        st.session_state.register = (*core.load_sample_register(), "synthetic_sample_register.json (SYNTHETIC)")
    return st.session_state.register


# ------------------------------------------------------------------ pages
def page_overview():
    st.title("CalibRisk")
    st.markdown(
        "**Downstream prediction-risk-aware calibration scheduling — research software.**\n\n"
        "CalibRisk asks whether the effect of an instrument's error on a downstream machine-learning "
        "prediction should influence when the instrument is verified. It combines a metrological "
        "register, GUM-style uncertainty budgets, a drift filter, verification-scheduling policies and "
        "a closed-loop simulator."
    )
    st.warning(core.DISCLAIMER)
    c1, c2, c3 = st.columns(3)
    insts, issues, src = current_register()
    c1.metric("Instruments in register", len(insts))
    c2.metric("Validation issues", len(issues))
    c3.metric("Register source", "sample" if "SYNTHETIC" in src else "uploaded")
    st.subheader("Pages")
    st.markdown(
        "- **Instrument register** — load and validate a register; see information gaps.\n"
        "- **Drift & risk review** — estimate drift from as-found history; P(|bias| > MPE); "
        "verification suggestions for human review.\n"
        "- **Uncertainty budget** — combined and expanded uncertainty of a corrected reading.\n"
        "- **Simulation explorer** — one closed-loop run of a policy on a synthetic plant.\n"
        "- **Policy comparison** — several policies on a few development seeds.\n"
        "- **Study results** — the pre-registered Phase 4 verdicts."
    )
    if core.phase4_available():
        st.info("Main study finding (synthetic simulation): adding the downstream-risk term did **not** "
                "improve verification scheduling consistently (H4 not supported). See *Study results*.")
    footer()


def page_register():
    st.header("Instrument register")
    st.caption("JSON with calibration history (see the sample) or an instrument CSV. Stored records are "
               "not verified certificates; a traceability claim in a record is the user's assertion.")
    up = st.file_uploader("Upload a register", type=["json", "csv"])
    c1, c2 = st.columns([1, 4])
    if up is not None:
        try:
            insts, issues = core.load_register_bytes(up.getvalue(), up.name)
            st.session_state.register = (insts, issues, up.name)
        except Exception as exc:  # shown to the user, not swallowed
            st.error(f"Could not read the file: {exc}")
    if c1.button("Use synthetic sample"):
        st.session_state.register = (*core.load_sample_register(), "synthetic_sample_register.json (SYNTHETIC)")
    insts, issues, src = current_register()
    c2.write(f"Source: **{src}**")
    if any(i.provenance == "SYNTHETIC" for i in insts):
        st.info("This register contains SYNTHETIC demonstration records. They are not real calibration "
                "certificates and describe no real instrument.")
    if issues:
        st.error(f"{len(issues)} validation issue(s)")
        st.dataframe(pd.DataFrame({"issue": [str(i) for i in issues]}), hide_index=True, use_container_width=True)
    else:
        st.success(f"{len(insts)} instrument(s) valid; 0 issues")
    if not insts:
        footer()
        return
    st.dataframe(core.register_frame(insts), hide_index=True, use_container_width=True)
    iid = st.selectbox("Instrument", [i.instrument_id for i in insts])
    inst = next(i for i in insts if i.instrument_id == iid)
    gaps = inst.missing_information()
    if gaps:
        st.warning("Information gaps:\n\n" + "\n".join(f"- {g}" for g in gaps))
    if inst.history:
        st.dataframe(core.history_frame(inst), hide_index=True, use_container_width=True)
    footer()


def _assumption_inputs(key: str) -> core.ReviewAssumptions:
    with st.expander("Assumptions (not read from any certificate — adjust to your instruments)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        stab = c1.number_input("Assumed drift (× MPE per year)", 0.05, 10.0, 1.0, 0.05, key=f"{key}s")
        h = c2.number_input("Look-ahead horizon (days)", 1, 365, 30, key=f"{key}h")
        p = c3.number_input("Risk threshold p*", 0.001, 0.5, 0.05, 0.01, format="%.3f", key=f"{key}p")
        rep = c4.number_input("Repeatability (0 = resolution/√12)", 0.0, 1e6, 0.0, key=f"{key}r", format="%.4f")
    return core.ReviewAssumptions(stab, None if rep == 0 else rep, int(h), p)


def _review_all(as_of: date, a: core.ReviewAssumptions):
    insts, _, _ = current_register()
    t = datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc)
    out = []
    for i in insts:
        try:
            out.append(core.review_instrument(i, t, a))
        except ValueError as exc:
            st.error(f"{i.instrument_id}: {exc}")
    return out


def page_review():
    st.header("Drift & risk review")
    st.caption("A local-linear-trend Kalman filter on the as-found history estimates the current bias. "
               "R_inst = P(|bias| > MPE) under the Gaussian state model. Suggestions are for human review.")
    a = _assumption_inputs("rv")
    as_of = st.date_input("Review date", date.today())
    reviews = _review_all(as_of, a)
    if not reviews:
        footer()
        return
    st.dataframe(core.review_frame(reviews), hide_index=True, use_container_width=True)
    est = [r for r in reviews if r["kalman"] is not None]
    if not est:
        st.info("No instrument has as-found history, so no drift can be estimated.")
        footer()
        return
    iid = st.selectbox("Instrument", [r["instrument_id"] for r in est])
    r = next(x for x in est if x["instrument_id"] == iid)
    insts, _, _ = current_register()
    inst = next(i for i in insts if i.instrument_id == iid)
    cur = core.drift_curve(r)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(cur.date) + list(cur.date[::-1]), y=list(cur.hi) + list(cur.lo[::-1]),
                             fill="toself", fillcolor=COLORS["band"], line=dict(width=0), name="forecast ± 2 sd"))
    fig.add_trace(go.Scatter(x=cur.date, y=cur["mean"], line=dict(color=COLORS["truth"]), name="forecast bias"))
    h = [x for x in inst.history if x.as_found_error is not None]
    fig.add_trace(go.Scatter(x=[x.timestamp for x in h], y=[x.as_found_error for x in h], mode="markers",
                             marker=dict(color=COLORS["verify"], size=9), name="as-found"))
    al = [x for x in inst.history if x.as_left_error is not None]
    if al:
        fig.add_trace(go.Scatter(x=[x.timestamp for x in al], y=[x.as_left_error for x in al], mode="markers",
                                 marker=dict(color=COLORS["adjust"], size=9, symbol="diamond"), name="as-left"))
    for s in (1, -1):
        fig.add_hline(y=s * inst.mpe, line=dict(color=COLORS["mpe"], dash="dash"),
                      annotation_text="+MPE" if s > 0 else "−MPE")
    fig.add_vline(x=datetime(as_of.year, as_of.month, as_of.day).timestamp() * 1000, line=dict(color="#555", dash="dot"))
    fig.update_layout(height=420, yaxis_title=f"error ({inst.unit})", margin=dict(t=30), legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"**{iid}: {r['recommendation']}**")
    if r.get("missing_reference_u"):
        st.warning(f"{r['missing_reference_u']} record(s) had no reference uncertainty; MPE/4 was assumed.")
    st.caption(f"Based on {r['n_obs']} as-found result(s). With few results the estimate is dominated by the "
               "assumed drift rate. The filter assumes the bias at the first record lay within ±MPE.")
    footer()


def page_budget():
    st.header("Uncertainty budget (GUM)")
    insts, _, _ = current_register()
    if not insts:
        st.info("Load a register first.")
        footer()
        return
    iid = st.selectbox("Instrument", [i.instrument_id for i in insts])
    inst = next(i for i in insts if i.instrument_id == iid)
    c1, c2 = st.columns(2)
    u_use = c1.number_input(f"In-use repeatability, standard uncertainty ({inst.unit})", 0.0, 1e6, 0.0, format="%.4f")
    include_drift = c2.checkbox("Include drift since last record (from the drift review)", True)
    u_drift = 0.0
    if include_drift:
        rv = core.review_instrument(inst, datetime.now(timezone.utc)) if inst.history else None
        if rv and rv["kalman"] is not None:
            u_drift = rv["sd_now"]
            c2.caption(f"Model posterior sd today: {u_drift:.4g} {inst.unit} (default assumptions)")
        else:
            c2.caption("No as-found history: drift term not available.")
    b = core.budget_for(inst, u_use, u_drift)
    if b is None:
        st.warning("The register states no calibration uncertainty for this instrument, so no budget can "
                   "be formed. Nothing is assumed in its place.")
        footer()
        return
    st.dataframe(core.budget_frame(b), hide_index=True, use_container_width=True)
    uc = b.combined_standard_uncertainty()
    U, k = b.expanded_uncertainty()
    c1, c2, c3 = st.columns(3)
    c1.metric("Combined standard uncertainty u_c", f"{uc:.4g} {inst.unit}")
    c2.metric("Expanded uncertainty U (≈95 %)", f"{U:.4g} {inst.unit}", f"k = {k:.3g}", delta_color="off")
    c3.metric("MPE / U", f"{inst.mpe / U:.2f}")
    st.caption("Expanded uncertainty uses the Welch–Satterthwaite effective degrees of freedom where "
               "available. MPE/U is shown for information; no decision rule or conformity statement is made.")
    footer()


@st.cache_resource(show_spinner=False)
def _cached_run(seed, spec, model, horizon):
    return core.run_simulation(seed, spec, model, horizon)


def page_simulation():
    st.header("Simulation explorer (SYNTHETIC)")
    st.caption("One closed-loop run on the synthetic, anaerobic-digestion-inspired plant. Development seeds "
               "only (0–999); the pre-registered test seeds are locked.")
    c1, c2, c3, c4 = st.columns(4)
    spec = c1.selectbox("Policy", list(POLICIES), format_func=lambda k: POLICIES[k], index=4)
    model = c2.selectbox("Downstream model", ["ridge", "gbm"])
    seed = c3.number_input("Seed", 0, 999, 7)
    horizon = c4.select_slider("Horizon (days)", [180, 365, 730], 365)
    if spec.startswith(SLOW):
        st.caption("Expected-loss policies take roughly 10–60 s per run.")
    params = (int(seed), spec, model, int(horizon))
    if st.button("Run simulation", type="primary"):
        st.session_state.sim_params = params
    if "sim_params" in st.session_state:
        if st.session_state.sim_params != params:
            st.info("Settings changed — press *Run simulation* to update. Showing the previous run.")
        with st.spinner("Simulating…"):
            run = _cached_run(*st.session_state.sim_params)
        s = run["eval"]["summary"]
        m = st.columns(5)
        m[0].metric("Total cost", f"{s['cost_total']:.1f}")
        m[1].metric("Verification cost", f"{s.get('cost_verification', 0):.1f}")
        m[2].metric("MPE-violation cost", f"{s['cost_inst_violation']:.1f}")
        m[3].metric("Prediction-violation cost", f"{s['cost_pred_violation']:.1f}")
        m[4].metric("Policy runtime (s)", f"{run['result'].policy_runtime_s:.1f}")
        st.caption("Costs are stated assumptions in arbitrary units (configs/scenario_ad_default.yaml), "
                   "not monetary savings.")
        iid = st.selectbox("Instrument", run["result"].instrument_ids)
        traj, ev = core.trajectory_frame(run, iid)
        mpe = next(x.mpe for x in run["cfg"].instruments if x.id == iid)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=traj.day, y=traj["true systematic error"], line=dict(color=COLORS["truth"]),
                                 name="true systematic error (evaluator only)"))
        for outcome, sym in (("check", "circle-open"), ("pass", "circle"), ("adjust", "diamond"), ("replace", "x")):
            e = ev[ev.outcome == outcome]
            if len(e):
                fig.add_trace(go.Scatter(x=e.day_measured, y=e.as_found, mode="markers", name=f"as-found ({outcome})",
                                         marker=dict(symbol=sym, size=9,
                                                     color=COLORS["verify" if outcome == "pass" else outcome])))
        for sgn in (1, -1):
            fig.add_hline(y=sgn * mpe, line=dict(color=COLORS["mpe"], dash="dash"))
        fig.update_layout(height=420, xaxis_title="deployment day", yaxis_title="error",
                          margin=dict(t=30), legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(run["eval"]["per_instrument"], hide_index=True, use_container_width=True)
        with st.expander("Event log"):
            st.dataframe(run["result"].events.drop(columns=["true_e_sys_at_measure", "true_e_sys_after"]),
                         hide_index=True, use_container_width=True)
    footer()


@st.cache_data(show_spinner=False)
def _cached_compare(seeds, specs, model, horizon):
    return core.compare_policies(list(seeds), list(specs), model, horizon)


def page_compare():
    st.header("Policy comparison (SYNTHETIC, development seeds)")
    st.caption("A quick exploratory comparison. It is not the pre-registered study: see *Study results* "
               "for the test-seed evidence.")
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox("Downstream model", ["ridge", "gbm"], key="cmp_m")
    first = c2.number_input("First seed", 0, 990, 20)
    n = c3.slider("Number of seeds", 1, 10, 3)
    horizon = st.select_slider("Horizon (days)", [180, 365, 730], 365, key="cmp_h")
    specs = st.multiselect("Policies", list(POLICIES), ["fixed:60", "icheck:30:0.5", "rinst:0.05:14"],
                           format_func=lambda k: POLICIES[k])
    if any(s.startswith(SLOW) for s in specs):
        st.caption("Expected-loss policies are slow (≈10–60 s per seed).")
    if st.button("Compare", type="primary") and specs:
        with st.spinner("Simulating…"):
            df = _cached_compare(tuple(range(int(first), int(first) + n)), tuple(specs), model, int(horizon))
        agg = (df.groupby("policy_spec")[["cost_total", "cost_inst_violation", "cost_pred_violation", "cost_verification"]]
                 .mean().sort_values("cost_total").round(2))
        st.dataframe(agg, use_container_width=True)
        fig = go.Figure()
        for sp in agg.index:
            d = df[df.policy_spec == sp]
            fig.add_trace(go.Box(y=d.cost_total, name=sp, boxpoints="all", marker_color=COLORS["truth"]))
        fig.update_layout(height=380, yaxis_title="total cost per seed", showlegend=False, margin=dict(t=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"{n} seed(s); with so few seeds the differences are not reliable.")
    footer()


def page_results():
    st.header("Study results (pre-registered, Phase 4)")
    if not core.phase4_available():
        st.info("No Phase 4 results found in results/phase4.")
        footer()
        return
    st.caption("Protocol v1.0 frozen and hash-locked before test seeds 1000–1099 were simulated. "
               "All data synthetic. Full write-up: paper/manuscript.md §6.")
    st.dataframe(core.phase4_verdicts(), hide_index=True, use_container_width=True)
    d = core.phase4_h4_descriptive()
    model = st.radio("Downstream model", ["ridge", "gbm"], horizontal=True)
    sub = d[(d.model == model) & (d.family != "never")].sort_values("cost_total_mean")
    names = {"eloss": "E (proposed)", "eloss_inst": "E, C_pred = 0", "rinst": "R_inst threshold (C)",
             "swh": "Sensitivity heuristic (D)", "icheck": "Intermediate check", "staircase": "Staircase",
             "fixed": "Fixed", "ttd": "TTD (B)", "oracle": "Oracle (not deployable)"}
    fig = go.Figure(go.Bar(x=sub.cost_total_mean, y=[names.get(f, f) for f in sub.family], orientation="h",
                           marker_color=[COLORS["adjust"] if f == "eloss" else COLORS["truth"] for f in sub.family]))
    fig.update_layout(height=380, xaxis_title="mean total cost per seed (100 test seeds)",
                      yaxis=dict(autorange="reversed"), margin=dict(t=30))
    st.plotly_chart(fig, use_container_width=True)
    h4 = core.phase4_json("h4")[model]
    rows = [{"comparator": k, "mean E − comparator": round(v["mean"], 2),
             "95 % CI": f"[{v['ci_lo']:.1f}, {v['ci_hi']:.1f}]",
             "Holm p": "< 1e-4" if v.get("p_holm") == 0 else f"{v['p_holm']:.3g}"}
            for k, v in h4["comparisons_eloss_minus"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.markdown(f"Per-model verdict: **{h4['verdict']}** (best baseline: {h4['best_baseline']}; "
                f"MPE-violation days E {h4['mpe_condition']['eloss_mean']:.1f} vs best "
                f"{h4['mpe_condition']['best_mean']:.1f}).")
    footer()


PAGES = {
    "Overview": page_overview,
    "Instrument register": page_register,
    "Drift & risk review": page_review,
    "Uncertainty budget": page_budget,
    "Simulation explorer": page_simulation,
    "Policy comparison": page_compare,
    "Study results": page_results,
}

choice = st.sidebar.radio("CalibRisk", list(PAGES))
st.sidebar.caption("Research software · recommendations for human review only")
PAGES[choice]()
