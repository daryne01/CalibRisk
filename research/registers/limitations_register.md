# Known-limitations register

| ID | Limitation | Affects | Status / mitigation |
|---|---|---|---|
| L-01 | Several key papers read at abstract/metadata level only (Elsevier/IEEE bot-blocked) | Related work, novelty | User asked to supply PDFs; claims restricted to abstracts |
| L-02 | Janatyan et al. 2025 unread; may overlap | Novelty claim | Must read before manuscript submission |
| L-03 | Literature search non-systematic | Novelty claim | Structured Scopus/WoS search before submission |
| L-04 | No public dataset with calibration/intervention records | H1, H4, H5 external validity | Synthetic/semi-synthetic only; stated in paper |
| L-05 | UCI Air Quality licence conflict (CC BY 4.0 vs research-only) | Commercial use | Research use only; do not redistribute in product |
| L-06 | Synthetic AD-inspired process is not a mechanistic AD model | Case study realism | Labelled throughout |
| L-07 | Intervention costs are assumptions | H4 | Cost-ratio sweeps; no economic savings claims |
| L-08 | Drift vs process change not identifiable without reference/redundancy | Module D | INSUFFICIENT_EVIDENCE flag; experiments with/without reference |
| L-09 | ISO/IEC 17025, NCSL RP-1 not accessed | Standards discussion | Cite only via ILAC-G24 statements |
| L-10 | Gibbs & Candès NeurIPS venue unconfirmed from fetched pages | Bibliography | Confirm before submission |
| L-11 | Software-only calibration correction mode not implemented | Module B fidelity | Planned; documented D-010 |
| L-12 | pH acts as proxy for unmeasured VS in the surrogate → large learned pH sensitivity; magnitude is a design artefact | H2/H3 interpretation | Reported in data card; sensitivity analysis with alternative surrogate in Phase 4 |
| L-13 | Downstream tolerance τ=30 Nm³/d and costs are arbitrary illustrative choices | H4 | Sweeps planned |
| L-14 | Downstream models not hyper-parameter tuned | H2 | Tune on dev period in Phase 4 |
| L-15 | Kalman filter treats as-left and as-found as independent although they share the reference error; over-confident after adjustment | Module D calibration | Documented; correlated-observation model possible later |
| L-16 | Decision engine treats instruments as independent (ignores shared-reference correlation) | H5 | Correlated-reference scenario in Phase 4 tests the consequence |
| L-17 | Downstream risk linearised; GBM's piecewise-constant response is poorly represented by a mean derivative | H2/H4 with GBM | Report ridge and GBM separately; MC check on a subset |
| L-18 | Expected-loss rule is a one-window heuristic, not dynamic programming; results depend on look-ahead h (tuned) | H4 | Disclosed; h tuned with the same budget as other parameters |
| L-19 | ACI with weekly, 7-day-delayed labels adapts slowly; large γ needed, costing pre-shift stability | Module F | Reported as a finding (test_intervals) |
| L-20 | Redundancy CUSUM has a non-zero false-alarm rate (3/20 seeds over 730 d in a no-drift scenario) | Module D | Reported; alarm triggers verification, not adjustment |
| L-21 | Romano et al. 2019 (CQR) cited from arXiv only; venue unconfirmed | Bibliography | Confirm before submission |
| L-22 | Seed-cluster bootstrap drops non-finite resamples; for H2 ratios (2–60 % finite) the reported CI upper bounds are not meaningful, lower bounds are conservative | H2 reporting | Stated in manuscript §6.2; fix in analysis code only with a recorded post-freeze change |
| L-23 | `calibrisk simulate` CLI fails for model-dependent policies (eloss, swh, oracle): no downstream model passed to make_policy | CLI usability (not Phase 4 results, which use run_grid) | FIXED in 0.1.1 (D-026); tests/test_cli.py |
| L-24 | H4 per-model verdicts differ (ridge contradicted, GBM inconclusive); overall verdict "inconclusive" follows DV-07, which defines support but not overall contradiction | H4 interpretation | Both per-model verdicts reported |
| L-25 | H3 evaluated on development seeds, as pre-registered; GBM target positive rate 0.84 (near-constant) | H3 | Reported |
