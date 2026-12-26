# Research progress log

## 2026-12-26 — Phase 1 (research and feasibility)

**Workspace**

- No CalibRisk files and none of the supplied articles were found locally.

**Literature retrieval**

- Retrieved and verified the bibliographic data for all 13 mandatory items.
- Full or partial text was read for:
  - Thompson 2024 (arXiv);
  - Gibbs & Candès;
  - Windmann 2026;
  - Tancev 2021;
  - Parthasarathy 2026;
  - Kondeti 2026;
  - ILAC-G24/OIML D10.
- Only the abstract was available for the Elsevier *Measurement: Sensors* papers, Sayghe 2026 and the
  two AD papers.
- Only metadata was available for Janatyan 2025.

**Outputs written**

- literature_review, references.bib, novelty_matrix
- problem_formulation, hypotheses
- dataset_review
- protocol v0.1 (draft)
- registers
- manuscript draft (provisional abstract, introduction, related work)
- MVP proposal

**State at the end of Phase 1**

- No code, experiments or results exist yet.

## 2026-12-26 — Phase 2 (minimum viable research engine)

**Built**

- Package `calibrisk` with modules metrology, uncertainty, simulation, decisions, prediction and
  evaluation.
- A CLI and an experiment runner.

**Tests**

- 48 tests, all passing.
- Mutation check: if the simulator treated recalibration as perfect (reference error removed), the
  residual-budget test fails. The observed SD was 0.056 against an expected 0.115.

**Smoke benchmark `EXP-20261226-020327`**

- Development seeds 0–29; policies never, fixed 60/90/180, staircase 90, intermediate check 14/30;
  models ridge and GBM.
- PRELIMINARY: not hypothesis evidence.

**Diagnostic run (seed 0, intermediate check every 14 days)**

- pH proxy effect: ridge derivative of −527 per pH unit.
- GBM shows spurious sensitivity to T_amb: mean |∂f/∂x| of 17.3 vs 0.8 for ridge.
- FT-301 stays inside MPE yet is a major contributor to downstream error.

## 2026-12-26 — Phase 3 (risk engine, policies 4–6, ablation D, oracle, intervals)

**Built**

- Kalman drift estimator, CUSUM/EWMA, redundancy monitor, identifiability flag.
- Policies ttd (4/B), rinst (5/C), swh (D), eloss (6/E), oracle (O).
- Split conformal, CQR and ACI with delayed labels.
- Equal-budget tuning; parallel runner.

**Tests:** 83 passing (38 s).

**Development comparison** (`results/phase3_dev_comparison/`, PRELIMINARY, not hypothesis evidence)

- Tuned on dev seeds 0–19 (6 points per family), evaluated on dev seeds 20–49.
- Paired median cost difference, eloss minus comparator, with bootstrap 95 % CI (negative = eloss
  cheaper):

| Comparator | Ridge | GBM |
|---|---|---|
| Fixed | −20.9 [−33.5, −0.2] | −31.4 [−44.9, −25.3] |
| Staircase | −3.7 [−25.4, 17.6] | −18.1 [−30.8, −3.2] |
| Intermediate check | +5.1 [−17.6, 28.2] | −6.4 [−20.0, 1.4] |
| rinst (C) | +11.3 [−10.8, 31.2] | −10.6 [−21.2, 2.4] |
| swh (D) | −3.2 [−10.4, 29.0] | −16.4 [−28.3, −7.5] |
| eloss with C_pred = 0 | +9.2 [−1.5, 31.1] | −3.0 [−9.3, 8.5] |
| Oracle | +73.3 [51.6, 106.0] | +41.3 [22.3, 54.6] |

**Reading**

- On development seeds, the downstream term of the proposed rule did **not** reduce cost relative to
  its own C_pred = 0 variant (ridge +9.2, GBM −3.0; both CIs include 0).
- eloss accepted many more MPE-violation days than rinst: median 168.5 vs 21 (ridge). Low-criticality
  violations are cheap under the stated costs.
- TTD (point forecast only) failed badly: 1220 median violation days. Its zero-mean drift prior
  never forecasts a crossing until data accumulate.
- The large gap to the oracle shows room for improvement.
- eloss runtime is about 50–70 s per run, against about 1.5 s for rinst.

## 2026-12-26 — Phase 4 (pre-registered test-seed experiments)

**Run**

- `python experiments/phase4_run.py all` under protocol lock v1.0; exit 0. Lock valid before and after.
- Seed counts checked: H1/H2/H4 100 test seeds (1000–1099), H4 robustness 50 (1000–1049), H5 30
  (1000–1029), H3 30 development seeds (20–49).
- Verdicts recomputed by hand from the result files against `protocol_v1.0.md` §5; all match the code.

**Verdicts**

| Hypothesis | Verdict |
|---|---|
| H1 | Inconclusive — violations and delay rose with heterogeneity; unnecessary-verification share did not |
| H2 | Supported, synthetic arm only (UCI arm not run) — at most partial |
| H3 | Contradicted (both models) |
| H4 | Inconclusive overall — ridge contradicted (+12.7 vs rinst); GBM cheaper (−8.8 vs icheck) but fails the MPE condition |
| H4 robustness | Not robust (4/10 cells); ratio-0 sanity check passed |
| H5 | Contradicted (pooled Spearman +0.34) |

**Key observation.** Removing the downstream term (C_pred = 0) lowered cost under ridge (+14.7 for E
relative to it) and made no difference under GBM. The downstream term did not help, consistent with the
Phase 3 development comparison.

**Manuscript.** Abstract, highlights, contributions, §6–9 written from the result files.

## 2026-12-26 — Phase 5 (Streamlit app)

- Seven-page app in `app/`; all pages exercised in a browser (overview, register, drift review, budget, simulation, comparison, results).
- 101 tests pass (11 new for the app). Lock v1.0.2 unchanged and valid.
- Environment: Streamlit 1.69.0, Plotly 7.3.0, pyarrow 18.1.0 (pyarrow 26 required NumPy 2; NumPy kept at 1.26.4).
- The Streamlit install upgraded starlette (1.11.2) and uvicorn (0.58.0) in the global Python; fastapi 0.109 in that environment expects starlette < 0.36. Not yet resolved (disk full; a project virtual environment could not be created).
- Environment fixed: project virtual environment `.venv` from pinned `requirements.txt` (101 tests pass in it; app runs from it). Global Python restored: streamlit, pydeck and pyarrow removed; starlette back to 0.35.1 for fastapi 0.109. uvicorn 0.58.0, plotly 7.3.0, protobuf 7.37.1 and watchdog 7.1.1 left in place (previous versions unknown; no conflicts).

## 2026-12-26 — Phase 6 (manuscript build, citation, CI, release)

- `paper/build_tex.py` generates `paper/manuscript.tex` from the Markdown (static checks: environments balanced, braces and math delimiters paired, no unmapped characters). No local LaTeX engine (installation not performed); the PDF is compiled by CI.
- `CITATION.cff` (author name only; no affiliation or ORCID supplied).
- `.github/workflows/ci.yml`: pinned install, lock check, 101 tests, manuscript build and PDF artifact. Not yet run on GitHub.
- Release notes `docs/release_notes_v0.1.1.md`; annotated tag v0.1.1 created locally.
- 101 tests pass in `.venv`; lock v1.0.2 valid.
