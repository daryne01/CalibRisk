# Changelog

## Release v0.1.1 — 2026-12-26 (Phases 5–6; package code unchanged from 0.1.1)

**Phase 6**

- `paper/manuscript.tex` generated from `paper/manuscript.md` by `paper/build_tex.py`; PDF compiled in CI.
- `CITATION.cff`; GitHub Actions workflow (`.github/workflows/ci.yml`): pinned install, protocol-lock
  check, full test suite, manuscript build.
- `requirements.txt` with the exact versions behind the frozen results.

**Phase 5**

- Added `app/streamlit_app.py` (seven pages) and `app/core.py` (testable logic), outside the locked
  package; the `calibrisk` package and lock v1.0.2 are unchanged.
- Register drift review uses a Kalman prior suited to register data with unknown pre-history
  (bias at first record within ±MPE) instead of the simulator's freshly-calibrated prior.
- The app refuses test seeds (≥ 1000).
- Added `tests/test_app_core.py` (11 tests).
- Licence: Apache-2.0 (LICENSE, NOTICE).

## 0.1.1 — 2026-12-26 (post-Phase-4 bug fix; lock v1.0.1)

- Fixed: `calibrisk simulate` refused model-dependent policies (`eloss`, `swh`, `oracle`). It now fits
  the downstream model on the pre-deployment period before building the policy, exactly as `run_grid`
  does (same `random_state`), so CLI and `bench` results agree.
- Added `tests/test_cli.py` (6 tests).
- Phase 4 results were produced by 0.1.0 under lock v1.0 and are unaffected: `run_grid` never used the
  changed code path. The v1.0 manifest is kept unchanged in `research/protocol_lock_v1.0.json`.

## 0.1.0 — 2026-12-26 (protocol v1.0 frozen)

- Protocol v1.0 frozen (`research/protocol_v1.0.md`).
- SHA-256 lock of the code, configs, analysis script and frozen settings (`calibrisk/lock.py`).
  Test seeds 1000–1099 run only while the lock verifies.
- Pre-registered statistics (`calibrisk/analysis.py`) and experiment script
  (`experiments/phase4_run.py`).
- Exact speed-ups to the expected-loss policy and runner; events and costs are verified identical.
- 84 tests.

## 0.0.3.dev0 — 2026-12-26 (Phase 3: risk engine, policies 4–6, oracle, intervals)

**Added**

- `calibrisk.drift`:
  - local-linear-trend Kalman drift estimator on reference comparisons, which handles delayed and
    out-of-order results, adjustments as control inputs, and replacement;
  - EWMA and CUSUM;
  - redundancy-pair CUSUM monitor;
  - identifiability assessment with an `INSUFFICIENT_EVIDENCE` status.
- `calibrisk.decisions.risk_policies`:
  - policy 4 / B: TTD point forecast;
  - policy 5 / C: instrument risk;
  - ablation D: sensitivity-weighted heuristic;
  - policy 6 / E: expected loss with explicit, separate instrument and downstream risk, and a
    verify-now vs defer comparison;
  - privileged myopic oracle;
  - every action carries a plain-language reason.
- `calibrisk.prediction.intervals`: split conformal, conformalised quantile regression, and ACI
  with delayed labels.
- `calibrisk.tuning`: equal-budget grid tuning; `tune` CLI command.
- Runner: one simulation shared across model-independent policies; parallel seeds.
- 83 automated tests.

**Changed**

- `InstrumentInfo` exposes measurand, stated repeatability and stated stability (public metadata).
- Simulator offers a truth accessor only to policies with `privileged = True`.

## 0.0.2.dev0 — 2026-12-26 (Phase 2: minimum research engine)

**Added**

- `calibrisk.metrology`:
  - unit registry with absolute and difference conversion;
  - instrument register;
  - CSV and JSON import that validates units, timezone-aware timestamps, mandatory fields, U = k·u
    consistency, and as-left results after adjustment;
  - missing-information report.
- `calibrisk.uncertainty`:
  - GUM budgets with double-counting guards, correlation and Welch–Satterthwaite;
  - linear analytical propagation;
  - first-order LPU;
  - JCGM 101 adaptive Monte Carlo;
  - time-dependent drift variance.
- `calibrisk.simulation`:
  - synthetic AD-inspired process;
  - closed-loop simulator with common random numbers, ground-truth isolation, verification,
    adjustment with as-left check, replacement, and uncertain, biased and delayed references.
- `calibrisk.decisions`:
  - fixed-interval, ILAC-G24 staircase and intermediate-check policies;
  - cost accounting.
- `calibrisk.prediction`: ridge, GBM and RF downstream models; sensitivity analysis.
- `calibrisk.evaluation`: metrology, decision, downstream and cost metrics.
- CLI (`python -m calibrisk`) and an experiment runner with metadata. Test seeds are locked.
- 48 automated tests.
- Synthetic sample register.

## 0.0.1 — 2026-12-26 (Phase 1)

- Research documents: literature review, novelty matrix, problem formulation, hypotheses,
  protocol v0.1 and registers.
- Manuscript draft.
