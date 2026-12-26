# CalibRisk v0.1.1 — release notes

Research software. All bundled data are synthetic. Recommendations are for human review only; no
real-world validation, metrological traceability or ISO/IEC 17025 conformity is claimed.

## What is included

- **Package `calibrisk` 0.1.1:** register validation, uncertainty budgets, closed-loop simulator,
  Kalman drift estimation, scheduling policies (fixed, staircase, intermediate check, TTD,
  instrument risk, sensitivity heuristic, expected loss, oracle), prediction intervals, tuning and
  statistics, protocol lock. CLI: `validate-register`, `simulate`, `bench`, `tune`.
- **Pre-registered study:** protocol v1.0 (`research/protocol_v1.0.md`), hash-locked before the test
  seeds were run; results in `results/phase4/`.
- **Streamlit app** (`app/`): register review, drift and risk review, uncertainty budget, simulation
  explorer, policy comparison, study results.
- **Manuscript draft** (`paper/`), not peer reviewed; CITATION.cff; CI.

## Main result (synthetic simulation)

The expected-loss rule with a downstream prediction-risk term did not reduce combined cost
consistently: ridge +12.7 per seed [2.6, 22.2] against the best baseline (contradicted); GBM
−8.8 [−12.5, −5.0] but with nearly twice the MPE-violation days (inconclusive); not robust across
cost ratios (4 of 10 cells). Removing the downstream term did not raise cost. H2 (equal drift has
unequal downstream impact) was supported on the synthetic arm only; H3 and H5 were contradicted;
H1 was inconclusive.

## Known limitations

See `research/registers/limitations_register.md`. In particular: one synthetic scenario family;
assumed costs; the UCI Air Quality arm of H2 was not run; several papers were read at abstract
level only (L-01, L-02).

## Reproduce

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest
.venv/Scripts/python experiments/phase4_run.py all
```

The full Phase 4 run took about 1 h 40 min on the author's machine (15:36–17:13 UTC, 2026-12-26).
