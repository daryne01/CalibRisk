# CalibRisk research protocol — v0.1 (DRAFT, not frozen)

| Field | Value |
|---|---|
| Created | 2026-12-26 |
| Status | Draft for user review. It is frozen as v1.0 (hash recorded in `registers/experiment_register.md`) **before any test-seed evaluation**. |
| Author of record | The project owner (the user). AI-assisted drafting is disclosed in the manuscript. |

## 1. Hypotheses

H1–H5 as in `hypotheses.md`, including their support and contradiction criteria.

## 2. Dataset selection criteria

1. Public, with a verified licence permitting research use.
2. A continuous measurand with co-located reference values, for downstream-risk experiments.
3. Documented units and timestamps.
4. No confidential employer data, ever.

**Selected datasets:**

- the synthetic AD-inspired process (primary);
- UCI Air Quality (H2 and H3 semi-synthetic);
- Muscatine WRRF (Phase 4, pending a data-dictionary review).

## 3. Variables

**Independent variables (scenario factors)**

| Factor | Levels |
|---|---|
| Drift type | linear / nonlinear / random-walk / abrupt |
| Drift-rate heterogeneity ς | 0 / 0.5 / 1.0 |
| Noise growth | off / on |
| Correlated reference error | off / on |
| Genuine process change | off / on |
| Reference uncertainty $u_{ref}$/MPE | 0.05 / 0.25 / 0.5 |
| Reference bias | 0 / 0.25 MPE |
| Reference spacing | 7 / 30 / 90 d |
| Reference delay | 0 / 14 d |
| Downstream model | ridge / gradient boosting (RF optional) |
| Cost ratio $C_{pred}/C_{inst}$ | 0 / 0.25 / 1 / 4 / 16 |
| Policy | 1–6 + oracle; ablations A–E |

**Dependent variables.** The metrics listed in §9 of the brief. Exact definitions are in
`metrics_definitions.md` (Phase 2).

## 4. Policies

| # | Policy | Description |
|---|---|---|
| 1 | Fixed | Fixed calendar interval $T$ |
| 2 | Staircase | ILAC-G24 Method 1: extend the interval by factor $a$ if $\lvert E^{AF}\rvert \le p\cdot$MPE, otherwise shorten it by factor $b$ |
| 3 | Intermediate-check threshold | ILAC-G24 Method 4: cheap check every $T_c$; full verification and adjustment if $\lvert E^{check}\rvert > g\cdot$MPE |
| 4 | Predicted time to out-of-tolerance | Kalman drift point forecast; verify when the predicted crossing time is ≤ margin $m$ (comparable to Parthasarathy 2026, "predictive") |
| 5 | Measurement-uncertainty-aware | Verify when $R^{inst}(t,h) > p^*$ (comparable to a lower-quantile trigger) |
| 6 | Proposed | Expected-loss rule (`problem_formulation.md` §6) |
| O | Oracle | Knows the true $e^{sys}$; verifies exactly when the next-epoch true loss justifies it. **Undeployable upper bound.** |

**Constraint for all policies:** maximum review interval $T^{max}$ by criticality class.

## 5. Tuning

- Each policy's free parameters ($T$; $a, b, p$; $T_c, g$; $m$; $p^*$; $h$) are tuned by grid search
  **on development seeds only**.
- The objective is the same total cost $J$ under the scenario's cost assumptions, subject to the MPE
  budget.
- Every policy gets the same tuning budget, measured in grid points.

## 6. Seeds and splits

| Seed set | Seeds | Use |
|---|---|---|
| Development | 0–49 | Tuning and debugging |
| Test | 1000–1099 | Final evaluation; **untouched** until the protocol is frozen |

- Each seed produces a two-year daily process. The downstream model's training data come from a
  separate **pre-deployment period** (days −365 to 0) in which the instruments are freshly calibrated.
- Chronological splits within each seed:

| Period | Use |
|---|---|
| Days −365 to −91 | Model training |
| Days −90 to 0 | Conformal calibration set |
| Days 0 to 730 | Deployment, where policies act |

- For real data: train on the first 60 % of time, conformal calibration on the next 15 %, test on the
  last 25 %. Scalers are fitted on the training period only.

## 7. Leakage prevention (each one tested)

1. No ground truth reaches the engine (type-level separation).
2. Reference results are released only at $t_k + d_k$.
3. Labels are released only after the label delay.
4. Normalisation and tuning use only the training and development data.
5. No future operating conditions are used: operating-point sampling for Monte Carlo uses a trailing
   window only.

## 8. Intervention-dependent simulation

Each policy changes the instrument trajectory. The simulator therefore:

- pre-draws all exogenous randomness (process, noise, drift innovations, reference errors, adjustment
  residuals, replacement draws) per seed, indexed by time and event count;
- applies policy actions on top of those draws.

All policies thus face the *same* world, and differ only in their interventions (common random
numbers).

## 9. Statistical analysis plan

- Paired per-seed differences against each baseline, with bootstrap CIs and Holm correction.
- Report the mean, median, IQR and worst decile across seeds.
- Never report only the best configuration.
- Sensitivity grids are reported in full.
- Unsuccessful experiments and negative results are logged in `registers/experiment_register.md`.

## 10. Success and failure criteria

Per hypothesis, as defined in `hypotheses.md`.

- **The project is a scientific success if the hypotheses are tested credibly, whatever the direction
  of the results.**
- It is a *method* success only if H4 is supported under the stated cost assumptions, with E > D.

## 11. Environment

- Windows 11, Python 3.11.9, numpy 1.26.4, scipy 1.17.1, pandas 2.2.0, scikit-learn 1.4.0, as present
  on 2026-12-26.
- A lock file is generated in Phase 2. Full CPU details are recorded at run time by the experiment
  runner.

## 12. Known limitations, a priori

- Synthetic degradation laws.
- No public intervention data.
- Assumed costs.
- The AD-inspired simulator is *not* a validated mechanistic AD model.
- Identifiability is assumed to be resolvable only via reference checks or redundancy.
- The decision rule is myopic (one horizon), not an optimal policy.
