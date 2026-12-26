# CalibRisk — research protocol v1.0 (FROZEN)

**Frozen:** 2026-12-26, before any test seed (1000–1099) was run.

**Lock.** The SHA-256 of this file, of `hypotheses.md`, of every `calibrisk/` module, of the configs,
of `experiments/phase4_run.py` and of `frozen_selection.json` is recorded in
`research/protocol_lock.json`. The code refuses test seeds unless every locked file is byte-identical
(`calibrisk/lock.py`).

**Limit of the lock.** There is no version-control history and no external timestamp, so the lock is
tamper-evidence inside this folder. It is not proof to third parties. A git commit or an external
timestamp of the lock file would strengthen it; that decision rests with the author and is pending.

**Decision recorded.** The author chose to freeze the policies *as they are* after the Phase 3
development comparison, in which the proposed rule did not beat its own C_pred = 0 variant. No rule
was revised after that comparison.

The hypotheses and their support and contradiction criteria are those of `hypotheses.md` (v0.1).
This document fixes how each criterion is computed. Where v0.1 was ambiguous or infeasible, the
choice is listed as a **deviation (DV)**, all made before test evaluation.

---

## 1. Scenario

| Item | Setting |
|---|---|
| Configuration | `configs/scenario_ad_default.yaml` (SYNTHETIC, AD-inspired), unchanged |
| Horizon | 730 deployment days, after 365 pre-deployment days |
| Instruments | Five |
| Downstream models | Ridge and gradient boosting; random forest only in H2 |

## 2. Policies and frozen settings

The settings are in `research/frozen_selection.json`.

- **Tuning.** Equal-budget tuning, with 6 grid points per family, on development seeds 0–19
  (`results/EXP-20261226-023601`). The objective is the median total cost per downstream model.

| Family | Ridge | GBM |
|---|---|---|
| 1 Fixed | fixed:60 | fixed:90 |
| 2 Staircase | staircase:60 | staircase:90 |
| 3 Intermediate check | icheck:30:0.5 | icheck:30:0.7 |
| 4 TTD (B) | ttd:30 | ttd:30 |
| 5 R_inst (C) | rinst:0.05:14 | rinst:0.05:14 |
| D Sensitivity heuristic | swh:0.05:14 | swh:0.05:14 |
| 6 Expected loss (E, proposed) | eloss:90 | eloss:60 |
| E with C_pred = 0 | eloss:60:0 | eloss:60:0 |
| Oracle (O) | oracle:30 | oracle:30 |

- **Best baseline (DV-08).** The best baseline is the family among policies 1–5 with the lowest
  **mean** total cost on development evaluation seeds 20–49 (`results/phase3_dev_comparison`):
  - **ridge → rinst** (152.0);
  - **GBM → icheck** (179.4).

  It is fixed here, and not chosen on test seeds.

## 3. Seeds

| Set | Seeds | Used for |
|---|---|---|
| Development | 0–19 | Tuning, including H1 and H4 cost-ratio re-tuning |
| Development | 20–49 | Phase 3 evaluation and best-baseline choice; H3 (train 20–34, test 35–49), as pre-registered in v0.1 |
| Test | 1000–1099 | H1, H2 and H4 primary |
| Test | 1000–1049 | H4 cost-ratio robustness (DV-05) |
| Test | 1000–1029 | H5 (DV-04) |

## 4. Statistics (`calibrisk/analysis.py`)

- **Paired differences** over seeds (common random numbers): mean, with a percentile-bootstrap
  95 % CI using 10 000 resamples of seeds and RNG seed 20261226. The median, IQR and worst decile are
  also reported.
- **p-values.** Two-sided percentile-bootstrap p-value, approximate.
- **Holm correction (DV-06).** "Holm-adjusted CI excludes 0" is computed as Holm-adjusted p < 0.05.
  - In H4 the Holm family, per model, is: E vs fixed, staircase, icheck, ttd, rinst and D (6 tests).
  - Unadjusted CIs are always reported.
- **Ratios and correlations** (H2 ratio, H3 AUROC gain, H3/H5 Spearman): seed-cluster bootstrap with
  10 000 resamples.

## 5. Hypotheses: computation

### H1 — fixed intervals under heterogeneous degradation

- **Interval.** The fixed interval is re-tuned at heterogeneity ς = 0 on development seeds 0–19
  (fixed grid, ridge cost).
- **Runs.** On test seeds 1000–1099 at ς ∈ {0, 0.5, 1.0}, under common random numbers.
- **Measured quantities, per seed**
  - (a) unnecessary verifications ÷ verifications;
  - (b) MPE-violation days per instrument-year;
  - (c) mean detection delay, where seeds without exceedance episodes are excluded (DV-12).
- **Support.** The paired difference at ς = 1 vs ς = 0 has a CI > 0 for (a), **and** for (b) or (c).
- **Contradiction.** All three CIs include 0, or the quantities decrease.
- **Otherwise** the result is inconclusive.

### H2 — same drift, different downstream impact

- **Data.** Test seeds 1000–1099. The models (ridge, GBM, RF) are fitted on the pre-deployment period.
  The test inputs are the deployment-period readings in their training-time condition (x°), with the
  true target.
- **Injection.** A bias of +ρ·MPE (and −ρ·MPE, reported) on one input at a time, with
  ρ ∈ {0.5, 1, 2}.
- **Statistic.** The ratio max/min over inputs of the seed-mean ΔRMSE, with a seed-cluster bootstrap
  CI. A non-positive minimum gives ratio = ∞.
- **Support, synthetic arm.** For at least one model at ρ = 1, ratio ≥ 2 and CI lower bound > 1.
- **Contradiction.** The CI lower bound is ≤ 1 for all models.
- **Missing arm (DV-01).** The UCI Air Quality arm is **not run**: the download has not been
  approved. **H2 can therefore be at most partially supported.**
- **Bootstrap unit (DV-02).** The bootstrap is over seeds, not "test windows".
- **Secondary**
  - Kendall τ between the models' rankings of inputs.
  - Ridge check: mean |Δŷ| = |w_i| ρ MPE_i, to relative error < 1e-9.

### H3 — complementarity of instrument and downstream risk

- **Trajectories.** Development seeds 20–49, under the frozen ridge `rinst:0.05:14` policy.
- **Epochs and windows.** Every 7 days, with a window W = 30 days.
- **Scores, per model input i**
  - R_inst = max over W of Pr(|b_i| > MPE_i), from a Kalman filter re-run on the results released by
    the epoch;
  - R_pred,i = max over W of Pr(|Δŷ| > τ) − max over W of Pr(|Δŷ − s_i b_i| > τ), the attributable
    downstream risk.
- **Target.** A day in W where |f(x_obs) − f(x°)| > τ, but where replacing input i alone by its
  healthy value brings the prediction within τ. This is an exact counterfactual through the model
  (DV-10).
- **Classifiers.** Standardised logistic regression (scikit-learn defaults), trained on seeds 20–34 and
  evaluated on seeds 35–49.
- **Support.** AUROC gain CI > 0 **and** Spearman(R_inst, R_pred) < 0.8.
- **Contradiction.** The gain CI includes 0, or Spearman ≥ 0.9.
- **Per model.** H3 is supported only if both models support it, and partially supported if one does.
- **Control condition not run (DV-03).** The homogeneous-sensitivity control is not run.

### H4 — the proposed rule reduces combined cost

- **Primary analysis.** Test seeds 1000–1099, per downstream model, frozen settings, default costs
  (C_pred / C_inst = 1).
- **Support, per model.** Mean J_E − J_best < 0 with Holm p < 0.05, **and** mean MPE-violation days of
  E ≤ 1.10 × those of the best baseline.
- **Contradiction.** The CI of E − best includes 0, or favours the baseline.
- **Overall (DV-07).** Supported only if supported for **both** models; partially supported if for
  one.
- **Method success.** Overall support **and** E beats D (Holm p < 0.05) for both models.
- **Robustness (DV-05)**
  - Cost ratios C_pred/C_inst ∈ {0, 0.25, 4, 16}.
  - Families 1–5, D and E are **re-tuned** per ratio on development seeds 0–19, with the same grids.
    The best baseline per ratio is the lowest mean tuning cost.
  - Evaluation on test seeds 1000–1049. Ratio 1 uses the primary runs on the same 50 seeds.
  - **Robust** if mean J_E − J_best < 0 in ≥ 70 % of the 10 (ratio × model) cells.
  - **Sanity check.** At ratio 0, E must show **no** improvement over the re-tuned rinst (C): the
    CI upper bound is ≥ 0.

### H5 — dependence on reference quality and availability

- **Data.** Ridge, test seeds 1000–1029, frozen ridge settings (not re-tuned per cell).
- **Policies.** E, the best baseline (rinst) and fixed:60.
- **Cells.** One factor at a time around the default (DV-04):
  - u_ref/MPE ∈ {0.05, 0.25, 0.5}, as ranks 0–2;
  - reference bias 0.25 MPE, as rank 1 vs default rank 0;
  - minimum reference spacing {7, 30, 90} d, as ranks 1–3 vs default rank 0;
  - result delay 14 d, as rank 1 vs default rank 0.
- **Statistic.** Relative advantage = (J_best − J_E)/J_best per seed and cell. Pooled Spearman
  (degradation rank vs relative advantage), with a seed-cluster bootstrap CI. Per-factor Spearman is
  also reported.
- **Support.** Pooled Spearman < 0, with CI excluding 0.
- **Contradiction.** The CI includes 0, or the correlation is positive.
- **Also reported.** Cells where E is worse than the fixed interval.

## 6. Deviations from v0.1 (all decided before test evaluation)

| ID | Deviation | Reason |
|---|---|---|
| DV-01 | H2 UCI arm not run | Dataset download not approved |
| DV-02 | H2 bootstrap over seeds | Seeds are the replication unit |
| DV-03 | H3 homogeneous-sensitivity control not run | No such scenario implemented |
| DV-04 | H5 uses a one-factor-at-a-time grid, 30 seeds, ridge only, no re-tuning | Compute: one E run takes about 12 s serial (`eloss:90`) |
| DV-05 | H4 robustness on 50 seeds with re-tuning | Compute; re-tuning keeps comparisons fair |
| DV-06 | Holm via adjusted bootstrap p | Operational definition of a Holm-adjusted CI |
| DV-07 | H4 overall requires both models | Avoids choosing the favourable model after the fact |
| DV-08 | Best baseline chosen on development evaluation means | Not chosen on test seeds |
| DV-09 | H1 interval tuned with ridge cost | Metrology metrics do not depend on the downstream model |
| DV-10 | H3 scores, target and trajectory policy defined as above | v0.1 left them unspecified |
| DV-11 | Exact speed-ups (skip discarded evaluations; short-circuit the defer branch; per-task parallelism, one thread per worker) | Verified to give identical events and costs (D-020) |
| DV-12 | H1 detection delay excludes seeds without episodes | Undefined otherwise |
| DV-13 | Random forest only in H2 | Compute |

## 7. Reporting

- **All results are reported**, including negative and inconclusive verdicts, together with the
  full descriptive tables (`results/phase4/`).
- **No real-world validation.** The results concern a synthetic simulator, and no real-world
  validation of any scheduling policy is claimed.
- **Recommendations are for human review only.**
