# CalibRisk — Competitor and novelty matrix

**Version:** 0.2 · 2026-12-27 (CalibRisk row revised to implemented capabilities; a mark does not mean the capability improved results)

## How to read the matrix

| Symbol | Meaning |
|---|---|
| ● | Addressed explicitly |
| ◐ | Addressed partly or implicitly |
| ○ | Not addressed |
| ? | Not verifiable at the access level obtained |

Access levels are given in `literature_review.md`.

## Capability matrix

**Capabilities (columns)**

| # | Capability |
|---|---|
| C1 | GUM-style measurement uncertainty (budget or propagation) |
| C2 | Time-dependent drift estimate *with uncertainty* |
| C3 | Calibration or verification *timing* decision (scheduling) |
| C4 | Explicit cost or risk formulation for the decision |
| C5 | Propagation of measurement error or uncertainty through a downstream ML model |
| C6 | Downstream prediction risk used *in* the calibration decision |
| C7 | Separation of verification, adjustment and replacement; imperfect adjustment; as-found vs as-left |
| C8 | Reference-measurement uncertainty or delay modelled |
| C9 | Closed-loop, intervention-dependent policy evaluation with repeated seeds |
| C10 | Prediction-interval coverage under shift (conformal or ACI) |
| C11 | Identifiability of process change vs drift addressed |
| C12 | Open code or data |

**Matrix**

| Source (access) | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C11 | C12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ILAC-G24/OIML D10 2022 (FULL) | ◐ | ◐ | ● | ◐ | ○ | ○ | ◐ | ◐ | ○ | ○ | ○ | n/a |
| Thompson 2024 (PARTIAL) | ● | ○ | ○ | ○ | ● | ○ | ○ | ○ | ○ | ○ | ○ | ? |
| Thompson 2025 (ABSTRACT) | ● | ○ | ○ | ○ | ● | ○ | ○ | ? | ○ | ○ | ○ | ? |
| Huber 2025 (ABSTRACT) | ● | ○ | ○ | ○ | ◐ | ○ | ○ | ◐ | ○ | ○ | ○ | ? |
| Dorst 2022 (ABSTRACT) | ● | ? | ○ | ○ | ◐ | ○ | ○ | ? | ○ | ○ | ○ | ? |
| Gibbs & Candès 2021 (PARTIAL) | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ● | ○ | ● |
| Windmann 2026 (PARTIAL) | ○ | ○ | ○ | ○ | ● (empirical fault impact) | ○ | ○ | ○ | ◐ (fault sweeps, single seed) | ○ | ○ | ● |
| Tancev 2021 (PARTIAL) | ◐ | ● (sim.) | ● | ○ | ○ | ○ | ○ | ◐ | ◐ (Monte Carlo populations) | ○ | ◐ | ? |
| Sayghe 2026 (ABSTRACT) | ? | ● | ○ (compensation, retraining) | ? | ○ | ○ | ? | ? | ? | ○ | ○ | ? |
| Janatyan 2025 (METADATA) | ? | ? | ● | ● (RPN) | ? | ? | ? | ? | ? | ? | ? | ? |
| Parthasarathy 2026 (FULL) | ○ | ● (TTD with quantiles) | ● | ● | ○ | ○ | ○ (reset to baseline plus noise) | ○ | ◐ (single run, validation split) | ○ | ○ | ◐ (link cited) |
| Kondeti 2026 (FULL) | ● | ◐ | ● | ● | ○ | ○ | ◐ | ◐ | ○ (illustrative tables) | ◐ (mentioned) | ○ | ○ |
| D'Elia 2024 (ABSTRACT) | ● (REU) | ◐ | ◐ (model update trigger) | ○ | ○ | ○ | ○ | ? | ? | ○ | ? | ? |
| Lee & Lee 2026 (ABSTRACT) | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ● | ○ | ? |
| Smith 2023 (ABSTRACT) | ◐ | ◐ | ○ | ○ | ○ | ○ | ○ | ● | ○ | ○ | ● | ? |
| **CalibRisk (this study)** | ● | ● | ● | ● | ● | ● | ● | ● | ● | ◐ (intervals used for monitoring only, §4.4 of the manuscript) | ◐ (flag plus redundancy or reference) | ● (public repository) |

## Overlap assessment and required scope change

**1. Already claimed by others — do not claim as new**

- The combination "drift prediction + measurement uncertainty + risk-based or predictive calibration
  scheduling + cost model". Parthasarathy 2026 and Kondeti 2026 claim it; Janatyan 2025 probably does
  too.
- "Downstream ML is sensitive to sensor faults" (Windmann 2026).
- "Uncertainty propagation through fixed ML models" (Thompson 2024).

**2. Not found in this review — candidate contribution, phrased narrowly.** This is a candidate
contribution, not established novelty.

- **(i) A downstream prediction-risk term.** It is derived by propagating the *posterior* of each
  instrument's time-dependent error through the *deployed* regression model. Analytically
  (Thompson-style) for linear models; by Monte Carlo for tree ensembles.
- **(ii) Kept separate from the MPE-exceedance probability**, and combined with it only inside an
  explicit expected-loss rule. Regulatory constraints apply: maximum interval and MPE action limits.
- **(iii) Evaluated in a closed-loop, common-random-number simulation** with:
  - separate verification, adjustment and replacement;
  - imperfect adjustment, with as-found and as-left values;
  - uncertain and delayed reference checks;
  - repeated seeds, development/test scenario separation, and an oracle upper bound.

**3. Scope change from the original brief**

- The title's implied claim ("prediction-risk-aware calibration scheduling" as a new paradigm) should be
  narrowed to an **empirical decision-analysis study**. The working revised title is:

  > *Does downstream prediction sensitivity improve instrument verification scheduling? A closed-loop
  > simulation study with uncertainty-aware baselines*

  The final title is to be chosen after the results are in.
- The contribution is **methodological plus a reproducible benchmark**. It is not a validated industrial
  system: no real intervention data exist in any public dataset reviewed (see `dataset_review.md`).

## Threats to the novelty claim

- Janatyan et al. 2025 has not been read. Its RPN "severity" term could already encode downstream
  consequence.
- The search was not systematic (no PRISMA protocol; Scopus and IEEE Xplore search interfaces were not
  available). Before submission:
  - run a structured search (Scopus / Web of Science) on the strings recorded in
    `registers/decision_log.md`;
  - check NCSL International conference proceedings, which contain much interval-analysis work.
- **Circularity risk.** If the evaluation cost counts downstream errors, a policy that optimises
  downstream risk can win *by construction*. Mitigations, written into the protocol:
  - report metrology-only metrics, on which the proposed policy may be *worse*;
  - use the MPE constraint as a hard requirement;
  - include sensitivity-weighted *heuristic* baselines (policy D) so that any gain must come from
    the uncertainty-aware risk estimate rather than from simple re-weighting;
  - report cost-ratio sweeps, including C_pred = 0, where the proposed policy should reduce to the
    MPE-risk policy.
