# Does downstream prediction sensitivity improve instrument verification scheduling? A closed-loop simulation study with uncertainty-aware baselines

**Draft v0.5 — 2026-12-26 — Phase 6 (not peer reviewed).** All sections are drafted. Results (§6) are from the
pre-registered test-seed runs under protocol lock v1.0. All data are synthetic.

**Author:** Daryne Bouadi. Affiliation: [to be supplied by the author; none invented].

---

## Abstract

**Problem.** Industrial machine-learning (ML) models consume measurements from instruments whose errors
change between calibrations. Calibration-interval guidance, and recent predictive-scheduling studies,
judge instrument condition against the instrument's own maximum permissible error (MPE). The
consequence of a given error for the downstream model is not represented in that decision.

**Approach.** This study tests whether adding a *downstream prediction-risk* term improves
verification scheduling. The term is obtained by propagating the time-dependent uncertainty of each
instrument's error through the deployed regression model. It is kept separate from the MPE-exceedance
risk and combined with it in an explicit expected-loss rule under a maximum-interval constraint.

**Evaluation.**

- Policies compared: the proposed rule against fixed-interval, staircase, intermediate-check, predicted
  time-to-out-of-tolerance and measurement-uncertainty-aware policies.
- Also included: a sensitivity-weighted heuristic, the rule without its downstream term, and an
  undeployable oracle.
- The comparison is a pre-registered closed-loop simulation with common random numbers, run on 100
  test seeds under a hash-locked protocol.
- The simulation models verification, imperfect adjustment and replacement separately, with uncertain
  and delayed reference checks.
- The scenario is synthetic and anaerobic-digestion-inspired; it is not a mechanistic model.

**Results**

- Equal drift (1 MPE) on different inputs changed downstream RMSE by a max/min ratio whose 95 % lower bound was at least 25 for every model.
- The proposed rule did not beat the best baseline consistently:
  - under a ridge model it cost more (+12.7 per seed, 95 % CI [2.6, 22.2]);
  - under gradient boosting it cost less (−8.8 [−12.5, −5.0]), but nearly doubled the days the
    instruments spent outside their MPE.
- Removing the downstream term did not raise cost.
- The result was not robust to the cost ratio (4 of 10 cells).
- The downstream score did not significantly improve the detection of attributable downstream
  exceedances.

**Conclusion.** In this simulation, downstream prediction sensitivity varied strongly between inputs,
but the implemented expected-loss rule did not turn it into better verification scheduling.

**Limitations**

- The results are simulation-based and come from one synthetic scenario family. No public dataset with
  calibration-intervention records was identified.
- Costs are stated assumptions.
- The planned real-data stress test was not run.

**Keywords:** artificial intelligence; metrology; measurement uncertainty; sensor drift; calibration
scheduling; predictive maintenance; industrial machine learning; trustworthy AI.

**Highlights**

- Closed-loop simulator separating verification, adjustment and replacement, with uncertain, delayed
  references.
- Pre-registered, hash-locked comparison of nine scheduling policies on 100 test seeds.
- Equal instrument drift produced strongly unequal downstream errors.
- Adding a downstream-risk term to an expected-loss rule did not improve scheduling consistently.
- Negative and inconclusive results are reported in full.

---

## 1. Introduction

**Measurement error propagates into ML outputs.**

- Data-driven models are increasingly used as soft sensors, forecasters and decision aids in process
  industries, including anaerobic digestion (AD) and biomethane production.
- Their outputs depend on the measurements that feed them, so a change in an instrument's metrological
  properties becomes, without any change to the model, a change in the model's predictions.
- Instrumental drift is defined in the International Vocabulary of Metrology as a change in indication
  "due to changes in metrological properties of a measuring instrument", unrelated to the measurand
  (JCGM 200:2012, 4.21, as reproduced in ILAC-G24:2022).
- Drift therefore matters twice: once for the measurement result, and again for every prediction
  computed from it.

**Current interval guidance is framed around the instrument's own limits.**

- ILAC-G24 / OIML D 10:2022 asks laboratories to set initial recalibration intervals by risk
  assessment.
- It describes five methods for reviewing them: staircase adjustment, control charts, in-use time,
  in-service checks, and other statistical approaches.
- It states that fixed intervals are not recommended unless a normative document prescribes them.
- The risk it asks users to weigh is that of the equipment exceeding predetermined limits such as the
  MPE, balanced against calibration cost.
- The guidance leaves the consequence of an in-limit (or out-of-limit) error for the specific downstream
  use to the user's risk assessment. It does not provide a way to quantify it.

**The ML literature shows that this consequence is not uniform.**

- Forecasting models that are best on clean data can degrade sharply under realistic sensor faults
  (Windmann et al., 2026).
- In AD, ML studies report lower accuracy at full scale than in controlled studies, and seldom report
  chronological validation or model-maintenance strategies (Turk et al., 2026).
- Reference measurements used to train and check such models are themselves uncertain. A global
  inter-laboratory study of biochemical methane potential found relative reproducibility standard
  deviations of 21–33 % in a first round, against 5–12 % among reference laboratories (Hafner et al.,
  2026).

**Recent scheduling work optimises instrument-limit violations, not downstream risk.**

- Predictive and uncertainty-aware calibration scheduling has been proposed:
  - time-to-drift forecasting with cost-aware triggers on an engine-degradation surrogate
    (Parthasarathy et al., 2026);
  - integrated uncertainty-aware frameworks illustrated on worked examples (Kondeti et al., 2026);
  - risk-priority-number and reliability-based interval prediction (Janatyan et al., 2025; full text
    not yet reviewed).
- Separately, analytical and Monte Carlo methods exist for propagating input uncertainty through
  trained regression models (Thompson, 2024, 2025).
- In the sources reviewed for this study, these two strands were not combined. The scheduling studies
  optimise violations of instrument thresholds; the propagation studies treat input uncertainty as
  static and do not address intervention decisions.
- This statement reflects a non-exhaustive review (Section 2) and is not a claim that no such work
  exists.

**Objective.** To test, under controlled and reproducible conditions, whether incorporating downstream
prediction risk improves verification-scheduling decisions relative to conventional and
uncertainty-aware baselines, and under which conditions it does not.

**Contributions**

1. **Simulator.** A measurement model and open-source simulator that separate:
   - verification, calibration correction, physical adjustment and replacement;
   - as-found and as-left errors;
   - reference-measurement uncertainty and delay.
2. **Risk measure.** A downstream prediction-risk measure obtained by propagating the posterior of
   time-dependent instrument error through the deployed model, kept distinct from the MPE-exceedance
   risk.
3. **Benchmark.** A pre-registered, hash-locked, closed-loop, common-random-number benchmark comparing
   the proposed rule with five conventional or uncertainty-aware policies, ablations and an
   undeployable oracle. It includes cost-ratio and reference-quality sensitivity analyses.
4. **Negative result.** A result reported in full: in this benchmark, the downstream term did not
   improve scheduling consistently (§6–7).

**Scope**

- Results on scheduling are simulation-based, because no public dataset with intervention records was
  found.
- The planned real-data sensitivity test (UCI Air Quality) was not run in this version.
- The software produces recommendations for human review; it does not act on equipment.

## 2. Related work

### 2.1 Calibration-interval determination and predictive scheduling

**Guidance and interval-analysis practice**

- ILAC-G24 / OIML D 10:2022 summarises interval-review methods and compares them qualitatively on
  reliability, effort, workload balance, applicability and equipment availability.
- Statistical interval analysis based on reliability targets is described in NCSL RP-1 (not accessed
  for this draft).
- Comparative reviews of interval-determination methods exist in the quality-engineering literature
  (Toteva et al., 2017).

**ML-based predictive scheduling**

- Parthasarathy et al. (2026):
  - re-purpose C-MAPSS run-to-failure trajectories as drift processes with virtual thresholds and
    synthetic resets;
  - predict time-to-drift with sequence models;
  - compare reactive, fixed, predictive and lower-quantile policies under a cost of
    1 × calibrations + 5 × violations;
  - find the predictive policy cheapest, and the quantile policy with fewest violations but highest
    cost;
  - evaluate on a single run on the validation split, without GUM uncertainty or downstream effects.
- Kondeti et al. (2026) integrate correction, drift prediction, an uncertainty budget, guard-banded
  conformity and scheduling. Their quantitative results come from supplied illustrative data, and they
  note that prototype and longitudinal validation are outstanding.
- Janatyan et al. (2025) predict calibration intervals from risk priority numbers and reliability with
  ML. [Content to be summarised once the full text is available.]

**Low-cost sensor networks**

- Tancev (2021) shows by simulation and field data that uniform recalibration intervals can be
  insufficient for some electrochemical sensors.
- He also shows that anomaly detection on calibration data does not work for every sensor system,
  owing to particular combinations of baseline and sensitivity drift.
- D'Elia et al. (2024) trigger calibration-model updates for low-cost NO₂ sensors with a concept-drift
  detector, judging updates against regulatory relative-expanded-uncertainty limits.

### 2.2 Drift compensation and sensor degradation

- Sayghe (2026) combines physics-constrained learning, SPC-based drift detection and selective
  retraining for transmitter calibration. Per the abstract, it is evaluated on 45 transmitters at three
  facilities over 18 months.
- Smith et al. (2023) infer calibration with uncertainty across sensor networks via co-location and
  mobile sensors.
- These works compensate for drift or transfer calibration. They do not decide *when* to verify based
  on downstream use.

### 2.3 Measurement-uncertainty propagation through ML models

- Thompson (2024) derives exact output means and variances for fixed linear, kernel-ridge, GP, SVM and
  RVM models, for Gaussian, uniform and triangular inputs. He shows a computational trade-off against
  Monte Carlo that depends on training-set size.
- Thompson (2025) extends this to a variance decomposition that combines data and model uncertainty.
- Huber et al. (2025) separate model error from measurement uncertainty by Bayesian inference.
- Dorst et al. (2022) carry calibration-derived uncertainty through an industrial ML data pipeline.
- These methods supply the propagation machinery used here. Their settings are static, without time
  evolution of input error or intervention decisions.

### 2.4 Downstream robustness to sensor faults

- Windmann et al. (2026) benchmark seven forecasting architectures under eight fault scenarios with a
  standardised severity model. Clean-data accuracy and fault robustness are not aligned; for example,
  PatchTST has the lowest clean MSE on Traffic but the second-largest worst-scenario degradation.
- This motivates H2. It does not address calibration decisions.

### 2.5 Prediction intervals under distribution shift

- Adaptive conformal inference (Gibbs & Candès, 2021) updates the working miscoverage level online.
  It guarantees that long-run average miscoverage approaches the target without distributional
  assumptions, but requires the true outcome to be revealed at each step.
- Lee and Lee (2026) evaluate split, weighted and adaptive conformal intervals for a full-scale
  wastewater pH soft sensor under operating drift.
- In settings with delayed or sparse laboratory labels, such as AD, these guarantees apply only in
  weakened form. This is examined in Section 6.

### 2.6 Positioning

Table 1 compares the closest works on twelve capabilities. It is condensed from
`research/novelty_matrix.md`, which gives the qualifications behind each mark. Marks for other works
reflect only the access level obtained (FULL, PARTIAL, ABSTRACT or METADATA). For CalibRisk, a mark
means the capability is implemented in this study. It does not mean the capability improved results:
see §6.

**Table 1.** Capabilities addressed by the closest works. ● addressed explicitly; ◐ addressed partly
or implicitly; ○ not addressed; ? not verifiable at the access level obtained.

- C1 GUM-style uncertainty; C2 drift estimate with uncertainty; C3 verification-timing decision;
  C4 explicit cost or risk formulation; C5 propagation through a downstream ML model.
- C6 downstream risk used in the decision; C7 separate verification, adjustment and replacement;
  C8 reference uncertainty or delay; C9 closed-loop evaluation over repeated seeds.
- C10 prediction-interval coverage under shift; C11 process change vs drift identifiability;
  C12 open code or data.

| Source (access) | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 | C10 | C11 | C12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ILAC-G24 / OIML D 10, 2022 (FULL) | ◐ | ◐ | ● | ◐ | ○ | ○ | ◐ | ◐ | ○ | ○ | ○ | n/a |
| Thompson 2024 (PARTIAL) | ● | ○ | ○ | ○ | ● | ○ | ○ | ○ | ○ | ○ | ○ | ? |
| Thompson 2025 (ABSTRACT) | ● | ○ | ○ | ○ | ● | ○ | ○ | ? | ○ | ○ | ○ | ? |
| Huber et al. 2025 (ABSTRACT) | ● | ○ | ○ | ○ | ◐ | ○ | ○ | ◐ | ○ | ○ | ○ | ? |
| Dorst et al. 2022 (ABSTRACT) | ● | ? | ○ | ○ | ◐ | ○ | ○ | ? | ○ | ○ | ○ | ? |
| Gibbs & Candès 2021 (PARTIAL) | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ● | ○ | ● |
| Windmann et al. 2026 (PARTIAL) | ○ | ○ | ○ | ○ | ● | ○ | ○ | ○ | ◐ | ○ | ○ | ● |
| Tancev 2021 (PARTIAL) | ◐ | ● | ● | ○ | ○ | ○ | ○ | ◐ | ◐ | ○ | ◐ | ? |
| Sayghe 2026 (ABSTRACT) | ? | ● | ○ | ? | ○ | ○ | ? | ? | ? | ○ | ○ | ? |
| Janatyan et al. 2025 (METADATA) | ? | ? | ● | ● | ? | ? | ? | ? | ? | ? | ? | ? |
| Parthasarathy et al. 2026 (FULL) | ○ | ● | ● | ● | ○ | ○ | ○ | ○ | ◐ | ○ | ○ | ◐ |
| Kondeti et al. 2026 (FULL) | ● | ◐ | ● | ● | ○ | ○ | ◐ | ◐ | ○ | ◐ | ○ | ○ |
| D'Elia et al. 2024 (ABSTRACT) | ● | ◐ | ◐ | ○ | ○ | ○ | ○ | ? | ? | ○ | ? | ? |
| Lee & Lee 2026 (ABSTRACT) | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ○ | ● | ○ | ? |
| Smith et al. 2023 (ABSTRACT) | ◐ | ◐ | ○ | ○ | ○ | ○ | ○ | ● | ○ | ○ | ● | ? |
| CalibRisk (this study) | ● | ● | ● | ● | ● | ● | ● | ● | ● | ◐ | ◐ | ● |

CalibRisk's C10 is partial because the intervals are only used for monitoring (§4.4), and C11 is
partial because drift is identified only through reference checks or a redundant instrument (§3.5).
The elements not found in the reviewed works are:

- (i) a downstream-risk term derived from the error posterior and the deployed model;
- (ii) its separation from MPE risk inside an explicit loss under interval constraints;
- (iii) closed-loop evaluation with separate verification, adjustment and replacement, uncertain
  references, repeated seeds and an untouched test set.

## 3. Problem formulation and metrological foundation

The notation matches the implementation in `calibrisk/simulation/simulator.py` and
`calibrisk/uncertainty/`.

### 3.1 Measurement model

For instrument $i$ on day $t$, the indication is

$$X_i(t)=\mathcal Q_{r_i}\!\left[Y_i(t)+b_i(t)+\kappa_i\,(T_{amb}(t)-T_0)+\sigma_i(a)\,\varepsilon_i(t)\right],$$

where:

| Symbol | Meaning |
|---|---|
| $Y_i$ | Measurand |
| $b_i$ | Instrument bias |
| $\kappa_i$ | Cross-sensitivity to ambient temperature (reference $T_0 = 20$ °C) |
| $\sigma_i(a)$ | Repeatability standard deviation, which may grow with unit age $a$ |
| $\varepsilon_i\sim\mathcal N(0,1)$ | Standardised random error |
| $\mathcal Q_r$ | Quantisation to resolution $r_i$ |

All quantities are in the instrument's unit $[Q_i]$.

**Systematic error.** The systematic error of the reading, $e^{sys}_i=b_i+\kappa_i(T_{amb}-T_0)$, is
the quantity compared with the maximum permissible error $\mathrm{MPE}_i$ (VIM 4.26).

**Bias.** The bias evolves with unit age as

$$b_i(t)=o_i+D_i(a)-A_i(t),$$

where:

- $o_i$ is the residual offset at installation;
- $D_i$ is the drift path: a linear term with a unit-specific rate drawn from a log-normal
  population, optional quadratic, random-walk and abrupt components;
- $A_i$ is the cumulative physical adjustment.

### 3.2 Verification, adjustment and replacement

A verification on day $t$ compares the mean of $n$ indications with a reference value
$R=Y_i(t)+\nu$, where $\nu\sim\mathcal N(\beta_{ref},u_{ref}^2)$ allows for reference uncertainty and
reference bias. This yields the as-found error

$$E^{AF}=\bar X - R.$$

The verification itself does not change the instrument. Under a site rule applied identically to all
policies:

| As-found result | Action |
|---|---|
| $\lvert E^{AF}\rvert > \theta_{adj}\mathrm{MPE}$ | Physical adjustment: $A_i \leftarrow A_i + E^{AF}+\omega$, with $\omega\sim\mathcal N(0,u_{adj}^2)$. An as-left check against the same standard follows (VIM 3.11, Note 3). |
| $\lvert E^{AF}\rvert > \theta_{rep}\mathrm{MPE}$ | Replacement: a new unit with fresh drift characteristics |

**Residual error after adjustment.** The residual systematic error is

$$e^{sys}_+ \approx \nu-\bar\varepsilon\,\sigma+\omega,$$

with standard deviation $\sqrt{u_{ref}^2+\sigma^2/n+u_{adj}^2}$. It therefore inherits any reference
bias, and is never exactly zero. The as-left check shares $\nu$ with the as-found comparison, so it
cannot reveal reference error.

### 3.3 Uncertainty budget and propagation

**Combined standard uncertainty.** The uncertainty of a corrected reading combines:

- the calibration reference;
- calibration repeatability;
- in-use repeatability;
- resolution, only where it is not already reflected in a repeatability estimate obtained from
  quantised readings;
- uncorrected environmental effects;
- drift since the last calibration.

They are combined by the law of propagation of uncertainty, including correlations (JCGM 100:2008,
eq. 13). The implementation refuses to add components that cover the same effect, to prevent double
counting.

**Expanded uncertainty.** $U=k\,u_c$, with $k$ from the Welch–Satterthwaite effective degrees of
freedom. The formula is not applied when correlations are present.

**Propagation to downstream predictions**

- For a linear downstream model $\hat y=w^\top x+b$, the measurement-induced prediction change
  $\Delta\hat y=w^\top e$ has variance $w^\top\Sigma_e w$ (exact; cf. Thompson 2024, Theorem 1).
- For nonlinear models, propagation uses the adaptive Monte Carlo procedure of JCGM 101:2008 §7.9.

### 3.4 Downstream prediction error

The prediction error decomposes into the model's error on inputs in their training-time condition
$x^\circ$, and the measurement-induced part:

$$y-f(\hat x)=[y-f(x^\circ)]+[f(x^\circ)-f(\hat x)].$$

Only the second term is attributed to instrument condition. A downstream violation is a day on which
$\lvert f(\hat x)-f(x^\circ)\rvert>\tau$, where $\tau$ is the application tolerance on prediction error.
The word *tolerance* is reserved for $\tau$; instrument limits are called MPE.

### 3.5 Drift estimation and decision risk

Implemented in `calibrisk/drift/kalman.py`, `calibrisk/decisions/risk.py` and
`calibrisk/decisions/risk_policies.py`.

**Drift estimator.** For each instrument, the bias and drift rate $x=[b,\beta]^\top$ follow a
local-linear-trend model with process-noise intensities $q_b$ and $q_\beta$. The state is observed
only through reference comparisons $z=b(t_m)+v$, with $\operatorname{Var}(v)=u_{ref}^2+\sigma^2/n$.

- **Adjustment** enters as a known control, $b\leftarrow b-E^{AF}$, with added variance $u_{adj}^2$.
- **Replacement** re-initialises the state.
- **Priors** use public information only: stated stability, stated repeatability and stated
  reference uncertainty. The drift sign is a priori unknown.
- **Delayed and out-of-order results** are handled exactly, by re-filtering in measurement order.

**Identifiability.** A change in the readings of a single instrument is not attributed to drift. Drift
is treated as identifiable only from reference comparisons, or from a redundant instrument of the
same measurand, through a CUSUM on the reading difference. Otherwise the software reports
`INSUFFICIENT_EVIDENCE`.

**Instrument risk.** Over a look-ahead window $W$,
$R^{inst}_i(d)=\Pr(\lvert b_i(d)\rvert>\mathrm{MPE}_i)$ under the Gaussian predictive distribution.

**Downstream risk.** $R^{pred}(d)=\Pr(\lvert\sum_i s_i b_i(d)\rvert>\tau)$, where:

- $s_i$ is the sensitivity of the downstream prediction to input $i$: exact weights for ridge,
  mean finite-difference derivative otherwise;
- instruments are treated as independent.

**Decision rule.** For instrument $i$ on day $t$, with $D$ a deferral step:

$$L_{wait}=C_{inst}w_i\sum_W R^{inst}_i+C_{pred}\sum_W R^{pred},$$

$$L_{now}=C_{ver}+\Pr(\mathrm{adj})(C_{adj}+C_{down}T_{down})+C_{inst}w_i\sum_W R^{inst,+}_i+C_{pred}\sum_W R^{pred,+}_i,$$

where the post-verification quantities (+) are computed by normal quadrature over the predictive
distribution of $E^{AF}$. The quadrature applies the Kalman update, then the site adjustment rule.
$L_{defer}$ is the same calculation for a verification $D$ days later.

**Decision criteria**

- A verification is recommended if $L_{now}<L_{wait}$ and $L_{now}\le L_{defer}$, or if the maximum
  review interval is reached.
- **A verification that passes cannot change expected loss.** It does not change the instrument, and
  by the tower property the expected loss is unchanged. A verification helps only through the
  possibility of adjustment. An automated test checks this: with adjustment disabled, the rule
  never verifies outside the maximum interval.
- **Built-in safeguard against circularity.** Setting $C_{pred}=0$ makes the rule independent of the
  downstream model. A test checks that decisions are identical for ridge and GBM in that case.

## 4. Proposed methodology

### 4.1 Simulation environment (implemented, Phase 2)

**Plant and data**

- The closed-loop simulator generates a synthetic, AD-inspired plant: a documented surrogate, not a
  mechanistic AD model.
- Five instruments, one of which is a redundant temperature sensor.
- A daily process covering 365 pre-deployment days, used to train the downstream model with
  maintained instruments, and 730 deployment days.
- Weekly delayed laboratory labels.

**Common random numbers**

- Every random draw is keyed by seed, purpose, instrument and index. This covers process noise,
  measurement noise, drift innovations, reference errors, adjustment residuals and replacement units.
- As a result, all policies face the same exogenous world and differ only in their interventions.
  This is verified by an automated test.

**Information isolation**

- Policies receive only public instrument metadata, causal read-only readings, released reference
  results and released labels.
- Ground truth is held by the evaluator.
- A causality test confirms that perturbing the latent process after a day $T^*$ leaves every
  decision and observation before $T^*$ unchanged.

### 4.2 Conventional comparison policies

| Policy | Description |
|---|---|
| (1) Fixed calendar interval | — |
| (2) Staircase interval review | ILAC-G24 Method 1: the interval is multiplied by 1.25 after an as-found result within 0.5 MPE and by 0.6 otherwise, within bounds |
| (3) Intermediate-check threshold | ILAC-G24 Method 4: frequent low-cost checks with a less accurate reference, escalating to a full verification when a check exceeds $g\cdot$MPE |

All policies respect a criticality-dependent maximum review interval.

### 4.3 Risk-based policies, ablations and oracle (implemented, Phase 3)

| Policy | Ablation | Rule |
|---|---|---|
| (4) | B | Predicted time to out-of-tolerance from the Kalman point forecast (comparable to the "predictive" trigger of Parthasarathy et al. 2026) |
| (5) | C | Uncertainty-aware: verify when $\max_W R^{inst}>p^*$ |
| — | D | Heuristic sensitivity weighting of the $R^{inst}$ threshold, without propagation to the output |
| (6) | E | The expected-loss rule of §3.5 |
| O | — | Oracle |

**The oracle**

- It sees the true systematic error of the installed unit and applies the same comparison with
  realised indicators.
- It verifies only when the site rule will adjust.
- It is undeployable and myopic, so it is a strong reference rather than a proven optimum.

**Tuning.** Every family receives the same tuning budget of six grid points, tuned on development
seeds 0–19. Evaluation uses development seeds 20–49. Test seeds of 1000 and above were used only after
the protocol was frozen (§5).

### 4.4 Prediction intervals (implemented, Phase 3)

Three interval methods are implemented, each calibrated on a chronological split of the
pre-deployment period:

- split conformal;
- conformalised quantile regression;
- adaptive conformal inference (Gibbs & Candès 2021), updated only when delayed laboratory labels
  are released.

They are used to *monitor* downstream reliability, and are not used as triggers in this version.

## 5. Experimental design

The design follows `research/protocol_v1.0.md`. It was frozen on 2026-12-26, before any test seed
was simulated, and is protected by a SHA-256 lock of the code, configuration, analysis script and
selected settings.

**No revision after the development comparison.** The proposed rule was not revised after a
development-seed comparison in which its downstream term showed no benefit (§7).

**Tuning and evaluation**

- Policy parameters were tuned with an equal budget of six grid points per family, on development
  seeds 0–19.
- The best conventional baseline was fixed per downstream model from development seeds 20–49:
  the uncertainty-aware threshold policy for ridge, and the intermediate-check policy for GBM.
- Hypotheses were evaluated on test seeds 1000–1099, or pre-declared subsets of them.

**Statistical units and tests**

- **Unit of replication:** the seed. All policies share the exogenous world through common random
  numbers.
- **Paired differences:** summarised by their mean, with 10 000-resample percentile-bootstrap 95 %
  confidence intervals.
- **Multiple comparisons:** handled by Holm's step-down procedure on bootstrap p-values.

**Pre-declared deviations from the draft protocol** (DV-01 to DV-13). These include:

- omitting the UCI Air Quality arm of H2, because the dataset was not downloaded;
- a one-factor-at-a-time design for H5, to fit the compute budget;
- requiring H4 to hold for both downstream models.

## 6. Experimental results

**Source of every number below.** Each number is taken from the files in `results/phase4/` produced by
`experiments/phase4_run.py` under protocol lock v1.0 (lock verified before and after the run). All
data are **synthetic**.

**Notation**

- Intervals are 95 % percentile-bootstrap CIs.
- "Holm p" is the Holm-adjusted bootstrap p-value; values reported as 0 are written < 10⁻⁴.
- MPE-violation days are summed over the five instruments and 730 deployment days of one seed.

**Verdicts at a glance**

| Hypothesis | Pre-registered verdict | Seeds |
|---|---|---|
| H1 Fixed intervals under heterogeneity | **Inconclusive** | test 1000–1099 |
| H2 Same drift, different downstream impact | **Supported (synthetic arm only; at most partial)** | test 1000–1099 |
| H3 Complementarity of $R^{inst}$ and $R^{pred}$ | **Contradicted** (both models) | development 20–49 |
| H4 Proposed rule reduces combined cost | **Inconclusive** (ridge contradicted; GBM inconclusive) | test 1000–1099 |
| H4 robustness to cost ratio | **Not robust** (4 of 10 cells) | test 1000–1049 |
| H5 Dependence on reference quality | **Contradicted** (correlation in the opposite direction) | test 1000–1029 |

### 6.1 H1 — fixed intervals under heterogeneous degradation

**Setup.** The fixed interval re-tuned at heterogeneity ς = 0 was **60 days**. Each quantity is a
paired difference, ς = 1 minus ς = 0, over 100 test seeds.

| Quantity | Mean at ς = 0 / 0.5 / 1 | Paired difference ς=1 − ς=0 | 95 % CI |
|---|---|---|---|
| (a) Unnecessary verifications ÷ verifications | 0.636 / 0.631 / 0.623 | −0.013 | [−0.036, 0.009] |
| (b) MPE-violation days per instrument-year | 5.54 / 9.41 / 17.60 | +12.06 | [9.37, 14.90] |
| (c) Mean detection delay (d), n = 94 seeds | 14.8 / 15.4 / 19.2 | +5.0 | [2.5, 7.5] |

**Verdict: inconclusive.**

- Support required (a), the share of unnecessary verifications, to increase. It did not.
- Heterogeneity did increase MPE-violation days and detection delay, so the result is not a
  contradiction either.

### 6.2 H2 — same drift, different downstream impact (synthetic arm only)

**Statistic.** The ratio of the largest to the smallest seed-mean ΔRMSE across inputs, for an injected
bias of +1 MPE.

| Model | Ratio (ρ = 1) | CI lower bound | ΔRMSE by input: pH / $T_{dig}$ / $Q_{feed}$ / $T_{amb}$ |
|---|---|---|---|
| Ridge | 768 | 83.9 | 9.00 / 4.69 / 3.77 / 0.012 |
| GBM | ∞ ($T_{amb}$ ΔRMSE < 0) | 25.0 | 5.36 / 1.58 / 3.31 / −0.097 |
| Random forest | ∞ ($T_{amb}$ ΔRMSE < 0) | 44.2 | 4.99 / 1.30 / 3.62 / −0.123 |

**Verdict.** The synthetic-arm criterion (ratio ≥ 2 with CI lower bound > 1 for at least one model) is
met for all three models at every ρ. Because the pre-registered UCI arm was not run (DV-01), H2 is at
most **partially supported**.

**Secondary checks**

- Kendall τ between the models' rankings of inputs: ridge–GBM 0.67, ridge–RF 0.67, GBM–RF 1.0.
- The ridge linear check had a maximum relative error of 3.4 × 10⁻¹¹, within the < 10⁻⁹ criterion.

**Caveats**

- **The heterogeneity is largely built in.** The synthetic scenario gives $T_{amb}$ almost no influence
  on the target.
- **CI upper bounds are not meaningful.** Bootstrap resamples with a non-positive minimum (ratio = ∞)
  were dropped before taking quantiles. Only 2–60 % of resamples were finite, depending on the cell.
  Dropping only the largest values makes the reported lower bounds conservative.

### 6.3 H3 — complementarity of instrument and downstream risk

**Setup**

- Development seeds, as pre-registered: classifiers trained on 20–34, evaluated on 35–49.
- 5 940 evaluation rows per model.
- Trajectories under `rinst:0.05:14`.

| Model | AUROC, $R^{inst}$ only | AUROC, $R^{inst}$ + $R^{pred}$ | Gain [95 % CI] | Spearman($R^{inst}$, $R^{pred}$) | Target positive rate |
|---|---|---|---|---|---|
| Ridge | 0.646 | 0.672 | +0.026 [−0.033, 0.082] | 0.37 [0.27, 0.46] | 0.26 |
| GBM | 0.662 | 0.648 | −0.014 [−0.040, 0.012] | 0.38 [0.29, 0.46] | 0.84 |

**Verdict: contradicted for both models.** The AUROC-gain CI includes 0.

- **The two scores are only weakly correlated (Spearman ≈ 0.37),** so $R^{pred}$ is not a re-scaling of
  $R^{inst}$.
- **Adding** $R^{pred}$ **did not significantly improve discrimination** of attributable downstream
  exceedances.
- **Log loss improved slightly** (ridge 0.578 → 0.534; GBM 0.436 → 0.431). This quantity was not
  pre-registered.
- **The GBM target is not very informative.** Its positive rate of 0.84 means it was close to
  constant.

### 6.4 H4 — expected-loss rule versus the best baseline (primary)

**Setup.** 100 test seeds, frozen settings, cost ratio $C_{pred}$/$C_{inst}$ = 1.

**Descriptive means per seed**

| Policy | Ridge: total cost | Ridge: MPE-viol. days | Ridge: verifications | GBM: total cost | GBM: MPE-viol. days | GBM: verifications |
|---|---|---|---|---|---|---|
| E, expected loss (proposed) | 151.3 | 149.7 | 35.8 | 162.1 | 156.9 | 38.0 |
| E with $C_{pred}$ = 0 | 136.6 | 160.6 | 36.0 | 161.9 | 160.6 | 36.0 |
| $R^{inst}$ threshold (C) | **138.7** | 36.2 | 72.0 | 172.3 | 36.2 | 72.0 |
| Sensitivity heuristic (D) | 143.9 | 68.1 | 74.7 | 177.2 | 64.9 | 75.0 |
| Intermediate check | 146.6 | 47.0 | 44.0 | 170.9 | 83.3 | 29.4 |
| Staircase | 153.8 | 54.0 | 73.3 | 180.1 | 87.8 | 61.8 |
| Fixed | 160.8 | 94.1 | 60.0 | 198.5 | 201.6 | 40.0 |
| TTD (B) | 310.1 | 1175.3 | 14.2 | 327.0 | 1175.3 | 14.2 |
| Oracle (undeployable) | 76.8 | 17.0 | 30.2 | 122.6 | 14.1 | 29.6 |
| No verification | 689.2 | 2183.4 | 0 | 664.6 | 2183.4 | 0 |

**Paired differences, E minus comparator** (mean [95 % CI], Holm p within the six-test family)

| Comparator | Ridge | GBM |
|---|---|---|
| Fixed | −9.4 [−15.6, −3.3], 0.012 | −36.4 [−44.1, −28.6], < 10⁻⁴ |
| Staircase | −2.5 [−11.1, 6.4], 0.58 | −18.0 [−22.9, −13.1], < 10⁻⁴ |
| Intermediate check | +4.8 [−3.0, 12.6], 0.46 | **−8.8 [−12.5, −5.0], < 10⁻⁴** (best baseline) |
| TTD | −158.7 [−172.9, −144.6], < 10⁻⁴ | −164.9 [−176.3, −153.6], < 10⁻⁴ |
| $R^{inst}$ threshold | **+12.7 [2.6, 22.2], 0.054** (best baseline) | −10.2 [−15.7, −5.2], < 10⁻⁴ |
| Sensitivity heuristic (D) | +7.5 [−2.5, 16.6], 0.42 | −15.1 [−21.1, −9.6], < 10⁻⁴ |
| E with $C_{pred}$ = 0 (not in Holm family) | +14.7 [8.0, 21.6] | +0.2 [−3.6, 3.9] |
| Oracle (not in Holm family) | +74.5 [66.1, 83.2] | +39.5 [35.6, 43.4] |

**Verdicts**

- **Ridge: contradicted.** E cost more than the best baseline ($R^{inst}$ threshold), and the CI favours
  the baseline.
- **GBM: inconclusive.** E was cheaper than the best baseline (intermediate check) with Holm p < 10⁻⁴.
  However, it failed the MPE condition: 156.9 MPE-violation days, against an allowed
  1.10 × 83.3 = 91.6.
- **Overall (DV-07): inconclusive.** Method success, which also requires E to beat D for both
  models, was **not** achieved.

**Isolating the downstream term**

- Under ridge, removing the downstream term ($C_{pred}$ = 0) **lowered** cost by 14.7.
- Under GBM it made no detectable difference.
- The GBM advantage of E over the conventional baselines therefore cannot be attributed to the
  downstream-risk term.

### 6.5 H4 robustness to the cost ratio

**Setup.** At each cost ratio, families 1–5, D and E were re-tuned on development seeds 0–19 and
evaluated on test seeds 1000–1049. The best baseline is re-chosen per cell.

| $C_{pred}$ / $C_{inst}$ | Ridge: E − best [95 % CI] (best) | GBM: E − best [95 % CI] (best) |
|---|---|---|
| 0 | +2.6 [−4.9, 11.3] (icheck) | +2.6 [−4.9, 11.3] (icheck) |
| 0.25 | −14.5 [−19.4, −9.7] (rinst) | −12.2 [−16.1, −8.3] (icheck) |
| 1 (primary runs, seeds 1000–1049) | +17.7 [5.7, 30.0] (rinst) | −12.5 [−17.2, −7.7] (icheck) |
| 4 | +18.4 [0.6, 37.0] (rinst) | +15.0 [4.8, 27.3] (rinst) |
| 16 | −80.2 [−129.0, −18.5] (icheck) | +88.0 [50.7, 125.9] (fixed) |

**Robustness.** E had the lower mean cost in **4 of 10** cells, below the 70 % threshold, so the
result is **not robust**.

**Sanity check (passed).** At ratio 0, E against the re-tuned $R^{inst}$ policy gave −2.3 [−9.4, 5.5]. The
upper bound is ≥ 0, so E shows no improvement when the downstream cost is zero.

- Ridge and GBM cells are identical at ratio 0, as expected: no policy then depends on the downstream
  model.
- There is no monotone pattern in the cost ratio.

### 6.6 H5 — dependence on reference quality and availability

**Setup.** Ridge, 30 test seeds, frozen settings (not re-tuned per cell). Relative advantage =
($J_{best}$ − $J_E$)/$J_{best}$, where $J_{best}$ is the $R^{inst}$ threshold policy. The table gives cell means of total
cost.

| Cell | $J_E$ | $J_{best}$ ($R^{inst}$) | $J_{\mathrm{fixed:60}}$ | Relative advantage |
|---|---|---|---|---|
| Default | 134.5 | 125.5 | 145.2 | −0.039 |
| $u_{ref}$/MPE = 0.05 | 135.7 | 123.1 | 141.8 | −0.079 |
| $u_{ref}$/MPE = 0.25 | 142.0 | 138.0 | 153.4 | −0.018 |
| $u_{ref}$/MPE = 0.5 | 198.9 | 242.4 | 221.0 | +0.172 |
| Reference bias 0.25 MPE | 156.2 | 149.8 | 159.4 | −0.056 |
| Minimum spacing 7 d | 148.9 | 302.3 | 145.2 | +0.400 |
| Minimum spacing 30 d | 181.3 | 467.4 | 145.2 | +0.623 |
| Minimum spacing 90 d | 558.6 | 607.0 | 637.0 | +0.068 |
| Result delay 14 d | 175.3 | 153.4 | 184.7 | −0.117 |

**Verdict: contradicted.** The pooled Spearman correlation between degradation rank and relative
advantage was **+0.34 [0.23, 0.45]**, the opposite sign to the hypothesis.

**Per factor (Spearman)**

| Factor | Spearman [95 % CI] |
|---|---|
| $u_{ref}$ | +0.37 [0.23, 0.52] |
| Spacing | +0.15 [0.03, 0.27] |
| Reference bias | +0.01 [−0.18, 0.20] |
| Delay | −0.15 [−0.31, 0.00] |

**Where E was worse than fixed:60.** At minimum spacings of 7 d and 30 d.

**Reading the advantage.** The positive correlation comes mainly from the $R^{inst}$ threshold policy
degrading sharply, at its frozen settings, when reference checks are scarce or very uncertain. E did
not improve in those cells. Because settings were not re-tuned per cell (DV-04), this measures
robustness of the frozen settings, not of the policy families.

## 7. Discussion

**Main finding.** In this simulator, the downstream-risk term did not improve verification
scheduling. Three pre-registered tests point the same way, and a fourth matches the development
comparison of Phase 3:

- **H4 under ridge.** The proposed rule cost more than the uncertainty-aware threshold baseline.
- **Removing the downstream term.** This lowered cost under ridge and left GBM unchanged.
- **Cost ratio.** The advantage was not robust across cost ratios.
- **H3.** The downstream score did not add significant discriminative information to the instrument
  score.

**Which question H2 answers.** H2 shows that equal drift in MPE units can have very different
downstream consequences. In this scenario that is partly by construction. The scheduling results show
that this heterogeneity was not exploited by the implemented rule. The question "does it matter?"
must therefore be kept separate from the question "can a scheduling rule use it?".

**The GBM result.** E was cheaper than every conventional baseline under GBM. It did so by accepting
nearly twice the MPE-violation days of the intermediate-check policy. Under the pre-registered
criterion this is not support, since an instrument operating outside its MPE is a metrological
non-conformity regardless of cost.

**Possible reasons the downstream term did not help.** These are post-hoc and untested; they are
hypotheses for future work, not findings.

- The linearised $R^{pred}$ may misrepresent a non-linear model.
- Under GBM, downstream exceedances were dominated by model error rather than measurement error.
  Every policy, including the oracle, had about 250–300 prediction-violation days, so the
  verification decision had little leverage on that component.
- The cost model treats downstream exceedance days as additive and independent of instrument
  exceedance.

**The gap to the oracle.** It remains large (+74.5 ridge, +39.5 GBM per seed). Better use of the
available information could reduce cost substantially in this simulator, but not through the
downstream term as implemented.

**H5.** Contrary to the hypothesis, the relative standing of E improved when reference checks were
uncertain or sparse. This happened because the threshold baseline deteriorated, not because E
improved.

**Not evidence of field performance.** None of these observations is evidence about real plants (§8).

## 8. Limitations and threats to validity

The full register is in `research/registers/limitations_register.md`. The points most relevant to the
results are:

1. **Synthetic data only.**
   - The scenario is anaerobic-digestion-inspired and not mechanistic, and there is one scenario
     family.
   - No real calibration-intervention data were used, and no real-world validation of any scheduling
     policy is claimed.
2. **Assumed costs.** Costs are stated assumptions. The cost-ratio analysis shows that conclusions
   about E depend on them in a non-monotone way.
3. **H2 is incomplete.**
   - The UCI Air Quality arm was not run.
   - The synthetic arm partly reflects how the scenario was designed.
   - The ratio CIs have unreliable upper bounds (§6.2).
4. **H3 design.** H3 was evaluated on development seeds, as pre-registered, without the
   homogeneous-sensitivity control. The GBM target was nearly constant.
5. **H5 design.** H5 used a one-factor-at-a-time grid, one model and frozen (not re-tuned) settings.
6. **Tuning budget.** Tuning used six grid points per family. A different budget or finer grids could
   change the rankings among close policies.
7. **Statistics.** p-values are approximate bootstrap p-values. The Holm adjustment covers only the
   six H4 comparisons per model.
8. **Single implementation.** The results concern this implementation of each policy. Other
   implementations, for example non-linearised downstream risk, may behave differently.

## 9. Conclusion and future work

In a pre-registered closed-loop simulation, an expected-loss verification rule that adds a downstream
prediction-risk term did not reduce combined cost relative to the best uncertainty-aware baseline in a
way that was consistent across downstream models or cost ratios. Removing the downstream term did not
worsen, and under ridge improved, the rule's performance. Equal instrument drift did produce strongly
unequal downstream effects in the scenario, but the implemented rule did not exploit this.

**Future work**

- Non-linearised downstream-risk estimates.
- Separating model error from measurement-induced error in the downstream loss.
- Re-tuning within the H5 cells.
- The UCI Air Quality arm.
- Above all, evaluation on data that record real verification and adjustment interventions.

## Statements

[To be completed truthfully by the author.]

- **Data availability:** [public datasets cited; synthetic generator and seeds in repository]
- **Code availability:** source code, configuration, protocol lock and results are at https://github.com/daryne01/CalibRisk (Apache-2.0).
- **Funding:** [author to state; none assumed]
- **Conflicts of interest:** [author to state]
- **Author contributions:** [author to state]
- **AI-assisted development and writing:** this draft and the accompanying software were developed with
  AI assistance under the author's direction. The author is responsible for all content. [Wording to
  be adapted to target-journal policy.]

## References

See `paper/references.bib`, which is identical to `research/references.bib`.
