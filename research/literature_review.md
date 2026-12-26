# CalibRisk — Critical literature and existing-software review

**Version:** 0.1 (Phase 1) · **Date:** 2026-12-26 · **Status:** working document, not peer reviewed

## 0. How this review was done, and what it can and cannot support

**Retrieval.** None of the supplied articles were on the local workstation. Each source was retrieved
from the open web on 2026-12-26 by four routes, in this order:

1. The publisher page or DOI landing page.
2. Open preprints (arXiv), open-access PDFs and university repositories.
3. Bibliographic metadata from Crossref, OpenAlex and Semantic Scholar, which give the verified title, authors, volume, article number and, where deposited, the abstract.
4. Targeted web searches for competing work.

**Elsevier sources.** ScienceDirect returned HTTP 403 or a CAPTCHA to automated access, including for
gold open-access *Measurement: Sensors* articles. I did not try to get around this. For those papers
this review uses only the deposited abstract and metadata.

**Access-level codes** used for each source:

| Code | Meaning |
|---|---|
| **FULL** | Complete text read |
| **PARTIAL** | Substantial portion read (stated which) |
| **ABSTRACT** | Abstract and bibliographic metadata only |
| **METADATA** | Bibliographic record only, no abstract |

**Rule applied throughout.** For ABSTRACT or METADATA sources, nothing beyond the abstract is
asserted. Fields such as "datasets" or "limitations" are marked *not verified* where the abstract
is silent. No numbers were invented. Every number quoted below appears in the source text,
abstract or verified metadata that was actually read.

**Papers the user is asked to supply** (institutional or personal copies) before the related-work
section is finalised:

- Janatyan et al. 2025 (CIE). Only metadata is available, and it is directly on topic.
- Huber et al. 2025; Thompson 2025; Dorst et al. 2022. Gold open access, but blocked to automated retrieval.
- Sayghe 2026. Open access, but IEEE Xplore blocked automated retrieval.
- Turk et al. 2026; Hafner et al. 2026.
- NCSL RP-1 (2010) and ISO/IEC 17025:2017 (standards).

---

## 1. Mandatory sources

### 1.1 Thompson (2024) — Analytical uncertainty propagation through trained ML regression models

**Source and access**

| Field | Detail |
|---|---|
| Bibliographic | Thompson, A. *Measurement* 234, 114841 (2024). doi:10.1016/j.measurement.2024.114841. Preprint: arXiv:2404.11224 (NPL author). |
| Access | **PARTIAL.** arXiv PDF text extracted locally; abstract, contributions, Sections 3–5 and the complexity study checked. |

**Problem.** Propagating input-data uncertainty through a *fixed, already-trained* ML regression
model. The paper states that model (epistemic) uncertainty is outside its scope.

**Method.** Closed-form mean and variance of the model output.

- *Linear models* (OLS, ridge, linear SVM). Only the input mean and covariance are needed:
  E[Y] = βᵀμ and Var[Y] = βᵀΓβ. The output is Gaussian when the inputs are Gaussian. The paper
  presents these as standard results.
- *Kernel models* (kernel ridge, GP point prediction, kernel SVM, RVM) with an RBF kernel:
  - Gaussian inputs with full covariance.
  - Independent uniform inputs.
  - Independent symmetric-triangular inputs (presented as a new result).
- Results are limited to *moments*, not quantiles or intervals.

**Data and experiments**

- Synthetic GP test function.
- Lithium-ion state-of-health from electrochemical impedance spectroscopy: 165 samples after filtering
  to SOH > 75 %, data from four measurement institutions. Input uncertainty came only from a 1 K
  temperature fluctuation.

**Results**

- Average test RMSE over 100 random 75:25 splits: 0.074 for the linear model and 0.055 for the GP.
- The RMSE between the analytical and Monte Carlo moments decreases as the number of Monte Carlo
  trials grows (Table 1; values below 10⁻⁵ for the reported settings).
- Running time scales roughly as O(n) for Monte Carlo and O(n²) for the analytical GP expression,
  where n is the number of training samples. So, for a fixed training-set size, there is a number of
  Monte Carlo samples above which Monte Carlo becomes the more expensive method.

**Limitations (stated in the paper)**

- RBF kernel only.
- Moments only.
- Tree ensembles and neural networks are not covered.
- Numerical stability of the kernel expressions is still to be analysed.
- Model uncertainty is deferred to later work (see 1.6).

**Relevance to CalibRisk.** Direct.

- For a linear or ridge downstream model, the **drift-induced shift in the prediction** is wᵀe(t), and
  its variance is wᵀΣ_e(t)w. This is exactly the downstream-risk quantity CalibRisk needs.
- Its own complexity result motivates comparing analytical and Monte Carlo propagation (Module C).
- Tree ensembles are not covered, so Monte Carlo propagation is necessary for gradient-boosting models.

**Reproducibility and overlap**

- Reproducible: yes, for linear and GP models.
- Overlap: **low.** Thompson does not consider drift, time, calibration decisions or scheduling.

### 1.2 Huber, Müller & Schmitt (2025) — Separating model error from measurement uncertainty in ML measurement models

| Field | Detail |
|---|---|
| Bibliographic | Huber, M., Müller, T., Schmitt, R. H. *Measurement: Sensors* 38, 101608 (2025). doi:10.1016/j.measen.2024.101608. Repository copies exist at RWTH and Fraunhofer, but both were bot-blocked. |
| Access | **ABSTRACT.** |
| Problem | ML measurement models are trained on data that carry their own uncertainty. If the model's approximation error is not separated from measurement uncertainty, their unknown correlation can produce a "too rough" uncertainty estimate. |
| Method (per abstract) | A Bayesian inference formulation that jointly estimates the model parameters, the model error and the measurement uncertainty. The paper compares prior-selection and posterior-approximation strategies and includes a metrological requirement analysis. |
| Data | A synthetic data set (per abstract). |
| Results / limitations | Not verifiable from the abstract. |
| Relevance | Conceptual. It supports keeping a strict separation in CalibRisk between (i) the downstream model's error under clean inputs and (ii) the measurement-induced prediction error. It also warns against adding residual-based uncertainty to propagated input uncertainty. |
| Reproducibility | Partly; the details are needed. |
| Overlap | **Low.** No scheduling, no drift. |

### 1.3 Gibbs & Candès (2021) — Adaptive Conformal Inference (ACI)

**Source and access**

| Field | Detail |
|---|---|
| Bibliographic | Gibbs, I., Candès, E. arXiv:2106.00170 (v3, 28 Oct 2021). Cited as NeurIPS 2021; the venue is not shown on the arXiv record and must be confirmed. |
| Access | **PARTIAL.** Sections 1–4.2.1 read verbatim; Sections 4.2 onward and 6–7 known only from a summary. |

**Problem.** Keeping prediction-interval coverage when the data distribution shifts over time.

**Method.** An online update of the working miscoverage level:

> α_{t+1} = α_t + γ(α − err_t), where err_t = 1 if Y_t falls outside the interval C_t(α_t), and 0 otherwise.

The experiments use γ = 0.005.

**Guarantee (Proposition 4.1).** This is a deterministic, distribution-free bound on the *long-run
average* miscoverage:

> |T⁻¹ Σ err_t − α| ≤ (max{α₁, 1−α₁} + γ)/(Tγ)

It is **not** a conditional or per-time-step guarantee. Per-step results need extra assumptions
(Section 4.2).

**Data.** Daily stock prices with GARCH(1,1) forecasts, and 2020 US election county-level data.

**Limitations (stated)**

- Requires that the true Y_t is revealed at every step.
- The theory keeps the score and quantile functions fixed.
- γ is chosen heuristically.

**Relevance to CalibRisk.** Module F baseline.

- Delayed or sparse reference labels — typical of laboratory analyses such as volatile fatty acids,
  or of biomethane potential — break the "Y_t revealed at each t" requirement.
- So CalibRisk can only claim ACI's long-run average property, and only where labels arrive, possibly
  with delay.
- Coverage loss can itself be an (indirect) drift signal.

**Reproducibility and overlap**

- Reproducible: **yes** (simple algorithm).
- Overlap: **low.**

### 1.4 Windmann et al. (2026) — SensorFault-Bench: sensor-fault robustness in forecasting

**Source and access**

| Field | Detail |
|---|---|
| Bibliographic | Windmann, A., Wittenberg, P., Manca, G., Dix, M., Brandt, J. U., Niggemann, O. arXiv:2605.10822 (v2, 3 Nov 2026). The arXiv comment states acceptance at the NeurIPS 2026 Evaluations & Datasets Track. Code: github.com/awindmann/SensorFault-Bench (Apache-2.0). |
| Access | **PARTIAL.** About 40k of 213k characters read verbatim, plus the README. |

**Problem.** Benchmarking how forecasting models degrade under realistic sensor faults in
cyber-physical systems.

**Method**

- Eight scored fault scenarios on a standardised severity model:
  - drift (offset of 0–0.75 standard deviations);
  - attenuation, noise and spike;
  - time-stretch and time-compress;
  - stuck sensor and missing data.
- Seven architectures: SeasonalNaive, DLinear, GRU, ModernTCN, TSMixer, PatchTST and Chronos-2 (zero-shot).
- Seven robustness methods.

**Data.** Beijing Air Tiantan, Penmanshiel WT08 wind-turbine SCADA, ETTh1 and Traffic.

**Results (README "key findings")**

- Models that do best on clean data can degrade sharply under faults. On Traffic, PatchTST has the
  lowest clean MSE (0.453) but a worst-scenario degradation of 1.676.
- Chronos-2 has the largest worst-scenario degradation on ETTh1 (1.448) and Traffic (1.911).
- The main table comes from a single training seed.

**Limitations (stated)**

- Robustness holds only within the evaluated scenarios.
- Single faults only.
- Requires validation against a deployment's recorded faults.

**Relevance to CalibRisk.** It is strong empirical support for **H2**: downstream impact depends on the
model, not only on the size of the fault. Its fault operators are a reference design for Module B.

**Reproducibility and overlap**

- Reproducible: **yes** (open code).
- Overlap: **moderate on downstream fault impact; none on calibration decisions.** There is no
  uncertainty budget and no intervention modelling.

### 1.5 Dorst et al. (2022) — Uncertainty-aware data pipeline of calibrated MEMS sensors for ML

| Field | Detail |
|---|---|
| Bibliographic | Dorst, T., Gruber, M., Seeger, B., Vedurmudi, A. P., Schneider, T., Eichstädt, S., Schütze, A. *Measurement: Sensors* 22, 100376 (2022). doi:10.1016/j.measen.2022.100376. CC BY. Met4FoF / PTB / ZeMA authors. |
| Access | **ABSTRACT.** |
| Problem | Bringing data from several calibrated MEMS sensors and several data-acquisition units into one consistent ML pipeline, with measurement uncertainty carried through. |
| Method (per abstract) | Alignment, interpolation schemes and handling of data defects feed an automated ML toolbox. Raw-data uncertainty is taken from calibration information and evaluated at every processing step. |
| Data | Lifetime test of an electromechanical cylinder (EMC); identifiers not verified. |
| Results | Lifetime-prognosis results are assessed for "fitness for purpose"; numbers not verified. |
| Relevance | The precedent for carrying calibration-derived uncertainty into ML pipelines. It does **not** feed ML outcomes back into calibration decisions. |
| Overlap | **Low–moderate.** |

### 1.6 Thompson (2025) — Combined data and model uncertainty for ML regression

| Field | Detail |
|---|---|
| Bibliographic | Thompson, A. *Measurement: Sensors* 38, 101788 (2025). doi:10.1016/j.measen.2024.101788. |
| Access | **ABSTRACT.** |
| Method (per abstract) | A variance-decomposition framework that combines data (input) uncertainty and model uncertainty. It gives analytical mean and variance for linear regression and GPs, extending the 2024 fixed-model results. Same EIS application. |
| Relevance | The formal basis for separating **propagated input uncertainty** from **model predictive uncertainty** (Module C, item 6). For a GP, the law of total variance gives Var = E[model variance] + Var[mean], which avoids double counting. |
| Overlap | **Low.** |

### 1.7 Tancev (2021) — Drift components and unit-to-unit variability in predictive maintenance of electrochemical sensors

**Source and access**

| Field | Detail |
|---|---|
| Bibliographic | Tancev, G. (METAS, Bern). *Sensors* 21(9), 3298 (2021). doi:10.3390/s21093298. Open access. |
| Access | **PARTIAL.** Roughly the first 40 % verbatim (abstract, introduction, methods up to the aging model); the rest known only from a summary and not relied on. |

**Problem.** Uniform recalibration intervals may give insufficient performance for some low-cost
electrochemical sensors, because drift and unit-to-unit variability differ between units. The paper
asks whether predictive maintenance can be driven by calibration data alone.

**Method**

- Confidence regions are built around the calibration data, and the paper monitors how often incoming
  signals fall outside them.
- Four unsupervised detectors are compared: robust covariance, LOF, one-class SVM and isolation forest.
- A Monte Carlo sensing-and-aging model is used, with linear baseline drift and exponential
  sensitivity decay.

**Data.** Field data from co-located Alphasense CO, NO₂ and O₃ sensors (Zimmerman et al.), plus simulation.

**Result (abstract).** The simulations suggest the approach does not work for every sensor system,
because of "unfavorable arrangements of baseline drifts paired with sensitivity drift".

**Limitations.** Masking between drift and genuine atmospheric change, which is the identifiability
problem. Short field period.

**Relevance.** The closest metrology-institute precedent for **H1** (uniform intervals are a poor fit
for heterogeneous drift) and for the **identifiability** discussion.

**Reproducibility and overlap**

- Reproducible: partly; the code link mentioned in the summary is unverified.
- Overlap: **moderate on H1; none on downstream ML risk.**

### 1.8 Sayghe (2026) — Physics-informed adaptive drift compensation for transmitter calibration

**Source and access**

| Field | Detail |
|---|---|
| Bibliographic | Sayghe, A. *IEEE Access* 14, 36378–36400 (2026). doi:10.1109/ACCESS.2026.3665823. CC BY per Semantic Scholar. |
| Access | **ABSTRACT** (IEEE Xplore blocked automated access). |

**Problem.** ML calibration of pressure, temperature, flow and level transmitters that ignores sensor
physics and adapts poorly as drift evolves.

**Method (per abstract)**

- A physics-constrained loss enforcing thermodynamic consistency.
- Drift detection by statistical process control (SPC).
- Selective retraining, only when drift is detected.
- Nine ML algorithms compared.

**Data (per abstract).** 45 transmitters at three petroleum facilities over 18 months, plus a pilot
deployment. Public availability is not verified.

**Results (as stated in the abstract)**

- PI-ADC with XGBoost gives 52.3 % lower RMSE than polynomial fitting (p < 0.001).
- 34.7 % better long-term stability than standalone ML.
- 67 % lower retraining frequency.
- Accuracy maintained within ±0.1 % of full scale.

**Relevance.** It addresses *compensating* for drift (correcting the indication), not *scheduling
verification* or downstream ML risk. It is a candidate Module D comparator, if its data were available.

**Overlap.** **Low–moderate.** Its SPC-triggered retraining is analogous to threshold policies.

### 1.9 Janatyan, Alavi & Shafiee (2025) — Calibration interval from risk priority number and reliability using ML

| Field | Detail |
|---|---|
| Bibliographic | *Computers & Industrial Engineering* 210, 111570 (Dec 2025). doi:10.1016/j.cie.2025.111570. Verified via Crossref. |
| Access | **METADATA only.** No abstract in Crossref or OpenAlex; ScienceDirect blocked. |
| Content | **Not verified.** From the title alone: interval prediction combining an FMEA-style risk priority number (RPN) with reliability, using ML. |
| Relevance | **Potentially high.** It is the most directly comparable "risk-based interval with ML" paper. |
| Overlap | **Unknown. Paper requested from the user.** |

### 1.10 Parthasarathy et al. (2026) — Transformer-based predictive maintenance for risk-aware instrument calibration

**Source and access**

| Field | Detail |
|---|---|
| Bibliographic | Parthasarathy, A., Kirubakaran, A. M., Deshpande, A., Bodala, R. S., Malempati, S., Chockalingam, N., Punniyamoorthy, V., Aarella, S. G. In *ICAISET 2026*, pp. 1–6. doi:10.1109/ICAISET66439.2026.11541399. Preprint: arXiv:2603.20297. |
| Access | **FULL** (arXiv HTML). |

**Problem.** Calibration scheduling framed as predicting time-to-drift (TTD) and acting before a
threshold is violated.

**Method**

- NASA C-MAPSS engine-degradation runs are re-purposed as drift trajectories. Drift-sensitive sensors
  are selected by Spearman correlation with operating cycle.
- Virtual thresholds are set at 55–80 % of the span from baseline to tail.
- Synthetic recalibration events reset the sensor to "baseline plus noise", up to three per run.
- TTD is predicted with regressors, recurrent and convolutional models, and a Transformer.
- A quantile LSTM provides the uncertainty-aware trigger (the q0.1 quantile).
- Cost model: c_cal·N_cal + c_vio·N_vio, with c_cal = 1 and c_vio = 5.
- Policies compared: reactive, fixed, predictive and quantile-based.

**Results (FD001)**

| Policy | Cost |
|---|---|
| Predictive | 1193 |
| Reactive | 1734 |
| Fixed | 1862 |
| Quantile@10 | 2516 (fewest violations, 26) |

Across splits, the quantile policy has the fewest violations but the highest cost.

**Limitations**

- Stated: single run, no variance reported; cost ratio assumed; no per-condition normalisation.
- Observed: results are on the validation split only.
- Observed: no GUM uncertainty, no reference-standard uncertainty, no as-found/as-left distinction,
  no downstream ML impact.
- Observed: recalibration is effectively a reset to baseline plus noise.

**Relevance. Closest published competitor** on "predictive or uncertainty-aware calibration triggers
plus a cost model". CalibRisk must include a **TTD-threshold policy (policy 4) and a
lower-quantile trigger** as baselines in order to differ from it credibly.

**Reproducibility and overlap**

- Reproducible: likely (a GitHub link is cited but was not verified).
- Overlap: **high on policy framing; none on the downstream and metrological components.**

### 1.11 Met4FoF — Metrology for the Factory of the Future (EMPIR 17IND12)

| Field | Detail |
|---|---|
| Source | github.com/Met4FoF. The organisation page was read; 10 of 15 repositories are listed. |
| Content | agentMET4FOF (agent-based metrological ML framework); ZeMA testbed Bayesian ML (LNE, LGPL-3.0); Met4FoF-redundancy (evaluating redundant measurements); SmartUpUnit firmware (PTB); NPL jitter-noise MCMC (LGPL-3.0). Licences for most repositories are not shown on the listing. |
| Relevance | Infrastructure precedent for uncertainty-aware industrial ML. **Met4FoF-redundancy** is relevant to identifiability (redundant sensors). PyDynamic and the datasets were not verified in the listing. |
| Overlap | **Low** for scheduling. |

### 1.12 Standards and guidance

| Document | Access | Use in CalibRisk |
|---|---|---|
| JCGM 100:2008 (GUM), doi:10.59161/JCGM100-2008E | Title and DOI verified on BIPM page; content from domain knowledge, to be cited by clause after re-reading | Law of propagation of uncertainty; Type A/B; coverage factor; standard vs expanded uncertainty |
| JCGM 101:2008 (Supplement 1, Monte Carlo), doi:10.59161/JCGM101-2008 | Same | Monte Carlo propagation; adaptive number of trials (also cited by Thompson 2024) |
| JCGM 102:2011 (Supplement 2) | Same | Multivariate outputs, covariance |
| JCGM GUM-6:2020 (measurement models), doi:10.59161/JCGMGUM-6-2020 | Same | Building the measurement model (Section 4 of the manuscript) |
| JCGM 200:2012 (VIM3) | Definitions verified **verbatim through ILAC-G24 Section 3**: calibration (2.39), adjustment (3.11), instrumental drift (4.21), MPE (4.26), measurement uncertainty (2.26) | Terminology. Note VIM 4.26 Note 2: *"tolerance" should not be used to designate MPE.* |
| JCGM 106:2012 (conformity assessment) | Title only | Guard bands; probability of false accept / reject on as-found decisions |
| **ILAC-G24:2022 / OIML D 10:2022** | **FULL** | See below |
| ISO/IEC 17025:2017 | Title only (paywalled) | Calibration programme and intermediate checks are referenced through ILAC-G24 §4.9. **CalibRisk must not claim compliance or certification.** |
| NCSL RP-1 (2010) | Not accessed | Statistical interval analysis (reliability targets); Method 5 baseline |

**ILAC-G24 / OIML D 10:2022 — key points (paraphrased)**

- The purposes of calibration (§4.2) are three:
  - estimating the deviation from a reference value, and its uncertainty, *at the time the
    equipment is used*;
  - supporting the declared uncertainty;
  - detecting alterations that cast doubt on past results.
- Calibration costs must be balanced against the increased uncertainty and reliability risk of longer
  intervals (§4.5).
- No single best practice exists (§4.6).
- The initial interval is a risk-assessment decision based on 14 factors (§5.1). These include
  required uncertainty, the risk of exceeding the MPE, drift tendency, environment, and the frequency
  and quality of intermediate checks.
- **Fixed intervals are "not recommended" unless prescribed by a normative document (§6.1).**
- Five review methods (§6.2–6.6), compared in Table 1 of the document:

| Method | Reliability | Effort |
|---|---|---|
| (1) Staircase | Medium | Low |
| (2) Control chart | High | High |
| (3) In-use time | Medium | — |
| (4) In-service check / black box | High | Low |
| (5) Other statistical approaches, e.g. NCSL RP-1 | Medium | High |

- The document refers **only to the instrument's own limits** (MPE or accuracy requirements). It does
  not consider the consequences of measurement error in *downstream use* such as ML prediction.
  §5.1(c) mentions "accuracy requirements in use". This is the documented gap that CalibRisk's
  downstream-risk term targets — as an *additional, use-dependent* input to the risk assessment the
  guidance already asks for, not as a replacement for MPE compliance.
- Calibration vs adjustment (VIM 3.11, Note 3): *after an adjustment the system must usually be
  recalibrated.* This supports modelling verification, adjustment and replacement as distinct events.

### 1.13 Application research

#### 1.13.1 Turk et al. (2026) — Systematic review of ML applications in anaerobic digestion

| Field | Detail |
|---|---|
| Bibliographic | *Biomass Futures* 4, 100073. doi:10.1016/j.bmf.2026.100073. CC BY. |
| Access | **ABSTRACT.** |

**Content (per abstract)**

- Reviews 73 papers from 2017–2025, mostly laboratory scale.
- Applications fall into four groups: prediction, soft sensing, optimisation and hybrid models.
- Accuracy drops from controlled to full-scale conditions: median R² of 0.96 for controlled
  single-substrate studies against 0.91 for heterogeneous full-scale feedstocks.
- Three deployment gaps:
  1. temporal leakage, i.e. no chronological splits;
  2. little cross-site validation;
  3. little reporting of real-time integration and **model maintenance**.

**Relevance.** It justifies chronological splitting and the AD-inspired case study. It also shows that
**measurement maintenance in AD ML is under-reported**, as far as the abstract shows.

**Overlap.** None.

#### 1.13.2 Hafner et al. (2026) — Reliable biochemical methane potential testing: global interlaboratory study

| Field | Detail |
|---|---|
| Bibliographic | *Bioresource Technology* 446, 134136. doi:10.1016/j.biortech.2026.134136. CC BY. |
| Access | **ABSTRACT.** |

**Results (per abstract)**

- 31 laboratories tested six substrates.
- Relative reproducibility standard deviation for four substrates: 21–33 % in the first test, falling
  to 9–19 % in the second, against 5–12 % among reference laboratories.
- Within-laboratory repeatability was 2–4 % for reference laboratories and 3–7 % for evaluation
  laboratories.
- Evaluation laboratories showed a persistent negative bias of 5–16 %.
- The cellulose validation criteria improved reproducibility but not accuracy.

**Relevance**

- It quantifies **reference-measurement uncertainty and bias** for a key AD laboratory quantity. This
  directly motivates **H5**: reference labels for AD models are themselves uncertain and can be biased.
- The ranges can parameterise *illustrative* reference-uncertainty scenarios, cited as such and not
  treated as CalibRisk results.

**Overlap.** None.

---

## 2. Additional and competing work found (2026-12-26 search)

### 2.1 Kondeti, Ijiga & Kataria (2026) — Uncertainty-aware AI framework for risk-based calibration optimisation

**Source and access**

| Field | Detail |
|---|---|
| Bibliographic | *Int. J. Technology and Applied Science* 17(11), 1507. doi:10.71097/ijtas.v17.i11.1507. |
| Access | **FULL** (PDF text extracted). |

**Content**

- An integrated framework built around a registered device design. It covers multichannel correction,
  drift prediction, a GUM-style budget, guard-banded conformity decisions and adaptive scheduling.
- Compared with XGBoost, LSTM, RF and SVR.

**Evidence base**

- The paper describes its data as a **"supplied" illustrative worked example**: an 11-point pressure
  series, 13 drift observations and a scheduling table.
- It explicitly states that physical prototype validation and independent longitudinal data are
  still needed.
- The "65 vs 120 annual calibrations" figure is a scenario table, not a measured outcome.

**What it does not consider (in the extracted text)**

- No downstream ML-prediction consequences of measurement error.
- No closed-loop counterfactual policy simulation with repeated seeds.

**Relevance. Close in framing** (it uses the same vocabulary of uncertainty-aware AI plus risk-based
scheduling). It is weak as evidence, and it shows that the generic "uncertainty-aware AI for calibration
scheduling" idea is **already claimed in the literature**. CalibRisk therefore cannot claim novelty for
combining drift prediction, measurement uncertainty and risk-based scheduling *per se*.

### 2.2 Other related work

| Source | Access | Relevance |
|---|---|---|
| D'Elia et al. 2024, *Sensors* 24, 2786 (ENEA; De Vito group) | ABSTRACT | Updates a low-cost NO₂ calibration model when a concept-drift detector fires, judged against the EU relative-expanded-uncertainty limits. An *uncertainty-compliance-triggered recalibration* precedent; no downstream ML. |
| Lee & Lee 2026, PMLR 329 | ABSTRACT | Split, weighted and online adaptive conformal intervals for a full-scale wastewater pH soft sensor under operating drift. A direct industrial precedent for Module F; no calibration decisions. |
| Smith et al. 2023, *JRSS C*, doi:10.1093/jrsssc/qlad075 | ABSTRACT | Variational inference of calibration (with uncertainty) across low-cost sensor networks via co-location. Relevant to identifiability through redundancy or reference. |
| Harris et al. 2025, *Metrology* 5(1) 3 (NPL / DFM / VTT / VSL, FunSNM project) | ABSTRACT | Uncertainty evaluation for sensor-network metrology. The NMI-community context. |
| Kabir et al. 2026, *Metrology* 6(4) 95 | ABSTRACT | Review of trustworthy ML and GUM/VIM traceability. Context for the introduction. |
| Sundkvist 2024, MSc thesis, Univ. Helsinki | Abstract / snippet | Interval optimisation from historical drift with uncertainty. Grey literature. |
| Toteva et al. 2017, MATEC 94, 04012 | ABSTRACT | Comparison of interval-determination methods (ISO 9001 / 17020 / 17025 context). |
| Castrup (2009), "An Examination of Measurement Decision Risk…" | Abstract (OpenAlex) | False accept / reject risk; NCSL tradition. Grey literature, venue not verified. |
| Khatri et al. 2020, *J. Ambient Intell. Humaniz. Comput.*, doi:10.1007/s12652-020-02469-y | METADATA | ML drift compensation for water-quality sensors. A search snippet claimed an "uncertainty-driven calibration schedule" with an MSE reduction; **this is not verified** and must not be cited until read. |

---

## 3. Synthesis

1. **Interval guidance** (ILAC-G24, NCSL RP-1) is framed around the *instrument's* own limits and
   reliability. It asks for risk-based decisions and intermediate checks, but it does not formalise the
   consequences of measurement error in downstream use.
2. **Uncertainty propagation through ML** (Thompson 2024/2025; Huber 2025; Dorst 2022) is mature for
   fixed models and static uncertainty. It is not connected to time-varying drift or intervention
   decisions.
3. **Downstream fault impact** (Windmann 2026; Lee & Lee 2026) is studied empirically for forecasting
   and soft sensors. It is not connected to metrological calibration decisions or GUM uncertainty.
4. **Predictive and risk-aware calibration scheduling** (Parthasarathy 2026; Kondeti 2026; Janatyan
   2025, unread; Tancev 2021) exists. It optimises *instrument-threshold violations*, not downstream
   prediction error. The available evaluations are either single-run on a surrogate (Parthasarathy) or
   illustrative worked examples (Kondeti).
5. **Identifiability** (Tancev 2021; Smith 2023; Met4FoF-redundancy) is recognised: drift and genuine
   process change can mask each other without a reference or redundancy.

**Defensible narrow contribution (see novelty_matrix.md).** No source found here that:

- (a) estimates time-dependent instrument error *with uncertainty* from uncertain, sparse reference
  checks;
- (b) propagates that uncertainty through the *deployed downstream ML model* to obtain a downstream
  prediction-risk measure that is kept separate from the MPE-exceedance risk;
- (c) uses both in an explicit expected-loss verification rule *under a maximum-interval and MPE
  constraint*; and
- (d) evaluates it against the ILAC-G24-style and TTD baselines in a **closed-loop, common-random-number
  simulation** that models verification, imperfect adjustment and replacement separately, with
  repeated seeds and untouched test scenarios.

This is a claim about the **absence of findings in a non-exhaustive review**, not a claim of priority.
It must be phrased as such in the manuscript and re-checked after Janatyan et al. 2025 is read.
