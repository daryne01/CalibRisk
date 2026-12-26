# CalibRisk — Metrological problem formulation

**Version:** 0.1 · 2026-12-26 · Terminology follows VIM3 (JCGM 200:2012). Uncertainty evaluation
follows GUM (JCGM 100:2008), GUM-S1 (JCGM 101:2008) and GUM-6:2020.

## 1. Measurement model for one instrument *i*

| Symbol | Meaning | Unit |
|---|---|---|
| $Y_i(t)$ | Measurand: true value of the quantity at the measuring point (latent) | $[Q_i]$, e.g. °C, pH, m³ h⁻¹ |
| $X_i(t)$ | Indication (raw observed reading) | $[Q_i]$ |
| $Z(t)$ | Vector of influence quantities (ambient temperature, humidity, …) | various |
| $b_i(t)$ | Instrument systematic error (bias) at time $t$ | $[Q_i]$ |
| $\kappa_i$ | Cross-sensitivity coefficients to influence quantities | $[Q_i]/[Z]$ |
| $\varepsilon_i(t)$ | Random error (repeatability), $\mathbb{E}=0$, $\mathrm{sd}=\sigma_i(t)$ | $[Q_i]$ |
| $r_i$ | Resolution (quantisation step) | $[Q_i]$ |
| $\hat c_i$ | Calibration correction currently applied (from the last calibration) | $[Q_i]$ |
| $\hat x_i(t)$ | Corrected measured value used downstream | $[Q_i]$ |
| $R_{i,k}$ | Reference value at verification $k$ | $[Q_i]$ |
| $u_{\mathrm{ref},i}$ | Standard uncertainty of the reference value | $[Q_i]$ |
| $\mathrm{MPE}_i$ | Maximum permissible error (symmetric, $\pm$) | $[Q_i]$ |

**Indication model** (additive offset form; a gain term is added in v0.2 if needed):

$$X_i(t) = \mathcal{Q}_{r_i}\!\big[\,Y_i(t) + b_i(t) + \kappa_i^\top (Z(t)-Z_0) + \varepsilon_i(t)\,\big],\qquad \mathcal{Q}_r[v] = r\,\mathrm{round}(v/r).$$

**Corrected value and its error:**

$$\hat x_i(t) = X_i(t) - \hat c_i,\qquad e_i(t) = \hat x_i(t) - Y_i(t).$$

**Systematic part of the error:**

$$e^{\mathrm{sys}}_i(t) = b_i(t) - \hat c_i + \kappa_i^\top(Z-Z_0).$$

**Bias dynamics after the last adjustment or replacement at time $t_a$:**

$$b_i(t) = b_i(t_a^+) + \delta_i(t-t_a),$$

with drift process $\delta_i$ chosen per scenario:

| Drift type | Form |
|---|---|
| Linear | $\beta_i\tau$ |
| Nonlinear | $\beta_i\tau + \eta_i\tau^2$, or exponential sensitivity decay as in Tancev (2021) |
| Random walk | $\sum \xi_j$ with $\xi_j\sim\mathcal N(0,q_i\Delta t)$ |
| Abrupt shift | $+\Delta_i\,\mathbb 1[\tau>\tau_s]$ |

Noise growth is modelled by $\sigma_i(t)$ increasing over time.

**Faults that are not drift** (stuck readings, dropout) are modelled as separate data-quality states.
They are not folded into $b_i$.

## 2. Events: verification ≠ calibration ≠ adjustment ≠ replacement

Following VIM 2.39 and 3.11, and ILAC-G24 §3.2–3.3:

- **Verification or intermediate check at $t_k$.** A reference $R_{i,k} = Y_i(t_k) + \nu_k$ is applied,
  with $\nu_k\sim\mathcal N(0,u_{\mathrm{ref},i}^2)$, possibly biased (H5 scenarios). The observed
  **as-found error** is
  $E^{\mathrm{AF}}_{i,k} = \bar{\hat x}_i(t_k) - R_{i,k}$, the mean of $n$ repeated readings.
  - It estimates $e^{\mathrm{sys}}_i(t_k)$ with standard uncertainty
    $u^2 = u_{\mathrm{ref}}^2 + \sigma_i^2/n + r_i^2/12$.
  - Resolution is added only if it is not already reflected in $\sigma_i$; see §4.
  - *Nothing about the instrument changes.*
  - The result may arrive with delay $d_k$ (laboratory reference), and is usable only at $t_k + d_k$.
- **Calibration.** Establishing the relation between indication and reference, with uncertainty.
  - In software this updates the correction to
    $\hat c_i \leftarrow \hat c_i + E^{\mathrm{AF}}_{i,k}$ (a *correction*, not a physical change).
  - It is **not** perfect: the new residual equals $-\nu_k - \bar\varepsilon$, so the correction
    inherits the reference uncertainty.
- **Adjustment.** Physical or firmware operation on the instrument. It sets
  $b_i(t_a^+) = \hat c_i^{\,\text{new}} + \omega$, with $\omega\sim\mathcal N(0,u_{\mathrm{adj}}^2)$,
  and **must be followed by an as-left check** (VIM 3.11, Note 3). As-left error = error after
  adjustment, measured with the same reference uncertainty.
- **Replacement.** A new unit with a fresh initial bias $b_i(t^+)\sim$ the manufacturer's spec
  distribution, a fresh drift rate drawn from the population, and a known install date.

**Decision outcome at a verification** (guard-banded, JCGM 106 style):

| Condition | Outcome |
|---|---|
| $\lvert E^{\mathrm{AF}}\rvert \le g\cdot\mathrm{MPE}$ | Pass; no adjustment. The verification was "unnecessary" in hindsight if $\lvert e^{\mathrm{sys}}\rvert<\theta_u\,\mathrm{MPE}$; see the metrics definition. |
| $g\cdot\mathrm{MPE} < \lvert E^{\mathrm{AF}}\rvert \le \mathrm{MPE}_{\text{repl}}$ | Adjust, then as-left check |
| Otherwise | Replace |

**Recalibration does not automatically remove bias.** Residual bias after an event is drawn from the
reference and adjustment uncertainty. The evaluator tracks the true residual; the decision engine sees
only as-found and as-left values.

## 3. Information sets (leakage control)

| Quantity | Evaluator | Decision engine |
|---|---|---|
| $Y_i(t)$, $b_i(t)$, $\delta_i$, drift type, true residuals | ✔ | ✘ |
| $X_i(t)$, $\hat c_i$, $Z(t)$ (if instrumented) | ✔ | ✔ (causal, up to $t$) |
| $E^{\mathrm{AF}}, E^{\mathrm{AL}}$, $u_{\mathrm{ref}}$ | ✔ | ✔ only after the arrival time $t_k + d_k$ |
| Downstream target $y(t)$ (lab label) | ✔ | ✔ only after the label delay, sparse |

This is enforced in code by a `GroundTruth` object held only by the evaluator. The engine receives an
`Observation` stream with timestamps. A unit test asserts that no engine-side object references the
`GroundTruth` type.

## 4. Uncertainty budget at time $t$ since last event (instrument $i$)

**Combined standard uncertainty of the corrected value:**

$$u_c^2(\hat x_i,t) = \underbrace{u^2(\hat c_i)}_{\text{calibration: ref + repeatability at cal}} + \underbrace{\sigma_i^2}_{\text{in-use repeatability}} + \underbrace{u_{\mathrm{res}}^2}_{r_i^2/12\ \text{if not in }\sigma_i} + \underbrace{\textstyle\sum_j \kappa_{ij}^2u^2(Z_j)}_{\text{environment (uncorrected)}} + \underbrace{u^2_{\mathrm{drift}}(t)}_{\text{posterior variance of } b_i(t)-b_i(t_c)}.$$

**Expanded uncertainty:** $U = k\,u_c$, with $k = 2$ under a normal approximation, or $k$ from the
Welch–Satterthwaite effective degrees of freedom where Type A components dominate. The coverage
probability is stated with $k$; it is *not* asserted to be exactly 95 %.

**Double-counting rules**

1. If $\sigma_i$ is estimated from residuals of readings quantised at $r_i$, the resolution term is
   already included. Do not add $r_i^2/12$ again.
2. The drift term is the *posterior predictive* variance from the drift estimator (Module D). Do not
   add a separate "drift allowance" on top of it.
3. When residual-based ML predictive uncertainty already reflects measurement noise present in the
   training data, propagated input noise must not be added to it. Propagate only the *change* in the
   error distribution relative to training conditions (the drift and bias increments). This is the
   separation argued by Huber et al. (2025) and Thompson (2025).

**Correlation**

- Instruments verified against the **same working standard** share the reference error $\nu$. Their
  correction errors are correlated, with $\mathrm{cov} = u_{\mathrm{ref}}^2$ for a shared standard.
- A common ambient influence induces correlated $\kappa^\top\Delta Z$.
- The covariance $\Sigma_e(t)$ is used for downstream propagation (Thompson 2024, Theorem 1:
  $\mathrm{Var}[w^\top e] = w^\top\Sigma_e w$).

**Tolerance vs uncertainty.** MPE is a *specification limit on error*. $U$ is a *dispersion parameter of
knowledge about the value*. They are compared only through conformity rules (guard bands). VIM 4.26
Note 2: "tolerance" should not be used to designate MPE. In CalibRisk the word *tolerance* is reserved
for the **downstream application tolerance** $\tau$ on prediction error.

## 5. Downstream prediction error

The deployed model is $\hat y = f(\hat{\mathbf x})$, trained on data from correctly calibrated
instruments.

**Decomposition**

$$y - f(\hat{\mathbf x}) = \underbrace{\big[y - f(\mathbf x^{\circ})\big]}_{\text{model error, clean inputs}} \;+\; \underbrace{\big[f(\mathbf x^{\circ}) - f(\hat{\mathbf x})\big]}_{\text{measurement-induced error }\Delta\hat y},$$

where $\mathbf x^{\circ}$ is the input the model *would* have received with instruments in their
training-time condition. CalibRisk's downstream risk concerns only $\Delta\hat y$. The model error is
handled by the conformal and ACI intervals (Module F).

**Downstream risk at horizon $h$**, given the engine's posterior $p(\mathbf e^{\mathrm{sys}}(t+h)\mid\mathcal I_t)$:

$$R^{\mathrm{pred}}_i(t,h) = \Pr\big(|\Delta\hat y(t+h)| > \tau \,\big|\, \mathcal I_t\big),$$

computed two ways:

| Model type | Method |
|---|---|
| Linear / ridge | Analytically: $\Delta\hat y\sim\mathcal N(w^\top\mu_e, w^\top\Sigma_e w)$ |
| Tree ensembles | Monte Carlo over the posterior and over operating points sampled from the recent input window |

The **sensitivity** $s_i = \mathbb E_{\mathbf x}[\partial f/\partial x_i]$ is computed by central finite
differences for non-differentiable models. It is reported separately as an interpretable quantity.

**Instrument risk:**

$$R^{\mathrm{inst}}_i(t,h)=\Pr\big(|e^{\mathrm{sys}}_i(t+h)|>\mathrm{MPE}_i\,\big|\,\mathcal I_t\big).$$

If the drift posterior is not credibly calibrated (checked on development scenarios by PIT and coverage
of $e^{\mathrm{sys}}$), both quantities are labelled **heuristic risk scores**, not probabilities.

## 6. Decision formulation (interpretable expected loss, per instrument per decision epoch)

**Actions:** $a\in\{\text{wait},\ \text{verify}\}$. Adjustment and replacement are *outcomes* of a
verification under the rule in §2. They are not chosen blindly.

**Losses over the planning horizon $h$** (e.g. until the next decision epoch):

$$L(\text{wait}) = C_{\mathrm{inst}}\,\overline{R^{\mathrm{inst}}_i}(t,h)\,h + C_{\mathrm{pred}}\,\overline{R^{\mathrm{pred}}_i}(t,h)\,h,$$

$$L(\text{verify}) = C_{\mathrm{ver}} + C_{\mathrm{down}}\,T_{\mathrm{down}} + \Pr(\text{adjust})\,C_{\mathrm{adj}} + L(\text{wait}\mid \text{post-verification posterior}).$$

Verify if $L(\text{verify})<L(\text{wait})$, **or** if $t-t_{\text{last ver}}\ge T^{\max}_i$ (the
criticality-dependent maximum review interval; a hard constraint).

- The bars denote averages over the horizon.
- The cost units are user-stated: currency, or relative units.
- $C_{\mathrm{inst}}$ and $C_{\mathrm{pred}}$ are cost *rates* per unit time at risk.

**Ablation correspondence**

| Variant | Description |
|---|---|
| A | Fixed $T$ |
| B | Drift point estimate only (TTD) |
| C | Uses $R^{\mathrm{inst}}$ |
| D | Uses $R^{\mathrm{inst}}$ and a heuristic weight $\lvert s_i\rvert$, without uncertainty propagation |
| E | Full rule |

Setting $C_{\mathrm{pred}}=0$ makes E reduce to an uncertainty-aware MPE-risk policy (C with cost
calibration). This is a built-in sanity check.

## 7. Distinctions the software and paper must respect

| Pair | Working distinction in CalibRisk |
|---|---|
| Error vs uncertainty | $e_i(t)$ is a (unknowable) quantity value difference; $u_c$ characterises dispersion of knowledge (VIM 2.16 vs 2.26) |
| Random vs systematic | $\varepsilon$ averages down with $n$; $b$, $\hat c$ residual and $\kappa\Delta Z$ do not |
| Standard vs expanded | $u_c$ vs $U=k u_c$ with stated $k$ |
| MPE vs uncertainty | Specification limit vs knowledge dispersion; compared via guard bands |
| Calibration vs adjustment | Correction update (software, no physical change) vs physical change requiring as-left check |
| As-found vs as-left | Error measured before vs after an adjustment |
| Physical drift vs concept drift | Change in instrument metrological properties (VIM 4.21) vs change in $p(y\mid\mathbf x)$ or $p(\mathbf x)$ |
| Metrological vs statistical calibration | Instrument–reference relation vs reliability of predicted probabilities or intervals |
| Measurement vs model uncertainty | Propagated input uncertainty vs epistemic and approximation uncertainty of $f$ |
| Process change vs degradation | $Y_i$ changes (genuine) vs $b_i$ changes; identifiable only with reference, redundancy or physical constraints. Otherwise flag `INSUFFICIENT_EVIDENCE` |

**Traceability.** Storing a certificate does not establish metrological traceability. CalibRisk records
the *claimed* traceability chain as provenance metadata and labels it "user-asserted, not verified by
CalibRisk".
