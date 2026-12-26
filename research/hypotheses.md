# CalibRisk — Falsifiable hypotheses

**Version:** 0.1 · 2026-12-26 · None of these hypotheses is assumed to be true.

## General rules

**Statistical units and estimation**

- The unit of replication is a **scenario seed**: one simulated plant with its instrument population,
  process trajectory and fault draws.
- All policies are run on the *same* seed using common random numbers.
- Paired differences are summarised by their mean, with **95 % percentile bootstrap CIs** (10 000
  resamples over seeds).
- Comparisons against several baselines use Holm correction.

**Thresholds**

- Numerical thresholds below are *pre-registered* in protocol v0.1. They may be revised only before
  test-seed evaluation, and any revision is recorded in `registers/decision_log.md`.

**Definitions**

- *MPE-violation time* is time with $|e^{sys}_i| > \mathrm{MPE}_i$.
- *Downstream-violation time* is time with $|\Delta\hat y| > \tau$.

---

## H1 — Fixed intervals under heterogeneous degradation

**Statement.** Under heterogeneous degradation, a fixed calendar interval produces both unnecessary
verifications and delayed detection of out-of-MPE instruments, and both get worse as heterogeneity
increases.

**Operationalisation**

- Population drift rates are $\beta_i\sim\mathrm{LogNormal}(\mu,\varsigma^2)$, with heterogeneity
  $\varsigma\in\{0, 0.5, 1.0\}$ and the median rate held fixed.
- The fixed interval $T$ is tuned on development seeds at $\varsigma=0$, to the cost-minimising value.

**Measured quantities, per instrument-year**

- (a) Unnecessary-verification fraction: verifications with true $|e^{sys}|<0.5\,\mathrm{MPE}$.
- (b) MPE-violation days.
- (c) Mean detection delay: days from the first MPE exceedance to its detection.

**Support criterion.** At $\varsigma=1.0$ vs $\varsigma=0$, (a) **and** at least one of (b) or (c)
increase, with the bootstrap CI of the paired difference excluding 0.

**Contradiction criterion.** Both CIs include 0, or the quantities decrease.

**Note.** H1 is close to expected behaviour. Its value is in *quantifying* the effect and establishing
the baseline regime. It is not a contribution claim.

---

## H2 — Same drift, different downstream impact

**Statement.** Drift of equal metrological size, $|b|=\rho\cdot\mathrm{MPE}_i$, applied to different
instruments produces different increases in downstream prediction error.

**Operationalisation**

- For each model $f\in\{$ridge, gradient boosting, RF$\}$ and each input $i$, inject a bias of
  $\rho\in\{0.5,1,2\}\times\mathrm{MPE}_i$ on held-out test data.
- Measure $\Delta\mathrm{RMSE}_i$ against clean inputs.
- Use the synthetic AD-inspired case and the UCI Air Quality semi-synthetic case.

**Support criterion.** The ratio $\max_i\Delta\mathrm{RMSE}_i/\min_i\Delta\mathrm{RMSE}_i \ge 2$, with a
bootstrap CI (over test windows) excluding 1, for at least one model on each dataset.

**Contradiction criterion.** The ratio CI includes 1 for all models.

**Secondary**

- Report whether the ranking of instruments by impact differs between models (Kendall τ).
- Report whether the analytical linear prediction $w_i\rho\,\mathrm{MPE}_i$ matches the empirical
  $\Delta\mathrm{RMSE}_i$ for ridge regression (a validity check of the propagation code).

---

## H3 — Instrument risk and downstream risk are complementary

**Statement.** $R^{inst}$ and $R^{pred}$ carry non-redundant information for anticipating downstream
violations.

**Operationalisation**

- On development seeds, at each decision epoch, compute both scores.
- Target: downstream violation within horizon $h$ (from ground truth).
- Fit (i) a logistic model on $R^{inst}$ alone and (ii) a logistic model on $R^{inst}$ + $R^{pred}$.
- Evaluate on held-out development seeds with AUROC and log-loss.

**Support criterion.** The AUROC gain from (i) to (ii) has a CI excluding 0, **and** the Spearman
correlation between scores, across instrument-epochs, is < 0.8.

**Contradiction criterion.** The AUROC gain CI includes 0, or Spearman ≥ 0.9.

**Pre-registered prediction.** H3 is expected to *fail* when sensitivities are homogeneous across
instruments. This is a control condition.

---

## H4 — The risk-aware policy reduces combined cost

**Statement.** Policy E (full rule) achieves lower total cost than the best-tuned conventional and
uncertainty-aware baselines (policies 1–5), without exceeding the MPE-violation budget.

**Total cost**

$$J = \sum C_{ver} + \sum C_{adj} + \sum C_{repl} + C_{down}T_{down} + C_{inst}\cdot\text{MPE-violation time} + C_{pred}\cdot\text{downstream-violation time}.$$

**Support criterion** (on **untouched test seeds**, all policies tuned on development seeds only)

- Mean paired $J_E - J_{best\ baseline} < 0$, with a Holm-adjusted CI excluding 0.
- MPE-violation time of E ≤ that of the best baseline + a pre-set margin (10 %).

**Robustness criterion.** The sign of the effect holds over at least 70 % of the cost-ratio grid,
$C_{pred}/C_{inst}\in\{0, 0.25, 1, 4, 16\}$. The trivial $C_{pred}=0$ case should show **no**
improvement over policy C.

**Contradiction criterion.** The CI includes 0 or favours a baseline.

If contradicted, report which simpler policy wins and analyse why (e.g. homogeneous sensitivity,
uninformative reference checks).

**Circularity safeguard.** Policy D (sensitivity-weighted heuristic without uncertainty) is the key
comparator. "E beats D" is the evidence that the uncertainty-aware risk estimate adds value beyond
simply re-weighting by sensitivity.

---

## H5 — Dependence on reference measurement quality and availability

**Statement.** E's advantage over the best baseline shrinks as reference uncertainty grows, as
reference bias appears, and as reference checks become rarer or slower.

**Operationalisation.** Grid over:

- $u_{ref}/\mathrm{MPE}\in\{0.05, 0.25, 0.5\}$;
- reference bias $\in\{0, 0.25\}\times\mathrm{MPE}$;
- check availability: minimum spacing $\in\{7, 30, 90\}$ days;
- result delay $\in\{0, 14\}$ days.

**Support criterion.** The Spearman correlation between degradation level and E's relative advantage is
negative, with a CI excluding 0.

**Contradiction criterion.** No monotone relation, or a positive one.

**Additional report.** The regime where E is *worse* than a fixed interval, if any.
