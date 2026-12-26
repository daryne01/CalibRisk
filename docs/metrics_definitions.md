# Metric definitions (v0.1, implemented in `calibrisk/evaluation/metrics.py`)

All metrics are computed by the **evaluator**, which has access to the simulated ground truth.
Decision policies never see these quantities.

**Notation**

| Symbol | Meaning |
|---|---|
| $Y_i(t)$ | Latent measurand of instrument $i$ on day $t$ |
| $b_i(t)$ | True bias |
| $e^{sys}_i(t) = b_i(t)+\kappa_i(T_{amb}(t)-20\,^\circ\mathrm C)$ | Systematic error of the reading (random error excluded) |
| $x_i(t)$ | Observed reading |

## Metrology

| Metric | Definition |
|---|---|
| `mae_total`, `rmse_total` | Mean absolute and RMS of $x_i(t)-Y_i(t)$ over days with a reading (random + systematic error) |
| `mean_e_sys` | Mean of $e^{sys}_i(t)$ over the horizon (measurement bias) |
| `rmse_e_sys` | RMS of $e^{sys}_i(t)$ |
| `mpe_violation_days` | $\#\{t: \lvert e^{sys}_i(t)\rvert > \mathrm{MPE}_i\}$ |
| Exceedance episode | Maximal run of consecutive MPE-violation days |
| `mean_detection_delay` | Mean over episodes of the days from episode start to the *measurement day* of the first verification that leads to an adjustment or replacement within the episode |
| `n_missed_episodes` | Episodes with no such intervention before they end (including at the horizon) |

## Decisions

| Metric | Definition |
|---|---|
| `n_verify` | Number of full verifications (reference comparisons) |
| `n_check` | Number of intermediate checks |
| `n_adjust` | Number of physical adjustments |
| `n_replace` | Number of replacements |
| `n_unnecessary_verify` | Verifications with true $\lvert e^{sys}\rvert < 0.5\,\mathrm{MPE}$ at measurement (H1 definition) |
| `n_false_reject_adjust` | Adjustments made while true $\lvert e^{sys}\rvert \le$ adjust-threshold × MPE (the as-found result exceeded the threshold only because of reference or repeatability error) |
| `n_false_accept` | Verifications with outcome *pass* while true $\lvert e^{sys}\rvert > \mathrm{MPE}$ |
| `downtime_days` | (adjustments + replacements) × `adjustment_downtime_days` |
| `rejected_actions` | Requests refused because a reference was not yet available (minimum spacing) |

## Downstream

**Model training.** The downstream model $f$ is trained on the pre-deployment period only.

| Metric | Definition |
|---|---|
| `pred_mae`, `pred_rmse`, `pred_r2` | Error of $f(x_{obs})$ against the true target $y$. $x_{obs}$ is imputed causally by last observation carried forward. |
| `pred_rmse_healthy` | The same error with inputs $x^\circ$: readings in the training-time condition (no bias, same noise). This is the model-error floor. |
| `measurement_induced_rmse` | RMS of $\Delta\hat y = f(x_{obs}) - f(x^\circ)$ |
| `pred_violation_days` | $\#\{t: \lvert\Delta\hat y(t)\rvert > \tau\}$ |

## Cost

`cost_total` = $\sum$ (counts × unit costs) + downtime + criticality-weighted instrument-violation days
+ downstream-violation days. All values are in **user-stated relative units**; see
`calibrisk/decisions/costs.py`. **These are not economic savings.**

## Not yet implemented (Phase 3)

- Intervention lead time, which needs a counterfactual no-intervention trajectory.
- Error in the estimated time to out-of-tolerance.
- Uncertainty-interval coverage and width for the drift estimate.
- Prediction-interval coverage and width, rolling coverage, ACI.
