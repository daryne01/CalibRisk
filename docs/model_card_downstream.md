# Model card — downstream regression models (`calibrisk/prediction/models.py`)

| Item | Ridge | Gradient boosting (HistGB) | Random forest (optional) |
|---|---|---|---|
| Task | Predict the daily methane-production proxy from T_dig, pH, Q_feed and T_amb readings | same | same |
| Training data | Pre-deployment year of the synthetic scenario, with instruments maintained | same | same |
| Hyper-parameters | StandardScaler + Ridge(α = 1) (fixed, not tuned) | max_iter 300, learning rate 0.05 | 200 trees, min_samples_leaf 3 |
| Missing-input handling | LOCF, then training mean (causal) | same | same |
| Sensitivity | Exact weights in input units (`linear_weights`) | Central finite differences | Central finite differences |

## Intended use

- A research comparator only.
- Not a validated AD process model.
- Not for operational control.

## Observed behaviour (development seed 0; preliminary)

These observations are from experiment `EXP-20261226-020327` and the diagnostic script described in
`research/registers/progress_log.md`.

- **Ridge:** derivatives of about 67 per °C (T_dig), −527 per pH unit, 12.6 per m³ d⁻¹ (Q_feed) and
  0.8 per °C (T_amb).
- **GBM:** similar mean derivatives on the main inputs, but a larger mean *absolute* sensitivity to
  T_amb (17.3 vs 0.8). This spurious sensitivity to a low-criticality instrument is consistent with
  overfitting.
- **GBM saturation:** under large unmanaged drift, GBM shows smaller measurement-induced error than ridge,
  because trees saturate outside the training range.

## Known limitations

- Hyper-parameters are not tuned.
- No prediction intervals yet (Phase 3).
