# CalibRisk — Public dataset review

**Version:** 0.1 · 2026-12-26

All facts in this file were read from the dataset landing pages on 2026-12-26. Nothing has been
downloaded yet; downloading needs the user's approval (see `mvp_proposal.md`).

## Datasets reviewed

| Dataset | Verified facts | Reference ground truth? | Calibration or intervention records? | Licence | Suitability |
|---|---|---|---|---|---|
| **UCI Air Quality** (id 360, doi:10.24432/C59K5F; De Vito et al.) | 9358 hourly averages, Mar 2004 – Feb 2005. 5 metal-oxide sensor responses (PT08.S1–S5, unitless), T (°C), RH (%), AH. Missing values coded −200. | **Yes.** Co-located certified analyser for CO (mg m⁻³), NMHC (µg m⁻³), C₆H₆ (µg m⁻³), NOx (ppb), NO₂ (µg m⁻³). | **None listed** | Page shows CC BY 4.0 but the text says "research purposes only; commercial purposes fully excluded". **Conflict unresolved.** | **Selected** for the H2 semi-synthetic stress test: inject drift into sensor channels, measure the downstream effect on predicting the reference concentration. Research use only until the licence is clarified; not to be bundled in a commercial product. |
| **UCI Gas Sensor Array Drift** (id 224, doi:10.24432/C5RP6W; Vergara 2012) | 13910 recordings, 16 MOX sensors × 8 features, 36 months, 10 batches, 6 gas classes. | No reference analyser; controlled gas delivery | None | CC BY 4.0, same research-only text | Real long-term drift, but it is a classification task with no continuous measurand and no intervention records. **Secondary**: a qualitative drift-shape reference only. |
| UCI id 270 (drift at different concentrations, doi:10.24432/C5MK6M) | 13910 × 128, with concentration in ppmv. The page gives Jan 2008 start; id 224 says Jan 2007 (**discrepancy**). | Nominal delivered concentration | None | Same | Possible regression variant. Deferred. |
| **EPA Air Sensor Toolbox — Data Tools** | The page lists *software* (sensortoolkit, ASNAT, RETIGO, …), **not** a downloadable co-location dataset. | Via AQS / AirNow pulls | None | n/a | **Not usable as a dataset** in the MVP. sensortoolkit is a possible future tool. |
| **Muscatine WRRF AD co-digestion** (doi:10.25820/data.006715; Schroer & Just, Univ. Iowa) | LAB (122 kB csv), SCADA (84.7 MB, minute-scale biogas flows and operating conditions), data dictionaries. 2020-01-01 to 2023-02-28. | Laboratory analyses could act as references for some SCADA quantities; **not verified** | Not documented on the landing page | ODC-By 1.0 (permits commercial use with attribution) | **Selected as second real dataset (Phase 4)**: retrospective downstream stress test on a real AD biogas-forecasting task. Variables and units must be read from the data dictionary first. |
| **Met4FoF / ZeMA EMC lifetime data** | Mentioned in the Dorst 2022 abstract; dataset DOI not verified | Calibrated MEMS sensors | Unknown | Unknown | Investigate in Phase 4 |

## Conclusion

**None of the reviewed public datasets contains calibration or intervention event records.** It follows
that:

- the calibration-scheduling policies (H1, H4, H5) can only be evaluated on **synthetic** or explicitly
  **semi-synthetic** scenarios;
- real data support H2 and H3 (sensitivity and complementarity) and the conformal-coverage experiments.

No claim of real-world validation of a scheduling policy will be made.
