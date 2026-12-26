# Claim-to-reference register

Every quantitative or factual claim in the manuscript is listed here. Each row gives the claim, its
source and the access level at which the source was read.

**Types:**

- **EXT** — a published external result;
- **OWN** — a CalibRisk measured result, with experiment ID;
- **DEF** — a definition;
- **HYP** — an untested hypothesis.

| ID | Manuscript location | Claim | Type | Source | Access |
|---|---|---|---|---|---|
| C-001 | Intro ¶2 | ILAC-G24 states fixed intervals are not recommended unless prescribed by a normative document | EXT | ILAC-G24:2022 §6.1 | FULL |
| C-002 | Intro ¶2 | ILAC-G24 lists five methods for reviewing intervals | EXT | ILAC-G24:2022 §6.2–6.6 | FULL |
| C-003 | Intro ¶3 | Median R² 0.96 (controlled) vs 0.91 (full-scale) in ML-for-AD literature; temporal-leakage and model-maintenance reporting gaps | EXT | Turk et al. 2026 | ABSTRACT |
| C-004 | Intro ¶3 | BMP inter-laboratory relative reproducibility SD 21–33 % (first test) vs 5–12 % for reference labs; persistent negative bias 5–16 % | EXT | Hafner et al. 2026 | ABSTRACT |
| C-005 | RW §2.4 | On Traffic, PatchTST lowest clean MSE (0.453) yet worst-scenario degradation 1.676 | EXT | Windmann et al. 2026 (README key findings) | PARTIAL |
| C-006 | RW §2.1 | Parthasarathy et al. use c_cal=1, c_vio=5 on C-MAPSS surrogate; quantile policy fewest violations but highest cost | EXT | Parthasarathy et al. 2026 Tables II–III | FULL |
| C-007 | RW §2.1 | Kondeti et al. results are a worked example on supplied illustrative data | EXT | Kondeti et al. 2026 §1.7, §4 | FULL |
| C-008 | RW §2.3 | Thompson 2024 closed-form moments for linear/kernel models; fixed-model scope | EXT | Thompson 2024 | PARTIAL |
| C-009 | RW §2.5 | ACI long-run average miscoverage bound (Prop. 4.1) | EXT | Gibbs & Candès 2021 | PARTIAL |
| C-010 | RW §2.2 | Tancev: uniform intervals may be insufficient for some sensors; PdM fails for some drift arrangements | EXT | Tancev 2021 abstract | PARTIAL |
| C-011 | RW §2.2 | Sayghe: 45 transmitters, 3 facilities, 18 months; 52.3 % RMSE reduction | EXT | Sayghe 2026 abstract | ABSTRACT |
| C-012 | §6.1, Abstract | H1 (fixed:60, test 1000–1099): ς=1 vs 0 unnecessary-verification share −0.013 [−0.036, 0.009]; MPE-viol. days/inst-yr +12.06 [9.37, 14.90]; detection delay +5.0 d [2.5, 7.5]; verdict INCONCLUSIVE | OWN | results/phase4/h1/h1_result.json (EXP-20261226-153636/153640/153645) | — |
| C-013 | §6.2, Abstract | H2 synthetic arm, ρ=1: max/min ΔRMSE ratio ridge 768 (CI lo 83.9), GBM ∞ (CI lo 25.0), RF ∞ (CI lo 44.2); Kendall τ 0.67/0.67/1.0; ridge linear check 3.4e-11; verdict SUPPORTED (synthetic arm only) | OWN | results/phase4/h2/h2_result.json | — |
| C-014 | §6.3, Abstract | H3 (dev 20–49): AUROC gain ridge +0.026 [−0.033, 0.082], GBM −0.014 [−0.040, 0.012]; Spearman 0.37 / 0.38; verdict CONTRADICTED | OWN | results/phase4/h3/h3_result.json | — |
| C-015 | §6.4, Abstract | H4 primary (test 1000–1099): E − rinst (ridge) +12.7 [2.6, 22.2], Holm p 0.054; E − icheck (GBM) −8.8 [−12.5, −5.0], Holm p < 1e-4, MPE-viol. days 156.9 vs 83.3; E − E(C_pred=0) ridge +14.7 [8.0, 21.6], GBM +0.2 [−3.6, 3.9]; verdict INCONCLUSIVE, method success false | OWN | results/phase4/h4/h4_result.json, h4_descriptive.csv (EXP-20261226-160412, 161313) | — |
| C-016 | §6.5, Abstract | H4 cost-ratio robustness (test 1000–1049): E better in 4/10 cells, not robust; ratio-0 sanity E − rinst −2.3 [−9.4, 5.5] passed | OWN | results/phase4/h4cost/h4cost_result.json | — |
| C-017 | §6.6 | H5 (ridge, test 1000–1029): pooled Spearman +0.34 [0.23, 0.45]; verdict CONTRADICTED; E worse than fixed:60 at spacing 7 d and 30 d | OWN | results/phase4/h5/h5_result.json, h5_cell_means.csv | — |
| C-018 | §7 | Explanations of why the downstream term did not help (linearisation, GBM model-error dominance, additive cost model) | HYP | Post-hoc; not tested | — |
