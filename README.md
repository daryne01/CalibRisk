# CalibRisk

A research project on whether downstream ML prediction risk improves instrument verification and
calibration scheduling.

**Status: Phase 4 complete (version 0.1.1); Phase 5 app added; 101 passing tests.** Pre-registered test-seed results are in `results/phase4/` (summary in `results/phase4/verdicts.json` and `paper/manuscript.md` §6). The main hypothesis, that the downstream-risk term improves scheduling (H4), was **not supported**. All data are synthetic; no real-world validation is claimed. A Streamlit app is included (Phase 5; see "Graphical interface").

## Install and run (Windows / PowerShell, Python ≥ 3.10)

The commands use dependencies already present: numpy, scipy, pandas, scikit-learn, PyYAML, pytest.

```powershell
cd calibrisk
```

```powershell
python -m pytest
```

```powershell
python -m calibrisk validate-register datasets/synthetic_sample_register.json
```

```powershell
python -m calibrisk simulate --config configs/scenario_ad_default.yaml --seed 0 --policy icheck:14
```

```powershell
python -m calibrisk bench --config configs/scenario_ad_default.yaml --seeds 0-29 --policies never fixed:90 staircase:90 icheck:14 --models ridge gbm --label smoke
```

**Policy specifications**

| Spec | Policy |
|---|---|
| `never` | No verification (diagnostic only) |
| `fixed:<days>` | Fixed calendar interval |
| `staircase:<days>` | ILAC-G24 Method 1 |
| `icheck:<days>[:g]` | ILAC-G24 Method 4 (intermediate checks) |
| `ttd:<margin>` | Policy 4 / ablation B: Kalman point forecast of crossing time |
| `rinst:<p>:<h>` | Policy 5 / ablation C: instrument risk over a look-ahead |
| `swh:<p>:<h>` | Ablation D: sensitivity-weighted heuristic |
| `eloss:<h>[:cpred[:defer]]` | Policy 6 / E: expected loss (`cpred` = 0 gives the circularity check) |
| `oracle:<h>` | Undeployable reference with ground-truth access |
| `…:red` suffix | Adds the redundancy CUSUM trigger to Kalman policies |

```powershell
python -m calibrisk tune --config configs/scenario_ad_default.yaml --seeds 0-19
```

```powershell
python experiments/phase3_dev_comparison.py
```

**Locked test seeds.** Seeds 1000 and above are refused until the protocol is frozen.

## Where to find things

| Path | Contents |
|---|---|
| `research/literature_review.md` | Critical review of the mandatory and competing sources, with the access level of each |
| `research/novelty_matrix.md` | Competitor matrix and the narrowed contribution |
| `research/problem_formulation.md` | Measurement model, uncertainty budget, risk and decision formulation |
| `research/hypotheses.md` | H1–H5 with support and contradiction criteria |
| `research/protocol_v0.1.md` | Draft experimental protocol (not frozen) |
| `research/dataset_review.md` | Verified public dataset facts |
| `research/mvp_proposal.md` | Proposed minimum experiment, and the decisions needed |
| `research/registers/` | Decision, progress, limitations, claim, evidence and experiment registers |
| `paper/manuscript.md` | Draft manuscript: provisional abstract, introduction, related work |

## Important caveats

- Nothing in this repository is certified.
- No ISO/IEC 17025 compliance is claimed.
- Any data labelled synthetic are synthetic.

## Graphical interface (Streamlit app)

Use a project virtual environment, so the app's dependencies do not change other Python projects
(Streamlit upgrades starlette and uvicorn). `requirements.txt` pins the exact versions used for the
frozen results.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address localhost
```

The app opens at http://localhost:8501 and is reachable only from this computer. pyarrow is pinned
below 19 because newer pyarrow requires NumPy 2, and the results were produced with NumPy 1.26.4.

| Page | What it does |
|---|---|
| Overview | Purpose, disclaimer, register summary, main study finding |
| Instrument register | Upload a JSON/CSV register or use the synthetic sample; validation issues and information gaps |
| Drift & risk review | Kalman drift estimate from as-found history, P(\|bias\| > MPE) over a look-ahead, interval check; suggestions for human review |
| Uncertainty budget | GUM budget of a corrected reading from stated values and user inputs; combined and expanded uncertainty |
| Simulation explorer | One closed-loop run of any policy on the synthetic plant (development seeds only) |
| Policy comparison | Several policies on a few development seeds |
| Study results | The pre-registered Phase 4 verdicts and H4 tables, read from `results/phase4/` |

The app's logic is in `app/core.py` (tested in `tests/test_app_core.py`); it calls the `calibrisk`
package without modifying it. Assumptions the review needs (drift rate, repeatability, threshold)
are shown and editable; none is read from a certificate.

## Manuscript

`paper/manuscript.md` is the single source. `paper/manuscript.tex` is generated from it, and the
PDF is compiled by the CI workflow (artifact `manuscript-pdf`):

```powershell
python paper/build_tex.py
```

To compile locally, a LaTeX distribution is needed (for example `latexmk -pdf manuscript.tex` in
`paper/`). The draft is not peer reviewed.

## Citation

See [CITATION.cff](CITATION.cff).

## Licence

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
