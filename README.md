# Behind the Average

**What does an "average wage" describe: a typical county, or a typical worker?** The answer changes the ranking of
U.S. industries. Information (tech and media) pays seventh of 19 private sectors when every county gets one vote,
and first when every worker gets one.

[Project page](https://audreylyu.github.io/bls-wage-story/) ·
[Live app](https://behind-the-average-195621502085.us-central1.run.app) ·
[Paper (PDF)](reports/report/report.pdf) ·
[Video](https://youtu.be/peWPuoM-YkU)

![County and worker averages by sector, and how the ranking changes](reports/figures/paper/fig1_teaser.png)

## Findings

| Question | Answer |
|---|---|
| Did pay really jump in April 2020? | No. Low-paid workers lost their jobs and left the average. |
| How far apart are the typical county and the typical worker? | In tech, 174%. Half of the tech payroll that BLS publishes by county comes from seven counties. |
| Does a bigger job cluster mean higher pay? | For software developers, yes. Across 255 occupations, the median correlation is close to zero. |
| Can a county's structure predict its wages? | Largely. Gradient boosting reaches R² 0.78 (log wages) on 626 counties it never saw; the best simple baseline reaches 0.68. |

## Method

- **Data.** Six public BLS programs and Census boundaries: 18 monthly series (2014–2025), wages in 3,143 counties for
  19 private sectors (2024), and pay percentiles for 831 occupations in 387 metro areas (May 2024).
- **Cleaning.** Nine steps, each logged with the problem it fixes and the rows it affects
  (`data/processed/cleaning_log.csv`). Missing October 2025 prices are never filled in.
- **Checks.** County-built averages are compared with BLS's own national totals. Every sector is within
  −5.7% to +3.5%, and the difference is traced to suppressed counties and to workers with no county recorded.
- **Model.** Whole counties are held out, so a county's other sectors cannot leak its wage level. Wage-derived
  features are excluded. Tuning uses grouped 5-fold cross-validation.

| Model, on held-out counties | RMSE (log) | MAE ($ per week) | R² (log) | Within ±20% |
|---|---|---|---|---|
| **Gradient boosting (selected)** | **0.235** | **187** | **0.78** | **72%** |
| Random forest | 0.245 | 198 | 0.76 | 69% |
| Ridge regression | 0.257 | 207 | 0.74 | 68% |
| Baseline: sector × state median | 0.282 | 233 | 0.68 | 62% |
| Baseline: sector median | 0.301 | 251 | 0.64 | 59% |

The bootstrap 95% interval for the selected model's R² is 0.76 to 0.80. It underpredicts a few very high-paying
hubs, such as finance in Manhattan.

## Run it

```bash
conda env create -f environment.yml && conda activate bls-wage-story
pip install -e . --no-deps
make test      # 31 checks: cleaning rules, both averages, charts, model, every app callback
make app       # the Dash app at http://127.0.0.1:8050
```

The repository includes the data, so both commands work offline. To rebuild everything from the source:

```bash
make fetch         # download from BLS
make data          # clean, engineer features, compute both averages
make model         # train and compare the models (about 2 minutes)
make experiments   # intervals, ablation, validation protocols (about 10 minutes)
make figures && make report
```

BLS revises some monthly series, so a new download can differ from the included snapshot.

## Layout

| Path | Contents |
|---|---|
| `src/blsstory/` | download, cleaning, both averages, model, experiments, charts |
| `app/` | Plotly Dash app: 19 interactive charts and a wage prediction tool |
| `notebooks/` | six executed notebooks, from data audit to experiments |
| `reports/` | the paper and its figures; every number is generated from the data |
| `models/` | trained model, metrics and experiment results |
| `tests/` | test suite |

## Credits

By Audrey Lyu. The work began as the individual final project of DSE 6000, Computing Platforms for Data Science, at
Wayne State University. Data: U.S. Bureau of Labor Statistics (CPI, CES, CPS, JOLTS, QCEW, OEWS, ECI) and U.S. Census
Bureau boundary files.
