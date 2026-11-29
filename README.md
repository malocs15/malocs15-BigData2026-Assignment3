# Assignment 3 — Explainable Wine Quality Inference

Big Data Analytics Techniques and Applications, Fall 2026.

## Setup
Python 3.12. Put `train.csv` and `test.csv` (from the Kaggle Data tab) in the repository root.
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## Reproduce the submissions
```bash
.venv/bin/python src/sub_v1.py submissions/v1_ridge_lgbm_blend.csv   # v1: Ridge + LGBM blend
.venv/bin/python src/train.py                                         # v2_* and v3_* submissions
.venv/bin/python src/variants.py                                      # v4_*: v3 models with other CV seeds (parallel, ~1.5 min)
```
All randomness is seeded (CV seeds 42, 7, 2026), so the outputs are byte-identical.

| File | Model | CV QWK | Public LB |
|---|---|---|---|
| `submissions/v1_ridge_lgbm_blend.csv` | Ridge + LightGBM, thresholds | 0.4138 | 0.4428 |
| `submissions/v2_cbm.csv` | Concept-bottleneck model (intrinsic) | 0.4160 | 0.4329 |
| `submissions/v2_blend.csv` | CBM + EBM + LightGBM, thresholds | 0.4166 | 0.4387 |
| `submissions/v3_cbm.csv` | CBM, improved threshold search | 0.4198 | 0.4427 |
| `submissions/v3_cbm_lgbm.csv` | CBM + LightGBM, improved threshold search | 0.4215 | 0.4423 |

`submissions/v4_*.csv`: the v3 models retrained with other seed triples (CV 0.4199–0.4220); they differ from v3 on 8–144 of the 10,000 test wines.

| File | CV QWK | Public LB |
|---|---|---|
| `submissions/v4_cbm_lgbm_s11-12-13.csv` | 0.4220 | 0.4460 |
| `submissions/v4_cbm_lgbm_s21-22-23.csv` | 0.4212 | 0.4470 |
| `submissions/v4_cbm_lgbm_s1-2-3.csv` | 0.4213 | – |
| `submissions/v4_cbm_s21-22-23.csv` | 0.4199 | 0.4440 |
| `submissions/v4_cbm_s1-2-3.csv` | 0.4203 | 0.4433 |
| `submissions/v4_cbm_s11-12-13.csv` | 0.4209 | – |
| `submissions/v4_cbm_lgbm_s21-22-23.csv` | 0.4212 | 0.4470 |
| `submissions/v4_cbm_s1-2-3.csv` | 0.4203 | 0.4433 |
| `submissions/v4_cbm_s21-22-23.csv` | 0.4199 | 0.4440 |

Thresholds: v1/v2 use Nelder-Mead only (`fit_t_nm`); v3 adds a coordinate search (`fit_t`), which escapes the local optimum where Nelder-Mead stops.

## Report figures and analysis
```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace assignment3.ipynb
```
Figures are written to `figures/`.

## Report
`report/report.tex` → `report/Asg3_315551818.pdf` (build: `cd report && latexmk -pdf report.tex`).

## Code
- `src/common.py`: data loading, QWK metric, threshold optimisation, CV
- `src/concept_model.py`: concept-bottleneck model (features → wine concepts → quality)
- `src/models.py`: model configurations
- `src/train.py`: final training and submission files
