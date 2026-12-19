# Hospital Readmission Prediction

Master's Thesis – MSc in Data Science  
Universitat Oberta de Catalunya (UOC)

## Overview

This project aims to predict hospital readmission risk at discharge among
patients with diabetes, with particular emphasis on early readmission.

The task is formulated as a multiclass classification problem with three
outcomes:

- NO: No recorded readmission.
- <30: Readmission within 30 days.
- >30: Readmission after 30 days.

Statistical and machine learning models are compared in terms of predictive
performance, probability estimation and their ability to prioritize
encounters at higher risk of early readmission.

## Dataset

Diabetes 130-US Hospitals (1999–2008).

Source: UCI Machine Learning Repository.

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999-2008 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J.

After applying the eligibility criteria and data preparation procedures,
the final cohort comprises 99,343 hospital encounters from 69,990 patients.

## Methodology

- All eligible hospital encounters are retained as individual prediction
  instances.
- Training, validation and test partitions are grouped by patient to prevent
  patient-level data leakage.
- Model optimization uses five patient-grouped cross-validation folds within
  the training partition.
- Preprocessing parameters are estimated exclusively from the corresponding
  fitting data.
- Multinomial Generalized Estimating Equations (GEE), CatBoost and Random
  Forest are evaluated.
- Alternative predictor sets, sampling strategies and model configurations
  are explored.
- Average precision for early readmission is the primary model selection
  metric, complemented by the Brier score and multiclass log loss.
- Class-specific decision weights are selected using out-of-fold predictions.
- Finalist models are compared on the validation partition, and the selected
  model is evaluated on the independent test partition.
- SHAP values are used to interpret global and individual model predictions.

## Project Structure

| Notebook | Description |
|---|---|
| `01_Data_Preparation` | Cohort preparation and eligibility criteria. |
| `02_Exploratory_Data_Analysis` | Descriptive and exploratory analysis. |
| `03_Preprocessing` | Patient-grouped partitions, cross-validation folds and preprocessing. |
| `04_GEEs_Baselines` | Multinomial GEE reference models with independence and time.exch association structures. |
| `04b_GEE_Optimization` | GEE specification search and decision weight selection. |
| `05a_CatBoost` | CatBoost optimization and decision weight selection. |
| `05b_Random_Forest` | Random Forest optimization and decision weight selection. |
| `06_Model_Comparison` | Comparison of finalist models on the validation partition. |
| `07_Final_Comparison` | Final evaluation of the selected model on the test partition. |
| `08_SHAP_Explainability` | Global and individual model explanations using SHAP. |

Additional directories:

- `src/`: reusable data preparation, preprocessing, evaluation and GEE fitting code.
- `tests/`: unit tests.
- `data/raw/`: original dataset files.
- `data/processed/`: processed datasets, trained models, predictions and intermediate results.
- `results/tables/`: exported tables.
- `results/figures/`: exported figures.

## Environment Setup

From the repository root, create and activate the Conda environment.

```bash
conda env create -f environment.yml
conda activate tfm_readmission
```

Use the Python kernel associated with `tfm_readmission` for the notebooks.
CatBoost training uses GPU acceleration and requires a compatible NVIDIA
GPU and driver configuration.

### R for GEE fitting

Install R 4.6.2 separately using the [CRAN installation guide](https://cran.r-project.org/doc/manuals/r-release/R-admin.html).
Ensure that its `Rscript` is on `PATH` after activating Conda. Then install
`multgee` 1.9.0 from CRAN and verify both versions.

```bash
Rscript --vanilla -e 'install.packages("multgee", repos = "https://cloud.r-project.org")'
Rscript --vanilla -e 'stopifnot(getRversion() == "4.6.2", packageVersion("multgee") == "1.9.0")'
```

If CRAN serves a newer release, use the 1.9.0 source from the
[CRAN package archive](https://cran.r-project.org/src/contrib/Archive/multgee/).
Install its dependencies (`gnm`, `VGAM`, `Rcpp`, and `RcppArmadillo`) from CRAN
before installing the downloaded tarball. Source installation requires the
platform's R build tools.

```bash
Rscript --vanilla -e 'install.packages(c("gnm", "VGAM", "Rcpp", "RcppArmadillo"), repos = "https://cloud.r-project.org")'
Rscript --vanilla -e 'install.packages("multgee_1.9.0.tar.gz", repos = NULL, type = "source")'
```

## Execution

1. Place `diabetic_data.csv` in `data/raw/`.
2. Activate the `tfm_readmission` environment.
3. Use `notebooks/` as the working directory. Run 01, 02, 03, 04, 04b, 05a,
   05b, 06, 07, and 08 in that order.

The modeling notebooks reuse existing valid experimental artifacts when
available and fit the required models when they are absent. Interrupted
hyperparameter searches can be resumed from saved results.

Generated datasets, trained models and exported results are excluded from
Git and are produced during notebook execution.

### Standalone scripts

To prepare the cohort and export the exploratory analysis from the repository
root, run these scripts in order.

```bash
python src/data_preparation.py
python src/exploratory_data_analysis.py
```

The first script writes `data/processed/df_processed_all_encounters.csv`.
The second reads that dataset and writes tables to `results/tables/eda/`
and figures to `results/figures/eda/`.

When a baseline GEE fit is needed, notebook 04 invokes `src/GEE_baseline.R`
with the modeling directory containing notebook 03's `statistical_inputs.csv`
and an output directory. Notebook 04b invokes `src/GEE_optimization.R` with
`--cv` for a fold's fitting and evaluation inputs or `--refit` for the selected
full-training design. It prepares the input files and supplies the output
directory.

### Tests

Run the unit tests from the repository root.

```bash
python -m pytest
```

## Main Results

CatBoost achieved the best probabilistic performance on the validation
partition and was selected for final evaluation.

| Model | Early-readmission AP | Brier score | Log loss |
|---|---:|---:|---:|
| CatBoost | 0.2314 | 0.0959 | 0.8731 |
| Random Forest | 0.2263 | 0.0967 | 0.8805 |
| Optimized GEE | 0.2181 | 0.0967 | 0.8888 |

On the test partition, CatBoost achieved:

- Early-readmission average precision: 0.2278.
- Early-readmission ROC AUC: 0.6736.
- Early-readmission Brier score: 0.0960.
- Multiclass log loss: 0.8811.

Prioritizing the 10% of encounters with the highest estimated
early-readmission probability identified 23.58% of observed early
readmissions.

SHAP analysis identified previous inpatient admissions and discharge
destination as the most influential predictors of early readmission
within the selected model.

## Limitations

The selected model demonstrates moderate discrimination and an ability
to prioritize early readmissions above random selection.

However, predictive performance is limited, external validation has not
been conducted, and clinical utility has not been established.
SHAP explanations describe model predictions rather than causal effects.

## License

Copyright © 2026 Robert Cuello López.

This work is licensed under the [Creative Commons Attribution-NonCommercial
4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/).

The original dataset is subject to its own CC BY 4.0 license.
