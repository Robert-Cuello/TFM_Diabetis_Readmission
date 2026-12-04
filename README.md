# Hospital Readmission Prediction

Master's Thesis – MSc in Data Science

## Overview

This project focuses on predicting and interpreting
hospital readmission risk among inpatient admissions.

## Dataset

Diabetes 130-US Hospitals (1999–2008).

Source: UCI Machine Learning Repository.

## Project Structure

- `notebooks/01_Data_Preparation.ipynb` and `src/data_preparation.py` prepare the eligible cohort and write `data/processed/df_processed_all_encounters.csv`.
- `notebooks/02_Exploratory_Data_Analysis.ipynb` and `src/exploratory_data_analysis.py` describe the cohort. The script writes tables and figures to `results/tables/eda/` and `results/figures/eda/`.
- `notebooks/03_Preprocessing.ipynb` defines the patient splits and exports `partition_manifest.csv` and `statistical_inputs.csv` under `data/processed/modeling/`. `src/preprocessing.py` provides the reusable training and transformation functions.
- `notebooks/04_GEEs_Baselines.ipynb` evaluates the reference models. `src/GEE.R` fits them and `src/utils_evaluations.py` provides the evaluation functions.
- `tests/` contains the synthetic unit tests.

## Environment Setup

Create and activate the Python environment from the repository root.

```bash
conda env create -f environment.yml
conda activate tfm_readmission
```

For GEE fitting, install R with `Rscript` on your path and install `multgee` in R with `install.packages("multgee")`.

Place the original dataset files in `data/raw/`. Run notebook 01 or `python -m src.data_preparation` from the repository root to prepare the cohort. Run notebook 02 or `python -m src.exploratory_data_analysis` for the descriptive analysis. Run notebook 03 before notebook 04 when preparing the inputs for the first time. Use `notebooks/` as the working directory for notebook execution.

Run the tests from the repository root with `python -m pytest`.

## Methodology

The analysis retains all eligible encounters and uses patient-grouped splits and
cross-validation. The multinomial GEE reference models use `independence` and
`time.exch` working association structures. Predictive performance is evaluated
per hospital encounter.

The descriptive analysis suggests that readmission rates vary with the number
of eligible encounters per patient. This motivated consideration of CWGEE for
possible informative cluster size (ICS). The evidence is descriptive, and formal
assessment of ICS and implementation of CWGEE remain outside the thesis scope.
Both are discussed as a methodological limitation and direction for future
research in [Methodological decisions](docs/methodological_decisions.md).

## Results

The GEE models, coefficient tables, validation predictions, metrics and figures are stored in `data/processed/modeling/gee_baseline/`. Notebook 04 uses the saved fit summary, coefficients and predictions by default. Set `REFIT_GEE = True` only when intentionally fitting the models again.

[Methodological decisions](docs/methodological_decisions.md) describes how to reconstruct derived datasets from the full cohort and patient manifest. `Decisions metodològiques.docx` records earlier proposals for historical reference.
