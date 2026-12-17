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
- `notebooks/04_GEEs_Baselines.ipynb` evaluates the reference models. `src/GEE_baseline.R` fits them and `src/utils_evaluations.py` provides the evaluation functions.
- `notebooks/04b_GEE_Optimization.ipynb` runs the reduced, patient-grouped GEE search on the five internal folds of `train`.
- `tests/` contains the synthetic unit tests.

## Environment Setup

Create and activate the Conda environment from the repository root.

```bash
conda env create -f environment.yml
conda activate tfm_readmission
```

GEE fitting requires a second installation step after activation. Conda provides
R and the build tools. Install the R dependencies and the version of `multgee`
declared in `environment.yml` from CRAN into the environment's R library.

```bash
Rscript --vanilla -e '
  version <- Sys.getenv("MULTGEE_VERSION")
  stopifnot(nzchar(version))
  filename <- paste0("multgee_", version, ".tar.gz")
  mirror <- "https://cloud.r-project.org"
  install.packages(c("gnm", "VGAM", "Rcpp", "RcppArmadillo"), repos = mirror, lib = .Library)
  cran <- paste0(mirror, "/src/contrib/")
  tarball <- tempfile(fileext = ".tar.gz")
  status <- try(download.file(paste0(cran, filename), tarball, quiet = TRUE), silent = TRUE)
  if (!isTRUE(status == 0)) {
    download.file(paste0(cran, "Archive/multgee/", filename), tarball)
  }
  install.packages(tarball, repos = NULL, type = "source", lib = .Library)
  stopifnot(as.character(packageVersion("multgee", lib.loc = .Library)) == version)
'
```

Place the original dataset files in `data/raw/`. Run notebook 01 or `python -m src.data_preparation` from the repository root to prepare the cohort. Run notebook 02 or `python -m src.exploratory_data_analysis` for the descriptive analysis. Run notebook 03 before notebook 04 when preparing the inputs for the first time. Use `notebooks/` as the working directory for notebook execution.

Run the tests from the repository root with `python -m pytest`.

## Methodology

The analysis retains all eligible encounters. The patient-grouped splits and
internal cross-validation folds are defined. The multinomial GEE reference models
use `independence` and `time.exch` working association structures. Predictive
performance is evaluated per hospital encounter.

The descriptive analysis suggests that readmission rates vary with the number
of eligible encounters per patient. This motivated consideration of CWGEE for
possible informative cluster size (ICS). The evidence is descriptive, and formal
assessment of ICS and implementation of CWGEE remain outside the thesis scope.
Both are discussed as a methodological limitation and direction for future
research in [Methodological decisions](docs/methodological_decisions.md).

## Results

The GEE models, coefficient tables, validation predictions, metrics and figures are stored in `data/processed/modeling/gee_baseline/`. Notebook 04 runs `Rscript --vanilla src/GEE_baseline.R MODELING_DIR OUTPUT_DIR` when the fit summary is absent. It reuses the saved baseline predictions when the summary is present.

[Methodological decisions](docs/methodological_decisions.md) is the consolidated methodology reference and explains how to reconstruct derived datasets from the full cohort and patient manifest.

### Running the GEE search

After notebooks 01 and 03 have produced the cohort and patient manifest, run 04b from top to bottom. It uses `src/GEE_optimization.R --cv FITTING.csv EVALUATION.csv OUTPUT_DIR` for the search and reuses completed folds with valid predictions in `data/processed/modeling/gee_optimization_v1/`. The `--refit FITTING.csv OUTPUT_DIR` mode fits the selected specification when the final model is absent. When intentionally fitting new models, use a separate output directory. The directory also contains per-fit errors and logs, the fold summaries and the complete OOF probabilities. Previous results in `gee_cv/`, `gee_cv_recoded/` and `gee_benchmark/` retain their original specifications.

The technical benchmark compared prevalence, native and independence starts on two designs from internal fold 1. Native `bstart = NULL` was the fastest equivalent start in that run. Two simultaneous R processes with `OMP_NUM_THREADS=4` per process completed the same pair in about 222 seconds with equivalent probabilities and a peak sampled combined RSS of about 5.9 GiB. Those measurements apply to the benchmark machine and workload. The search uses that process configuration and the native start. The reference models in notebook 04 keep their original entry point and initialization sequence.
