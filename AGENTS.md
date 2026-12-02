# TFM — Diabetes Readmission Prediction

## Project objective
Predict hospital readmission risk at discharge using
the Diabetes 130-US Hospitals dataset.

## Methodological constraints
- The target is multiclass: NO, <30 and >30.
- The prediction is made at hospital discharge.
- Retain all eligible hospital encounters.
- Multiple encounters from the same patient are correlated.
- Patient-level grouping must be respected during validation.
- Never use information unavailable at prediction time.
- patient_nbr and encounter_id are identifiers, not predictors.
- Do not assume encounter_id is a verified chronological timestamp.
- Fit learned preprocessing transformations only on training data.
- Use multinomial GEE as the statistical reference.
- Compare statistical models with multiple ML algorithms.
- Evaluate predictive performance at the encounter level.
- Keep the descriptive analysis of cluster size and readmission. Formal
  assessment of informative cluster size (ICS) and implementation of CWGEE are
  outside the thesis scope and remain future research.

## Coding instructions
- Prioritize scientific correctness and reproducibility.
- Preserve existing code wherever possible.
- Do not change methodological decisions without approval.
- Explain proposed modifications before major changes.
- Run relevant checks after modifications.
- Report changed files, tests, and unresolved issues.
- Read docs/methodological_decisions.md before making changes
  that affect data preparation or modeling.
