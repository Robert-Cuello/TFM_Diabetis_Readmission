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
- GEE and CWGEE are planned statistical reference models.
- Compare statistical models with multiple ML algorithms.
- Evaluate both encounter-level and patient-weighted performance.
- Do not treat sample weighting as equivalent to GEE/CWGEE.

## Coding instructions
- Prioritize scientific correctness and reproducibility.
- Preserve existing code wherever possible.
- Do not change methodological decisions without approval.
- Explain proposed modifications before major changes.
- Run relevant checks after modifications.
- Report changed files, tests, and unresolved issues.
- Read docs/methodological_decisions.md before making changes
  that affect data preparation or modeling.
