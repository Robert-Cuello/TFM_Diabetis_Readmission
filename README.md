# Hospital Readmission Prediction

Master's Thesis – MSc in Data Science

## Overview

This project focuses on predicting and interpreting
hospital readmission risk among inpatient admissions.

## Dataset

Diabetes 130-US Hospitals (1999–2008).

Source: UCI Machine Learning Repository.

## Project Structure

## Environment Setup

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
