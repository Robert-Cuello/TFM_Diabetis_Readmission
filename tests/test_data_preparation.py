"""Tests for preparing the eligible encounter dataset."""

import numpy as np
import pandas as pd
import pytest

from src.data_preparation import (
    add_derived_features, add_lab_features, correct_value_type, load_raw_data, main,
    map_icd9_group, prepare_oral_medication, select_eligible_encounters,
)


def test_eligible_encounters_preserve_order_and_repeated_patients():
    df = pd.DataFrame({
        "encounter_id": [20, 10, 30, 40, 50, 60, 70, 5, 80],
        "patient_nbr": [1, 2, 2, 2, 2, 2, 2, 1, 3],
        "discharge_disposition_id": [1, 11, 13, 14, 19, 20, 21, 18, 3],
        "admission_type_id": 1,
        "admission_source_id": 1,
        "race": [np.nan] + ["Caucasian"] * 8,
        "readmitted": ["NO"] * 7 + ["<30", ">30"],
    })
    eligible = select_eligible_encounters(correct_value_type(df))
    expected = pd.DataFrame({
        "encounter_id": [20, 5, 80],
        "patient_nbr": [1, 1, 3],
        "readmitted": [0, 1, 2],
    })
    pd.testing.assert_frame_equal(
        eligible[expected.columns].reset_index(drop=True), expected
    )
    assert eligible["race"].tolist() == ["Missing", "Caucasian", "Caucasian"]
    assert pd.isna(eligible.loc[7, "discharge_disposition_id"])


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("459.9", "Circulatory"), ("519.9", "Respiratory"), ("579.8", "Digestive"),
        ("629.9", "Genitourinary"), ("739.9", "Musculoskeletal"), ("239.9", "Neoplasms"),
        ("999.9", "Injury"), ("785.1", "Circulatory"), ("460.0", "Respiratory"),
        ("250.13", "Diabetes"), ("E812.0", "Other"), ("V58.6", "Other"),
        ("?", "Missing"), ("Missing", "Missing"), (np.nan, "Missing"), ("abc", "Other"),
    ],
)
def test_icd9_mapping(code, expected):
    assert map_icd9_group(code) == expected


def test_oral_counts_ignore_missing_and_preserve_insulin_categories():
    df = pd.DataFrame({
        "metformin": [np.nan, "Steady", "Down", "No"],
        "repaglinide": [pd.NA, "Up", "No", "No"],
        "insulin": ["Up", "Down", "Steady", "No"],
        "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
        "num_lab_procedures": 0, "num_procedures": 0,
        "num_medications": 0, "time_in_hospital": 1,
    })
    df, oral_meds_present = prepare_oral_medication(df)
    df = add_derived_features(df, oral_meds_present)
    assert df["oral_med_count"].tolist() == [0, 2, 1, 0]
    assert df["total_changes"].tolist() == [0, 1, 1, 0]
    assert df["insulin"].tolist() == ["Up", "Down", "Steady", "No"]


def test_unavailable_lab_results_keep_literal_category(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text(
        "admission_type_id,discharge_disposition_id,admission_source_id,A1Cresult,max_glu_serum\n"
        "1,1,1,None,?\n"
        "1,1,1,>8,Norm\n",
        encoding="utf-8",
    )
    df = correct_value_type(load_raw_data(path))
    df = add_lab_features(df)
    assert df.loc[0, ["A1Cresult", "max_glu_serum"]].tolist() == ["None", "None"]
    assert df.loc[0, ["a1c_measured", "glu_measured"]].tolist() == [0, 0]
    assert df.loc[0, ["a1c_level", "glu_level", "a1c_high", "glu_high"]].isna().all()
    assert df.loc[1, ["a1c_measured", "glu_measured", "a1c_level", "glu_level",
                      "a1c_high", "glu_high"]].tolist() == [1, 1, 3, 1, 1, 0]


def test_export_preserves_rows_columns_and_literal_lab_category(tmp_path):
    raw = pd.DataFrame({
        "encounter_id": [30, 15, 20],
        "patient_nbr": [1, 2, 1],
        "readmitted": [">30", "NO", "<30"],
        "A1Cresult": ["None", "Norm", ">8"],
        "max_glu_serum": "None",
        "admission_type_id": [1, 5, 3],
        "discharge_disposition_id": [1, 18, 3],
        "admission_source_id": [1, 9, 7],
        "race": "Caucasian", "medical_specialty": "InternalMedicine",
        "diag_1": "250.13", "diag_2": "786", "diag_3": "459.9",
        "age": "[60-70)",
        "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
        "num_lab_procedures": 0, "num_procedures": 0,
        "num_medications": 0, "time_in_hospital": 1,
    })
    raw_path = tmp_path / "data/raw/diabetic_data.csv"
    raw_path.parent.mkdir(parents=True)
    raw.to_csv(raw_path, index=False)

    main(tmp_path)

    output_path = tmp_path / "data/processed/df_processed_all_encounters.csv"
    admin_cols = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
    exported = pd.read_csv(
        output_path,
        keep_default_na=False,
        na_values=[""],
        dtype={column: str for column in [*admin_cols, "payer_code"]},
    )
    assert exported.columns.tolist() == raw.columns.tolist() + [
        "oral_med_count", "total_changes", "total_visits", "total_procedures",
        "medication_complexity", "a1c_measured", "glu_measured", "a1c_level",
        "glu_level", "a1c_high", "glu_high",
    ]
    expected = raw[[
        "encounter_id", "patient_nbr", "readmitted", "A1Cresult", "max_glu_serum",
    ]].assign(
        readmitted=[2, 0, 1]
    )
    pd.testing.assert_frame_equal(exported[expected.columns], expected)
    assert exported.loc[1, admin_cols].isna().all()
    assert exported.loc[0, admin_cols].tolist() == ["1.0", "1.0", "1.0"]
    assert exported.loc[2, admin_cols].tolist() == ["3.0", "3.0", "7.0"]
