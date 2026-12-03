"""Tests for the preprocessing rules shared by modeling experiments."""

from math import sqrt

import pandas as pd
import pytest

from src.preprocessing import (
    apply_rare_categories,
    fit_preprocessing,
    learn_rare_categories,
    preprocess,
    transform_data,
)


def test_rare_specialties_count_encounters_and_admin_codes_count_patients():
    train = pd.DataFrame({
        "patient_nbr": list(range(15)) + [15] * 485 + [16, 17, 18],
        "medical_specialty": ["Common"] * 500 + ["Rare", "Missing", "Other"],
        "admission_type_id": ["01"] * 15 + ["02"] * 486 + ["Missing", "Other"],
    })
    rules = learn_rare_categories(train, ["medical_specialty", "admission_type_id"])

    assert rules == {"medical_specialty": ["Rare"], "admission_type_id": ["02"]}
    grouped = apply_rare_categories(train, rules)
    assert grouped["medical_specialty"].value_counts().to_dict() == {
        "Common": 500, "Other": 2, "Missing": 1,
    }
    assert grouped["admission_type_id"].value_counts().to_dict() == {
        "01": 15, "Other": 487, "Missing": 1,
    }


def test_imputation_and_scaling_use_only_training_values():
    train = pd.DataFrame({
        "time_in_hospital": [1.0, 1.0, 4.0],
        "change": [1, 1, 0],
    })
    validation = pd.DataFrame({
        "time_in_hospital": [None, 10.0, 13.0],
        "change": [None, 0, 0],
    })
    X_train, X_validation, _ = preprocess(
        train, validation, ["time_in_hospital"], ["change"], [],
    )

    # Training median is 1, mean is 2, and standard deviation is sqrt(2).
    assert X_train["time_in_hospital"].tolist() == pytest.approx([-1 / sqrt(2), -1 / sqrt(2), sqrt(2)])
    assert X_validation["time_in_hospital"].tolist() == pytest.approx([-1 / sqrt(2), 8 / sqrt(2), 11 / sqrt(2)])
    assert X_validation["change"].tolist() == [1, 0, 0]


def test_unseen_levels_and_missing_categories_follow_fitted_support():
    train = pd.DataFrame({
        "race": ["Caucasian", "Caucasian", "Other", "Other"],
        "A1Cresult": ["None", "Norm", "None", None],
    })
    validation = pd.DataFrame({
        "race": ["Unseen", None, "Caucasian"],
        "A1Cresult": [None, "Unseen", "None"],
    })
    columns = ["race", "A1Cresult"]
    _, statistical, _ = preprocess(train, validation, [], [], columns)
    _, tree, _ = preprocess(train, validation, [], [], columns, statistical=False)

    assert statistical["race_Other"].tolist() == [1, 0, 0]
    assert statistical[["A1Cresult_Missing", "A1Cresult_Norm"]].values.tolist() == [
        [1, 0], [0, 0], [0, 0],
    ]
    assert tree[["race_Caucasian", "race_Other"]].values.tolist() == [
        [0, 1], [0, 0], [1, 0],
    ]
    assert tree[["A1Cresult_Missing", "A1Cresult_None", "A1Cresult_Norm"]].values.tolist() == [
        [1, 0, 0], [0, 0, 0], [0, 1, 0],
    ]


def test_statistical_and_tree_designs_keep_different_columns_and_scales():
    train = pd.DataFrame({
        "age": [40, 60],
        "change": [1, 1],
        "race": ["Zulu", "Alpha"],
    })
    statistical, _ = fit_preprocessing(train, ["age"], ["change"], ["race"])
    tree, _ = fit_preprocessing(train, ["age"], ["change"], ["race"], statistical=False)

    assert statistical.columns.tolist() == ["age", "race_Zulu"]
    assert statistical.values.tolist() == [[-1, 1], [1, 0]]
    assert tree.columns.tolist() == ["age", "change", "race_Alpha", "race_Zulu"]
    assert tree.values.tolist() == [[40, 1, 0, 1], [60, 1, 1, 0]]


def test_transform_new_rows_reuses_the_fitted_design_and_preserves_row_order():
    train = pd.DataFrame({
        "age": [40, 60],
        "change": [1, 1],
        "race": ["Alpha", "Beta"],
    })
    X_train, fitted = fit_preprocessing(train, ["age"], ["change"], ["race"])
    new_data = pd.DataFrame({
        "encounter_id": [20, 10],
        "race": ["Beta", "Beta"],
        "change": [1, 0],
        "age": [80, 20],
    }, index=[9, 4])

    transformed = transform_data(new_data, fitted)

    assert transformed.index.tolist() == [9, 4]
    assert transformed.columns.tolist() == X_train.columns.tolist()
    assert transformed.values.tolist() == [[3, 1], [-3, 1]]
