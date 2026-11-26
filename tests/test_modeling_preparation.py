"""Tests for notebook regressions and patient-level modeling preparation."""

import ast
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from statsmodels.genmod.generalized_estimating_equations import NominalGEE

from src.modeling_preparation import (
    ADMINISTRATIVE, BINARY, CATEGORICAL, ENCOUNTER, NUMERIC, PATIENT, TARGET,
    assign_splits, build_preprocessor, cluster_metadata, design_diagnostics,
    historical_cohort, iter_cv_folds, load_encounters, make_cv_manifest,
    make_split_manifest, statistical_matrix,
)


def _preparation_cell(cell_id):
    path = Path(__file__).resolve().parents[1] / "notebooks/01_Data_Preparation.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "".join(next(cell["source"] for cell in notebook["cells"] if cell["id"] == cell_id))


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
def test_icd9_notebook_mapping(code, expected):
    node = ast.parse(_preparation_cell("fc8f4bdc")).body[0]
    namespace = {"pd": pd}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<notebook>", "exec"), namespace)
    assert namespace["map_icd9_group"](code) == expected


def test_oral_counts_in_notebook_ignore_missing():
    frame = pd.DataFrame({
        "drug_a": [np.nan, "Steady", "Change", "No"],
        "drug_b": [pd.NA, "Change", "No", "No"],
        "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
        "num_lab_procedures": 0, "num_procedures": 0,
        "num_medications": 0, "time_in_hospital": 1,
    })
    exec(_preparation_cell("2fe6908f"), {"df": frame, "oral_meds_present": ["drug_a", "drug_b"]})
    assert frame["oral_med_count"].tolist() == [0, 2, 1, 0]
    assert frame["total_changes"].tolist() == [0, 1, 1, 0]


@pytest.fixture
def encounters():
    n = 210
    values = np.arange(n)
    frame = pd.DataFrame({
        ENCOUNTER: 1000 + values, PATIENT: values // 3, TARGET: values % 3,
        **{column: values + i for i, column in enumerate(NUMERIC)},
        **{column: values % 2 for column in BINARY},
        **{column: np.where(values % 3 == 0, "Alternate", "Main") for column in CATEGORICAL},
    })
    frame["A1Cresult"] = np.where(values % 3 == 0, "Norm", "None")
    frame["max_glu_serum"] = "None"
    return frame


def test_patient_group_manifests_are_stable_and_inherited(encounters):
    manifest = make_split_manifest(encounters)
    pd.testing.assert_frame_equal(manifest, make_split_manifest(encounters.iloc[::-1]))
    full = assign_splits(encounters, manifest)
    assert full[ENCOUNTER].tolist() == encounters[ENCOUNTER].tolist()
    assert full.groupby(PATIENT)["split"].nunique().eq(1).all()
    assert not full["split"].isna().any()
    historical = historical_cohort(full)
    assert historical[PATIENT].is_unique
    assert historical.set_index(PATIENT)["split"].equals(manifest.set_index(PATIENT)["split"])
    train = full.loc[full["split"].eq("train")]
    inner = make_cv_manifest(train)
    pd.testing.assert_frame_equal(inner, make_cv_manifest(train.iloc[::-1]))
    seen = []
    for dev, validation in iter_cv_folds(train, inner):
        assert set(train.iloc[dev][PATIENT]).isdisjoint(train.iloc[validation][PATIENT])
        assert set(train.iloc[validation][TARGET]) == {0, 1, 2}
        seen.extend(validation)
    assert sorted(seen) == list(range(len(train)))
    with pytest.raises(ValueError, match="master training"):
        make_cv_manifest(full)


def test_cluster_weights_and_order(encounters):
    full = assign_splits(encounters, make_split_manifest(encounters))
    meta = cluster_metadata(full)
    assert meta.index.tolist() == full[ENCOUNTER].tolist()
    assert meta[TARGET].tolist() == full[TARGET].tolist()
    assert meta["cluster_size"].eq(3).all()
    np.testing.assert_allclose(meta.groupby(PATIENT)["cluster_weight"].sum(), 1)
    assert cluster_metadata(historical_cohort(full))["cluster_weight"].eq(1).all()


def test_read_preserves_literal_none(tmp_path):
    path = tmp_path / "lab.csv"
    path.write_text("A1Cresult,max_glu_serum,admission_source_id\nNone,Norm,01\n,,-\n")
    data = load_encounters(path)
    assert data.loc[0, "A1Cresult"] == "None"
    assert data.loc[0, "admission_source_id"] == "01"
    assert pd.isna(data.loc[1, "A1Cresult"])


def test_preprocessor_fit_is_independent_of_validation(encounters):
    train = encounters.iloc[:150].copy()
    validation = encounters.iloc[150:].copy()
    one_patient = train[PATIENT].eq(train[PATIENT].iloc[0])
    train.loc[one_patient, ADMINISTRATIVE[0]] = "Rare"
    train.loc[train.index[4], ADMINISTRATIVE[0]] = None
    train.loc[one_patient, "medical_specialty"] = "Small"
    stats = build_preprocessor(specialty_min_encounters=4, admin_min_patients=2).fit(train)
    initial = joblib.hash(stats)
    validation.loc[:, [ADMINISTRATIVE[0], "medical_specialty", "insulin"]] = "Unseen"
    validation.loc[validation.index[1], ADMINISTRATIVE[0]] = None
    validation.loc[:, "age"] = 1000
    validation.loc[:, TARGET] = 2
    X = statistical_matrix(stats, validation)
    grouped = stats.named_steps["categories"]
    assert grouped.grouped_levels_[ADMINISTRATIVE[0]] == ["Rare"]
    assert grouped.grouped_levels_["medical_specialty"] == ["Small"]
    report = grouped.mapping_report(validation).set_index(["variable", "event"])
    assert report.loc[(ADMINISTRATIVE[0], "unseen"), "mapped_to"] == "Other"
    assert report.loc[(ADMINISTRATIVE[0], "missing"), "mapped_to"] == "Missing"
    assert report.loc[("insulin", "unseen"), "mapped_to"] == grouped.references_["insulin"]
    assert all(column not in X for column in (PATIENT, ENCOUNTER, TARGET, "cluster_weight"))
    assert X.index.tolist() == validation[ENCOUNTER].tolist()
    assert joblib.hash(stats) == initial
    np.testing.assert_array_equal(stats.named_steps["columns"].named_transformers_["numeric"]
                                  .named_steps["scale"].mean_, train[list(NUMERIC)].mean())


def test_tree_encoder_has_no_scaler_and_unknown_block_is_zero(encounters):
    train = encounters.iloc[:150]
    tree = build_preprocessor(statistical=False, specialty_min_encounters=4, admin_min_patients=2).fit(train)
    prediction = encounters.iloc[150:151].assign(insulin="Unseen")
    X = tree.transform(prediction).toarray()
    features = tree.get_feature_names_out()
    assert "scale" not in tree.named_steps["columns"].named_transformers_["numeric"].named_steps
    assert np.count_nonzero(X[0, np.char.startswith(features.astype(str), "insulin_")]) == 0
    assert X[0, list(features).index("age")] == prediction["age"].iloc[0]
    assert "insulin_Main" in features and "insulin_Alternate" in features
    assert "All-zero block" in tree.named_steps["categories"].mapping_report(prediction)["mapped_to"].values


def test_design_reports_exact_alias_without_dropping_it():
    X = pd.DataFrame({"first": [1, 2, 3], "copy": [1, 2, 3], "sum": [2, 4, 6]})
    result = design_diagnostics(X)
    assert result["rank"] == 1
    assert result["duplicate_columns"] == ["copy"]
    assert len(result["rank_deficient_columns"]) == 2
    assert X.shape[1] == 3


def test_nominal_gee_synthetic_expansion_and_target_reference():
    y = np.array([0, 1, 2, 0, 1, 2])
    groups = np.repeat([1, 2], 3)
    X = pd.DataFrame({"value": [1, 2, 3, 4, 5, 6]})
    model = NominalGEE(y, X, groups)
    assert model.exog.shape == (12, 2)
    assert model.endog_values.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(model.endog.reshape(-1, 2), y[:, None] == [0, 1])
    assert all("value" in name for name in model.exog_names)
    with_constant = NominalGEE(y, X.assign(intercept=1), groups)
    assert with_constant.exog.shape == (12, 4)
    assert sum("intercept" in name for name in with_constant.exog_names) == 2
