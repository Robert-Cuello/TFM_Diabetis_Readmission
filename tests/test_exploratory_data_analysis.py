import numpy as np
import pandas as pd
import pytest

from src.exploratory_data_analysis import (
    compute_cramers_v, summarize_cluster_sizes, summarize_cohort_targets,
)


def test_cramers_v_uses_complete_pairs():
    first = pd.Series(["a"] * 4 + ["b"] * 4 + ["a", None])
    second = pd.Series(["A"] * 4 + ["B"] * 4 + [None, "B"])

    # With the existing 2-by-2 continuity correction, chi-square is 4.5 for 8 pairs.
    assert compute_cramers_v(first, second) == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("first", "second"),
    [(["a", "a"], ["x", "y"]), (["a", None], [None, "x"])],
)
def test_cramers_v_is_undefined_without_two_paired_categories(first, second):
    assert np.isnan(compute_cramers_v(pd.Series(first), pd.Series(second)))


def test_cluster_summary_distinguishes_patient_and_encounter_counts():
    encounters = pd.DataFrame({
        "patient_nbr": [1, 2, 2, 3, 3],
        "readmitted": [0, 0, 1, 1, 2],
    })
    summary, target, patients_by_band, band_percentages = summarize_cluster_sizes(encounters)

    assert summary.loc[2].to_dict() == {"Patients": 2, "Encounters": 4, "Encounters (%)": 80}
    assert target["Encounter counts"].loc[2].to_dict() == {
        "NO": 1, "<30": 2, ">30": 1, "Total": 4,
    }
    assert target["Within cluster size (%)"].loc[2].tolist() == [25, 50, 25]
    assert patients_by_band.loc["2"] == 2
    assert band_percentages.loc["2"].tolist() == [25, 50, 25]


def test_cohort_summary_uses_lowest_encounter_id_and_within_cohort_denominators():
    encounters = pd.DataFrame({
        "patient_nbr": [1, 2, 1, 2, 3],
        "encounter_id": [20, 5, 10, 15, 30],
        "readmitted": [1, 0, 0, 2, 0],
    })
    summary = summarize_cohort_targets(encounters)
    counts = summary["Encounter counts"]
    percentages = summary["Within-cohort (%)"]

    assert counts.loc["Historical cohort"].tolist() == [3, 0, 0, 3]
    assert counts.loc["Full cohort"].tolist() == [3, 1, 1, 5]
    assert counts.loc["Additional encounters"].tolist() == [0, 1, 1, 2]
    assert percentages.loc["Historical cohort"].tolist() == [100, 0, 0]
    assert percentages.loc["Additional encounters"].tolist() == [0, 50, 50]
