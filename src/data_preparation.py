"""Prepare the eligible encounters from the original Diabetes 130-US Hospitals CSV."""

from pathlib import Path

import numpy as np
import pandas as pd


readmitted_codes = {"NO": 0, "<30": 1, ">30": 2}
excluded_discharge_ids = [11, 13, 14, 19, 20, 21]

# Keep both identifiers as metadata for validation and patient grouping.
metadata_columns = ["encounter_id", "patient_nbr"]


def load_raw_data(path):
    return pd.read_csv(
        path,
        na_values=["?"],
        keep_default_na=False,
        dtype={"payer_code": str},
    )


def correct_value_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms the codes and values that represent NaN in this dataset
    """

    df = df.copy()
    # In the following columns, this numbers indicate missing information:
    missing_codes = {
        "admission_type_id": [5, 6, 8],
        "discharge_disposition_id": [18, 25, 26],
        "admission_source_id": [9, 15, 17, 20, 21],
    }

    for column, codes in missing_codes.items():
        df[column] = df[column].replace(codes, np.nan)

    # Keep unavailable lab results as an explicit category.
    for col in ["max_glu_serum", "A1Cresult"]:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    return df


def select_eligible_encounters(df):
    df = df.assign(
        readmitted=df["readmitted"].map(readmitted_codes),
        race=df["race"].fillna("Missing"),
    )

    # Exclude encounters ending in death or hospice discharge.
    return df.loc[~df["discharge_disposition_id"].isin(excluded_discharge_ids)]


def map_icd9_group(val):
    """
    Maps ICD-9 codes to fixed diagnosis groups based on Strack et al. (2014).
    """
    if pd.isna(val) or val == "?" or val == "Missing":
        return "Missing"

    val_str = str(val).strip()

    if val_str.startswith(("E", "V")):
        return "Other"

    if val_str.startswith("250"):
        return "Diabetes"

    try:
        num = int(float(val_str))  # Compare the three-digit ICD-9 category.
    except (ValueError, OverflowError):
        return "Other"

    if (390 <= num <= 459) or (num == 785):
        return "Circulatory"
    if (460 <= num <= 519) or (num == 786):
        return "Respiratory"
    if (520 <= num <= 579) or (num == 787):
        return "Digestive"
    if (580 <= num <= 629) or (num == 788):
        return "Genitourinary"
    if 710 <= num <= 739:
        return "Musculoskeletal"
    if 140 <= num <= 239:
        return "Neoplasms"
    if 800 <= num <= 999:
        return "Injury"

    return "Other"


def prepare_specialty_and_diagnoses(df):
    df = df.copy()
    # Normalize missing specialties without learning category frequencies.
    df["medical_specialty"] = (
        df["medical_specialty"].fillna("Missing").replace("?", "Missing")
    )

    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].apply(map_icd9_group)

    return df


def simplify_med_status(x):
    """
    Simplifies oral medication status labels by unifying
    'Up' and 'Down' modifications into a single category ('Change').
    """

    if pd.isna(x):
        return x
    if x == "No":
        return "No"
    if x == "Steady":
        return "Steady"
    if x in ["Up", "Down"]:
        return "Change"
    return x


def prepare_oral_medication(df):
    df = df.copy()
    oral_med_cols = [
        "metformin",
        "repaglinide",
        "nateglinide",
        "chlorpropamide",
        "glimepiride",
        "acetohexamide",
        "glipizide",
        "glyburide",
        "tolbutamide",
        "pioglitazone",
        "rosiglitazone",
        "acarbose",
        "miglitol",
        "troglitazone",
        "tolazamide",
        "glyburide-metformin",
        "glipizide-metformin",
        "glimepiride-pioglitazone",
        "metformin-rosiglitazone",
        "metformin-pioglitazone",
    ]

    oral_meds_present = [c for c in oral_med_cols if c in df.columns]

    for col in oral_meds_present:
        df[col] = df[col].apply(simplify_med_status)

    return df, oral_meds_present


# Feature engineering

def add_derived_features(df, oral_meds_present):
    df = df.copy()
    df["oral_med_count"] = df[oral_meds_present].isin(["Steady", "Change"]).sum(axis=1)

    df["total_changes"] = (df[oral_meds_present] == "Change").sum(axis=1)

    df["total_visits"] = (
        df["number_outpatient"].fillna(0)
        + df["number_emergency"].fillna(0)
        + df["number_inpatient"].fillna(0)
    )

    df["total_procedures"] = df["num_lab_procedures"].fillna(0) + df[
        "num_procedures"
    ].fillna(0)

    df["medication_complexity"] = df["num_medications"] / (df["time_in_hospital"])

    return df


def map_a1c_level(x):
    """
    Maps HbA1c categorical results to an ordinal integer scale (0-3).
    """
    if pd.isna(x) or x == "None":
        return np.nan
    if x == "Norm":
        return 1
    if x == ">7":
        return 2
    if x == ">8":
        return 3
    return 0


def map_glu_level(x):
    """
    Maps glucose categorical results to an ordinal integer scale (0-3).
    """
    if pd.isna(x) or x == "None":
        return np.nan
    if x == "Norm":
        return 1
    if x == ">200":
        return 2
    if x == ">300":
        return 3
    return 0


def add_lab_features(df):
    df = df.copy()
    # First approach is whether a result is available in the dataset.
    df["a1c_measured"] = (df["A1Cresult"] != "None").astype(int)
    df["glu_measured"] = (df["max_glu_serum"] != "None").astype(int)

    # Second approach is the level of the measurement, ordered
    df["a1c_level"] = df["A1Cresult"].apply(map_a1c_level)
    df["glu_level"] = df["max_glu_serum"].apply(map_glu_level)

    # Third approach is whether the measurement is high or not
    df["a1c_high"] = df["A1Cresult"].map({"Norm": 0, ">7": 1, ">8": 1})

    df["glu_high"] = df["max_glu_serum"].map({"Norm": 0, ">200": 1, ">300": 1})

    return df


def prepare_age_and_data_types(df):
    df = df.copy()
    # Convert age bins into numerical middleground continuous values
    age_map = {
        "[0-10)": 5,
        "[10-20)": 15,
        "[20-30)": 25,
        "[30-40)": 35,
        "[40-50)": 45,
        "[50-60)": 55,
        "[60-70)": 65,
        "[70-80)": 75,
        "[80-90)": 85,
        "[90-100)": 95,
    }

    df["age"] = df["age"].map(age_map)

    # Correct the data types of the columns that require so
    binary_mappings = {
        "gender": {"Male": 1, "Female": 0, "Unknown/Invalid": np.nan},
        "change": {"Ch": 1, "No": 0},
        "diabetesMed": {"Yes": 1, "No": 0},
    }

    for col, mapping in binary_mappings.items():
        if col in df.columns:
            df[col] = df[col].map(mapping).astype("Int64")

    id_cols = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
    for col in id_cols:
        if col in df.columns:
            df[col] = df[col].astype("string")

    return df


def validate_prepared_encounters(df):
    assert not df[metadata_columns].isna().any().any(), (
        "Missing encounter or patient identifier"
    )
    assert df["encounter_id"].is_unique, "Duplicate encounter identifiers"
    assert df["readmitted"].isin(readmitted_codes.values()).all(), (
        "Missing or invalid readmission label"
    )


def main(root=Path(__file__).resolve().parents[1]):
    # Load the dataset, normalize missing values and retain eligible encounters.
    df_raw = load_raw_data(root / "data/raw/diabetic_data.csv")
    df = correct_value_type(df_raw)
    df = select_eligible_encounters(df)

    # Prepare specialties, diagnoses and oral medication categories.
    df = prepare_specialty_and_diagnoses(df)
    df, oral_meds_present = prepare_oral_medication(df)

    # Feature engineering and final data types.
    df = add_derived_features(df, oral_meds_present)
    df = add_lab_features(df)
    df = prepare_age_and_data_types(df)

    # Validate the cohort and export it for later phases.
    validate_prepared_encounters(df)
    output_path = root / "data/processed/df_processed_all_encounters.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Exported: {output_path} ({len(df):,} rows, {len(df.columns)} columns)")


if __name__ == "__main__":
    main()
