"""Cohort splitting, train-only preprocessing, diagnostics, and artifact I/O."""

import csv
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import qr, svdvals
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

PATIENT = "patient_nbr"
ENCOUNTER = "encounter_id"
TARGET = "readmitted"
TARGET_LABELS = {0: "NO", 1: "<30", 2: ">30"}
ADMINISTRATIVE = ("admission_type_id", "admission_source_id", "discharge_disposition_id")
NUMERIC = (
    "age", "number_outpatient", "number_emergency", "number_inpatient",
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_diagnoses", "oral_med_count", "total_changes",
)
BINARY = ("gender", "change", "diabetesMed")
CATEGORICAL = (
    "race", *ADMINISTRATIVE, "medical_specialty", "diag_1", "diag_2", "diag_3",
    "A1Cresult", "max_glu_serum", "insulin",
)
PREDICTORS = (*NUMERIC, *BINARY, *CATEGORICAL)
ORAL_MEDICATIONS = (
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
    "metformin-rosiglitazone", "metformin-pioglitazone",
)
MEDICATIONS = (*ORAL_MEDICATIONS, "insulin", "examide", "citoglipton")
SPLITS = ("train", "validation", "test")
SEED = 42


def load_encounters(path):
    """Read an encounter or modeling CSV without parsing literal None as null."""
    return pd.read_csv(
        path, keep_default_na=False, na_values=[""],
        dtype={name: str for name in (*ADMINISTRATIVE, "payer_code")},
    )


def validate_encounters(frame):
    """Check key uniqueness, group identifiers, target, and numeric validity."""
    required = {PATIENT, ENCOUNTER, TARGET, *PREDICTORS}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    ids = frame[[PATIENT, ENCOUNTER]]
    if len(frame) == 0 or ids.isna().any().any() or not ids[ENCOUNTER].is_unique:
        raise ValueError("Expected nonempty data, nonmissing IDs, and unique encounter IDs")
    if frame[TARGET].isna().any() or set(frame[TARGET]) != set(TARGET_LABELS):
        raise ValueError("Expected exactly the three readmission labels 0, 1, and 2")
    if np.isinf(frame.select_dtypes("number").to_numpy(dtype=float)).any():
        raise ValueError("Infinite values in encounter data")


def _patient_folds(frame, n_splits, seed):
    # Sorting makes the manifest reproducible after row reordering.
    ordered = frame.sort_values(ENCOUNTER).reset_index(drop=True)
    if ordered[PATIENT].isna().any() or not ordered[ENCOUNTER].is_unique:
        raise ValueError("Expected nonmissing patient IDs and unique encounter IDs")
    assigned = np.full(len(ordered), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, held_out) in enumerate(
        splitter.split(ordered[[ENCOUNTER]], ordered[TARGET], ordered[PATIENT])
    ):
        if (assigned[held_out] >= 0).any():
            raise ValueError("An encounter was assigned to more than one fold")
        if set(ordered.iloc[held_out][TARGET]) != set(TARGET_LABELS):
            raise ValueError(f"Fold {fold} does not contain every target class")
        assigned[held_out] = fold
    assignments = ordered[[PATIENT]].assign(fold=assigned)
    if (assigned < 0).any() or assignments.groupby(PATIENT)["fold"].nunique().max() != 1:
        raise ValueError("Invalid patient-level fold assignments")
    return assignments.drop_duplicates(PATIENT).sort_values(PATIENT).reset_index(drop=True)


def make_split_manifest(frame, seed=SEED):
    """Create the master patient manifest from the full eligible cohort."""
    manifest = _patient_folds(frame, 7, seed)
    manifest["split"] = manifest["fold"].map({0: "validation", 1: "test"}).fillna("train")
    return manifest


def assign_splits(frame, manifest):
    """Attach patient splits without changing the number or order of encounters."""
    split = frame[PATIENT].map(manifest.set_index(PATIENT)["split"])
    if split.isna().any() or not split.isin(SPLITS).all():
        raise ValueError("Every encounter needs a valid split")
    return frame.assign(split=split)


def historical_cohort(full):
    """Retain the lowest eligible encounter ID per patient as an operational rule."""
    return full.sort_values(ENCOUNTER).drop_duplicates(PATIENT).reset_index(drop=True)


def make_cv_manifest(train, seed=SEED):
    """Assign the five inner folds to patients from the master training split."""
    if set(train["split"]) != {"train"}:
        raise ValueError("Inner folds require the master training split")
    return _patient_folds(train, 5, seed).rename(columns={"fold": "cv_fold"})


def iter_cv_folds(train, manifest):
    """Yield positional train and validation indices from the saved inner manifest."""
    if set(train["split"]) != {"train"}:
        raise ValueError("Inner folds require the master training split")
    if set(train[PATIENT]) != set(manifest[PATIENT]):
        raise ValueError("Inner manifest patients must match the training patients")
    assignment = train[PATIENT].map(manifest.set_index(PATIENT)["cv_fold"])
    if assignment.isna().any() or set(assignment) != set(range(5)):
        raise ValueError("Invalid inner fold assignments")
    for fold in range(5):
        held_out = assignment.eq(fold).to_numpy()
        yield np.flatnonzero(~held_out), np.flatnonzero(held_out)


def cluster_metadata(cohort):
    """Return encounter-aligned outcome, identifiers, split, and retrospective weights."""
    meta = cohort[[ENCOUNTER, PATIENT, TARGET, "split"]].copy().set_index(ENCOUNTER)
    groups = meta.groupby(["split", PATIENT], sort=False)
    if meta.groupby(PATIENT)["split"].nunique().max() != 1 or not meta.index.is_unique:
        raise ValueError("Metadata has overlapping patients or duplicate encounters")
    meta["cluster_size"] = groups[TARGET].transform("size")
    meta["cluster_weight"] = 1 / meta["cluster_size"]
    weights = meta["cluster_weight"]
    if not np.isfinite(weights).all() or not weights.gt(0).all():
        raise ValueError("Cluster weights must be positive and finite")
    np.testing.assert_allclose(weights.groupby(meta[PATIENT]).sum(), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(weights.sum(), meta[PATIENT].nunique(), rtol=0, atol=1e-9)
    return meta


def _categorical_values(values):
    return values.astype("string").fillna("Missing")


def _reference(values):
    return values.value_counts().sort_index().idxmax()


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    """Learn support on training data and map new values without changing the fit."""

    def __init__(self, specialty_min_encounters=500, admin_min_patients=15, statistical=True):
        self.specialty_min_encounters = specialty_min_encounters
        self.admin_min_patients = admin_min_patients
        self.statistical = statistical

    def fit(self, X, y=None):
        """Fit observed levels, pooling rules, and references on the supplied rows."""
        if PATIENT not in X or X[PATIENT].isna().any():
            raise ValueError("Training input needs patient IDs for category support")
        if self.specialty_min_encounters < 1 or self.admin_min_patients < 1:
            raise ValueError("Support thresholds must be positive")
        self.known_levels_ = {}
        self.grouped_levels_ = {}
        self.output_levels_ = {}
        self.references_ = {}
        for column in CATEGORICAL:
            values = _categorical_values(X[column])
            if column == "medical_specialty":
                support = values.value_counts()
                rare = support[support.lt(self.specialty_min_encounters)].index
            elif column in ADMINISTRATIVE:
                support = X[PATIENT].groupby(values).nunique()
                rare = support[support.lt(self.admin_min_patients)].index
            else:
                rare = pd.Index([])
            pooled = sorted(set(rare) - {"Missing", "Other"})
            mapped = values.mask(values.isin(pooled), "Other")
            self.known_levels_[column] = sorted(values.unique().tolist())
            self.grouped_levels_[column] = pooled
            self.output_levels_[column] = sorted(mapped.unique().tolist())
            self.references_[column] = _reference(mapped)
        return self

    def _map(self, X, column):
        values = _categorical_values(X[column])
        levels = self.output_levels_[column]
        missing = values.eq("Missing")
        rare = values.isin(self.grouped_levels_[column])
        unseen = ~missing & ~values.isin(self.known_levels_[column])
        mapped = values.mask(rare, "Other")
        fallback = self.references_[column] if self.statistical else None
        if "Other" in levels:
            mapped = mapped.mask(unseen, "Other")
        elif fallback is not None:
            mapped = mapped.mask(unseen, fallback)
        if "Missing" not in levels and fallback is not None:
            mapped = mapped.mask(missing, fallback)
        events = np.select(
            [missing.to_numpy(), rare.to_numpy(), unseen.to_numpy()],
            ["missing", "known_rare", "unseen"], default="known",
        )
        return mapped, events

    def transform(self, X):
        """Apply fitted mappings and return only the common predictor columns."""
        check_is_fitted(self, "references_")
        result = X.loc[:, list(PREDICTORS)].copy()
        for column in CATEGORICAL:
            result[column], _ = self._map(X, column)
        return result

    def get_feature_names_out(self, input_features=None):
        """Report the predictor schema passed to the column transformer."""
        check_is_fitted(self, "references_")
        return np.asarray(PREDICTORS, dtype=object)

    def mapping_report(self, X):
        """Summarize mapped missing, known rare, and unseen inputs without refitting."""
        check_is_fitted(self, "references_")
        records = []
        for column in CATEGORICAL:
            mapped, event = self._map(X, column)
            destination = mapped.where(mapped.isin(self.output_levels_[column]), "All-zero block")
            counts = pd.DataFrame({"event": event, "mapped_to": destination}).value_counts()
            records.extend(
                (column, status, level, int(n)) for (status, level), n in counts.items()
                if status != "known"
            )
        return pd.DataFrame(records, columns=["variable", "event", "mapped_to", "encounters"])


class ReferenceOneHotEncoder(TransformerMixin, BaseEstimator):
    """Encode train levels with the modal category as an explicit reference."""

    def fit(self, X, y=None):
        self.references_ = {column: _reference(X[column]) for column in X}
        self.encoder_ = OneHotEncoder(
            drop=list(self.references_.values()), handle_unknown="error", sparse_output=False,
        ).fit(X)
        return self

    def transform(self, X):
        check_is_fitted(self, "encoder_")
        return self.encoder_.transform(X)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "encoder_")
        return self.encoder_.get_feature_names_out(input_features)


def build_preprocessor(statistical=True, specialty_min_encounters=500, admin_min_patients=15):
    """Return a fresh preprocessor suitable for fitting inside a single fold."""
    categories = RareCategoryGrouper(specialty_min_encounters, admin_min_patients, statistical)
    numeric = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if statistical:
        numeric.append(("scale", StandardScaler()))
    encoder = (
        ReferenceOneHotEncoder() if statistical
        else OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    )
    columns = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric), list(NUMERIC)),
            ("binary", SimpleImputer(strategy="most_frequent", keep_empty_features=True), list(BINARY)),
            ("categorical", encoder, list(CATEGORICAL)),
        ],
        sparse_threshold=0 if statistical else 1.0,
        verbose_feature_names_out=False,
    )
    steps = [("categories", categories), ("columns", columns)]
    if statistical:
        steps.append(("nonconstant", VarianceThreshold()))
    return Pipeline(steps)


def statistical_matrix(preprocessor, frame):
    """Produce a numeric design indexed by encounter ID and with stable names."""
    if not frame[ENCOUNTER].is_unique:
        raise ValueError("Expected unique encounter IDs for the design matrix")
    values = preprocessor.transform(frame.loc[:, list(PREDICTORS)])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite values in the statistical design")
    return pd.DataFrame(
        values, columns=preprocessor.get_feature_names_out(),
        index=pd.Index(frame[ENCOUNTER], name=ENCOUNTER),
    )


def category_support(frame, columns):
    """Count encounters, distinct patients, and outcomes for each observed level."""
    parts = []
    for column in columns:
        levels = _categorical_values(frame[column])
        counts = pd.crosstab(levels, frame[TARGET]).reindex(columns=list(TARGET_LABELS), fill_value=0)
        counts.columns = [f"class_{label}" for label in TARGET_LABELS]
        counts["encounters"] = counts.sum(axis=1)
        counts["patients"] = frame[PATIENT].groupby(levels).nunique()
        parts.append(counts.rename_axis("category").reset_index().assign(variable=column))
    return pd.concat(parts, ignore_index=True)[
        ["variable", "category", "encounters", "patients", "class_0", "class_1", "class_2"]
    ]


def administrative_support(train, grouper, mapping_path):
    """Describe the train-only pooling of administrative codes using the source labels."""
    labels = {column: {} for column in ADMINISTRATIVE}
    section = None
    with Path(mapping_path).open(encoding="utf-8-sig", newline="") as stream:
        for code, description in csv.reader(stream):
            if code in labels and description == "description":
                section = code
            elif code and section is not None:
                labels[section][code] = description.strip()
    report = category_support(train, ADMINISTRATIVE).rename(columns={"category": "original_code"})
    report["original_description"] = [
        "Missing source value" if code == "Missing"
        else labels[column].get(code.split(".")[0], "Code absent from source mapping")
        for column, code in zip(report["variable"], report["original_code"], strict=True)
    ]
    report["resulting_category"] = [
        "Other" if code in grouper.grouped_levels_[column] else code
        for column, code in zip(report["variable"], report["original_code"], strict=True)
    ]
    return report


def design_diagnostics(X):
    """Report constants, duplicate columns, rank, and possible exact aliases."""
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Design diagnostics require finite values")
    # QR supplies a basis for any numerical rank deficiency; no columns are dropped.
    singular = svdvals(values)
    tolerance = max(values.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    aliases = []
    if rank < values.shape[1]:
        _, _, pivot = qr(values, mode="economic", pivoting=True)
        aliases = X.columns[pivot[rank:]].tolist()
    return {
        "rows": len(X), "columns": X.shape[1], "rank": rank, "tolerance": tolerance,
        "condition_number": float(singular[0] / singular[-1]) if singular[-1] else None,
        "constant_columns": X.columns[X.nunique().lt(2)].tolist(),
        "duplicate_columns": X.columns[X.T.duplicated()].tolist(),
        "rank_deficient_columns": aliases,
    }


def file_digest(path):
    """Compute the SHA-256 digest of an input or exported artifact."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_modeling(output_dir, tables, preprocessor, config, source_path, reports):
    """Stage a complete export and publish its integrity manifest last."""
    output = Path(output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp)
        for name, table in tables.items():
            table.to_csv(staged / f"{name}.csv", index=table.index.name == ENCOUNTER)
        for name, table in reports.items():
            table.to_csv(staged / f"{name}.csv", index=False)
        joblib.dump(preprocessor, staged / "statistical_preprocessor.joblib")
        _write_json(staged / "feature_config.json", config)
        manifest = {
            "source_file": Path(source_path).name,
            "source_sha256": file_digest(source_path),
            "preparation_code_sha256": file_digest(__file__),
            "split_seed": SEED,
            "master_split": {"folds": 7, "validation_fold": 0, "test_fold": 1},
            "inner_cv_folds": 5,
            "target_labels": TARGET_LABELS,
            "python_version": platform.python_version(),
            "package_versions": {
                name: version(name)
                for name in ("pandas", "numpy", "scipy", "scikit-learn", "statsmodels", "joblib", "pytest")
            },
            "tables": {name: list(table.shape) for name, table in {**tables, **reports}.items()},
            "artifact_sha256": {item.name: file_digest(item) for item in sorted(staged.iterdir())},
        }
        _write_json(staged / "reproducibility_manifest.json", manifest)
        output.mkdir(exist_ok=True)
        for name in manifest["artifact_sha256"]:
            (staged / name).replace(output / name)
        (staged / "reproducibility_manifest.json").replace(output / "reproducibility_manifest.json")
    return manifest


def load_statistical_split(output_dir, split):
    """Load an exported train or validation matrix and its aligned metadata."""
    if split not in {"train", "validation"}:
        raise ValueError("Only train and validation design matrices are exported")
    output = Path(output_dir)
    X = pd.read_csv(output / f"X_{split}.csv", index_col=ENCOUNTER)
    metadata = pd.read_csv(output / "full_metadata.csv", index_col=ENCOUNTER)
    metadata = metadata.loc[metadata["split"].eq(split)]
    config = json.loads((output / "feature_config.json").read_text(encoding="utf-8"))
    if not X.index.equals(metadata.index) or not X.index.is_unique:
        raise ValueError("Design and metadata are misaligned")
    if X.columns.tolist() != config["transformed_feature_names"]:
        raise ValueError("Exported feature names do not match their configuration")
    return X, metadata
