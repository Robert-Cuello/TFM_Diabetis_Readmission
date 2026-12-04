"""Reusable preprocessing for the statistical and tree designs in 03_Preprocessing.ipynb.

Each modeling experiment supplies its predictor columns. Fit the transformations
on its training rows and reuse them on the corresponding validation or new rows.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def learn_rare_categories(train, categorical_cols):
    """Learn which levels to pool into Other from the training encounters.

    train contains the original values and the patient ID used to count
    administrative support. categorical_cols lists the selected categorical
    predictors. Return a dictionary of levels below 500 encounters for medical
    specialty or 15 distinct patients for administrative codes, keeping the
    existing Missing and Other levels separate from these lists.
    """
    rare_categories = {}
    admin_cols = [
        "admission_type_id",
        "admission_source_id",
        "discharge_disposition_id",
    ]

    # Medical specialty: count encounters.
    if "medical_specialty" in categorical_cols:
        counts = train["medical_specialty"].value_counts()
        rare_categories["medical_specialty"] = counts[counts < 500].index.tolist()

    # Administrative variables: count unique patients.
    for col in admin_cols:
        if col in categorical_cols:
            counts = train.groupby(col)["patient_nbr"].nunique()
            rare_categories[col] = counts[counts < 15].index.tolist()

    # Preserve Missing and Other.
    for col in rare_categories:
        rare_categories[col] = [
            category for category in rare_categories[col]
            if category not in ["Missing", "Other"]
        ]

    return rare_categories


def apply_rare_categories(data, rare_categories):
    """Return a copy of data with the listed levels replaced by Other.

    rare_categories maps selected column names to levels identified in training.
    Values outside these lists are carried forward for encoding.
    """
    data = data.copy()
    for col, categories in rare_categories.items():
        data[col] = data[col].replace(categories, "Other")
    return data


def fit_preprocessing(train, numeric_cols, binary_cols, categorical_cols,
                      statistical=True):
    """Fit preprocessing and transform the supplied training encounters.

    train is the training table. numeric_cols, binary_cols and categorical_cols
    define the predictor set and its order. Include patient IDs for administrative
    grouping and at least one observed training value per numerical or binary
    predictor. Return the transformed data and the fitted preprocessing rules.

    With statistical=True, use modal references with lexical tie-breaking,
    scale numerical predictors, and drop constants. The tree design keeps all
    indicators and the original numerical scales.
    """
    # 1. Feature selection
    numeric_cols = list(numeric_cols)
    binary_cols = list(binary_cols)
    categorical_cols = list(categorical_cols)
    predictor_cols = numeric_cols + binary_cols + categorical_cols

    if not predictor_cols or len(predictor_cols) != len(set(predictor_cols)):
        raise ValueError("Select at least one predictor, without duplicates.")
    if set(predictor_cols) & {
        "encounter_id", "patient_nbr", "readmitted", "split", "cv_fold", "fold"
    }:
        raise ValueError("Identifiers, target and partitions are not predictors.")

    X_train = train[predictor_cols].copy()

    # 2. Rare category grouping
    rare_categories = learn_rare_categories(train, categorical_cols)
    X_train = apply_rare_categories(X_train, rare_categories)

    # 3. Missing value imputation
    # A numerical/binary predictor must have at least one observed train value.
    empty_cols = X_train[numeric_cols + binary_cols].columns[
        X_train[numeric_cols + binary_cols].isna().all()
    ].tolist()
    if empty_cols:
        raise ValueError(f"Predictors entirely missing in train: {empty_cols}")

    numeric_imputer = None
    if numeric_cols:
        numeric_imputer = SimpleImputer(strategy="median")
        X_train[numeric_cols] = numeric_imputer.fit_transform(X_train[numeric_cols])

    binary_imputer = None
    if binary_cols:
        binary_imputer = SimpleImputer(strategy="most_frequent")
        X_train[binary_cols] = binary_imputer.fit_transform(X_train[binary_cols])

    for col in categorical_cols:
        X_train[col] = X_train[col].astype("string").fillna("Missing")

    # 4. Categorical encoding
    known_categories = {}
    references = {}
    for col in categorical_cols:
        known_categories[col] = X_train[col].unique().tolist()
        references[col] = X_train[col].value_counts().sort_index().idxmax()

    encoder = None
    if categorical_cols:
        if statistical:
            encoder = OneHotEncoder(
                drop=[references[col] for col in categorical_cols],
                handle_unknown="error",
                sparse_output=False,
            )
        else:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            )
        encoder.set_output(transform="pandas")
        X_train_cat = encoder.fit_transform(X_train[categorical_cols])
        X_train = pd.concat([
            X_train[numeric_cols + binary_cols], X_train_cat
        ], axis=1)

    # 5. Numerical scaling (statistical models only)
    scaler = None
    if statistical and numeric_cols:
        scaler = StandardScaler()
        X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])

    # 6. Remove constant predictors (statistical models only)
    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Training predictors contain NaN or infinite values.")

    constant_cols = []
    if statistical:
        constant_cols = X_train.columns[X_train.nunique() <= 1].tolist()
        X_train = X_train.drop(columns=constant_cols)

    # Keep the fitted objects and rules, not the original training dataset.
    preprocessing = {
        "numeric_cols": numeric_cols,
        "binary_cols": binary_cols,
        "categorical_cols": categorical_cols,
        "statistical": statistical,
        "rare_categories": rare_categories,
        "numeric_imputer": numeric_imputer,
        "binary_imputer": binary_imputer,
        "known_categories": known_categories,
        "references": references,
        "encoder": encoder,
        "scaler": scaler,
        "constant_cols": constant_cols,
    }

    return X_train, preprocessing


def transform_data(data, preprocessing):
    """Apply an existing preprocessing fit to validation or other new data.

    data contains the requested predictors and preprocessing is the dictionary
    returned by fit_preprocessing. Return a data frame with the fitted predictor
    columns in the original row order. Map unseen levels other than Missing to
    Other when supported. Remaining unseen levels use the fitted reference in
    the statistical design or an all-zero indicator block in the tree design.
    """
    # 1. Feature selection
    numeric_cols = preprocessing["numeric_cols"]
    binary_cols = preprocessing["binary_cols"]
    categorical_cols = preprocessing["categorical_cols"]
    predictor_cols = numeric_cols + binary_cols + categorical_cols
    X = data[predictor_cols].copy()

    # 2. Rare category grouping
    X = apply_rare_categories(X, preprocessing["rare_categories"])

    # 3. Missing value imputation
    if numeric_cols:
        X[numeric_cols] = preprocessing["numeric_imputer"].transform(X[numeric_cols])
    if binary_cols:
        X[binary_cols] = preprocessing["binary_imputer"].transform(X[binary_cols])
    for col in categorical_cols:
        X[col] = X[col].astype("string").fillna("Missing")

    # 4. Categorical encoding: handle unknown categories before encoding.
    for col in categorical_cols:
        known = preprocessing["known_categories"][col]
        unknown = ~X[col].isin(known)

        # Unknown categories, excluding Missing.
        if "Other" in known:
            X.loc[unknown & (X[col] != "Missing"), col] = "Other"

        # Remaining unknown categories: use the statistical reference.
        # For trees, the encoder handles them with an all-zero representation.
        if preprocessing["statistical"]:
            unknown = ~X[col].isin(known)
            X.loc[unknown, col] = preprocessing["references"][col]

    if categorical_cols:
        X_cat = preprocessing["encoder"].transform(X[categorical_cols])
        X = pd.concat([X[numeric_cols + binary_cols], X_cat], axis=1)

    # 5. Numerical scaling
    if preprocessing["scaler"] is not None:
        X[numeric_cols] = preprocessing["scaler"].transform(X[numeric_cols])

    # 6. Remove the same constant predictors identified in train.
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Transformed predictors contain NaN or infinite values.")

    return X.drop(columns=preprocessing["constant_cols"])


def preprocess(train, validation, numeric_cols, binary_cols, categorical_cols,
               statistical=True):
    """Fit on train and transform validation using the fitted rules.

    train supplies the fitting encounters, and validation supplies the rows to
    transform. The three column lists specify the predictor types and order.
    statistical selects the statistical design when true and the tree design
    otherwise. Return the transformed training and validation data frames and
    the fitted preprocessing dictionary.
    """
    X_train, preprocessing = fit_preprocessing(
        train, numeric_cols, binary_cols, categorical_cols, statistical
    )
    X_validation = transform_data(validation, preprocessing)
    return X_train, X_validation, preprocessing
