"""Validation metrics for models that predict the three readmission classes."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)


def evaluate_multiclass(y_true, probabilities, sample_weight=None):
    """Summarize classes 0, 1, 2 using argmax and one-vs-rest probabilities."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)
    labels = [0, 1, 2]
    if y_true.ndim != 1 or set(y_true) != set(labels):
        raise ValueError("Evaluation requires a one-dimensional target with all three classes")
    if (
        probabilities.shape != (len(y_true), 3)
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("Expected one valid probability vector in class order 0, 1, 2 per row")

    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predictions, labels=labels, sample_weight=sample_weight, zero_division=0,
    )
    per_class = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=pd.Index(labels, name="class"),
    )
    observed = y_true[:, None] == np.array(labels)
    per_class["roc_auc"] = [
        roc_auc_score(observed[:, k], probabilities[:, k], sample_weight=sample_weight)
        for k in labels
    ]
    per_class["average_precision"] = [
        average_precision_score(observed[:, k], probabilities[:, k], sample_weight=sample_weight)
        for k in labels
    ]
    squared_error = (observed - probabilities) ** 2
    summary = {
        "accuracy": accuracy_score(y_true, predictions, sample_weight=sample_weight),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions, sample_weight=sample_weight),
        "macro_f1": f1.mean(),
        "roc_auc_macro": per_class["roc_auc"].mean(),
        "average_precision_macro": per_class["average_precision"].mean(),
        "log_loss": log_loss(y_true, probabilities, labels=labels, sample_weight=sample_weight),
        "brier_multiclass": np.average(squared_error.sum(axis=1), weights=sample_weight),
        "brier_class_1": np.average(squared_error[:, 1], weights=sample_weight),
    }
    return summary, per_class
