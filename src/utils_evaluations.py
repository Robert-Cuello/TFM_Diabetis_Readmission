"""Evaluate aligned encounter-level predictions for the three readmission classes.

Each probabilities dictionary maps model names to arrays with columns ordered
as 0 (NO), 1 (<30 days), and 2 (>30 days). Rows follow the observed outcome order.
The notebook handles data alignment, display and file export.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


LABELS = (0, 1, 2)


def align_predictions(predictions, observed, metadata_cols, probability_cols):
    """Align predictions indexed by encounter ID and validate the saved rows."""
    if (predictions.index.hasnans or not predictions.index.is_unique
            or set(predictions.index) != set(observed.index)):
        raise ValueError("Prediction encounter IDs must match the observed encounters exactly.")

    aligned = predictions.loc[observed.index]
    if not aligned[metadata_cols].eq(observed[metadata_cols]).fillna(False).all().all():
        raise ValueError("Prediction metadata must match the observed encounters.")

    probabilities = aligned[probability_cols].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities must be finite and in [0, 1].")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8, rtol=0):
        raise ValueError("Predicted class probabilities must sum to 1.")

    return aligned


def validate_saved_selection(path, expected, dtype=None):
    """Require a single saved configuration or decision rule matching the selection."""
    saved = pd.read_csv(path, usecols=list(expected.index), dtype=dtype)
    if len(saved) != 1 or not saved.iloc[0].eq(expected).fillna(False).all():
        raise ValueError(f"{path} does not match the selected configuration or decision rule.")


def calculate_metrics(y_true, probabilities):
    """Return overall and per-class metric tables for the given models.

    y_true contains the observed outcome for each encounter. Each array in
    probabilities follows that row order. Use argmax for class predictions
    and one-vs-rest probabilities for ROC-AUC and average precision.
    """
    y_true = np.asarray(y_true)
    y_binary = (y_true[:, None] == np.array(LABELS)).astype(int)
    global_results = []
    class_results = []

    for model, scores in probabilities.items():
        # With columns ordered 0, 1, 2, the argmax index is the class label.
        y_pred = np.argmax(scores, axis=1)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=LABELS, zero_division=0
        )
        auc = roc_auc_score(y_binary, scores, average=None)
        ap = average_precision_score(y_binary, scores, average=None)

        # Macro averages give the same weight to each outcome class.
        global_results.append({
            "model": model,
            "accuracy": accuracy_score(y_true, y_pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "macro_f1": f1.mean(),
            "macro_auc": auc.mean(),
            "macro_ap": ap.mean(),
            "log_loss": log_loss(y_true, scores, labels=LABELS),
            "brier_multiclass": np.mean(
                np.sum((scores - y_binary)**2, axis=1)
            ),
            "brier_class_1": np.mean(
                (scores[:, 1] - y_binary[:, 1])**2
            ),
        })

        for i, label in enumerate(LABELS):
            class_results.append({
                "model": model,
                "class": label,
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "auc": auc[i],
                "average_precision": ap[i],
                "support": support[i],
            })

    return pd.DataFrame(global_results), pd.DataFrame(class_results)


def calculate_confusion_matrices(y_true, probabilities):
    """Return one count matrix per model using observed labels and argmax predictions.

    y_true and the arrays in probabilities share the same encounter order.
    Each returned matrix has observed classes as rows and predicted classes
    as columns, both in order 0, 1, 2.
    """
    confusion_matrices = {}
    for model, scores in probabilities.items():
        y_pred = np.argmax(scores, axis=1)
        confusion_matrices[model] = confusion_matrix(y_true, y_pred, labels=LABELS)

    return confusion_matrices


def plot_confusion_matrices(
    confusion_matrices, class_names, normalize=False, show_counts=False
):
    """Plot one confusion matrix per model.

    Set normalize=True to show percentages within each observed class.
    Set show_counts=True to display counts alongside percentages.
    """

    fig, axes = plt.subplots(
        1, len(confusion_matrices), figsize=(15, 4), squeeze=False
    )

    for ax, (model, cm) in zip(axes[0], confusion_matrices.items()):

        counts = cm
        values_format = None
        color_limits = None

        if normalize:
            cm = cm / cm.sum(axis=1, keepdims=True)
            values_format = ".1%"
            color_limits = {"vmin": 0, "vmax": 1}

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=class_names
        ).plot(
            ax=ax,
            cmap="Blues",
            values_format=values_format,
            colorbar=False,
            im_kw=color_limits
        )

        if normalize and show_counts:
            for annotation, count in zip(disp.text_.flat, counts.flat):
                annotation.set_text(f"{count:,}\n{annotation.get_text()}")

        ax.set_title(model)

    fig.tight_layout()

    return fig


def plot_roc_curves(y_true, probabilities, class_names):
    """Return one-vs-rest ROC panels for the aligned outcomes and probabilities.

    Pass class_names in class order. Each panel compares the models with the
    chance diagonal and reports ROC-AUC in the legend.
    """
    y_binary = (np.asarray(y_true)[:, None] == np.array(LABELS)).astype(int)
    fig, axes = plt.subplots(1, len(LABELS), figsize=(15, 4))

    for i, ax in enumerate(axes):
        for model, scores in probabilities.items():
            fpr, tpr, _ = roc_curve(y_binary[:, i], scores[:, i])
            auc = roc_auc_score(y_binary[:, i], scores[:, i])
            ax.plot(fpr, tpr, label=f"{model} (AUC={auc:.3f})")

        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set_title(class_names[i])
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend()

    fig.tight_layout()
    return fig


def plot_precision_recall_curves(y_true, probabilities, class_names):
    """Return one-vs-rest precision-recall panels for the aligned predictions.

    The observed class prevalence provides the no-skill baseline.
    The constant training-prevalence comparator is not plotted.
    """
    y_binary = (np.asarray(y_true)[:, None] == np.array(LABELS)).astype(int)
    fig, axes = plt.subplots(1, len(LABELS), figsize=(15, 4))

    for i, ax in enumerate(axes):
        for model, scores in probabilities.items():

            if model == "Train prevalence":
                continue

            precision, recall, _ = precision_recall_curve(
                y_binary[:, i], scores[:, i]
            )
            ap = average_precision_score(y_binary[:, i], scores[:, i])
            ax.plot(recall, precision, label=f"{model} (AP={ap:.3f})")

        prevalence = y_binary[:, i].mean()

        ax.axhline(
            prevalence,
            linestyle="--",
            color="grey",
            label=f"Prevalence ({prevalence:.3f})"
        )

        ax.set_title(class_names[i])
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()

    fig.tight_layout()
    return fig


def plot_calibration_curves(y_true, probabilities):
    """Return the class 1 calibration figure for aligned outcomes and probabilities.

    Compare the observed event fraction and mean predicted probability in
    ten equal-width bins for each model.
    """
    is_class_1 = (np.asarray(y_true) == 1).astype(int)
    fig, ax = plt.subplots(figsize=(7, 6))

    for model, scores in probabilities.items():
        observed, predicted = calibration_curve(
            is_class_1, scores[:, 1], n_bins=10, strategy="uniform"
        )
        ax.plot(predicted, observed, marker="o", label=model)

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="grey",
        label="Perfect calibration",
    )
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction of positives")
    ax.set_title("Calibration — Readmission <30 days")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()

    fig.tight_layout()
    return fig


def plot_probability_histograms(probabilities):
    """Return one histogram per model for its class 1 probabilities.

    Use 20 equal-width bins over [0, 1] and a shared encounter-count axis.
    """
    fig, axes = plt.subplots(
        1, len(probabilities), figsize=(15, 4), sharey=True, squeeze=False
    )

    for ax, (model, scores) in zip(axes[0], probabilities.items()):
        ax.hist(scores[:, 1], bins=np.linspace(0, 1, 21), edgecolor="black")
        ax.set_title(model)
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Number of encounters")
        ax.set_xlim(0, 1)

    fig.tight_layout()
    return fig


def count_calibration_bins(probabilities):
    """Return encounter counts by class 1 probability range for each model.

    Count the class 1 column of each probability array in the same ten
    uniform bins as the calibration curve. An internal edge belongs to
    the lower bin, and the endpoints 0 and 1 are included.
    """
    calibration_counts = pd.DataFrame(
        index=[f"{i/10:.1f}–{(i+1)/10:.1f}" for i in range(10)]
    )

    edges = np.linspace(0.0, 1.0, 11)
    for model, scores in probabilities.items():
        bin_ids = np.searchsorted(edges[1:-1], scores[:, 1], side="left")
        calibration_counts[model] = np.bincount(bin_ids, minlength=10)

    return calibration_counts
