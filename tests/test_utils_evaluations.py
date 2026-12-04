"""Check the evaluation conventions with small, explicit predictions."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from src.utils_evaluations import (
    calculate_confusion_matrices,
    calculate_metrics,
    count_calibration_bins,
    plot_calibration_curves,
    plot_confusion_matrices,
    plot_precision_recall_curves,
    plot_probability_histograms,
    plot_roc_curves,
)


def test_perfect_predictions_have_perfect_scores_and_zero_brier_error():
    observed = [2, 0, 1]
    scores = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])
    metrics, per_class = calculate_metrics(observed, {"Perfect": scores})

    assert metrics.loc[0, "accuracy"] == 1
    assert metrics.loc[0, "macro_auc"] == 1
    assert metrics.loc[0, "brier_multiclass"] == 0
    assert per_class["recall"].tolist() == [1, 1, 1]


def test_imperfect_predictions_use_argmax_and_sum_multiclass_brier_errors():
    observed = [2, 0, 1, 0]
    scores = np.array([
        [0.20, 0.45, 0.35],
        [0.40, 0.35, 0.25],
        [0.10, 0.50, 0.40],
        [0.45, 0.30, 0.25],
    ])
    metrics, per_class = calculate_metrics(observed, {"Example": scores})

    # Argmax gives [1, 0, 1, 0], including maxima below 0.5.
    assert metrics.loc[0, "accuracy"] == 0.75
    assert metrics.loc[0, "balanced_accuracy"] == pytest.approx(2 / 3)
    assert per_class["class"].tolist() == [0, 1, 2]
    assert per_class["recall"].tolist() == [1, 1, 0]
    assert per_class["auc"].tolist() == pytest.approx([1, 1, 2 / 3])

    # The per-encounter sums of squared errors are 0.665, 0.545, 0.420 and 0.455.
    assert metrics.loc[0, "brier_multiclass"] == pytest.approx(0.52125)
    assert metrics.loc[0, "brier_class_1"] == pytest.approx(0.16625)


def test_confusion_matrix_uses_class_order_and_observed_rows():
    observed = [2, 1, 0, 2, 0]
    scores = np.array([
        [0.20, 0.45, 0.35],
        [0.20, 0.20, 0.60],
        [0.60, 0.30, 0.10],
        [0.10, 0.20, 0.70],
        [0.30, 0.30, 0.40],
    ])
    matrices = calculate_confusion_matrices(observed, {"Example": scores})

    assert matrices["Example"].tolist() == [
        [1, 0, 1],
        [0, 0, 1],
        [0, 1, 1],
    ]


def test_calibration_counts_include_bin_edges_and_both_endpoints():
    scores = np.array([
        [1.00, 0.00, 0.00],
        [0.91, 0.09, 0.00],
        [0.90, 0.10, 0.00],
        [0.51, 0.49, 0.00],
        [0.50, 0.50, 0.00],
        [0.09, 0.91, 0.00],
        [0.00, 1.00, 0.00],
    ])
    counts = count_calibration_bins({"Example": scores})

    # Internal edges count in the lower bin, as in the calibration curve.
    # The first and last bins include 0.0 and 1.0, respectively.
    assert counts["Example"].tolist() == [3, 0, 0, 0, 2, 0, 0, 0, 0, 2]


def test_plots_return_figures_for_one_or_multiple_models():
    observed = [2, 0, 1]
    first = np.array([
        [0.10, 0.20, 0.70],
        [0.70, 0.10, 0.20],
        [0.20, 0.70, 0.10],
    ])
    second = np.array([
        [0.20, 0.50, 0.30],
        [0.60, 0.20, 0.20],
        [0.20, 0.60, 0.20],
    ])
    class_names = ["NO", "<30 days", ">30 days"]

    with plt.ioff():
        for probabilities in ({"First": first}, {"First": first, "Second": second}):
            matrices = calculate_confusion_matrices(observed, probabilities)
            plots = [
                (plot_confusion_matrices, (matrices, class_names)),
                (plot_confusion_matrices, (matrices, class_names, True)),
                (plot_roc_curves, (observed, probabilities, class_names)),
                (plot_precision_recall_curves, (observed, probabilities, class_names)),
                (plot_calibration_curves, (observed, probabilities)),
                (plot_probability_histograms, (probabilities,)),
            ]
            for plot, arguments in plots:
                figure = plot(*arguments)
                assert isinstance(figure, Figure)
                try:
                    figure.canvas.draw()
                finally:
                    plt.close(figure)
