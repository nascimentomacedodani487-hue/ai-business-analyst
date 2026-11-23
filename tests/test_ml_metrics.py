"""Testes das métricas de avaliação para experimentos de ML."""

import numpy as np
import pandas as pd
import pytest

from ai_analyst.ml.metrics import (
    calculate_classification_metrics,
    predict_labels_from_probabilities,
)

# ---------------------------------------------------------------------------
# Métricas básicas
# ---------------------------------------------------------------------------


def test_metrics_calculate_perfect_binary_classification():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    predictions = predict_labels_from_probabilities(probabilities)

    metrics = calculate_classification_metrics(
        y_true,
        predictions,
        y_score=probabilities,
        y_probability=probabilities,
    )

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["specificity"] == pytest.approx(1.0)
    assert metrics["negative_predictive_value"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["matthews_corrcoef"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["brier_score"] == pytest.approx(0.025)
    assert metrics["log_loss"] is not None


def test_metrics_calculate_expected_confusion_matrix():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 0, 1, 0])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["true_negative"] == 3
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1


def test_metrics_calculate_expected_class_support():
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 0, 1])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["negative_support"] == 3
    assert metrics["positive_support"] == 2
    assert metrics["sample_count"] == 5
    assert metrics["positive_rate"] == pytest.approx(0.4)


def test_metrics_calculate_expected_precision_recall_and_f1():
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1, 0])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)


def test_metrics_calculate_specificity_and_negative_predictive_value():
    y_true = np.array([0, 0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1, 0])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["specificity"] == pytest.approx(2 / 3)
    assert metrics["negative_predictive_value"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Classes desbalanceadas
# ---------------------------------------------------------------------------


def test_metrics_detects_perfect_majority_class_prediction():
    y_true = np.array([0] * 98 + [1] * 2)
    y_pred = np.zeros(100, dtype=np.int8)

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["accuracy"] == pytest.approx(0.98)
    assert metrics["precision"] == pytest.approx(0.0)
    assert metrics["recall"] == pytest.approx(0.0)
    assert metrics["specificity"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.0)
    assert metrics["matthews_corrcoef"] == pytest.approx(0.0)
    assert metrics["positive_support"] == 2
    assert metrics["positive_rate"] == pytest.approx(0.02)


def test_metrics_calculates_ranking_quality_with_imbalanced_data():
    y_true = np.array([0] * 8 + [1] * 2)
    scores = np.array([0.05, 0.10, 0.15, 0.20, 0.30, 0.35, 0.40, 0.45, 0.65, 0.90])

    predictions = predict_labels_from_probabilities(scores)

    metrics = calculate_classification_metrics(
        y_true,
        predictions,
        y_score=scores,
    )

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["positive_support"] == 2


def test_metrics_reports_missing_probability_metrics_when_not_supplied():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None
    assert metrics["brier_score"] is None
    assert metrics["log_loss"] is None


def test_metrics_uses_probability_for_ranking_when_score_is_not_supplied():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    predictions = np.array([0, 0, 1, 1])

    metrics = calculate_classification_metrics(
        y_true,
        predictions,
        y_probability=probabilities,
    )

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["brier_score"] is not None


def test_metrics_uses_decision_scores_for_ranking():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    decision_scores = np.array([-2.0, -1.0, 1.0, 2.0])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
        y_score=decision_scores,
    )

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["brier_score"] is None


def test_metrics_separates_ranking_scores_from_probability_scores():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])

    ranking_scores = np.array([-3.0, -1.0, 1.0, 3.0])
    probabilities = np.array([0.4, 0.4, 0.6, 0.6])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
        y_score=ranking_scores,
        y_probability=probabilities,
    )

    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["average_precision"] == pytest.approx(1.0)
    assert metrics["brier_score"] == pytest.approx(0.16)


# ---------------------------------------------------------------------------
# Ausência de uma das classes
# ---------------------------------------------------------------------------


def test_metrics_handles_partition_without_positive_class():
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 1, 0])
    scores = np.array([0.1, 0.2, 0.7, 0.3])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
        y_score=scores,
    )

    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None
    assert metrics["recall"] is None
    assert metrics["specificity"] == pytest.approx(0.75)
    assert metrics["balanced_accuracy"] is None


def test_metrics_handles_partition_without_negative_class():
    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([1, 1, 0, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.7])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
        y_score=scores,
    )

    assert metrics["roc_auc"] is None
    assert metrics["average_precision"] is None
    assert metrics["recall"] == pytest.approx(0.75)
    assert metrics["specificity"] is None
    assert metrics["balanced_accuracy"] is None


def test_metrics_handles_no_predicted_positive_samples():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.zeros(4, dtype=np.int8)

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["precision"] == pytest.approx(0.0)
    assert metrics["recall"] == pytest.approx(0.0)
    assert metrics["f1"] == pytest.approx(0.0)
    assert metrics["true_positive"] == 0


def test_metrics_handles_no_predicted_negative_samples():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.ones(4, dtype=np.int8)

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["negative_predictive_value"] == pytest.approx(0.0)
    assert metrics["specificity"] == pytest.approx(0.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(2 / 3)


# ---------------------------------------------------------------------------
# Rótulos personalizados
# ---------------------------------------------------------------------------


def test_metrics_supports_custom_class_labels():
    y_true = np.array(["delivered", "delivered", "canceled", "canceled"])
    y_pred = np.array(["delivered", "delivered", "canceled", "delivered"])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
        positive_label="canceled",
        negative_label="delivered",
    )

    assert metrics["true_negative"] == 2
    assert metrics["false_positive"] == 0
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1
    assert metrics["recall"] == pytest.approx(0.5)


def test_metrics_accepts_pandas_series():
    y_true = pd.Series([0, 0, 1, 1])
    y_pred = pd.Series([0, 0, 1, 1])

    metrics = calculate_classification_metrics(
        y_true,
        y_pred,
    )

    assert metrics["accuracy"] == pytest.approx(1.0)


def test_metrics_rejects_identical_class_labels():
    with pytest.raises(ValueError, match="devem ser distintos"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            positive_label=1,
            negative_label=1,
        )


# ---------------------------------------------------------------------------
# Validação de y_true e y_pred
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([], []),
        (None, [0, 1]),
        ([0, 1], None),
    ],
)
def test_metrics_rejects_empty_or_invalid_label_vectors(y_true, y_pred):
    with pytest.raises((TypeError, ValueError)):
        calculate_classification_metrics(
            y_true,
            y_pred,
        )


def test_metrics_rejects_multidimensional_y_true():
    with pytest.raises(ValueError, match="unidimensional"):
        calculate_classification_metrics(
            [[0], [1]],
            [0, 1],
        )


def test_metrics_rejects_multidimensional_y_pred():
    with pytest.raises(ValueError, match="unidimensional"):
        calculate_classification_metrics(
            [0, 1],
            [[0], [1]],
        )


def test_metrics_rejects_different_label_vector_lengths():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        calculate_classification_metrics(
            [0, 1, 0],
            [0, 1],
        )


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([0, 1, None], [0, 1, 0]),
        ([0, np.nan, 1], [0, 1, 1]),
        ([0, 1, 0], [0, pd.NA, 1]),
    ],
)
def test_metrics_rejects_missing_labels(y_true, y_pred):
    with pytest.raises(ValueError, match="ausentes"):
        calculate_classification_metrics(
            y_true,
            y_pred,
        )


def test_metrics_rejects_unexpected_true_class():
    with pytest.raises(ValueError, match="classes diferentes"):
        calculate_classification_metrics(
            [0, 1, 2],
            [0, 1, 1],
        )


def test_metrics_rejects_unexpected_predicted_class():
    with pytest.raises(ValueError, match="classes diferentes"):
        calculate_classification_metrics(
            [0, 1, 0],
            [0, 2, 0],
        )


# ---------------------------------------------------------------------------
# Validação de scores
# ---------------------------------------------------------------------------


def test_metrics_rejects_multidimensional_scores():
    with pytest.raises(ValueError, match="unidimensional"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_score=[[0.1], [0.9]],
        )


def test_metrics_rejects_score_length_mismatch():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        calculate_classification_metrics(
            [0, 1, 0],
            [0, 1, 0],
            y_score=[0.1, 0.9],
        )


@pytest.mark.parametrize(
    "invalid_scores",
    [
        [0.1, np.nan],
        [0.1, np.inf],
        [0.1, -np.inf],
    ],
)
def test_metrics_rejects_non_finite_scores(invalid_scores):
    with pytest.raises(ValueError, match="ausentes|finitos"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_score=invalid_scores,
        )


def test_metrics_rejects_non_numeric_scores():
    with pytest.raises(TypeError, match="numéricos"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_score=["low", "high"],
        )


# ---------------------------------------------------------------------------
# Validação de probabilidades
# ---------------------------------------------------------------------------


def test_metrics_rejects_probability_length_mismatch():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        calculate_classification_metrics(
            [0, 1, 0],
            [0, 1, 0],
            y_probability=[0.1, 0.9],
        )


@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [0.1, np.nan],
        [0.1, np.inf],
        [0.1, -np.inf],
    ],
)
def test_metrics_rejects_non_finite_probabilities(invalid_probabilities):
    with pytest.raises(ValueError, match="ausentes|finitos"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_probability=invalid_probabilities,
        )


@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [-0.1, 0.9],
        [0.1, 1.1],
    ],
)
def test_metrics_rejects_probabilities_outside_unit_interval(
    invalid_probabilities,
):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_probability=invalid_probabilities,
        )


def test_metrics_rejects_multidimensional_probabilities():
    with pytest.raises(ValueError, match="unidimensional"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_probability=[[0.1], [0.9]],
        )


# ---------------------------------------------------------------------------
# Conversão de probabilidades em classes
# ---------------------------------------------------------------------------


def test_threshold_uses_default_value():
    probabilities = np.array([0.1, 0.4, 0.5, 0.9])

    predictions = predict_labels_from_probabilities(probabilities)

    assert predictions.tolist() == [0, 0, 1, 1]


def test_threshold_classifies_equal_probability_as_positive():
    probabilities = np.array([0.49, 0.50, 0.51])

    predictions = predict_labels_from_probabilities(
        probabilities,
        threshold=0.5,
    )

    assert predictions.tolist() == [0, 1, 1]


def test_threshold_can_be_lowered_to_increase_positive_predictions():
    probabilities = np.array([0.10, 0.25, 0.40, 0.70, 0.90])

    default_predictions = predict_labels_from_probabilities(probabilities)

    lower_threshold_predictions = predict_labels_from_probabilities(
        probabilities,
        threshold=0.25,
    )

    assert default_predictions.sum() == 2
    assert lower_threshold_predictions.sum() == 4


def test_threshold_can_be_configured_to_one():
    predictions = predict_labels_from_probabilities(
        [0.0, 0.5, 1.0],
        threshold=1.0,
    )

    assert predictions.tolist() == [0, 0, 1]


def test_threshold_can_be_configured_to_zero():
    predictions = predict_labels_from_probabilities(
        [0.0, 0.5, 1.0],
        threshold=0.0,
    )

    assert predictions.tolist() == [1, 1, 1]


def test_threshold_supports_custom_labels():
    predictions = predict_labels_from_probabilities(
        [0.2, 0.8],
        threshold=0.5,
        positive_label="canceled",
        negative_label="delivered",
    )

    assert predictions.tolist() == [
        "delivered",
        "canceled",
    ]


@pytest.mark.parametrize(
    "invalid_threshold",
    [
        "0.5",
        None,
        True,
        False,
        np.bool_(True),
    ],
)
def test_threshold_rejects_non_numeric_threshold(invalid_threshold):
    with pytest.raises(TypeError, match="número"):
        predict_labels_from_probabilities(
            [0.2, 0.8],
            threshold=invalid_threshold,
        )


@pytest.mark.parametrize(
    "invalid_threshold",
    [
        -0.1,
        1.1,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_threshold_rejects_out_of_range_or_non_finite_threshold(
    invalid_threshold,
):
    with pytest.raises(ValueError):
        predict_labels_from_probabilities(
            [0.2, 0.8],
            threshold=invalid_threshold,
        )


@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [],
        [0.2, np.nan],
        [0.2, np.inf],
        [-0.1, 0.8],
        [0.2, 1.1],
    ],
)
def test_threshold_rejects_invalid_probability_vectors(
    invalid_probabilities,
):
    with pytest.raises(ValueError):
        predict_labels_from_probabilities(invalid_probabilities)


def test_threshold_rejects_multidimensional_probabilities():
    with pytest.raises(ValueError, match="unidimensional"):
        predict_labels_from_probabilities(
            [[0.2], [0.8]],
        )


def test_threshold_rejects_identical_class_labels():
    with pytest.raises(ValueError, match="devem ser distintos"):
        predict_labels_from_probabilities(
            [0.2, 0.8],
            positive_label=1,
            negative_label=1,
        )
