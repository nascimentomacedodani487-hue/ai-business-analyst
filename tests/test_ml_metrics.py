"""Testes das métricas de avaliação para experimentos de ML."""

import numpy as np
import pandas as pd
import pytest

from ai_analyst.ml.metrics import (
    calculate_calibration_curve,
    calculate_classification_metrics,
    calculate_regression_metrics,
    predict_labels_from_probabilities,
)

# ---------------------------------------------------------------------------
# Métricas básicas de classificação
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
    assert metrics["expected_calibration_error"] is None
    assert metrics["maximum_calibration_error"] is None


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


@pytest.mark.parametrize(
    "invalid_scores",
    [
        [0.1 + 0.2j, 0.9],
        np.array([0.1 + 0.2j, 0.9], dtype=np.complex128),
        np.array([0.1 + 0.2j, 0.9], dtype=object),
    ],
)
def test_metrics_rejects_complex_scores(invalid_scores):
    with pytest.raises(TypeError, match="valores reais"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_score=invalid_scores,
        )


def test_metrics_rejects_scores_that_overflow_float64_conversion():
    with pytest.raises(TypeError, match="numéricos"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_score=[10**400, 0.9],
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


@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [0.1 + 0.2j, 0.9],
        np.array([0.1 + 0.2j, 0.9], dtype=np.complex128),
        np.array([0.1 + 0.2j, 0.9], dtype=object),
    ],
)
def test_metrics_rejects_complex_probabilities(invalid_probabilities):
    with pytest.raises(TypeError, match="valores reais"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_probability=invalid_probabilities,
        )


def test_metrics_rejects_probabilities_that_overflow_float64_conversion():
    with pytest.raises(TypeError, match="numéricos"):
        calculate_classification_metrics(
            [0, 1],
            [0, 1],
            y_probability=[10**400, 0.9],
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


@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [0.2 + 0.1j, 0.8],
        np.array([0.2 + 0.1j, 0.8], dtype=np.complex128),
        np.array([0.2 + 0.1j, 0.8], dtype=object),
    ],
)
def test_threshold_rejects_complex_probabilities(invalid_probabilities):
    with pytest.raises(TypeError, match="valores reais"):
        predict_labels_from_probabilities(invalid_probabilities)


def test_threshold_rejects_probabilities_that_overflow_float64_conversion():
    with pytest.raises(TypeError, match="numéricos"):
        predict_labels_from_probabilities(
            [10**400, 0.8],
        )


# ===========================================================================
# MÉTRICAS DE REGRESSÃO
# ===========================================================================


# ---------------------------------------------------------------------------
# Métricas básicas
# ---------------------------------------------------------------------------


def test_regression_metrics_calculates_perfect_predictions():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([10.0, 20.0, 30.0, 40.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["medae"] == pytest.approx(0.0)
    assert metrics["r2"] == pytest.approx(1.0)
    assert metrics["wape"] == pytest.approx(0.0)
    assert metrics["sample_count"] == 4


def test_regression_metrics_calculates_expected_error_values():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 33.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert metrics["mae"] == pytest.approx(7.0 / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(17.0 / 3.0))
    assert metrics["medae"] == pytest.approx(2.0)
    assert metrics["r2"] == pytest.approx(0.915)
    assert metrics["wape"] == pytest.approx((7.0 / 60.0) * 100.0)
    assert metrics["sample_count"] == 3


def test_regression_metrics_returns_expected_metric_keys():
    metrics = calculate_regression_metrics(
        [10.0, 20.0, 30.0],
        [11.0, 19.0, 31.0],
    )

    assert set(metrics) == {
        "mae",
        "rmse",
        "medae",
        "r2",
        "wape",
        "sample_count",
    }


def test_regression_metrics_returns_finite_error_metrics():
    metrics = calculate_regression_metrics(
        [10.0, 20.0, 30.0, 40.0],
        [12.0, 18.0, 33.0, 38.0],
    )

    for metric_name in ("mae", "rmse", "medae", "wape"):
        assert np.isfinite(metrics[metric_name])


def test_regression_metrics_accepts_pandas_series():
    y_true = pd.Series([10.0, 20.0, 30.0])
    y_pred = pd.Series([11.0, 19.0, 29.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["sample_count"] == 3


# ---------------------------------------------------------------------------
# Comportamento das métricas
# ---------------------------------------------------------------------------


def test_regression_metrics_median_absolute_error_is_robust_to_outlier():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 0.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert metrics["mae"] == pytest.approx(20.0)
    assert metrics["medae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2000.0))


def test_regression_metrics_rmse_penalizes_large_errors_more_than_mae():
    y_true = np.array([10.0, 10.0, 10.0, 10.0])
    y_pred = np.array([10.0, 10.0, 10.0, 30.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert metrics["mae"] == pytest.approx(5.0)
    assert metrics["rmse"] == pytest.approx(10.0)
    assert metrics["rmse"] > metrics["mae"]


def test_regression_metrics_can_return_negative_r2():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([100.0, 100.0, 100.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert metrics["r2"] < 0.0


def test_regression_metrics_accepts_zero_actual_values_when_wape_is_defined():
    y_true = np.array([0.0, 10.0, 20.0])
    y_pred = np.array([1.0, 10.0, 20.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert metrics["mae"] == pytest.approx(1.0 / 3.0)
    assert metrics["wape"] == pytest.approx((1.0 / 30.0) * 100.0)


def test_regression_metrics_wape_uses_absolute_actual_values():
    y_true = np.array([-10.0, 20.0, -30.0])
    y_pred = np.array([-8.0, 18.0, -27.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    expected_wape = (2.0 + 2.0 + 3.0) / (10.0 + 20.0 + 30.0) * 100.0

    assert metrics["wape"] == pytest.approx(expected_wape)


def test_regression_metrics_accepts_negative_targets():
    y_true = np.array([-10.0, -5.0, 0.0, 5.0])
    y_pred = np.array([-9.0, -6.0, 0.0, 4.0])

    metrics = calculate_regression_metrics(
        y_true,
        y_pred,
    )

    assert metrics["mae"] == pytest.approx(0.75)
    assert metrics["wape"] is not None


# ---------------------------------------------------------------------------
# Casos em que determinadas métricas são indefinidas
# ---------------------------------------------------------------------------


def test_regression_metrics_returns_none_for_r2_with_single_observation():
    metrics = calculate_regression_metrics(
        [10.0],
        [12.0],
    )

    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(2.0)
    assert metrics["medae"] == pytest.approx(2.0)
    assert metrics["r2"] is None
    assert metrics["wape"] == pytest.approx(20.0)


def test_regression_metrics_returns_none_for_r2_with_constant_target():
    metrics = calculate_regression_metrics(
        [10.0, 10.0, 10.0],
        [10.0, 11.0, 12.0],
    )

    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(5.0 / 3.0))
    assert metrics["medae"] == pytest.approx(1.0)
    assert metrics["r2"] is None


def test_regression_metrics_returns_none_for_wape_when_actual_sum_is_zero():
    metrics = calculate_regression_metrics(
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 3.0],
    )

    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(14.0 / 3.0))
    assert metrics["medae"] == pytest.approx(2.0)
    assert metrics["r2"] is None
    assert metrics["wape"] is None


def test_regression_metrics_returns_zero_wape_for_perfect_zero_targets():
    metrics = calculate_regression_metrics(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    )

    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["medae"] == pytest.approx(0.0)
    assert metrics["r2"] is None
    assert metrics["wape"] is None


# ---------------------------------------------------------------------------
# Validação dos vetores de regressão
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([], []),
        (None, [10.0, 20.0]),
        ([10.0, 20.0], None),
    ],
)
def test_regression_metrics_rejects_empty_or_invalid_vectors(y_true, y_pred):
    with pytest.raises((TypeError, ValueError)):
        calculate_regression_metrics(
            y_true,
            y_pred,
        )


def test_regression_metrics_rejects_multidimensional_y_true():
    with pytest.raises(ValueError, match="unidimensional"):
        calculate_regression_metrics(
            [[10.0], [20.0]],
            [10.0, 20.0],
        )


def test_regression_metrics_rejects_multidimensional_y_pred():
    with pytest.raises(ValueError, match="unidimensional"):
        calculate_regression_metrics(
            [10.0, 20.0],
            [[10.0], [20.0]],
        )


def test_regression_metrics_rejects_different_vector_lengths():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        calculate_regression_metrics(
            [10.0, 20.0, 30.0],
            [10.0, 20.0],
        )


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([10.0, None, 30.0], [10.0, 20.0, 30.0]),
        ([10.0, np.nan, 30.0], [10.0, 20.0, 30.0]),
        ([10.0, 20.0, 30.0], [10.0, pd.NA, 30.0]),
    ],
)
def test_regression_metrics_rejects_missing_values(y_true, y_pred):
    with pytest.raises(ValueError, match="ausentes"):
        calculate_regression_metrics(
            y_true,
            y_pred,
        )


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([10.0, np.inf], [10.0, 20.0]),
        ([10.0, -np.inf], [10.0, 20.0]),
        ([10.0, 20.0], [10.0, np.inf]),
        ([10.0, 20.0], [10.0, -np.inf]),
    ],
)
def test_regression_metrics_rejects_infinite_values(y_true, y_pred):
    with pytest.raises(ValueError, match="finitos"):
        calculate_regression_metrics(
            y_true,
            y_pred,
        )


def test_regression_metrics_rejects_non_numeric_y_true():
    with pytest.raises(TypeError, match="numéricos"):
        calculate_regression_metrics(
            ["short", "long"],
            [10.0, 20.0],
        )


def test_regression_metrics_rejects_non_numeric_y_pred():
    with pytest.raises(TypeError, match="numéricos"):
        calculate_regression_metrics(
            [10.0, 20.0],
            ["short", "long"],
        )


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([1.0 + 2.0j, 2.0 + 0.0j], [1.0, 2.0]),
        ([1.0, 2.0], [1.0 + 2.0j, 2.0 + 0.0j]),
        (
            np.array([1.0 + 2.0j, 2.0 + 0.0j], dtype=object),
            [1.0, 2.0],
        ),
    ],
)
def test_regression_metrics_rejects_complex_values(y_true, y_pred):
    with pytest.raises(TypeError, match="valores reais"):
        calculate_regression_metrics(
            y_true,
            y_pred,
        )


@pytest.mark.parametrize(
    ("y_true", "y_pred"),
    [
        ([10**400, 20.0], [10.0, 20.0]),
        ([10.0, 20.0], [10**400, 20.0]),
    ],
)
def test_regression_metrics_rejects_values_that_overflow_float64_conversion(
    y_true,
    y_pred,
):
    with pytest.raises(TypeError, match="numéricos"):
        calculate_regression_metrics(
            y_true,
            y_pred,
        )


# ===========================================================================
# DIAGNÓSTICO DE CALIBRAÇÃO
# ===========================================================================


# ---------------------------------------------------------------------------
# Curva de calibração
# ---------------------------------------------------------------------------


def test_calibration_curve_calculates_expected_uniform_bins():
    curve = calculate_calibration_curve(
        y_true=[0, 1, 0, 1],
        y_probability=[0.1, 0.8, 0.4, 0.9],
        n_bins=2,
    )

    assert curve["bin_lower_bounds"] == pytest.approx((0.0, 0.5))
    assert curve["bin_upper_bounds"] == pytest.approx((0.5, 1.0))
    assert curve["mean_predicted_probability"] == pytest.approx((0.25, 0.85))
    assert curve["observed_positive_rate"] == pytest.approx((0.0, 1.0))
    assert curve["sample_count"] == (2, 2)


def test_calibration_curve_preserves_empty_bins():
    curve = calculate_calibration_curve(
        y_true=[0, 1],
        y_probability=[0.05, 0.95],
        n_bins=4,
    )

    assert curve["sample_count"] == (1, 0, 0, 1)

    assert curve["mean_predicted_probability"] == (
        pytest.approx(0.05),
        None,
        None,
        pytest.approx(0.95),
    )

    assert curve["observed_positive_rate"] == (
        pytest.approx(0.0),
        None,
        None,
        pytest.approx(1.0),
    )


def test_calibration_curve_assigns_boundary_probabilities_consistently():
    curve = calculate_calibration_curve(
        y_true=[0, 1, 1],
        y_probability=[0.0, 0.5, 1.0],
        n_bins=2,
    )

    # As faixas são [0.0, 0.5) e [0.5, 1.0].
    # O valor 0.5 pertence à segunda faixa.
    # O valor 1.0 também pertence à última faixa.
    assert curve["sample_count"] == (1, 2)
    assert curve["mean_predicted_probability"] == pytest.approx((0.0, 0.75))
    assert curve["observed_positive_rate"] == pytest.approx((0.0, 1.0))


def test_calibration_curve_supports_custom_class_labels():
    curve = calculate_calibration_curve(
        y_true=["delivered", "canceled", "delivered", "canceled"],
        y_probability=[0.1, 0.8, 0.4, 0.9],
        n_bins=2,
        positive_label="canceled",
        negative_label="delivered",
    )

    assert curve["sample_count"] == (2, 2)
    assert curve["observed_positive_rate"] == pytest.approx((0.0, 1.0))


def test_calibration_curve_supports_partitions_with_only_one_class():
    curve = calculate_calibration_curve(
        y_true=[0, 0, 0],
        y_probability=[0.1, 0.2, 0.3],
        n_bins=2,
    )

    assert curve["sample_count"] == (3, 0)
    assert curve["observed_positive_rate"][0] == pytest.approx(0.0)
    assert curve["observed_positive_rate"][1] is None


def test_calibration_curve_uses_default_ten_bins():
    curve = calculate_calibration_curve(
        y_true=[0, 1],
        y_probability=[0.1, 0.9],
    )

    assert len(curve["bin_lower_bounds"]) == 10
    assert len(curve["bin_upper_bounds"]) == 10
    assert len(curve["sample_count"]) == 10
    assert sum(curve["sample_count"]) == 2


# ---------------------------------------------------------------------------
# Expected Calibration Error e Maximum Calibration Error
# ---------------------------------------------------------------------------


def test_metrics_calculates_expected_calibration_error_and_maximum_gap():
    metrics = calculate_classification_metrics(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 0, 1],
        y_probability=[0.1, 0.8, 0.4, 0.9],
        calibration_n_bins=2,
    )

    assert metrics["expected_calibration_error"] == pytest.approx(0.20)
    assert metrics["maximum_calibration_error"] == pytest.approx(0.25)


def test_metrics_returns_zero_calibration_errors_for_perfect_probabilities():
    metrics = calculate_classification_metrics(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 0, 1],
        y_probability=[0.0, 1.0, 0.0, 1.0],
        calibration_n_bins=2,
    )

    assert metrics["expected_calibration_error"] == pytest.approx(0.0)
    assert metrics["maximum_calibration_error"] == pytest.approx(0.0)


def test_metrics_calculates_calibration_errors_with_empty_bins():
    metrics = calculate_classification_metrics(
        y_true=[0, 1],
        y_pred=[0, 1],
        y_probability=[0.05, 0.95],
        calibration_n_bins=4,
    )

    assert metrics["expected_calibration_error"] == pytest.approx(0.05)
    assert metrics["maximum_calibration_error"] == pytest.approx(0.05)


def test_metrics_calibration_bin_count_changes_diagnostic_resolution():
    y_true = [0, 1]
    y_pred = [0, 1]
    probabilities = [0.1, 0.4]

    two_bins = calculate_classification_metrics(
        y_true,
        y_pred,
        y_probability=probabilities,
        calibration_n_bins=2,
    )

    four_bins = calculate_classification_metrics(
        y_true,
        y_pred,
        y_probability=probabilities,
        calibration_n_bins=4,
    )

    assert two_bins["expected_calibration_error"] == pytest.approx(0.25)
    assert four_bins["expected_calibration_error"] == pytest.approx(0.35)

    assert (
        two_bins["expected_calibration_error"]
        != four_bins["expected_calibration_error"]
    )


def test_metrics_calibration_errors_are_none_without_probabilities():
    metrics = calculate_classification_metrics(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 1, 0, 1],
        y_score=[-1.0, 1.0, -0.5, 0.5],
    )

    assert metrics["expected_calibration_error"] is None
    assert metrics["maximum_calibration_error"] is None


# ---------------------------------------------------------------------------
# Validação de quantidade de faixas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_bins", "exception_type"),
    [
        (True, TypeError),
        (False, TypeError),
        (np.bool_(True), TypeError),
        (1.5, TypeError),
        ("2", TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_calibration_curve_rejects_invalid_bin_count(
    n_bins,
    exception_type,
):
    with pytest.raises(exception_type, match="n_bins"):
        calculate_calibration_curve(
            y_true=[0, 1],
            y_probability=[0.1, 0.9],
            n_bins=n_bins,
        )


@pytest.mark.parametrize(
    ("n_bins", "exception_type"),
    [
        (True, TypeError),
        (1.5, TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_classification_metrics_rejects_invalid_calibration_bin_count(
    n_bins,
    exception_type,
):
    with pytest.raises(exception_type, match="n_bins"):
        calculate_classification_metrics(
            y_true=[0, 1],
            y_pred=[0, 1],
            calibration_n_bins=n_bins,
        )


# ---------------------------------------------------------------------------
# Validação de rótulos da curva
# ---------------------------------------------------------------------------


def test_calibration_curve_rejects_identical_class_labels():
    with pytest.raises(ValueError, match="devem ser distintos"):
        calculate_calibration_curve(
            y_true=[0, 1],
            y_probability=[0.1, 0.9],
            positive_label=1,
            negative_label=1,
        )


def test_calibration_curve_rejects_unexpected_true_class():
    with pytest.raises(ValueError, match="classes diferentes"):
        calculate_calibration_curve(
            y_true=[0, 1, 2],
            y_probability=[0.1, 0.9, 0.8],
        )


@pytest.mark.parametrize(
    "invalid_y_true",
    [
        [],
        [0, None],
        [0, np.nan],
    ],
)
def test_calibration_curve_rejects_empty_or_missing_labels(invalid_y_true):
    with pytest.raises(ValueError):
        calculate_calibration_curve(
            y_true=invalid_y_true,
            y_probability=[0.1, 0.9],
        )


def test_calibration_curve_rejects_multidimensional_true_labels():
    with pytest.raises(ValueError, match="unidimensional"):
        calculate_calibration_curve(
            y_true=[[0], [1]],
            y_probability=[0.1, 0.9],
        )


# ---------------------------------------------------------------------------
# Validação de probabilidades da curva
# ---------------------------------------------------------------------------


def test_calibration_curve_rejects_probability_length_mismatch():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        calculate_calibration_curve(
            y_true=[0, 1, 0],
            y_probability=[0.1, 0.9],
        )


@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [],
        [0.1, np.nan],
        [0.1, np.inf],
        [0.1, -np.inf],
    ],
)
def test_calibration_curve_rejects_empty_or_non_finite_probabilities(
    invalid_probabilities,
):
    with pytest.raises(ValueError):
        calculate_calibration_curve(
            y_true=[0, 1] if len(invalid_probabilities) == 2 else [0],
            y_probability=invalid_probabilities,
        )


@pytest.mark.parametrize(
    "invalid_probabilities",
    [
        [-0.1, 0.9],
        [0.1, 1.1],
    ],
)
def test_calibration_curve_rejects_probabilities_outside_unit_interval(
    invalid_probabilities,
):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calculate_calibration_curve(
            y_true=[0, 1],
            y_probability=invalid_probabilities,
        )


def test_calibration_curve_rejects_multidimensional_probabilities():
    with pytest.raises(ValueError, match="unidimensional"):
        calculate_calibration_curve(
            y_true=[0, 1],
            y_probability=[[0.1], [0.9]],
        )


def test_calibration_curve_rejects_non_numeric_probabilities():
    with pytest.raises(TypeError, match="numéricos"):
        calculate_calibration_curve(
            y_true=[0, 1],
            y_probability=["low", "high"],
        )


def test_calibration_curve_rejects_complex_probabilities():
    with pytest.raises(TypeError, match="valores reais"):
        calculate_calibration_curve(
            y_true=[0, 1],
            y_probability=[0.1 + 0.2j, 0.9],
        )
