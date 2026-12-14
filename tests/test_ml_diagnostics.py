"""Testes dos diagnósticos quantitativos de Machine Learning."""

from types import MappingProxyType

import numpy as np
import pytest

from ai_analyst.ml.diagnostics import (
    build_classification_diagnostic,
    build_forecasting_diagnostic,
    build_regression_diagnostic,
)
from ai_analyst.ml.explainability import DiagnosticReport

# ---------------------------------------------------------------------------
# Regressão: resíduos e erros
# ---------------------------------------------------------------------------


def test_regression_diagnostic_calculates_residual_metrics():
    actual = [10, 20, 30, 40]
    predicted = [8, 22, 30, 44]

    report = build_regression_diagnostic(actual, predicted)

    assert isinstance(report, DiagnosticReport)
    assert report.category == "regression_residual_analysis"
    assert report.sample_count == 4

    assert report.metrics["mae"] == pytest.approx(2.0)
    assert report.metrics["rmse"] == pytest.approx(np.sqrt(6))
    assert report.metrics["mean_residual"] == pytest.approx(-1.0)
    assert report.metrics["median_residual"] == pytest.approx(-1.0)
    assert report.metrics["max_absolute_error"] == pytest.approx(4.0)
    assert report.metrics["residual_definition"] == "actual_minus_predicted"
    assert report.metrics["positive_residual_interpretation"] == "underprediction"


def test_regression_diagnostic_calculates_wape():
    report = build_regression_diagnostic(
        [100, 200, 300],
        [90, 210, 300],
    )

    assert report.metrics["wape"] == pytest.approx(20 / 600)


def test_regression_diagnostic_returns_none_wape_when_actual_sum_is_zero():
    report = build_regression_diagnostic(
        [0, 0, 0],
        [1, -1, 0],
    )

    assert report.metrics["wape"] is None


def test_regression_diagnostic_calculates_absolute_error_quantiles():
    report = build_regression_diagnostic(
        [10, 20, 30, 40],
        [10, 22, 32, 44],
    )

    assert report.metrics["p90_absolute_error"] == pytest.approx(3.4)
    assert report.metrics["p95_absolute_error"] == pytest.approx(3.7)


def test_regression_diagnostic_reports_residual_bias_direction():
    report = build_regression_diagnostic(
        [10, 20, 30],
        [8, 18, 28],
    )

    assert report.metrics["mean_residual"] == pytest.approx(2.0)

    assert any("subestimação" in finding for finding in report.findings)


def test_regression_diagnostic_reports_overprediction_bias():
    report = build_regression_diagnostic(
        [10, 20, 30],
        [12, 22, 32],
    )

    assert report.metrics["mean_residual"] == pytest.approx(-2.0)

    assert any("superestimação" in finding for finding in report.findings)


def test_regression_diagnostic_reports_zero_mean_residual():
    report = build_regression_diagnostic(
        [10, 20, 30],
        [8, 22, 30],
    )

    assert report.metrics["mean_residual"] == pytest.approx(-0.0)

    assert any("aproximadamente zero" in finding for finding in report.findings)


def test_regression_diagnostic_detects_outlier_using_modified_z_score():
    residuals = [0, 1, 2, 2, 3, 4, 100]

    report = build_regression_diagnostic(
        residuals,
        [0] * len(residuals),
    )

    assert report.metrics["anomaly_detection_method"] == ("modified_z_score_mad")
    assert report.metrics["anomaly_count"] == 1
    assert report.metrics["anomaly_rate"] == pytest.approx(1 / 7)

    assert any("observações extremas" in finding for finding in report.findings)


def test_regression_diagnostic_uses_tukey_fallback_when_mad_is_zero():
    residuals = [0, 0, 0, 0, 0, 1, 2, 100]

    report = build_regression_diagnostic(
        residuals,
        [0] * len(residuals),
    )

    assert report.metrics["residual_mad"] == 0.0
    assert report.metrics["anomaly_detection_method"] == "tukey_iqr_fallback"
    assert report.metrics["anomaly_count"] == 1


def test_regression_diagnostic_uses_median_fallback_when_mad_and_iqr_are_zero():
    residuals = [0, 0, 0, 0, 0, 0, 0, 0, 20]

    report = build_regression_diagnostic(
        residuals,
        [0] * len(residuals),
    )

    assert report.metrics["anomaly_detection_method"] == ("median_deviation_fallback")
    assert report.metrics["anomaly_count"] == 1


def test_regression_diagnostic_does_not_flag_constant_residuals():
    report = build_regression_diagnostic(
        [10, 20, 30, 40],
        [8, 18, 28, 38],
    )

    assert report.metrics["anomaly_count"] == 0
    assert report.metrics["anomaly_rate"] == 0.0


def test_regression_diagnostic_accepts_custom_anomaly_threshold():
    report = build_regression_diagnostic(
        [0, 1, 2, 2, 3, 4, 100],
        [0] * 7,
        anomaly_threshold=4.0,
    )

    assert report.metrics["anomaly_threshold"] == 4.0


@pytest.mark.parametrize(
    "threshold",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_regression_diagnostic_rejects_invalid_anomaly_threshold(threshold):
    with pytest.raises((TypeError, ValueError), match="anomaly_threshold"):
        build_regression_diagnostic(
            [1, 2, 3],
            [1, 2, 3],
            anomaly_threshold=threshold,
        )


def test_regression_diagnostic_accepts_numpy_arrays():
    actual = np.array([10, 20, 30], dtype=np.int64)
    predicted = np.array([9, 21, 30], dtype=np.float64)

    report = build_regression_diagnostic(actual, predicted)

    assert report.sample_count == 3
    assert report.metrics["mae"] == pytest.approx(2 / 3)


def test_regression_diagnostic_does_not_modify_input_arrays():
    actual = np.array([10.0, 20.0, 30.0])
    predicted = np.array([8.0, 22.0, 30.0])

    original_actual = actual.copy()
    original_predicted = predicted.copy()

    build_regression_diagnostic(actual, predicted)

    np.testing.assert_array_equal(actual, original_actual)
    np.testing.assert_array_equal(predicted, original_predicted)


def test_regression_diagnostic_preserves_explicit_identifier():
    report = build_regression_diagnostic(
        [1, 2, 3],
        [1, 2, 4],
        diagnostic_id="custom-regression-diagnostic",
    )

    assert report.diagnostic_id == "custom-regression-diagnostic"


# ---------------------------------------------------------------------------
# Regressão: validação de entradas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([], []),
        ([1, 2], [1]),
        ([[1, 2]], [[1, 2]]),
        ([1, 2], [[1, 2]]),
    ],
)
def test_regression_diagnostic_rejects_invalid_dimensions_or_lengths(
    actual,
    predicted,
):
    with pytest.raises(ValueError):
        build_regression_diagnostic(actual, predicted)


@pytest.mark.parametrize(
    "values",
    [
        ["a", "b"],
        [True, False],
        [1, None],
        [1, float("nan")],
        [1, float("inf")],
        [1, float("-inf")],
    ],
)
def test_regression_diagnostic_rejects_invalid_numeric_values(values):
    with pytest.raises((TypeError, ValueError)):
        build_regression_diagnostic(
            values,
            [0, 0],
        )


def test_regression_diagnostic_rejects_non_numeric_input_object():
    with pytest.raises(TypeError, match="numérica"):
        build_regression_diagnostic(
            object(),
            [1, 2, 3],
        )


# ---------------------------------------------------------------------------
# Regressão: segmentação
# ---------------------------------------------------------------------------


def test_regression_diagnostic_calculates_metrics_by_city():
    report = build_regression_diagnostic(
        [10, 20, 30, 40],
        [8, 18, 27, 36],
        segments={
            "city": [
                "City A",
                "City A",
                "City B",
                "City B",
            ]
        },
    )

    assert report.segments["city"]["City A"]["sample_count"] == 2
    assert report.segments["city"]["City A"]["mae"] == pytest.approx(2.0)

    assert report.segments["city"]["City B"]["sample_count"] == 2
    assert report.segments["city"]["City B"]["mae"] == pytest.approx(3.5)


def test_regression_diagnostic_calculates_multiple_segment_dimensions():
    report = build_regression_diagnostic(
        [10, 20, 30, 40],
        [9, 18, 27, 36],
        segments={
            "city": ["A", "A", "B", "B"],
            "window": ["W1", "W1", "W2", "W2"],
        },
    )

    assert set(report.segments) == {"city", "window"}
    assert set(report.segments["city"]) == {"A", "B"}
    assert set(report.segments["window"]) == {"W1", "W2"}


def test_regression_diagnostic_preserves_segment_first_occurrence_order():
    report = build_regression_diagnostic(
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        segments={
            "city": ["B", "A", "B", "C"],
        },
    )

    assert list(report.segments["city"]) == ["B", "A", "C"]


def test_regression_diagnostic_rejects_invalid_segment_mapping():
    with pytest.raises(TypeError, match="segments"):
        build_regression_diagnostic(
            [1, 2],
            [1, 2],
            segments=["A", "B"],
        )


def test_regression_diagnostic_rejects_segment_length_mismatch():
    with pytest.raises(ValueError, match="exatamente"):
        build_regression_diagnostic(
            [1, 2, 3],
            [1, 2, 3],
            segments={
                "city": ["A", "B"],
            },
        )


def test_regression_diagnostic_rejects_empty_segment_dimension():
    with pytest.raises(ValueError, match="não podem ser vazios"):
        build_regression_diagnostic(
            [1, 2],
            [1, 2],
            segments={
                " ": ["A", "B"],
            },
        )


def test_regression_diagnostic_rejects_non_string_segment_labels():
    with pytest.raises(TypeError, match="string"):
        build_regression_diagnostic(
            [1, 2],
            [1, 2],
            segments={
                "city": ["A", 2],
            },
        )


def test_regression_diagnostic_rejects_empty_segment_labels():
    with pytest.raises(ValueError, match="está vazio"):
        build_regression_diagnostic(
            [1, 2],
            [1, 2],
            segments={
                "city": ["A", " "],
            },
        )


# ---------------------------------------------------------------------------
# Classificação: matriz de confusão
# ---------------------------------------------------------------------------


def test_classification_diagnostic_calculates_confusion_matrix():
    report = build_classification_diagnostic(
        y_true=[0, 0, 1, 1, 1, 0],
        y_pred=[0, 1, 1, 0, 1, 0],
        positive_label=1,
    )

    assert isinstance(report, DiagnosticReport)
    assert report.category == "classification_error_analysis"
    assert report.sample_count == 6

    assert report.metrics["true_positive"] == 2
    assert report.metrics["true_negative"] == 2
    assert report.metrics["false_positive"] == 1
    assert report.metrics["false_negative"] == 1

    assert report.metrics["accuracy"] == pytest.approx(4 / 6)
    assert report.metrics["error_rate"] == pytest.approx(2 / 6)
    assert report.metrics["precision"] == pytest.approx(2 / 3)
    assert report.metrics["recall"] == pytest.approx(2 / 3)
    assert report.metrics["specificity"] == pytest.approx(2 / 3)
    assert report.metrics["f1"] == pytest.approx(2 / 3)
    assert report.metrics["false_positive_rate"] == pytest.approx(1 / 3)
    assert report.metrics["false_negative_rate"] == pytest.approx(1 / 3)


def test_classification_diagnostic_accepts_string_labels():
    report = build_classification_diagnostic(
        y_true=["cancelled", "delivered", "delivered", "cancelled"],
        y_pred=["cancelled", "cancelled", "delivered", "delivered"],
        positive_label="cancelled",
    )

    assert report.metrics["true_positive"] == 1
    assert report.metrics["true_negative"] == 1
    assert report.metrics["false_positive"] == 1
    assert report.metrics["false_negative"] == 1
    assert report.metrics["positive_label"] == "cancelled"
    assert report.metrics["negative_label"] == "delivered"


def test_classification_diagnostic_handles_no_predicted_positive():
    report = build_classification_diagnostic(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 0, 0, 0],
        positive_label=1,
    )

    assert report.metrics["true_positive"] == 0
    assert report.metrics["false_positive"] == 0
    assert report.metrics["false_negative"] == 2
    assert report.metrics["precision"] is None
    assert report.metrics["recall"] == 0.0
    assert report.metrics["f1"] == 0.0


def test_classification_diagnostic_handles_missing_actual_positive_class():
    report = build_classification_diagnostic(
        y_true=[0, 0, 0],
        y_pred=[0, 1, 0],
        positive_label=1,
    )

    assert report.metrics["true_positive"] == 0
    assert report.metrics["false_positive"] == 1
    assert report.metrics["false_negative"] == 0
    assert report.metrics["precision"] == 0.0
    assert report.metrics["recall"] is None


def test_classification_diagnostic_uses_explicit_positive_label():
    report = build_classification_diagnostic(
        y_true=["no", "yes", "no"],
        y_pred=["yes", "yes", "no"],
        positive_label="yes",
    )

    assert report.metrics["true_positive"] == 1
    assert report.metrics["false_positive"] == 1
    assert report.metrics["positive_label"] == "yes"


def test_classification_diagnostic_reports_false_positive_imbalance():
    report = build_classification_diagnostic(
        y_true=[0, 0, 0, 1, 1],
        y_pred=[1, 1, 0, 1, 1],
        positive_label=1,
    )

    assert report.metrics["false_positive"] == 2
    assert report.metrics["false_negative"] == 0

    assert any("mais falsos positivos" in finding for finding in report.findings)


def test_classification_diagnostic_reports_false_negative_imbalance():
    report = build_classification_diagnostic(
        y_true=[0, 0, 1, 1, 1],
        y_pred=[0, 0, 0, 0, 1],
        positive_label=1,
    )

    assert report.metrics["false_negative"] == 2
    assert report.metrics["false_positive"] == 0

    assert any("mais falsos negativos" in finding for finding in report.findings)


def test_classification_diagnostic_reports_equal_error_counts():
    report = build_classification_diagnostic(
        y_true=[0, 0, 1, 1],
        y_pred=[1, 0, 0, 1],
        positive_label=1,
    )

    assert report.metrics["false_positive"] == 1
    assert report.metrics["false_negative"] == 1

    assert any("iguais" in finding for finding in report.findings)


def test_classification_diagnostic_accepts_numpy_arrays():
    report = build_classification_diagnostic(
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 1, 1]),
        positive_label=1,
    )

    assert report.sample_count == 4
    assert report.metrics["true_positive"] == 2


def test_classification_diagnostic_preserves_identifier():
    report = build_classification_diagnostic(
        [0, 1],
        [0, 1],
        diagnostic_id="classification-custom",
    )

    assert report.diagnostic_id == "classification-custom"


# ---------------------------------------------------------------------------
# Classificação: validação de entradas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("actual", "predicted"),
    [
        ([], []),
        ([0, 1], [0]),
        ([[0, 1]], [[0, 1]]),
        ([0, 1], [[0, 1]]),
    ],
)
def test_classification_diagnostic_rejects_invalid_dimensions_or_lengths(
    actual,
    predicted,
):
    with pytest.raises(ValueError):
        build_classification_diagnostic(actual, predicted)


@pytest.mark.parametrize(
    "values",
    [
        ["yes", " "],
        [0, float("nan")],
        [0, float("inf")],
        [0, None],
        [0, []],
    ],
)
def test_classification_diagnostic_rejects_invalid_labels(values):
    with pytest.raises((TypeError, ValueError)):
        build_classification_diagnostic(
            values,
            [0, 1],
        )


def test_classification_diagnostic_rejects_more_than_two_classes():
    with pytest.raises(ValueError, match="duas classes"):
        build_classification_diagnostic(
            [0, 1, 2],
            [0, 1, 2],
        )


def test_classification_diagnostic_rejects_positive_label_not_present():
    with pytest.raises(ValueError, match="positive_label"):
        build_classification_diagnostic(
            [0, 1, 0],
            [0, 1, 0],
            positive_label=2,
        )


def test_classification_diagnostic_rejects_non_scalar_positive_label():
    with pytest.raises(TypeError, match="positive_label"):
        build_classification_diagnostic(
            [0, 1],
            [0, 1],
            positive_label=[],
        )


# ---------------------------------------------------------------------------
# Classificação: segmentação
# ---------------------------------------------------------------------------


def test_classification_diagnostic_calculates_metrics_by_city():
    report = build_classification_diagnostic(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 0, 1, 1],
        positive_label=1,
        segments={
            "city": ["A", "A", "B", "B"],
        },
    )

    city_a = report.segments["city"]["A"]
    city_b = report.segments["city"]["B"]

    assert city_a["false_negative"] == 1
    assert city_a["false_positive"] == 0

    assert city_b["false_positive"] == 1
    assert city_b["false_negative"] == 0


def test_classification_diagnostic_calculates_multiple_dimensions():
    report = build_classification_diagnostic(
        y_true=[0, 1, 0, 1],
        y_pred=[0, 0, 1, 1],
        positive_label=1,
        segments={
            "city": ["A", "A", "B", "B"],
            "window": ["W1", "W1", "W2", "W2"],
        },
    )

    assert set(report.segments) == {"city", "window"}
    assert set(report.segments["city"]) == {"A", "B"}


def test_classification_diagnostic_rejects_segment_length_mismatch():
    with pytest.raises(ValueError, match="exatamente"):
        build_classification_diagnostic(
            [0, 1, 0],
            [0, 1, 0],
            segments={
                "city": ["A", "B"],
            },
        )


def test_classification_diagnostic_rejects_invalid_segment_labels():
    with pytest.raises(TypeError, match="string"):
        build_classification_diagnostic(
            [0, 1],
            [0, 1],
            segments={
                "city": ["A", 1],
            },
        )


# ---------------------------------------------------------------------------
# Forecasting: erros globais
# ---------------------------------------------------------------------------


def test_forecasting_diagnostic_calculates_global_metrics():
    report = build_forecasting_diagnostic(
        y_true=[10, 20, 30, 40],
        y_pred=[8, 22, 28, 44],
    )

    assert isinstance(report, DiagnosticReport)
    assert report.category == "forecasting_error_analysis"
    assert report.sample_count == 4

    assert report.metrics["mae"] == pytest.approx(2.5)
    assert report.metrics["rmse"] == pytest.approx(np.sqrt(7))
    assert report.metrics["mean_residual"] == pytest.approx(-0.5)
    assert report.metrics["city_count"] == 0
    assert report.metrics["validation_window_count"] == 0


def test_forecasting_diagnostic_documents_underforecast_convention():
    report = build_forecasting_diagnostic(
        [10, 20],
        [8, 18],
    )

    assert report.metrics["residual_definition"] == "actual_minus_predicted"
    assert report.metrics["positive_residual_interpretation"] == "underforecast"


def test_forecasting_diagnostic_preserves_identifier():
    report = build_forecasting_diagnostic(
        [10, 20],
        [9, 21],
        diagnostic_id="forecasting-custom",
    )

    assert report.diagnostic_id == "forecasting-custom"


# ---------------------------------------------------------------------------
# Forecasting: cidade e janela temporal
# ---------------------------------------------------------------------------


def test_forecasting_diagnostic_calculates_metrics_by_city():
    report = build_forecasting_diagnostic(
        y_true=[10, 20, 30, 40],
        y_pred=[8, 18, 27, 36],
        city_labels=["A", "A", "B", "B"],
    )

    assert report.segments["city"]["A"]["mae"] == pytest.approx(2.0)
    assert report.segments["city"]["B"]["mae"] == pytest.approx(3.5)


def test_forecasting_diagnostic_counts_distinct_cities():
    report = build_forecasting_diagnostic(
        y_true=[10, 20, 30, 40, 50],
        y_pred=[9, 19, 29, 39, 49],
        city_labels=["A", "A", "A", "B", "B"],
    )

    assert report.metrics["city_count"] == 2


def test_forecasting_diagnostic_calculates_metrics_by_validation_window():
    report = build_forecasting_diagnostic(
        y_true=[10, 20, 30, 40],
        y_pred=[9, 18, 27, 36],
        validation_window_labels=["W1", "W1", "W2", "W2"],
    )

    assert report.segments["validation_window"]["W1"]["mae"] == pytest.approx(1.5)
    assert report.segments["validation_window"]["W2"]["mae"] == pytest.approx(3.5)


def test_forecasting_diagnostic_counts_distinct_validation_windows():
    report = build_forecasting_diagnostic(
        y_true=[10, 20, 30, 40, 50],
        y_pred=[9, 19, 29, 39, 49],
        validation_window_labels=["W1", "W1", "W2", "W2", "W2"],
    )

    assert report.metrics["validation_window_count"] == 2


def test_forecasting_diagnostic_calculates_mae_stability_between_windows():
    report = build_forecasting_diagnostic(
        y_true=[10, 20, 30, 40],
        y_pred=[9, 18, 27, 36],
        validation_window_labels=["W1", "W1", "W2", "W2"],
    )

    assert report.metrics["validation_window_mae_mean"] == pytest.approx(2.5)
    assert report.metrics["validation_window_mae_std"] == pytest.approx(1.0)
    assert report.metrics["validation_window_mae_range"] == pytest.approx(2.0)


def test_forecasting_diagnostic_calculates_bias_range_between_windows():
    report = build_forecasting_diagnostic(
        y_true=[10, 20, 30, 40],
        y_pred=[8, 18, 33, 43],
        validation_window_labels=["W1", "W1", "W2", "W2"],
    )

    assert report.metrics["validation_window_bias_range"] == pytest.approx(5.0)


def test_forecasting_diagnostic_returns_none_stability_without_windows():
    report = build_forecasting_diagnostic(
        [10, 20, 30],
        [9, 19, 29],
    )

    assert report.metrics["validation_window_mae_mean"] is None
    assert report.metrics["validation_window_mae_std"] is None
    assert report.metrics["validation_window_mae_range"] is None
    assert report.metrics["validation_window_bias_range"] is None


def test_forecasting_diagnostic_accepts_city_and_window_together():
    report = build_forecasting_diagnostic(
        y_true=[10, 20, 30, 40],
        y_pred=[9, 18, 27, 36],
        city_labels=["A", "B", "A", "B"],
        validation_window_labels=["W1", "W1", "W2", "W2"],
    )

    assert set(report.segments) == {
        "city",
        "validation_window",
    }
    assert set(report.segments["city"]) == {"A", "B"}
    assert set(report.segments["validation_window"]) == {"W1", "W2"}


def test_forecasting_diagnostic_preserves_window_occurrence_order():
    report = build_forecasting_diagnostic(
        [10, 20, 30, 40],
        [9, 19, 29, 39],
        validation_window_labels=["W2", "W1", "W2", "W3"],
    )

    assert list(report.segments["validation_window"]) == [
        "W2",
        "W1",
        "W3",
    ]


def test_forecasting_diagnostic_rejects_city_label_length_mismatch():
    with pytest.raises(ValueError, match="exatamente"):
        build_forecasting_diagnostic(
            [10, 20, 30],
            [9, 19, 29],
            city_labels=["A", "B"],
        )


def test_forecasting_diagnostic_rejects_window_label_length_mismatch():
    with pytest.raises(ValueError, match="exatamente"):
        build_forecasting_diagnostic(
            [10, 20, 30],
            [9, 19, 29],
            validation_window_labels=["W1", "W2"],
        )


# ---------------------------------------------------------------------------
# Contrato de saída e serialização
# ---------------------------------------------------------------------------


def test_regression_diagnostic_produces_json_serializable_report():
    report = build_regression_diagnostic(
        [10, 20, 30, 40],
        [9, 19, 28, 39],
    )

    serialized = report.to_dict()

    assert serialized["category"] == "regression_residual_analysis"
    assert serialized["sample_count"] == 4
    assert isinstance(serialized["metrics"], dict)


def test_classification_diagnostic_produces_json_serializable_report():
    report = build_classification_diagnostic(
        [0, 0, 1, 1],
        [0, 1, 1, 1],
    )

    serialized = report.to_dict()

    assert serialized["category"] == "classification_error_analysis"
    assert serialized["sample_count"] == 4


def test_forecasting_diagnostic_produces_json_serializable_report():
    report = build_forecasting_diagnostic(
        [10, 20, 30, 40],
        [9, 19, 28, 39],
        city_labels=["A", "A", "B", "B"],
        validation_window_labels=["W1", "W1", "W2", "W2"],
    )

    serialized = report.to_dict()

    assert serialized["category"] == "forecasting_error_analysis"
    assert serialized["sample_count"] == 4


def test_diagnostic_report_metrics_are_immutable():
    report = build_regression_diagnostic(
        [10, 20, 30],
        [9, 19, 29],
    )

    assert isinstance(report.metrics, MappingProxyType)

    with pytest.raises(TypeError):
        report.metrics["mae"] = 999.0


def test_diagnostic_report_segments_are_immutable():
    report = build_forecasting_diagnostic(
        [10, 20, 30],
        [9, 19, 29],
        city_labels=["A", "B", "A"],
    )

    with pytest.raises(TypeError):
        report.segments["city"] = {}


def test_diagnostic_report_json_round_trip():
    report = build_regression_diagnostic(
        [10, 20, 30, 40],
        [8, 22, 30, 44],
    )

    serialized = report.to_dict()
    restored = DiagnosticReport.from_dict(serialized)

    assert restored == report


def test_diagnostic_report_rejects_mutation():
    report = build_regression_diagnostic(
        [10, 20, 30],
        [9, 19, 29],
    )

    with pytest.raises((AttributeError, TypeError)):
        report.summary = "Resumo alterado"
