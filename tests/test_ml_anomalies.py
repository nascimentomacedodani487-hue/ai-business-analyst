"""Testes unitários e contratuais da detecção de anomalias nos resíduos."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

from ai_analyst.ml.anomalies import (
    DEFAULT_IQR_MULTIPLIER,
    DEFAULT_MAD_THRESHOLD,
    DEFAULT_ZSCORE_THRESHOLD,
    ResidualAnomalyMethodResult,
    ResidualAnomalyModelResult,
    ResidualAnomalyRecord,
    ResidualAnomalyReport,
    detect_delivery_duration_residual_anomalies,
)
from ai_analyst.ml.regression_runner import (
    NegativePredictionDiagnostics,
    PredictionIntervalDiagnostics,
    RegressionExperimentReport,
    RegressionHoldoutResult,
    RegressionPrediction,
    ResidualDiagnostics,
)
from ai_analyst.ml.schemas import PredictionMoment


def _build_report(
    residuals: list[float] | np.ndarray,
) -> RegressionExperimentReport:
    """Monta um relatório mínimo com previsões individuais de holdout."""

    values = np.asarray(residuals, dtype=np.float64)
    predictions = tuple(
        RegressionPrediction(
            order_id=10_000 + index,
            order_timestamp=f"2025-12-{index + 1:02d}T12:00:00",
            city="São Paulo",
            vehicle="motorcycle",
            is_raining=False,
            observed_minutes=float(30.0 + residual),
            predicted_minutes=30.0,
            lower_bound_minutes=25.0,
            upper_bound_minutes=35.0,
        )
        for index, residual in enumerate(values)
    )

    sample_count = len(values)

    if sample_count:
        residual_mean = float(np.mean(values))
        residual_median = float(np.median(values))
        residual_std = float(np.std(values, ddof=0))
        residual_minimum = float(np.min(values))
        residual_maximum = float(np.max(values))
        residual_mae = float(np.mean(np.abs(values)))
        residual_medae = float(np.median(np.abs(values)))
        residual_p90 = float(np.quantile(np.abs(values), 0.90))
        residual_p95 = float(np.quantile(np.abs(values), 0.95))
        residual_p99 = float(np.quantile(np.abs(values), 0.99))
        positive_count = int(np.count_nonzero(values > 0))
        negative_count = int(np.count_nonzero(values < 0))
        zero_count = int(np.count_nonzero(values == 0))
    else:
        residual_mean = 0.0
        residual_median = 0.0
        residual_std = 0.0
        residual_minimum = 0.0
        residual_maximum = 0.0
        residual_mae = 0.0
        residual_medae = 0.0
        residual_p90 = 0.0
        residual_p95 = 0.0
        residual_p99 = 0.0
        positive_count = 0
        negative_count = 0
        zero_count = 0

    residual_diagnostics = ResidualDiagnostics(
        sample_count=sample_count,
        mean=residual_mean,
        median=residual_median,
        standard_deviation=residual_std,
        minimum=residual_minimum,
        maximum=residual_maximum,
        mean_absolute_error=residual_mae,
        median_absolute_error=residual_medae,
        p90_absolute_error=residual_p90,
        p95_absolute_error=residual_p95,
        p99_absolute_error=residual_p99,
        positive_count=positive_count,
        negative_count=negative_count,
        zero_count=zero_count,
    )

    negative_diagnostics = NegativePredictionDiagnostics(
        sample_count=sample_count,
        negative_count=0,
        negative_rate=0.0,
        minimum_prediction=30.0,
    )

    interval_diagnostics = PredictionIntervalDiagnostics(
        method="synthetic_test_interval",
        nominal_coverage=0.90,
        calibration_sample_count=max(sample_count, 1),
        calibration_absolute_error_quantile=1.0,
        holdout_sample_count=sample_count,
        holdout_coverage=1.0,
        mean_width=10.0,
        median_width=10.0,
        p90_width=10.0,
        negative_lower_bound_count=0,
    )

    holdout = RegressionHoldoutResult(
        train_start="2025-08-01T00:00:00",
        train_end="2025-11-05T00:00:00",
        test_start="2025-11-06T00:00:00",
        test_end="2025-12-31T00:00:00",
        train_count=100,
        test_count=sample_count,
        metrics={},
        residual_diagnostics=residual_diagnostics,
        negative_prediction_diagnostics=negative_diagnostics,
        prediction_interval=interval_diagnostics,
        segment_metrics=(),
    )

    return RegressionExperimentReport(
        experiment_id="anomaly-test",
        dataset_name="Synthetic Delivery Dataset",
        dataset_version="v2",
        dataset_fingerprint="a" * 64,
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
        feature_names=("prep_minutes",),
        selected_model="linear_regression",
        selection_metric="mean_validation_mae",
        validation_windows=(),
        model_results=(),
        selected_validation_metrics={"mae": 1.0},
        selected_pooled_validation_metrics={"mae": 1.0},
        validation_residual_diagnostics=residual_diagnostics,
        validation_negative_prediction_diagnostics=negative_diagnostics,
        holdout=holdout,
        holdout_predictions=predictions,
        artifact_path="data/ml/artifacts/anomaly-test",
        allow_retrospective_features=False,
        excluded_features=(),
        warnings=(),
    )


def _method(
    report: ResidualAnomalyReport,
    name: str,
) -> ResidualAnomalyMethodResult:
    return next(item for item in report.method_results if item.method == name)


# ---------------------------------------------------------------------------
# Contrato do relatório e integração
# ---------------------------------------------------------------------------


def test_returns_an_immutable_report_with_three_methods() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    )

    assert isinstance(result, ResidualAnomalyReport)
    assert result.experiment_id == "anomaly-test"
    assert result.dataset_version == "v2"
    assert result.dataset_fingerprint == "a" * 64
    assert result.selected_model == "linear_regression"
    assert result.reference_distribution == "holdout_residuals"
    assert result.residual_definition == ("observed_minutes - predicted_minutes")
    assert result.sample_count == 7
    assert {item.method for item in result.method_results} == {
        "zscore",
        "iqr",
        "mad",
    }


def test_uses_existing_predictions_without_mutating_regression_report() -> None:
    regression_report = _build_report([-2.0, -1.0, 0.0, 1.0, 2.0])
    original_predictions = regression_report.holdout_predictions
    original_holdout = regression_report.holdout

    result = detect_delivery_duration_residual_anomalies(regression_report)

    assert len(result.records) == len(original_predictions)
    assert regression_report.holdout_predictions is original_predictions
    assert regression_report.holdout is original_holdout


def test_preserves_order_ids_and_prediction_metadata() -> None:
    regression_report = _build_report([-2.0, -1.0, 0.0, 1.0])

    result = detect_delivery_duration_residual_anomalies(regression_report)

    assert [record.order_id for record in result.records] == [
        prediction.order_id for prediction in regression_report.holdout_predictions
    ]
    assert result.records[0].city == "São Paulo"
    assert result.records[0].vehicle == "motorcycle"
    assert result.records[0].order_timestamp == "2025-12-01T12:00:00"


def test_residual_is_observed_minus_predicted() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([-3.0, 0.0, 4.0])
    )

    assert [record.residual_minutes for record in result.records] == [
        -3.0,
        0.0,
        4.0,
    ]


def test_negative_residual_means_prediction_was_too_high() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([-5.0, 0.0, 5.0])
    )

    first = result.records[0]
    last = result.records[2]

    assert first.observed_minutes < first.predicted_minutes
    assert first.residual_minutes == -5.0
    assert last.observed_minutes > last.predicted_minutes
    assert last.residual_minutes == 5.0


def test_report_properties_summarize_union_and_method_agreement() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([0.0] * 8 + [20.0])
    )

    assert result.anomaly_count == 1
    assert result.anomaly_rate == pytest.approx(1 / 9)
    assert len(result.anomalous_records) == 1
    assert result.anomalous_records[0].order_id == 10_008

    # O Z-score (2,83) fica abaixo do limite 3,0.
    # IQR e MAD detectam o pedido, mas não existe concordância tripla.
    assert result.anomalous_records[0].detected_by == ("iqr", "mad")
    assert result.method_agreement_count == 0


def test_returns_records_in_original_prediction_order() -> None:
    regression_report = _build_report([4.0, -3.0, 2.0, -1.0])

    result = detect_delivery_duration_residual_anomalies(regression_report)

    assert [record.order_id for record in result.records] == [
        10_000,
        10_001,
        10_002,
        10_003,
    ]


def test_report_and_records_are_immutable() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([-2.0, -1.0, 0.0, 1.0, 2.0])
    )

    with pytest.raises(FrozenInstanceError):
        result.records[0].residual_minutes = 100.0  # type: ignore[misc]

    with pytest.raises(FrozenInstanceError):
        result.sample_count = 100  # type: ignore[misc]

    with pytest.raises(FrozenInstanceError):
        result.method_results[0].flagged_count = 100  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Z-score
# ---------------------------------------------------------------------------


def test_zscore_matches_population_standard_deviation_formula() -> None:
    residuals = np.asarray(
        [
            -10.0,
            -3.0,
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            50.0,
        ]
    )
    result = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        zscore_threshold=2.5,
    )

    method_result = _method(result, "zscore")
    center = float(np.mean(residuals))
    scale = float(np.std(residuals, ddof=0))
    expected_flags = np.abs((residuals - center) / scale) > 2.5

    assert method_result.center == pytest.approx(center)
    assert method_result.scale == pytest.approx(scale)
    assert method_result.lower_threshold == pytest.approx(center - 2.5 * scale)
    assert method_result.upper_threshold == pytest.approx(center + 2.5 * scale)
    assert method_result.flagged_count == int(np.count_nonzero(expected_flags))


def test_zscore_uses_configurable_threshold() -> None:
    residuals = [0.0] * 19 + [100.0]

    permissive = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        zscore_threshold=2.0,
    )
    restrictive = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        zscore_threshold=4.5,
    )

    assert _method(permissive, "zscore").flagged_count == 1
    assert _method(restrictive, "zscore").flagged_count == 0


def test_zscore_constant_distribution_is_degenerate_and_flags_nothing() -> None:
    result = detect_delivery_duration_residual_anomalies(_build_report([2.0] * 10))

    method_result = _method(result, "zscore")

    assert method_result.degenerate_scale is True
    assert method_result.scale == 0.0
    assert method_result.flagged_count == 0
    assert method_result.note is not None
    assert all(record.z_score == 0.0 for record in result.records)


# ---------------------------------------------------------------------------
# IQR
# ---------------------------------------------------------------------------


def test_iqr_matches_tukey_fence_formula() -> None:
    residuals = np.asarray(
        [
            -10.0,
            -3.0,
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            50.0,
        ]
    )
    result = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        iqr_multiplier=2.0,
    )

    method_result = _method(result, "iqr")
    q1, q3 = np.quantile(residuals, (0.25, 0.75))
    interquartile_range = q3 - q1
    lower = q1 - 2.0 * interquartile_range
    upper = q3 + 2.0 * interquartile_range
    expected_flags = (residuals < lower) | (residuals > upper)

    assert method_result.center == pytest.approx(np.median(residuals))
    assert method_result.scale == pytest.approx(interquartile_range)
    assert method_result.lower_threshold == pytest.approx(lower)
    assert method_result.upper_threshold == pytest.approx(upper)
    assert method_result.flagged_count == int(np.count_nonzero(expected_flags))


def test_iqr_uses_configurable_multiplier() -> None:
    residuals = [-10.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 20.0]

    restrictive = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        iqr_multiplier=1.0,
    )
    permissive = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        iqr_multiplier=3.0,
    )

    assert _method(restrictive, "iqr").flagged_count >= (
        _method(permissive, "iqr").flagged_count
    )


def test_iqr_flags_both_negative_and_positive_extreme_residuals() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([-20.0] + [0.0] * 10 + [20.0])
    )

    assert _method(result, "iqr").flagged_count == 2
    assert result.records[0].detected_by.count("iqr") == 1
    assert result.records[-1].detected_by.count("iqr") == 1


# ---------------------------------------------------------------------------
# MAD
# ---------------------------------------------------------------------------


def test_mad_matches_robust_zscore_formula() -> None:
    residuals = np.asarray(
        [
            -10.0,
            -3.0,
            -2.0,
            -1.0,
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            8.0,
            9.0,
            10.0,
            50.0,
        ]
    )
    result = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        mad_threshold=2.5,
    )

    method_result = _method(result, "mad")
    center = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - center)))
    robust_scores = 0.6744897501960817 * (residuals - center) / mad
    expected_flags = np.abs(robust_scores) > 2.5

    assert method_result.center == pytest.approx(center)
    assert method_result.scale == pytest.approx(mad)
    assert method_result.flagged_count == int(np.count_nonzero(expected_flags))

    for record, expected_score in zip(
        result.records,
        robust_scores,
        strict=True,
    ):
        assert record.robust_z_score == pytest.approx(expected_score)


def test_mad_uses_configurable_threshold() -> None:
    residuals = [-10.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 20.0]

    permissive = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        mad_threshold=2.0,
    )
    restrictive = detect_delivery_duration_residual_anomalies(
        _build_report(residuals),
        mad_threshold=8.0,
    )

    assert _method(permissive, "mad").flagged_count >= (
        _method(restrictive, "mad").flagged_count
    )


def test_mad_zero_returns_none_for_robust_scores() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([0.0] * 8 + [20.0])
    )

    method_result = _method(result, "mad")

    assert method_result.degenerate_scale is True
    assert method_result.scale == 0.0
    assert method_result.flagged_count == 1
    assert method_result.note is not None
    assert all(record.robust_z_score is None for record in result.records)


def test_mad_zero_does_not_flag_identical_residuals() -> None:
    result = detect_delivery_duration_residual_anomalies(_build_report([5.0] * 10))

    method_result = _method(result, "mad")

    assert method_result.degenerate_scale is True
    assert method_result.flagged_count == 0
    assert result.anomaly_count == 0


# ---------------------------------------------------------------------------
# Comparação entre métodos
# ---------------------------------------------------------------------------


def test_all_methods_detect_a_severe_positive_outlier() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([0.0] * 19 + [100.0])
    )

    assert all(
        _method(result, name).flagged_count == 1 for name in ("zscore", "iqr", "mad")
    )

    record = result.records[-1]

    assert record.is_anomaly is True
    assert record.detected_by == ("zscore", "iqr", "mad")
    assert result.method_agreement_count == 1


def test_all_methods_reject_a_constant_residual_distribution() -> None:
    result = detect_delivery_duration_residual_anomalies(_build_report([4.0] * 12))

    assert all(item.flagged_count == 0 for item in result.method_results)
    assert result.anomaly_count == 0
    assert result.anomaly_rate == 0.0
    assert result.method_agreement_count == 0


def test_union_does_not_duplicate_anomalies_detected_by_multiple_methods() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([0.0] * 8 + [20.0])
    )

    assert result.anomaly_count == 1
    assert result.anomalous_records[0].detected_by == ("iqr", "mad")


def test_method_rates_are_consistent_with_record_flags() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([-20.0] + [0.0] * 10 + [20.0])
    )

    for method_result in result.method_results:
        records_flagged = sum(
            method_result.method in record.detected_by for record in result.records
        )

        assert method_result.flagged_count == records_flagged
        assert method_result.flagged_rate == pytest.approx(
            records_flagged / result.sample_count
        )


# ---------------------------------------------------------------------------
# Validação do relatório de regressão recebido
# ---------------------------------------------------------------------------


def test_rejects_an_object_that_is_not_a_regression_report() -> None:
    with pytest.raises(TypeError, match="RegressionExperimentReport"):
        detect_delivery_duration_residual_anomalies(None)  # type: ignore[arg-type]


def test_rejects_invalid_dataset_fingerprint() -> None:
    regression_report = replace(
        _build_report([0.0, 1.0, 2.0]),
        dataset_fingerprint="invalid",
    )

    with pytest.raises(ValueError, match="fingerprint"):
        detect_delivery_duration_residual_anomalies(regression_report)


def test_rejects_empty_holdout_predictions() -> None:
    regression_report = _build_report([])

    with pytest.raises(ValueError, match="não possui previsões"):
        detect_delivery_duration_residual_anomalies(regression_report)


def test_rejects_prediction_count_different_from_holdout_count() -> None:
    regression_report = _build_report([0.0, 1.0, 2.0])
    inconsistent_holdout = replace(
        regression_report.holdout,
        test_count=4,
    )
    inconsistent_report = replace(
        regression_report,
        holdout=inconsistent_holdout,
    )

    with pytest.raises(ValueError, match="não corresponde"):
        detect_delivery_duration_residual_anomalies(inconsistent_report)


def test_rejects_duplicate_order_ids() -> None:
    regression_report = _build_report([0.0, 1.0, 2.0])
    duplicate_prediction = replace(
        regression_report.holdout_predictions[1],
        order_id=regression_report.holdout_predictions[0].order_id,
    )
    inconsistent_report = replace(
        regression_report,
        holdout_predictions=(
            regression_report.holdout_predictions[0],
            duplicate_prediction,
            regression_report.holdout_predictions[2],
        ),
    )

    with pytest.raises(ValueError, match="duplicado"):
        detect_delivery_duration_residual_anomalies(inconsistent_report)


def test_rejects_non_finite_observed_duration() -> None:
    regression_report = _build_report([0.0, 1.0, 2.0])
    invalid_prediction = replace(
        regression_report.holdout_predictions[1],
        observed_minutes=float("inf"),
    )
    inconsistent_report = replace(
        regression_report,
        holdout_predictions=(
            regression_report.holdout_predictions[0],
            invalid_prediction,
            regression_report.holdout_predictions[2],
        ),
    )

    with pytest.raises(ValueError, match="finito"):
        detect_delivery_duration_residual_anomalies(inconsistent_report)


def test_rejects_non_finite_predicted_duration() -> None:
    regression_report = _build_report([0.0, 1.0, 2.0])
    invalid_prediction = replace(
        regression_report.holdout_predictions[1],
        predicted_minutes=float("nan"),
    )
    inconsistent_report = replace(
        regression_report,
        holdout_predictions=(
            regression_report.holdout_predictions[0],
            invalid_prediction,
            regression_report.holdout_predictions[2],
        ),
    )

    with pytest.raises(ValueError, match="finito"):
        detect_delivery_duration_residual_anomalies(inconsistent_report)


def test_rejects_non_boolean_rain_metadata() -> None:
    regression_report = _build_report([0.0, 1.0, 2.0])
    invalid_prediction = replace(
        regression_report.holdout_predictions[1],
        is_raining=1,  # type: ignore[arg-type]
    )
    inconsistent_report = replace(
        regression_report,
        holdout_predictions=(
            regression_report.holdout_predictions[0],
            invalid_prediction,
            regression_report.holdout_predictions[2],
        ),
    )

    with pytest.raises(ValueError, match="chuva"):
        detect_delivery_duration_residual_anomalies(inconsistent_report)


def test_rejects_duplicate_or_invalid_prediction_metadata() -> None:
    regression_report = _build_report([0.0, 1.0, 2.0])
    invalid_prediction = replace(
        regression_report.holdout_predictions[1],
        city=" ",
    )
    inconsistent_report = replace(
        regression_report,
        holdout_predictions=(
            regression_report.holdout_predictions[0],
            invalid_prediction,
            regression_report.holdout_predictions[2],
        ),
    )

    with pytest.raises(ValueError, match="cidade"):
        detect_delivery_duration_residual_anomalies(inconsistent_report)


# ---------------------------------------------------------------------------
# Validação dos parâmetros públicos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("zscore_threshold", 0),
        ("zscore_threshold", -1),
        ("zscore_threshold", float("nan")),
        ("zscore_threshold", float("inf")),
        ("iqr_multiplier", 0),
        ("iqr_multiplier", -1),
        ("iqr_multiplier", float("nan")),
        ("mad_threshold", 0),
        ("mad_threshold", -1),
        ("mad_threshold", float("inf")),
    ],
)
def test_rejects_invalid_threshold_values(
    parameter: str,
    value: float,
) -> None:
    with pytest.raises(ValueError):
        detect_delivery_duration_residual_anomalies(
            _build_report([0.0, 1.0, 2.0]),
            **{parameter: value},
        )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("zscore_threshold", True),
        ("zscore_threshold", "3"),
        ("iqr_multiplier", False),
        ("iqr_multiplier", "1.5"),
        ("mad_threshold", True),
    ],
)
def test_rejects_non_numeric_threshold_types(
    parameter: str,
    value: object,
) -> None:
    with pytest.raises(TypeError):
        detect_delivery_duration_residual_anomalies(
            _build_report([0.0, 1.0, 2.0]),
            **{parameter: value},
        )


# ---------------------------------------------------------------------------
# Contratos dos modelos de saída
# ---------------------------------------------------------------------------


def test_method_result_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="desconhecido"):
        ResidualAnomalyMethodResult(
            method="unknown",
            center=0.0,
            scale=1.0,
            lower_threshold=-3.0,
            upper_threshold=3.0,
            detection_threshold=3.0,
            flagged_count=0,
            flagged_rate=0.0,
            degenerate_scale=False,
        )


def test_method_result_rejects_inverted_thresholds() -> None:
    with pytest.raises(ValueError, match="inferior"):
        ResidualAnomalyMethodResult(
            method="zscore",
            center=0.0,
            scale=1.0,
            lower_threshold=4.0,
            upper_threshold=-4.0,
            detection_threshold=3.0,
            flagged_count=0,
            flagged_rate=0.0,
            degenerate_scale=False,
        )


def test_record_rejects_inconsistent_anomaly_flag() -> None:
    with pytest.raises(ValueError, match="is_anomaly"):
        ResidualAnomalyRecord(
            order_id=1,
            order_timestamp="2025-12-01T12:00:00",
            city="São Paulo",
            vehicle="motorcycle",
            observed_minutes=30.0,
            predicted_minutes=30.0,
            residual_minutes=0.0,
            z_score=0.0,
            robust_z_score=0.0,
            detected_by=("iqr",),
            is_anomaly=False,
        )


def test_default_thresholds_match_documented_protocol() -> None:
    assert DEFAULT_ZSCORE_THRESHOLD == 3.0
    assert DEFAULT_IQR_MULTIPLIER == 1.5
    assert DEFAULT_MAD_THRESHOLD == 3.5


# ---------------------------------------------------------------------------
# Integração dos agrupamentos por cidade e restaurante (dataset v2)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def v2_delivery_dataset():
    """Carrega uma única vez o dataset v2 usado nos contratos de integração."""

    from ai_analyst.ml.datasets import load_delivery_dataset

    return load_delivery_dataset(Path("data/delivery_v2.duckdb"), version="v2")


def _build_report_for_dataset(dataset, sample_count: int = 60):
    """Associa previsões sintéticas a pedidos entregues reais do dataset v2."""

    delivered_orders = dataset.orders.loc[
        dataset.orders["status"].eq("delivered"),
        ["order_id", "city", "restaurant_id"],
    ]
    sample = delivered_orders.sample(n=sample_count, random_state=42)
    rows = sample.to_dict(orient="records")

    residuals = [0.0] * (sample_count - 4) + [20.0, -20.0, 25.0, -25.0]
    base_report = _build_report(residuals)
    predictions = tuple(
        replace(
            prediction,
            order_id=int(row["order_id"]),
            city=str(row["city"]),
        )
        for prediction, row in zip(
            base_report.holdout_predictions,
            rows,
            strict=True,
        )
    )

    return (
        replace(
            base_report,
            dataset_name="Delivery Dataset v2",
            dataset_version=dataset.metadata.version,
            dataset_fingerprint=dataset.metadata.fingerprint,
            holdout_predictions=predictions,
        ),
        rows,
    )


def test_builds_city_and_restaurant_summaries_from_real_dataset(
    v2_delivery_dataset,
) -> None:
    regression_report, sampled_orders = _build_report_for_dataset(v2_delivery_dataset)

    result = detect_delivery_duration_residual_anomalies(
        regression_report,
        dataset=v2_delivery_dataset,
    )

    assert result.restaurant_analysis_available is True
    assert len(result.city_summaries) > 1
    assert len(result.restaurant_summaries) > 1
    assert sum(item.sample_count for item in result.city_summaries) == (
        result.sample_count
    )
    assert sum(item.sample_count for item in result.restaurant_summaries) == (
        result.sample_count
    )

    expected_city_counts = {
        str(city): int(count)
        for city, count in (
            v2_delivery_dataset.orders.loc[
                v2_delivery_dataset.orders["order_id"].isin(
                    [row["order_id"] for row in sampled_orders]
                )
            ]
            .groupby("city")
            .size()
            .items()
        )
    }
    actual_city_counts = {
        summary.city: summary.sample_count for summary in result.city_summaries
    }
    assert actual_city_counts == expected_city_counts

    expected_restaurant_ids = {int(row["restaurant_id"]) for row in sampled_orders}
    actual_restaurant_ids = {
        int(summary.restaurant_id) for summary in result.restaurant_summaries
    }
    assert actual_restaurant_ids == expected_restaurant_ids


def test_enriches_records_with_restaurant_metadata_without_changing_features(
    v2_delivery_dataset,
) -> None:
    regression_report, sampled_orders = _build_report_for_dataset(v2_delivery_dataset)

    result = detect_delivery_duration_residual_anomalies(
        regression_report,
        dataset=v2_delivery_dataset,
    )

    restaurant_lookup = v2_delivery_dataset.restaurants.set_index("restaurant_id")
    sampled_by_order_id = {int(row["order_id"]): row for row in sampled_orders}

    assert len(result.records) == regression_report.holdout.test_count
    for record in result.records:
        order = sampled_by_order_id[record.order_id]
        restaurant_id = int(order["restaurant_id"])
        restaurant = restaurant_lookup.loc[restaurant_id]

        assert record.restaurant_id == restaurant_id
        assert record.restaurant_name == str(restaurant["name"])
        assert record.restaurant_category == str(restaurant["category"])
        assert record.restaurant_city == str(restaurant["city"])
        assert record.city == str(order["city"])

    # O identificador e o nome do restaurante são metadados de análise,
    # não variáveis que possam ser introduzidas retroativamente no modelo.
    assert "restaurant_id" not in regression_report.feature_names
    assert "restaurant_name" not in regression_report.feature_names


def test_group_summaries_reconcile_anomaly_counts_and_residual_metrics(
    v2_delivery_dataset,
) -> None:
    regression_report, _ = _build_report_for_dataset(v2_delivery_dataset)

    result = detect_delivery_duration_residual_anomalies(
        regression_report,
        dataset=v2_delivery_dataset,
    )

    for summary in result.city_summaries:
        records = [record for record in result.records if record.city == summary.city]
        residuals = np.asarray(
            [record.residual_minutes for record in records],
            dtype=np.float64,
        )

        assert summary.sample_count == len(records)
        assert summary.anomaly_count == sum(record.is_anomaly for record in records)
        assert summary.mean_residual_minutes == pytest.approx(np.mean(residuals))
        assert summary.mean_absolute_error_minutes == pytest.approx(
            np.mean(np.abs(residuals))
        )

    for summary in result.restaurant_summaries:
        records = [
            record
            for record in result.records
            if record.restaurant_id == summary.restaurant_id
        ]
        residuals = np.asarray(
            [record.residual_minutes for record in records],
            dtype=np.float64,
        )

        assert summary.sample_count == len(records)
        assert summary.anomaly_count == sum(record.is_anomaly for record in records)
        assert summary.mean_residual_minutes == pytest.approx(np.mean(residuals))
        assert summary.mean_absolute_error_minutes == pytest.approx(
            np.mean(np.abs(residuals))
        )


def test_city_summaries_remain_available_without_restaurant_enrichment() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report([-3.0, -1.0, 0.0, 2.0, 5.0])
    )

    assert result.restaurant_analysis_available is False
    assert result.restaurant_summaries == ()
    assert len(result.city_summaries) == 1
    assert result.city_summaries[0].city == "São Paulo"
    assert result.city_summaries[0].sample_count == 5


def test_rejects_dataset_with_fingerprint_different_from_regression_report(
    v2_delivery_dataset,
) -> None:
    regression_report, _ = _build_report_for_dataset(v2_delivery_dataset)
    inconsistent_report = replace(
        regression_report,
        dataset_fingerprint="0" * 64,
    )

    with pytest.raises(ValueError, match="fingerprint"):
        detect_delivery_duration_residual_anomalies(
            inconsistent_report,
            dataset=v2_delivery_dataset,
        )


def test_rejects_prediction_city_inconsistent_with_order_metadata(
    v2_delivery_dataset,
) -> None:
    regression_report, _ = _build_report_for_dataset(v2_delivery_dataset)
    first_prediction = replace(
        regression_report.holdout_predictions[0],
        city="Cidade incompatível",
    )
    inconsistent_report = replace(
        regression_report,
        holdout_predictions=(
            first_prediction,
            *regression_report.holdout_predictions[1:],
        ),
    )

    with pytest.raises(ValueError, match="cidade"):
        detect_delivery_duration_residual_anomalies(
            inconsistent_report,
            dataset=v2_delivery_dataset,
        )


def test_rejects_order_id_that_is_not_present_in_delivered_dataset(
    v2_delivery_dataset,
) -> None:
    regression_report, _ = _build_report_for_dataset(v2_delivery_dataset)
    first_prediction = replace(
        regression_report.holdout_predictions[0],
        order_id=9_999_999_999,
    )
    inconsistent_report = replace(
        regression_report,
        holdout_predictions=(
            first_prediction,
            *regression_report.holdout_predictions[1:],
        ),
    )

    with pytest.raises(ValueError):
        detect_delivery_duration_residual_anomalies(
            inconsistent_report,
            dataset=v2_delivery_dataset,
        )


# ---------------------------------------------------------------------------
# Isolation Forest — comparação com os métodos estatísticos
# ---------------------------------------------------------------------------


def test_isolation_forest_remains_opt_in_by_default() -> None:
    result = detect_delivery_duration_residual_anomalies(
        _build_report(np.linspace(-8.0, 8.0, 48))
    )

    assert result.isolation_forest_result is None
    assert result.isolation_forest_anomaly_count == 0
    assert result.all_detectors_agreement_count == result.method_agreement_count
    assert all(record.isolation_forest_score is None for record in result.records)
    assert all(record.isolation_forest_anomaly is None for record in result.records)
    assert all(
        set(record.detected_by).issubset({"zscore", "iqr", "mad"})
        for record in result.records
    )


def test_isolation_forest_records_scores_flags_and_configuration() -> None:
    regression_report = _build_report(np.linspace(-12.0, 12.0, 80))

    result = detect_delivery_duration_residual_anomalies(
        regression_report,
        include_isolation_forest=True,
        isolation_forest_contamination=0.10,
        isolation_forest_n_estimators=80,
        isolation_forest_max_samples=0.75,
        isolation_forest_random_state=17,
    )

    model_result = result.isolation_forest_result

    assert isinstance(model_result, ResidualAnomalyModelResult)
    assert model_result.method == "isolation_forest"
    assert model_result.contamination == pytest.approx(0.10)
    assert model_result.n_estimators == 80
    assert model_result.max_samples == pytest.approx(0.75)
    assert model_result.random_state == 17
    assert model_result.decision_score_threshold == 0.0
    assert model_result.sample_count == result.sample_count
    assert model_result.flagged_count == sum(
        "isolation_forest" in record.detected_by for record in result.records
    )
    assert model_result.flagged_rate == pytest.approx(
        model_result.flagged_count / result.sample_count
    )

    for record in result.records:
        assert record.isolation_forest_score is not None
        assert np.isfinite(record.isolation_forest_score)
        assert record.isolation_forest_anomaly is (
            "isolation_forest" in record.detected_by
        )
        assert record.isolation_forest_anomaly is (record.isolation_forest_score < 0.0)

    assert "isolation_forest" not in {item.method for item in result.method_results}
    assert result.isolation_forest_anomaly_count == model_result.flagged_count
    assert result.anomaly_count == sum(record.is_anomaly for record in result.records)
    assert result.method_agreement_count == sum(
        {"zscore", "iqr", "mad"}.issubset(record.detected_by)
        for record in result.records
    )
    assert result.all_detectors_agreement_count == sum(
        {"zscore", "iqr", "mad", "isolation_forest"}.issubset(record.detected_by)
        for record in result.records
    )

    with pytest.raises(FrozenInstanceError):
        model_result.flagged_count = 0  # type: ignore[misc]


def test_isolation_forest_is_reproducible_with_the_same_random_state() -> None:
    regression_report = _build_report(
        np.concatenate(
            (
                np.linspace(-4.0, 4.0, 56),
                np.asarray([-18.0, -15.0, -12.0, 12.0, 15.0, 18.0]),
            )
        )
    )
    options = {
        "include_isolation_forest": True,
        "isolation_forest_contamination": 0.10,
        "isolation_forest_n_estimators": 100,
        "isolation_forest_max_samples": "auto",
        "isolation_forest_random_state": 2026,
    }

    first = detect_delivery_duration_residual_anomalies(
        regression_report,
        **options,
    )
    second = detect_delivery_duration_residual_anomalies(
        regression_report,
        **options,
    )

    first_scores = [record.isolation_forest_score for record in first.records]
    second_scores = [record.isolation_forest_score for record in second.records]

    assert first_scores == pytest.approx(second_scores, abs=0.0, rel=0.0)
    assert [record.detected_by for record in first.records] == [
        record.detected_by for record in second.records
    ]
    assert first.isolation_forest_result == second.isolation_forest_result


def test_isolation_forest_requires_boolean_opt_in_flag() -> None:
    with pytest.raises(TypeError, match="booleano"):
        detect_delivery_duration_residual_anomalies(
            _build_report([0.0, 1.0, 2.0]),
            include_isolation_forest=1,  # type: ignore[arg-type]
        )


def test_isolation_forest_requires_at_least_two_holdout_observations() -> None:
    with pytest.raises(ValueError, match="duas observações"):
        detect_delivery_duration_residual_anomalies(
            _build_report([2.0]),
            include_isolation_forest=True,
        )


@pytest.mark.parametrize(
    ("parameter", "value", "exception"),
    [
        ("isolation_forest_contamination", 0, ValueError),
        ("isolation_forest_contamination", 0.6, ValueError),
        ("isolation_forest_contamination", True, TypeError),
        ("isolation_forest_contamination", "0.1", TypeError),
        ("isolation_forest_n_estimators", 0, ValueError),
        ("isolation_forest_n_estimators", True, TypeError),
        ("isolation_forest_n_estimators", 20.0, TypeError),
        ("isolation_forest_max_samples", 0, ValueError),
        ("isolation_forest_max_samples", 13, ValueError),
        ("isolation_forest_max_samples", 0.0, ValueError),
        ("isolation_forest_max_samples", 1.1, ValueError),
        ("isolation_forest_max_samples", True, TypeError),
        ("isolation_forest_max_samples", "invalid", ValueError),
        ("isolation_forest_random_state", -1, ValueError),
        ("isolation_forest_random_state", True, TypeError),
        ("isolation_forest_random_state", 42.0, TypeError),
    ],
)
def test_rejects_invalid_isolation_forest_configuration(
    parameter: str,
    value: object,
    exception: type[Exception],
) -> None:
    regression_report = _build_report([float(index) for index in range(12)])

    with pytest.raises(exception):
        detect_delivery_duration_residual_anomalies(
            regression_report,
            include_isolation_forest=True,
            **{parameter: value},
        )


def test_isolation_forest_flags_are_included_in_city_and_restaurant_summaries(
    v2_delivery_dataset,
) -> None:
    regression_report, _ = _build_report_for_dataset(v2_delivery_dataset)

    result = detect_delivery_duration_residual_anomalies(
        regression_report,
        dataset=v2_delivery_dataset,
        include_isolation_forest=True,
        isolation_forest_contamination=0.10,
        isolation_forest_n_estimators=60,
        isolation_forest_random_state=42,
    )

    assert result.isolation_forest_result is not None

    for summary in result.city_summaries:
        expected_count = sum(
            "isolation_forest" in record.detected_by
            for record in result.records
            if record.city == summary.city
        )
        assert summary.isolation_forest_flagged_count == expected_count

    for summary in result.restaurant_summaries:
        expected_count = sum(
            "isolation_forest" in record.detected_by
            for record in result.records
            if record.restaurant_id == summary.restaurant_id
        )
        assert summary.isolation_forest_flagged_count == expected_count

    assert (
        sum(summary.isolation_forest_flagged_count for summary in result.city_summaries)
        == result.isolation_forest_anomaly_count
    )
    assert (
        sum(
            summary.isolation_forest_flagged_count
            for summary in result.restaurant_summaries
        )
        == result.isolation_forest_anomaly_count
    )


def test_isolation_forest_preserves_statistical_results() -> None:
    regression_report = _build_report(
        np.concatenate((np.linspace(-5.0, 5.0, 50), np.asarray([-20.0, 20.0])))
    )

    statistical_only = detect_delivery_duration_residual_anomalies(regression_report)
    with_isolation_forest = detect_delivery_duration_residual_anomalies(
        regression_report,
        include_isolation_forest=True,
        isolation_forest_contamination=0.08,
        isolation_forest_n_estimators=80,
        isolation_forest_random_state=11,
    )

    assert statistical_only.method_results == with_isolation_forest.method_results
    assert [record.z_score for record in statistical_only.records] == [
        record.z_score for record in with_isolation_forest.records
    ]
    assert [record.robust_z_score for record in statistical_only.records] == [
        record.robust_z_score for record in with_isolation_forest.records
    ]
