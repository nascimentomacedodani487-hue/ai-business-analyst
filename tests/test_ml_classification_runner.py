"""Testes do executor temporal de classificação de cancelamentos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import ai_analyst.ml.classification_runner as runner_module
from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.artifacts import ArtifactAlreadyExistsError, ArtifactStore
from ai_analyst.ml.classification_runner import (
    run_cancellation_classification_experiment,
)
from ai_analyst.ml.datasets import (
    DATASET_NAME,
    DATASET_PERIOD,
    DATASET_VERSION,
    FINGERPRINT_ALGORITHM,
    DatasetMetadata,
    DeliveryDataset,
    calculate_dataset_fingerprint,
)
from ai_analyst.ml.history import ExperimentHistoryStore
from ai_analyst.ml.schemas import (
    ExperimentStatus,
    MLTaskType,
    PredictionMoment,
)

EXPERIMENT_ID = "classification-runner-test-001"
ENGINEERED_EXPERIMENT_ID = "classification-runner-engineered-test-001"
LINEAGE_CHILD_EXPERIMENT_ID = "classification-runner-lineage-child-001"

EXPECTED_MODEL_VERSION = "1.2.3"

EXPECTED_MODEL_NAMES = (
    "dummy_classifier",
    "logistic_regression",
)

EXPECTED_VALIDATION_WINDOWS = (
    ("2025-09-01", "2025-09-30"),
    ("2025-10-01", "2025-10-31"),
)

EXPECTED_HOLDOUT = (
    "2025-11-01",
    "2025-12-31",
)

EXPECTED_CALIBRATION_N_BINS = 10
EXPECTED_CALIBRATION_STRATEGY = "uniform"

EXPECTED_THRESHOLD_SELECTION_STRATEGY = "global_validation_oof_f1"

EXPECTED_THRESHOLD_DIAGNOSTIC_STRATEGY = "per_window_best_f1_exploratory"

EXPECTED_BASELINE_FEATURE_PROFILE = "baseline"
EXPECTED_ENGINEERED_FEATURE_PROFILE = "cancellation_engineered"

EXPECTED_BASELINE_FEATURE_COUNT = 11
EXPECTED_ENGINEERED_FEATURE_COUNT = 16

EXPECTED_CANCELLATION_FEATURES = {
    "is_peak_hour",
    "is_friday_to_sunday",
    "log_items_total",
    "has_discount",
    "discount_rate",
}

EXPECTED_BASELINE_FEATURES = {
    "order_hour",
    "order_day_of_week",
    "order_month",
    "is_weekend",
    "city",
    "items_total",
    "delivery_fee",
    "discount",
    "payment_method",
    "restaurant_category",
    "customer_tenure_days",
}

FORBIDDEN_FEATURES = {
    "order_id",
    "customer_id",
    "restaurant_id",
    "courier_id",
    "status",
    "delivery_minutes",
    "customer_rating",
    "distance_km",
    "vehicle",
    "prep_minutes",
    "is_raining",
    "restaurant_avg_rating",
}


# ---------------------------------------------------------------------------
# Dados auxiliares
# ---------------------------------------------------------------------------


def make_delivery_dataset(
    n_orders: int = 10_000,
) -> DeliveryDataset:
    """Cria um DeliveryDataset reproduzível para os testes de integração."""

    tables = generate_tables(
        seed=42,
        n_orders=n_orders,
    )

    fingerprint = calculate_dataset_fingerprint(
        tables,
        algorithm=FINGERPRINT_ALGORITHM,
    )

    metadata = DatasetMetadata(
        name=DATASET_NAME,
        version=DATASET_VERSION,
        period=DATASET_PERIOD,
        source_path="synthetic://classification-runner-tests",
        fingerprint=fingerprint.sha256,
        fingerprint_algorithm=FINGERPRINT_ALGORITHM,
        table_fingerprints=fingerprint.table_sha256,
        row_counts={
            table_name: len(dataframe) for table_name, dataframe in tables.items()
        },
    )

    return DeliveryDataset(
        _tables=tables,
        metadata=metadata,
    )


@pytest.fixture(scope="module")
def delivery_dataset() -> DeliveryDataset:
    """Dataset compartilhado pelos testes de integração."""

    return make_delivery_dataset()


@pytest.fixture(scope="module")
def completed_experiment(
    delivery_dataset: DeliveryDataset,
    tmp_path_factory,
):
    """Executa um experimento baseline completo e reutiliza seus resultados."""

    root = tmp_path_factory.mktemp("classification-runner")

    history_store = ExperimentHistoryStore(
        root / "history.sqlite3",
    )

    artifact_store = ArtifactStore(
        root / "artifacts",
    )

    report = run_cancellation_classification_experiment(
        experiment_id=EXPERIMENT_ID,
        dataset=delivery_dataset,
        history_store=history_store,
        artifact_store=artifact_store,
        model_names=EXPECTED_MODEL_NAMES,
        random_seed=42,
        n_jobs=1,
    )

    return {
        "report": report,
        "history": history_store,
        "artifacts": artifact_store,
        "root": root,
    }


@pytest.fixture(scope="module")
def completed_lineage_experiment(
    delivery_dataset: DeliveryDataset,
    completed_experiment,
):
    """Executa um experimento filho com linhagem real para um pai concluído.

    Reutiliza o mesmo histórico SQLite e o mesmo ArtifactStore do
    experimento pai. Dessa forma, a publicação do filho precisa validar
    um artefato pai efetivamente existente e íntegro.
    """

    history_store = completed_experiment["history"]
    artifact_store = completed_experiment["artifacts"]

    report = run_cancellation_classification_experiment(
        experiment_id=LINEAGE_CHILD_EXPERIMENT_ID,
        dataset=delivery_dataset,
        history_store=history_store,
        artifact_store=artifact_store,
        model_names=EXPECTED_MODEL_NAMES,
        random_seed=42,
        n_jobs=1,
        model_version=EXPECTED_MODEL_VERSION,
        parent_experiment_id=EXPERIMENT_ID,
    )

    return {
        "report": report,
        "history": history_store,
        "artifacts": artifact_store,
        "parent_experiment_id": EXPERIMENT_ID,
    }


@pytest.fixture(scope="module")
def completed_engineered_experiment(
    delivery_dataset: DeliveryDataset,
    tmp_path_factory,
):
    """Executa um experimento com feature engineering habilitado."""

    root = tmp_path_factory.mktemp("classification-runner-engineered")

    history_store = ExperimentHistoryStore(
        root / "history.sqlite3",
    )

    artifact_store = ArtifactStore(
        root / "artifacts",
    )

    report = run_cancellation_classification_experiment(
        experiment_id=ENGINEERED_EXPERIMENT_ID,
        dataset=delivery_dataset,
        history_store=history_store,
        artifact_store=artifact_store,
        model_names=EXPECTED_MODEL_NAMES,
        random_seed=42,
        n_jobs=1,
        include_cancellation_features=True,
    )

    return {
        "report": report,
        "history": history_store,
        "artifacts": artifact_store,
        "root": root,
    }


def make_stores(tmp_path: Path):
    """Cria repositórios isolados para testes de ciclo de vida."""

    history = ExperimentHistoryStore(
        tmp_path / "history.sqlite3",
    )

    artifacts = ArtifactStore(
        tmp_path / "artifacts",
    )

    return history, artifacts


# ---------------------------------------------------------------------------
# Integração dos perfis de features
# ---------------------------------------------------------------------------


def test_supervised_dataset_profiles_preserve_target_and_timestamp(
    delivery_dataset,
):
    baseline, baseline_names, _ = runner_module._build_supervised_dataset(
        delivery_dataset,
    )

    engineered, engineered_names, _ = runner_module._build_supervised_dataset(
        delivery_dataset,
        include_cancellation_features=True,
    )

    assert len(baseline) == len(engineered)

    assert baseline["is_canceled"].equals(engineered["is_canceled"])

    assert baseline["__ml_split_timestamp__"].equals(
        engineered["__ml_split_timestamp__"]
    )

    assert EXPECTED_BASELINE_FEATURES.issubset(baseline_names)

    assert EXPECTED_BASELINE_FEATURES.issubset(engineered_names)

    assert set(engineered_names) - set(baseline_names) == (
        EXPECTED_CANCELLATION_FEATURES
    )


def test_supervised_dataset_uses_baseline_profile_by_default(
    delivery_dataset,
):
    _, feature_names, _ = runner_module._build_supervised_dataset(
        delivery_dataset,
    )

    assert len(feature_names) == EXPECTED_BASELINE_FEATURE_COUNT

    assert EXPECTED_BASELINE_FEATURES.issubset(feature_names)

    assert EXPECTED_CANCELLATION_FEATURES.isdisjoint(feature_names)


def test_supervised_dataset_adds_only_expected_cancellation_features(
    delivery_dataset,
):
    _, baseline_names, _ = runner_module._build_supervised_dataset(
        delivery_dataset,
    )

    _, engineered_names, _ = runner_module._build_supervised_dataset(
        delivery_dataset,
        include_cancellation_features=True,
    )

    assert len(engineered_names) == EXPECTED_ENGINEERED_FEATURE_COUNT

    assert set(engineered_names) - set(baseline_names) == (
        EXPECTED_CANCELLATION_FEATURES
    )

    assert FORBIDDEN_FEATURES.isdisjoint(engineered_names)


def test_supervised_dataset_rejects_invalid_feature_profile_flag(
    delivery_dataset,
):
    for invalid_value in (None, 1, "true", np.bool_(True)):
        with pytest.raises(TypeError):
            runner_module._build_supervised_dataset(
                delivery_dataset,
                include_cancellation_features=invalid_value,
            )


def test_runner_uses_baseline_profile_by_default(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert len(report.feature_names) == EXPECTED_BASELINE_FEATURE_COUNT

    assert EXPECTED_BASELINE_FEATURES.issubset(report.feature_names)

    assert EXPECTED_CANCELLATION_FEATURES.isdisjoint(report.feature_names)


def test_runner_uses_engineered_profile_when_enabled(
    completed_engineered_experiment,
):
    report = completed_engineered_experiment["report"]

    assert len(report.feature_names) == EXPECTED_ENGINEERED_FEATURE_COUNT

    assert EXPECTED_BASELINE_FEATURES.issubset(report.feature_names)

    assert EXPECTED_CANCELLATION_FEATURES.issubset(report.feature_names)

    assert FORBIDDEN_FEATURES.isdisjoint(report.feature_names)


def test_runner_engineered_profile_preserves_dataset_identity(
    completed_engineered_experiment,
    delivery_dataset,
):
    report = completed_engineered_experiment["report"]

    assert report.dataset_fingerprint == delivery_dataset.metadata.fingerprint


def test_runner_engineered_profile_keeps_validation_windows(
    completed_engineered_experiment,
):
    report = completed_engineered_experiment["report"]

    for model_result in report.model_results:
        observed_windows = tuple(
            (
                window.test_start,
                window.test_end,
            )
            for window in model_result.windows
        )

        assert observed_windows == EXPECTED_VALIDATION_WINDOWS


# ---------------------------------------------------------------------------
# Contrato geral do executor
# ---------------------------------------------------------------------------


def test_runner_returns_experiment_report(completed_experiment):
    report = completed_experiment["report"]

    assert report.experiment_id == EXPERIMENT_ID
    assert isinstance(report.dataset_fingerprint, str)
    assert len(report.dataset_fingerprint) == 64

    assert report.selected_model in EXPECTED_MODEL_NAMES
    assert 0.0 <= report.selected_threshold <= 1.0
    assert report.threshold_metric == "f1"


def test_runner_returns_immutable_feature_names(completed_experiment):
    report = completed_experiment["report"]

    assert isinstance(report.feature_names, tuple)
    assert report.feature_names
    assert len(report.feature_names) == len(set(report.feature_names))


def test_runner_uses_only_verified_order_created_features(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert FORBIDDEN_FEATURES.isdisjoint(report.feature_names)

    assert {
        "order_hour",
        "order_day_of_week",
        "order_month",
        "is_weekend",
        "city",
        "items_total",
        "delivery_fee",
        "discount",
        "payment_method",
        "restaurant_category",
        "customer_tenure_days",
    }.issubset(report.feature_names)


def test_runner_preserves_dataset_fingerprint(
    completed_experiment,
    delivery_dataset,
):
    report = completed_experiment["report"]

    assert report.dataset_fingerprint == delivery_dataset.metadata.fingerprint


# ---------------------------------------------------------------------------
# Comparação dos modelos
# ---------------------------------------------------------------------------


def test_runner_evaluates_all_requested_models(completed_experiment):
    report = completed_experiment["report"]

    observed_names = tuple(result.model_name for result in report.model_results)

    assert observed_names == EXPECTED_MODEL_NAMES


def test_runner_uses_average_precision_for_model_selection(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.model_results

    scores = {
        result.model_name: result.mean_average_precision
        for result in report.model_results
    }

    assert report.selected_model in scores

    best_score = max(scores.values())

    assert scores[report.selected_model] == pytest.approx(best_score)


@pytest.mark.parametrize(
    "model_name",
    EXPECTED_MODEL_NAMES,
)
def test_runner_evaluates_each_model_in_both_validation_windows(
    completed_experiment,
    model_name,
):
    report = completed_experiment["report"]

    model_result = next(
        result for result in report.model_results if result.model_name == model_name
    )

    assert len(model_result.windows) == 2

    observed_windows = tuple(
        (
            window.test_start,
            window.test_end,
        )
        for window in model_result.windows
    )

    assert observed_windows == EXPECTED_VALIDATION_WINDOWS


def test_runner_computes_mean_average_precision_from_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    for model_result in report.model_results:
        values = [
            window.metrics["average_precision"] for window in model_result.windows
        ]

        expected = float(np.mean(values))

        assert model_result.mean_average_precision == pytest.approx(expected)


@pytest.mark.parametrize(
    "model_name",
    EXPECTED_MODEL_NAMES,
)
def test_runner_validation_metrics_contain_ranking_metrics(
    completed_experiment,
    model_name,
):
    report = completed_experiment["report"]

    model_result = next(
        result for result in report.model_results if result.model_name == model_name
    )

    for window in model_result.windows:
        assert window.metrics["average_precision"] is not None
        assert window.metrics["roc_auc"] is not None
        assert window.metrics["brier_score"] is not None


# ---------------------------------------------------------------------------
# Validação temporal e prevenção de vazamento
# ---------------------------------------------------------------------------


def test_runner_uses_expanding_validation_windows(completed_experiment):
    report = completed_experiment["report"]

    for model_result in report.model_results:
        first, second = model_result.windows

        assert first.train_count > 0
        assert second.train_count > first.train_count

        assert first.test_count > 0
        assert second.test_count > 0


def test_runner_never_trains_on_future_validation_records(
    completed_experiment,
):
    report = completed_experiment["report"]

    for model_result in report.model_results:
        for window in model_result.windows:
            assert window.train_end < window.test_start


def test_runner_records_validation_class_distribution(
    completed_experiment,
):
    report = completed_experiment["report"]

    for model_result in report.model_results:
        for window in model_result.windows:
            assert window.train_positive_count > 0
            assert window.test_positive_count > 0

            assert window.train_positive_count <= window.train_count
            assert window.test_positive_count <= window.test_count

            assert 0.0 < window.train_prevalence <= 1.0
            assert 0.0 < window.test_prevalence <= 1.0


def test_runner_uses_disjoint_validation_test_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    for model_result in report.model_results:
        first, second = model_result.windows

        assert first.test_end < second.test_start


def test_runner_keeps_final_holdout_after_validation(
    completed_experiment,
):
    report = completed_experiment["report"]

    for model_result in report.model_results:
        for window in model_result.windows:
            assert window.test_end < report.holdout.test_start

    assert report.holdout.test_start == EXPECTED_HOLDOUT[0]
    assert report.holdout.test_end == EXPECTED_HOLDOUT[1]


def test_runner_trains_final_model_before_holdout(
    completed_experiment,
):
    report = completed_experiment["report"]
    holdout = report.holdout

    assert holdout.train_count > holdout.test_count
    assert holdout.train_end < holdout.test_start

    assert holdout.test_positive_count > 0
    assert holdout.test_positive_count < holdout.test_count


def test_runner_includes_entire_last_day_before_holdout_in_training(
    completed_experiment,
):
    report = completed_experiment["report"]
    holdout = report.holdout

    assert str(holdout.train_end)[:10] == "2025-10-31"


def test_runner_does_not_include_holdout_in_model_comparison(
    completed_experiment,
):
    report = completed_experiment["report"]

    for model_result in report.model_results:
        assert len(model_result.windows) == len(EXPECTED_VALIDATION_WINDOWS)

        assert all(
            window.test_end < EXPECTED_HOLDOUT[0] for window in model_result.windows
        )


# ---------------------------------------------------------------------------
# Seleção de threshold
# ---------------------------------------------------------------------------


def test_runner_selects_threshold_using_validation_metrics(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.threshold_metric == "f1"
    assert report.validation_metrics["f1"] is not None
    assert report.validation_metrics["sample_count"] > 0


def test_runner_holdout_metrics_use_selected_threshold(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.holdout.metrics["f1"] is not None
    assert report.holdout.metrics["precision"] is not None
    assert report.holdout.metrics["recall"] is not None
    assert report.holdout.metrics["average_precision"] is not None
    assert report.holdout.metrics["brier_score"] is not None


def test_runner_reports_holdout_sample_count(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.holdout.metrics["sample_count"] == report.holdout.test_count


# ---------------------------------------------------------------------------
# Diagnóstico de calibração
# ---------------------------------------------------------------------------


def test_runner_reports_calibration_configuration(completed_experiment):
    report = completed_experiment["report"]

    assert report.calibration_n_bins == EXPECTED_CALIBRATION_N_BINS
    assert report.calibration_binning_strategy == EXPECTED_CALIBRATION_STRATEGY


@pytest.mark.parametrize(
    "model_name",
    EXPECTED_MODEL_NAMES,
)
def test_runner_records_calibration_curve_for_each_validation_window(
    completed_experiment,
    model_name,
):
    report = completed_experiment["report"]

    model_result = next(
        result for result in report.model_results if result.model_name == model_name
    )

    assert len(model_result.windows) == len(EXPECTED_VALIDATION_WINDOWS)

    for window in model_result.windows:
        curve = window.calibration_curve

        assert len(curve.bin_lower_bounds) == EXPECTED_CALIBRATION_N_BINS
        assert len(curve.bin_upper_bounds) == EXPECTED_CALIBRATION_N_BINS
        assert len(curve.mean_predicted_probability) == EXPECTED_CALIBRATION_N_BINS
        assert len(curve.observed_positive_rate) == EXPECTED_CALIBRATION_N_BINS

        assert sum(curve.sample_count) == window.test_count

        assert window.metrics["expected_calibration_error"] is not None
        assert window.metrics["maximum_calibration_error"] is not None

        assert np.isfinite(window.metrics["expected_calibration_error"])
        assert np.isfinite(window.metrics["maximum_calibration_error"])


def test_runner_reports_aggregated_validation_calibration_curve(
    completed_experiment,
):
    report = completed_experiment["report"]
    curve = report.validation_calibration_curve

    assert len(curve.bin_lower_bounds) == EXPECTED_CALIBRATION_N_BINS
    assert len(curve.bin_upper_bounds) == EXPECTED_CALIBRATION_N_BINS

    assert sum(curve.sample_count) == report.validation_metrics["sample_count"]

    assert report.validation_metrics["expected_calibration_error"] is not None
    assert report.validation_metrics["maximum_calibration_error"] is not None

    assert np.isfinite(report.validation_metrics["expected_calibration_error"])
    assert np.isfinite(report.validation_metrics["maximum_calibration_error"])


def test_runner_reports_holdout_calibration_curve(completed_experiment):
    report = completed_experiment["report"]
    holdout = report.holdout
    curve = holdout.calibration_curve

    assert len(curve.bin_lower_bounds) == EXPECTED_CALIBRATION_N_BINS
    assert len(curve.bin_upper_bounds) == EXPECTED_CALIBRATION_N_BINS

    assert sum(curve.sample_count) == holdout.test_count

    assert holdout.metrics["expected_calibration_error"] is not None
    assert holdout.metrics["maximum_calibration_error"] is not None

    assert np.isfinite(holdout.metrics["expected_calibration_error"])
    assert np.isfinite(holdout.metrics["maximum_calibration_error"])


def test_runner_uses_contiguous_uniform_calibration_bins(completed_experiment):
    report = completed_experiment["report"]
    curve = report.validation_calibration_curve

    assert curve.bin_lower_bounds == pytest.approx(
        tuple(
            index / EXPECTED_CALIBRATION_N_BINS
            for index in range(EXPECTED_CALIBRATION_N_BINS)
        )
    )

    assert curve.bin_upper_bounds == pytest.approx(
        tuple(
            (index + 1) / EXPECTED_CALIBRATION_N_BINS
            for index in range(EXPECTED_CALIBRATION_N_BINS)
        )
    )


# ---------------------------------------------------------------------------
# Diagnóstico de estabilidade do threshold
# ---------------------------------------------------------------------------


def test_runner_reports_one_threshold_diagnostic_per_validation_window(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert len(report.threshold_window_diagnostics) == len(EXPECTED_VALIDATION_WINDOWS)


def test_runner_threshold_diagnostics_match_validation_window_dates(
    completed_experiment,
):
    report = completed_experiment["report"]

    observed_windows = tuple(
        (
            diagnostic.test_start,
            diagnostic.test_end,
        )
        for diagnostic in report.threshold_window_diagnostics
    )

    assert observed_windows == EXPECTED_VALIDATION_WINDOWS


def test_runner_uses_same_global_threshold_across_validation_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert all(
        diagnostic.selected_threshold == pytest.approx(report.selected_threshold)
        for diagnostic in report.threshold_window_diagnostics
    )


def test_runner_threshold_diagnostics_match_window_sample_counts(
    completed_experiment,
):
    report = completed_experiment["report"]

    selected_model = next(
        result
        for result in report.model_results
        if result.model_name == report.selected_model
    )

    for diagnostic, window in zip(
        report.threshold_window_diagnostics,
        selected_model.windows,
        strict=True,
    ):
        assert diagnostic.sample_count == window.test_count


def test_runner_reports_operating_metrics_for_global_threshold_per_window(
    completed_experiment,
):
    report = completed_experiment["report"]

    expected_metric_names = {
        "precision",
        "recall",
        "specificity",
        "f1",
        "predicted_positive_count",
        "predicted_positive_rate",
    }

    for diagnostic in report.threshold_window_diagnostics:
        metrics = diagnostic.selected_threshold_metrics

        assert set(metrics) == expected_metric_names

        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert 0.0 <= metrics["specificity"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0

        assert 0 <= metrics["predicted_positive_count"] <= diagnostic.sample_count

        expected_rate = metrics["predicted_positive_count"] / diagnostic.sample_count

        assert metrics["predicted_positive_rate"] == pytest.approx(expected_rate)


def test_runner_reports_exploratory_threshold_for_each_validation_window(
    completed_experiment,
):
    report = completed_experiment["report"]

    for diagnostic in report.threshold_window_diagnostics:
        # A grade refinada permite thresholds em todo o intervalo [0.0, 1.0].
        assert 0.0 <= diagnostic.window_optimal_threshold <= 1.0

        metrics = diagnostic.window_optimal_metrics

        assert metrics["precision"] is not None
        assert metrics["recall"] is not None
        assert metrics["f1"] is not None

        assert 0.0 <= metrics["precision"] <= 1.0
        assert 0.0 <= metrics["recall"] <= 1.0
        assert 0.0 <= metrics["f1"] <= 1.0

        # O melhor threshold da janela deve alcançar F1 pelo menos
        # igual ao F1 do threshold global entre os mesmos candidatos.
        assert metrics["f1"] >= (diagnostic.selected_threshold_metrics["f1"] - 1e-12)


def test_runner_calculates_threshold_stability_statistics(
    completed_experiment,
):
    report = completed_experiment["report"]

    diagnostic_thresholds = np.asarray(
        [
            diagnostic.window_optimal_threshold
            for diagnostic in report.threshold_window_diagnostics
        ],
        dtype=np.float64,
    )

    stability = report.threshold_stability_metrics

    assert stability["window_optimal_threshold_mean"] == pytest.approx(
        np.mean(diagnostic_thresholds)
    )

    assert stability["window_optimal_threshold_std"] == pytest.approx(
        np.std(diagnostic_thresholds)
    )

    assert stability["window_optimal_threshold_min"] == pytest.approx(
        np.min(diagnostic_thresholds)
    )

    assert stability["window_optimal_threshold_max"] == pytest.approx(
        np.max(diagnostic_thresholds)
    )

    assert stability["window_optimal_threshold_range"] == pytest.approx(
        np.ptp(diagnostic_thresholds)
    )

    expected_absolute_deviation = np.mean(
        np.abs(diagnostic_thresholds - report.selected_threshold)
    )

    assert stability[
        "window_optimal_threshold_mean_absolute_deviation"
    ] == pytest.approx(expected_absolute_deviation)


def test_runner_threshold_stability_metrics_are_finite(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.threshold_stability_metrics

    for value in report.threshold_stability_metrics.values():
        assert np.isfinite(value)


def test_runner_threshold_diagnostic_configuration_is_explicit(
    completed_experiment,
):
    report = completed_experiment["report"]
    history = completed_experiment["history"]

    record = history.get_experiment(report.experiment_id)
    hyperparameters = record.config.hyperparameters

    assert (
        hyperparameters["threshold_selection_strategy"]
        == EXPECTED_THRESHOLD_SELECTION_STRATEGY
    )

    assert (
        hyperparameters["threshold_window_diagnostic_strategy"]
        == EXPECTED_THRESHOLD_DIAGNOSTIC_STRATEGY
    )


def test_runner_threshold_diagnostics_are_immutable(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert isinstance(report.threshold_window_diagnostics, tuple)

    diagnostic = report.threshold_window_diagnostics[0]

    with pytest.raises(TypeError):
        diagnostic.selected_threshold_metrics["f1"] = 0.0

    with pytest.raises(TypeError):
        report.threshold_stability_metrics["window_optimal_threshold_mean"] = 0.0


# ---------------------------------------------------------------------------
# Distribuição e integridade dos resultados
# ---------------------------------------------------------------------------


def test_runner_reports_prevalence_for_validation_and_holdout(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.validation_metrics["positive_support"] > 0
    assert report.validation_metrics["negative_support"] > 0

    assert report.holdout.metrics["positive_support"] > 0
    assert report.holdout.metrics["negative_support"] > 0


def test_runner_validation_metrics_are_finite(completed_experiment):
    report = completed_experiment["report"]

    for value in report.validation_metrics.values():
        if value is not None:
            assert np.isfinite(value)


def test_runner_holdout_metrics_are_finite(completed_experiment):
    report = completed_experiment["report"]

    for value in report.holdout.metrics.values():
        if value is not None:
            assert np.isfinite(value)


# ---------------------------------------------------------------------------
# Persistência no histórico
# ---------------------------------------------------------------------------


def test_runner_persists_completed_experiment_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.status is ExperimentStatus.COMPLETED
    assert record.config.task_type is MLTaskType.CLASSIFICATION
    assert record.config.target == "is_canceled"
    assert record.config.prediction_moment is PredictionMoment.ORDER_CREATED


def test_runner_persists_dataset_identity_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.config.dataset_name == DATASET_NAME
    assert record.config.dataset_fingerprint == report.dataset_fingerprint


def test_runner_persists_feature_definitions_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    observed_features = tuple(feature.name for feature in record.config.features)

    assert observed_features == report.feature_names
    assert "restaurant_avg_rating" not in observed_features


def test_runner_persists_baseline_feature_profile_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)
    hyperparameters = record.config.hyperparameters

    assert hyperparameters["feature_profile"] == EXPECTED_BASELINE_FEATURE_PROFILE

    assert hyperparameters["include_cancellation_features"] is False

    assert hyperparameters["feature_count"] == EXPECTED_BASELINE_FEATURE_COUNT

    assert tuple(hyperparameters["feature_names"]) == report.feature_names


def test_runner_persists_engineered_feature_profile_in_history(
    completed_engineered_experiment,
):
    history = completed_engineered_experiment["history"]
    report = completed_engineered_experiment["report"]

    record = history.get_experiment(report.experiment_id)
    hyperparameters = record.config.hyperparameters

    assert hyperparameters["feature_profile"] == EXPECTED_ENGINEERED_FEATURE_PROFILE

    assert hyperparameters["include_cancellation_features"] is True

    assert hyperparameters["feature_count"] == EXPECTED_ENGINEERED_FEATURE_COUNT

    assert tuple(hyperparameters["feature_names"]) == report.feature_names

    assert set(report.feature_names).issuperset(EXPECTED_CANCELLATION_FEATURES)


def test_runner_persists_engineered_feature_definitions_in_history(
    completed_engineered_experiment,
):
    history = completed_engineered_experiment["history"]
    report = completed_engineered_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    observed_features = tuple(feature.name for feature in record.config.features)

    assert observed_features == report.feature_names

    assert EXPECTED_CANCELLATION_FEATURES.issubset(observed_features)

    assert "restaurant_avg_rating" not in observed_features


def test_runner_persists_calibration_configuration_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)
    hyperparameters = record.config.hyperparameters

    assert hyperparameters["calibration_method"] == EXPECTED_CALIBRATION_STRATEGY
    assert hyperparameters["calibration_n_bins"] == EXPECTED_CALIBRATION_N_BINS


def test_runner_persists_final_metrics_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.metrics["holdout_average_precision"] == pytest.approx(
        report.holdout.metrics["average_precision"]
    )

    assert record.metrics["holdout_f1"] == pytest.approx(report.holdout.metrics["f1"])

    assert record.metrics["selected_threshold"] == pytest.approx(
        report.selected_threshold
    )


def test_runner_persists_calibration_metrics_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.metrics["validation_expected_calibration_error"] == pytest.approx(
        report.validation_metrics["expected_calibration_error"]
    )

    assert record.metrics["validation_maximum_calibration_error"] == pytest.approx(
        report.validation_metrics["maximum_calibration_error"]
    )

    assert record.metrics["holdout_expected_calibration_error"] == pytest.approx(
        report.holdout.metrics["expected_calibration_error"]
    )

    assert record.metrics["holdout_maximum_calibration_error"] == pytest.approx(
        report.holdout.metrics["maximum_calibration_error"]
    )


def test_runner_persists_threshold_window_diagnostics_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    for index, diagnostic in enumerate(
        report.threshold_window_diagnostics,
        start=1,
    ):
        prefix = f"validation_window_{index}"

        assert record.metrics[f"{prefix}_actual_positive_rate"] == pytest.approx(
            diagnostic.actual_positive_rate
        )

        assert record.metrics[f"{prefix}_selected_threshold"] == pytest.approx(
            diagnostic.selected_threshold
        )

        assert record.metrics[f"{prefix}_window_optimal_threshold"] == pytest.approx(
            diagnostic.window_optimal_threshold
        )

        for metric_name, value in diagnostic.selected_threshold_metrics.items():
            key = f"{prefix}_selected_threshold_{metric_name}"

            assert record.metrics[key] == pytest.approx(value)

        for metric_name, value in diagnostic.window_optimal_metrics.items():
            key = f"{prefix}_window_optimal_{metric_name}"

            assert record.metrics[key] == pytest.approx(value)


def test_runner_persists_threshold_stability_metrics_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    for name, value in report.threshold_stability_metrics.items():
        key = f"threshold_stability_{name}"

        assert record.metrics[key] == pytest.approx(value)


def test_runner_persists_artifact_path_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.artifact_path == report.artifact_path
    assert record.artifact_path is not None


# ---------------------------------------------------------------------------
# Versionamento e linhagem no histórico
# ---------------------------------------------------------------------------


def test_runner_defaults_model_version_and_parent_to_none(
    completed_experiment,
):
    history = completed_experiment["history"]
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)
    metadata = artifacts.verify(report.experiment_id)

    assert record.config.model_version is None
    assert record.config.parent_experiment_id is None

    assert metadata.model_version is None
    assert metadata.parent_experiment_id is None


def test_runner_persists_model_version_and_parent_in_history(
    completed_lineage_experiment,
):
    history = completed_lineage_experiment["history"]
    report = completed_lineage_experiment["report"]
    parent_experiment_id = completed_lineage_experiment["parent_experiment_id"]

    record = history.get_experiment(report.experiment_id)

    assert record.status is ExperimentStatus.COMPLETED

    assert record.config.model_version == EXPECTED_MODEL_VERSION
    assert record.config.parent_experiment_id == parent_experiment_id

    parent_record = history.get_experiment(parent_experiment_id)

    assert parent_record.status is ExperimentStatus.COMPLETED
    assert parent_record.config.task_type is MLTaskType.CLASSIFICATION


def test_runner_persists_model_version_and_parent_in_artifact_metadata(
    completed_lineage_experiment,
):
    artifacts = completed_lineage_experiment["artifacts"]
    report = completed_lineage_experiment["report"]
    parent_experiment_id = completed_lineage_experiment["parent_experiment_id"]

    metadata = artifacts.verify(report.experiment_id)

    assert metadata.model_version == EXPECTED_MODEL_VERSION
    assert metadata.parent_experiment_id == parent_experiment_id


def test_runner_child_artifact_references_existing_compatible_parent(
    completed_lineage_experiment,
):
    artifacts = completed_lineage_experiment["artifacts"]
    report = completed_lineage_experiment["report"]
    parent_experiment_id = completed_lineage_experiment["parent_experiment_id"]

    parent_metadata = artifacts.verify(parent_experiment_id)
    child_metadata = artifacts.verify(report.experiment_id)

    assert parent_metadata.experiment_id == parent_experiment_id
    assert child_metadata.experiment_id == report.experiment_id

    assert parent_metadata.task_type == MLTaskType.CLASSIFICATION.value
    assert child_metadata.task_type == parent_metadata.task_type

    assert child_metadata.parent_experiment_id == parent_metadata.experiment_id

    assert parent_metadata.artifact_sha256
    assert child_metadata.artifact_sha256


# ---------------------------------------------------------------------------
# Persistência e recuperação do modelo
# ---------------------------------------------------------------------------


def test_runner_persists_final_pipeline_artifact(
    completed_experiment,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)

    assert metadata.experiment_id == report.experiment_id
    assert metadata.model_name == report.selected_model
    assert metadata.task_type == "classification"
    assert metadata.dataset_fingerprint == report.dataset_fingerprint
    assert metadata.feature_names == report.feature_names


def test_runner_persists_baseline_feature_profile_in_artifact_metadata(
    completed_experiment,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)
    hyperparameters = metadata.hyperparameters

    assert hyperparameters["feature_profile"] == EXPECTED_BASELINE_FEATURE_PROFILE

    assert hyperparameters["include_cancellation_features"] is False

    assert hyperparameters["feature_count"] == EXPECTED_BASELINE_FEATURE_COUNT

    assert tuple(hyperparameters["feature_names"]) == report.feature_names


def test_runner_persists_engineered_feature_profile_in_artifact_metadata(
    completed_engineered_experiment,
):
    artifacts = completed_engineered_experiment["artifacts"]
    report = completed_engineered_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)
    hyperparameters = metadata.hyperparameters

    assert hyperparameters["feature_profile"] == EXPECTED_ENGINEERED_FEATURE_PROFILE

    assert hyperparameters["include_cancellation_features"] is True

    assert hyperparameters["feature_count"] == EXPECTED_ENGINEERED_FEATURE_COUNT

    assert tuple(hyperparameters["feature_names"]) == report.feature_names

    assert metadata.feature_names == report.feature_names

    assert EXPECTED_CANCELLATION_FEATURES.issubset(metadata.feature_names)


def test_runner_persists_calibration_configuration_in_artifact_metadata(
    completed_experiment,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)

    assert metadata.hyperparameters["calibration_method"] == (
        EXPECTED_CALIBRATION_STRATEGY
    )

    assert metadata.hyperparameters["calibration_n_bins"] == (
        EXPECTED_CALIBRATION_N_BINS
    )


def test_runner_persists_threshold_configuration_in_artifact_metadata(
    completed_experiment,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)
    hyperparameters = metadata.hyperparameters

    assert hyperparameters["selected_threshold"] == pytest.approx(
        report.selected_threshold
    )

    assert (
        hyperparameters["threshold_selection_strategy"]
        == EXPECTED_THRESHOLD_SELECTION_STRATEGY
    )

    assert (
        hyperparameters["threshold_window_diagnostic_strategy"]
        == EXPECTED_THRESHOLD_DIAGNOSTIC_STRATEGY
    )


def test_runner_persists_threshold_window_diagnostics_in_artifact_metadata(
    completed_experiment,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)

    stored_diagnostics = metadata.hyperparameters["threshold_window_diagnostics"]

    assert len(stored_diagnostics) == len(report.threshold_window_diagnostics)

    for stored, diagnostic in zip(
        stored_diagnostics,
        report.threshold_window_diagnostics,
        strict=True,
    ):
        assert stored["test_start"] == diagnostic.test_start
        assert stored["test_end"] == diagnostic.test_end
        assert stored["sample_count"] == diagnostic.sample_count

        assert stored["selected_threshold"] == pytest.approx(report.selected_threshold)

        assert stored["window_optimal_threshold"] == pytest.approx(
            diagnostic.window_optimal_threshold
        )

        assert stored["window_optimal_threshold_is_exploratory"] is True


def test_runner_persists_threshold_stability_metrics_in_artifact_metadata(
    completed_experiment,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)

    stored_metrics = metadata.hyperparameters["threshold_stability_metrics"]

    for name, value in report.threshold_stability_metrics.items():
        assert stored_metrics[name] == pytest.approx(value)


def test_runner_persists_pipeline_with_preprocessor(
    completed_experiment,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    model = artifacts.load_model(
        report.experiment_id,
        trusted=True,
    )

    assert hasattr(model, "named_steps")
    assert "preprocessor" in model.named_steps
    assert "model" in model.named_steps


def test_runner_artifact_produces_probabilities(
    completed_experiment,
    delivery_dataset,
):
    from ai_analyst.ml.features import build_delivery_feature_frame

    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    model = artifacts.load_model(
        report.experiment_id,
        trusted=True,
    )

    features = build_delivery_feature_frame(
        delivery_dataset.orders,
        delivery_dataset.restaurants,
        delivery_dataset.customers,
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    X = features.loc[:, list(report.feature_names)].head(20)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (20, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()


def test_engineered_runner_artifact_produces_probabilities(
    completed_engineered_experiment,
    delivery_dataset,
):
    from ai_analyst.ml.features import build_delivery_feature_frame

    artifacts = completed_engineered_experiment["artifacts"]
    report = completed_engineered_experiment["report"]

    model = artifacts.load_model(
        report.experiment_id,
        trusted=True,
    )

    features = build_delivery_feature_frame(
        delivery_dataset.orders,
        delivery_dataset.restaurants,
        delivery_dataset.customers,
        prediction_moment=PredictionMoment.ORDER_CREATED,
        include_cancellation_features=True,
    )

    X = features.loc[:, list(report.feature_names)].head(20)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (20, 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()


def test_runner_artifact_directory_is_published(
    completed_experiment,
):
    report = completed_experiment["report"]

    artifact_directory = Path(report.artifact_path)

    assert artifact_directory.is_dir()
    assert (artifact_directory / "model.joblib").is_file()
    assert (artifact_directory / "metadata.json").is_file()


def test_engineered_runner_artifact_directory_is_published(
    completed_engineered_experiment,
):
    report = completed_engineered_experiment["report"]

    artifact_directory = Path(report.artifact_path)

    assert artifact_directory.is_dir()
    assert (artifact_directory / "model.joblib").is_file()
    assert (artifact_directory / "metadata.json").is_file()


# ---------------------------------------------------------------------------
# Validação dos argumentos
# ---------------------------------------------------------------------------


def test_runner_rejects_duplicate_model_names(
    delivery_dataset,
    tmp_path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="duplicados"):
        run_cancellation_classification_experiment(
            experiment_id="duplicate-models-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=(
                "dummy_classifier",
                "dummy_classifier",
            ),
            n_jobs=1,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_unknown_model_name(
    delivery_dataset,
    tmp_path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="desconhecido"):
        run_cancellation_classification_experiment(
            experiment_id="unknown-model-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("unknown_model",),
            n_jobs=1,
        )

    assert history.count_experiments() == 0


@pytest.mark.parametrize(
    "invalid_candidates",
    [
        (),
        (0.5, 0.5),
        (-0.1, 0.5),
        (0.5, 1.1),
        (0.5, np.nan),
        (0.5, np.inf),
        (True, 0.5),
    ],
)
def test_runner_rejects_invalid_threshold_candidates(
    delivery_dataset,
    tmp_path,
    invalid_candidates,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="threshold"):
        run_cancellation_classification_experiment(
            experiment_id="invalid-threshold-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            threshold_candidates=invalid_candidates,
            n_jobs=1,
        )

    assert history.count_experiments() == 0


@pytest.mark.parametrize(
    ("invalid_bins", "exception_type"),
    [
        (True, TypeError),
        (False, TypeError),
        (np.bool_(True), TypeError),
        (1.5, TypeError),
        ("10", TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_runner_rejects_invalid_calibration_bin_count(
    delivery_dataset,
    tmp_path,
    invalid_bins,
    exception_type,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(exception_type, match="calibration_n_bins"):
        run_cancellation_classification_experiment(
            experiment_id="invalid-calibration-bins-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            calibration_n_bins=invalid_bins,
            n_jobs=1,
        )

    assert history.count_experiments() == 0


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        1,
        "true",
        np.bool_(True),
    ],
)
def test_runner_rejects_invalid_cancellation_feature_flag(
    delivery_dataset,
    tmp_path,
    invalid_value,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(TypeError):
        run_cancellation_classification_experiment(
            experiment_id="invalid-feature-profile-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            include_cancellation_features=invalid_value,
            n_jobs=1,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_invalid_experiment_identifier(
    delivery_dataset,
    tmp_path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="experiment_id"):
        run_cancellation_classification_experiment(
            experiment_id="../outside",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            n_jobs=1,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_boolean_random_seed(
    delivery_dataset,
    tmp_path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="random_seed"):
        run_cancellation_classification_experiment(
            experiment_id="invalid-seed-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            random_seed=True,
            n_jobs=1,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_boolean_n_jobs(
    delivery_dataset,
    tmp_path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(TypeError, match="n_jobs"):
        run_cancellation_classification_experiment(
            experiment_id="invalid-jobs-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            n_jobs=True,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_holdout_overlapping_validation(
    delivery_dataset,
    tmp_path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="holdout"):
        run_cancellation_classification_experiment(
            experiment_id="overlapping-holdout-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            validation_windows=(
                ("2025-09-01", "2025-09-30"),
                ("2025-10-01", "2025-11-15"),
            ),
            holdout_start="2025-11-01",
            holdout_end="2025-12-31",
            n_jobs=1,
        )

    assert history.count_experiments() == 0


# ---------------------------------------------------------------------------
# Ciclo de vida e tratamento de falhas
# ---------------------------------------------------------------------------


def test_runner_marks_history_as_failed_when_training_fails(
    delivery_dataset,
    tmp_path,
    monkeypatch,
):
    history, artifacts = make_stores(tmp_path)

    def fail_model_creation(*args, **kwargs):
        raise RuntimeError("Falha simulada na criação do classificador.")

    monkeypatch.setattr(
        runner_module,
        "create_classification_model",
        fail_model_creation,
    )

    with pytest.raises(
        RuntimeError,
        match="Falha simulada",
    ):
        run_cancellation_classification_experiment(
            experiment_id="failed-training-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            n_jobs=1,
        )

    record = history.get_experiment("failed-training-001")

    assert record.status is ExperimentStatus.FAILED
    assert record.error_message is not None
    assert "Falha simulada" in record.error_message
    assert record.finished_at is not None


def test_runner_rejects_duplicate_experiment_identifier(
    completed_experiment,
    delivery_dataset,
):
    history = completed_experiment["history"]
    artifacts = completed_experiment["artifacts"]

    with pytest.raises(ArtifactAlreadyExistsError):
        run_cancellation_classification_experiment(
            experiment_id=EXPERIMENT_ID,
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=EXPECTED_MODEL_NAMES,
            n_jobs=1,
        )
