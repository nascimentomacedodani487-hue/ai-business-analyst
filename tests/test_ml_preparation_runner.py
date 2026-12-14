"""Testes do executor temporal de regressão do tempo de preparo."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ai_analyst.ml.preparation_runner as runner_module
from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.artifacts import ArtifactNotFoundError, ArtifactStore
from ai_analyst.ml.datasets import (
    DATASET_NAME,
    DATASET_PERIOD,
    DATASET_VERSION,
    FINGERPRINT_ALGORITHM,
    DatasetMetadata,
    DeliveryDataset,
    calculate_dataset_fingerprint,
)
from ai_analyst.ml.features import build_preparation_feature_frame
from ai_analyst.ml.history import ExperimentHistoryStore
from ai_analyst.ml.preparation_runner import (
    DEFAULT_PREPARATION_HOLDOUT_END,
    DEFAULT_PREPARATION_HOLDOUT_START,
    DEFAULT_PREPARATION_HOLDOUT_TRAIN_END,
    DEFAULT_PREPARATION_MODEL_NAMES,
    DEFAULT_PREPARATION_VALIDATION_WINDOWS,
    PREPARATION_BASELINE_MODEL_NAMES,
    PREPARATION_TIME_COLUMN,
    PreparationModelResult,
    _build_preparation_model_frame,
    _select_best_model,
    run_preparation_time_regression_experiment,
)
from ai_analyst.ml.schemas import (
    ExperimentStatus,
    MLTaskType,
    PredictionMoment,
)
from ai_analyst.ml.targets import PREPARATION_TIME_TARGET_NAME

EXPERIMENT_ID = "preparation-runner-test-001"

EXPECTED_FEATURE_NAMES = (
    "restaurant_category",
    "is_peak",
)

EXPECTED_MODEL_NAMES = DEFAULT_PREPARATION_MODEL_NAMES

EXPECTED_VALIDATION_WINDOWS = DEFAULT_PREPARATION_VALIDATION_WINDOWS

EXPECTED_HOLDOUT = (
    DEFAULT_PREPARATION_HOLDOUT_START,
    DEFAULT_PREPARATION_HOLDOUT_END,
)

FORBIDDEN_FEATURES = {
    "order_id",
    "customer_id",
    "restaurant_id",
    "courier_id",
    "status",
    "prep_minutes",
    "delivery_minutes",
    "customer_rating",
    "distance_km",
    "vehicle",
    "is_raining",
    "restaurant_avg_rating",
}


# ---------------------------------------------------------------------------
# Dados auxiliares
# ---------------------------------------------------------------------------


def make_delivery_dataset(
    n_orders: int = 10_000,
) -> DeliveryDataset:
    """Cria um DeliveryDataset reproduzível para testes de integração."""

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
        source_path="synthetic://preparation-runner-tests",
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
    """Dataset compartilhado pelas verificações deste módulo."""

    return make_delivery_dataset()


@pytest.fixture(scope="module")
def completed_experiment(
    delivery_dataset: DeliveryDataset,
    tmp_path_factory: pytest.TempPathFactory,
):
    """Executa um experimento completo e reutiliza seu resultado."""

    root = tmp_path_factory.mktemp("preparation-runner")

    history_store = ExperimentHistoryStore(
        root / "history.sqlite3",
    )

    artifact_store = ArtifactStore(
        root / "artifacts",
    )

    report = run_preparation_time_regression_experiment(
        experiment_id=EXPERIMENT_ID,
        dataset=delivery_dataset,
        history_store=history_store,
        artifact_store=artifact_store,
        model_names=EXPECTED_MODEL_NAMES,
        random_seed=42,
        verbose=False,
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
# Construção do conjunto supervisionado
# ---------------------------------------------------------------------------


def test_model_frame_contains_only_preparation_features(
    delivery_dataset: DeliveryDataset,
):
    frame, feature_names = _build_preparation_model_frame(delivery_dataset)

    assert feature_names == EXPECTED_FEATURE_NAMES

    assert (
        tuple(
            column
            for column in frame.columns
            if column
            not in {
                PREPARATION_TIME_TARGET_NAME,
                PREPARATION_TIME_COLUMN,
            }
        )
        == EXPECTED_FEATURE_NAMES
    )

    assert FORBIDDEN_FEATURES.isdisjoint(feature_names)


def test_model_frame_preserves_order_id_as_index(
    delivery_dataset: DeliveryDataset,
):
    frame, _ = _build_preparation_model_frame(delivery_dataset)

    assert frame.index.is_unique
    assert frame.index.name == "order_id"


def test_model_frame_aligns_target_with_source_orders(
    delivery_dataset: DeliveryDataset,
):
    frame, _ = _build_preparation_model_frame(delivery_dataset)

    orders = delivery_dataset.orders.set_index("order_id")

    expected_target = orders.loc[
        frame.index,
        "prep_minutes",
    ].to_numpy(dtype=np.float64)

    observed_target = frame[PREPARATION_TIME_TARGET_NAME].to_numpy(
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        observed_target,
        expected_target,
    )


def test_model_frame_aligns_timestamps_with_order_id(
    delivery_dataset: DeliveryDataset,
):
    frame, _ = _build_preparation_model_frame(delivery_dataset)

    orders = delivery_dataset.orders.set_index("order_id")

    expected_timestamps = pd.to_datetime(
        orders.loc[frame.index, "order_ts"],
    ).to_numpy()

    observed_timestamps = pd.to_datetime(
        frame[PREPARATION_TIME_COLUMN],
    ).to_numpy()

    np.testing.assert_array_equal(
        observed_timestamps,
        expected_timestamps,
    )


def test_model_frame_includes_delivered_and_cancelled_orders(
    delivery_dataset: DeliveryDataset,
):
    frame, _ = _build_preparation_model_frame(delivery_dataset)

    orders = delivery_dataset.orders.set_index("order_id")
    aligned_orders = orders.loc[frame.index]

    assert len(frame) == len(delivery_dataset.orders)

    assert aligned_orders["status"].eq("delivered").any()
    assert aligned_orders["status"].eq("canceled").any()

    canceled_mask = aligned_orders["status"].eq("canceled")
    delivered_mask = aligned_orders["status"].eq("delivered")

    assert (
        frame.loc[
            canceled_mask,
            PREPARATION_TIME_TARGET_NAME,
        ]
        .notna()
        .all()
    )

    assert (
        frame.loc[
            delivered_mask,
            PREPARATION_TIME_TARGET_NAME,
        ]
        .notna()
        .all()
    )


def test_model_frame_contains_no_missing_preparation_targets(
    delivery_dataset: DeliveryDataset,
):
    frame, _ = _build_preparation_model_frame(delivery_dataset)

    assert frame[PREPARATION_TIME_TARGET_NAME].notna().all()
    assert np.isfinite(
        frame[PREPARATION_TIME_TARGET_NAME].to_numpy(dtype=np.float64)
    ).all()


def test_model_frame_contains_valid_peak_indicator(
    delivery_dataset: DeliveryDataset,
):
    frame, _ = _build_preparation_model_frame(delivery_dataset)

    observed_values = set(frame["is_peak"].dropna().unique().tolist())

    assert observed_values
    assert observed_values.issubset({0, 1, False, True})


def test_model_frame_preserves_expected_restaurant_categories(
    delivery_dataset: DeliveryDataset,
):
    frame, _ = _build_preparation_model_frame(delivery_dataset)

    assert frame["restaurant_category"].notna().all()
    assert frame["restaurant_category"].nunique() > 1


# ---------------------------------------------------------------------------
# Contrato geral do executor
# ---------------------------------------------------------------------------


def test_runner_returns_preparation_regression_report(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.experiment_id == EXPERIMENT_ID
    assert report.selected_model_name in {
        *EXPECTED_MODEL_NAMES,
        *PREPARATION_BASELINE_MODEL_NAMES,
    }

    assert report.feature_names == EXPECTED_FEATURE_NAMES
    assert report.model_results

    assert report.elapsed_seconds >= 0.0
    assert isinstance(report.artifact_path, str)
    assert report.artifact_path


def test_runner_returns_immutable_feature_names(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert isinstance(report.feature_names, tuple)
    assert len(report.feature_names) == len(set(report.feature_names))


def test_runner_excludes_retrospective_features(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert FORBIDDEN_FEATURES.isdisjoint(report.feature_names)


def test_runner_uses_order_created_prediction_moment(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.config.prediction_moment is PredictionMoment.ORDER_CREATED
    assert record.config.allow_retrospective_features is False


def test_runner_uses_regression_task(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.config.task_type is MLTaskType.REGRESSION
    assert record.config.target == PREPARATION_TIME_TARGET_NAME


# ---------------------------------------------------------------------------
# Comparação dos modelos
# ---------------------------------------------------------------------------


def test_runner_evaluates_all_requested_models_and_baselines(
    completed_experiment,
):
    report = completed_experiment["report"]

    observed_names = {result.model_name for result in report.model_results}

    expected_names = set(EXPECTED_MODEL_NAMES) | set(PREPARATION_BASELINE_MODEL_NAMES)

    assert observed_names == expected_names


def test_runner_returns_model_results_ranked_by_selection_criteria(
    completed_experiment,
):
    report = completed_experiment["report"]

    observed_order = [
        (
            result.mean_validation_mae,
            result.mean_validation_rmse,
            result.model_name,
        )
        for result in report.model_results
    ]

    assert observed_order == sorted(observed_order)


def test_runner_selects_model_by_mean_validation_mae(
    completed_experiment,
):
    report = completed_experiment["report"]

    selected = min(
        report.model_results,
        key=lambda result: (
            result.mean_validation_mae,
            result.mean_validation_rmse,
            result.model_name,
        ),
    )

    assert report.selected_model_name == selected.model_name


def test_runner_calculates_mean_mae_from_validation_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    for result in report.model_results:
        expected = float(
            np.mean([metrics["mae"] for metrics in result.validation_metrics])
        )

        assert result.mean_validation_mae == pytest.approx(expected)


def test_runner_calculates_mean_rmse_from_validation_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    for result in report.model_results:
        expected = float(
            np.mean([metrics["rmse"] for metrics in result.validation_metrics])
        )

        assert result.mean_validation_rmse == pytest.approx(expected)


def test_runner_records_metrics_for_each_validation_window(
    completed_experiment,
):
    report = completed_experiment["report"]

    for result in report.model_results:
        assert len(result.validation_metrics) == len(EXPECTED_VALIDATION_WINDOWS)

        for metrics in result.validation_metrics:
            assert metrics["mae"] is not None
            assert metrics["rmse"] is not None
            assert metrics["sample_count"] > 0


def test_runner_records_nonnegative_fit_time(
    completed_experiment,
):
    report = completed_experiment["report"]

    for result in report.model_results:
        assert np.isfinite(result.fit_seconds)
        assert result.fit_seconds >= 0.0


def test_model_selection_uses_rmse_as_secondary_criterion():
    results = (
        PreparationModelResult(
            model_name="model_b",
            mean_validation_mae=3.0,
            mean_validation_rmse=4.5,
            validation_metrics=({"mae": 3.0, "rmse": 4.5},),
            fit_seconds=1.0,
        ),
        PreparationModelResult(
            model_name="model_a",
            mean_validation_mae=3.0,
            mean_validation_rmse=4.0,
            validation_metrics=({"mae": 3.0, "rmse": 4.0},),
            fit_seconds=1.0,
        ),
    )

    selected = _select_best_model(results)

    assert selected.model_name == "model_a"


def test_model_selection_uses_model_name_as_deterministic_final_tie_breaker():
    results = (
        PreparationModelResult(
            model_name="ridge",
            mean_validation_mae=3.0,
            mean_validation_rmse=4.0,
            validation_metrics=({"mae": 3.0, "rmse": 4.0},),
            fit_seconds=1.0,
        ),
        PreparationModelResult(
            model_name="linear_regression",
            mean_validation_mae=3.0,
            mean_validation_rmse=4.0,
            validation_metrics=({"mae": 3.0, "rmse": 4.0},),
            fit_seconds=1.0,
        ),
    )

    selected = _select_best_model(results)

    assert selected.model_name == "linear_regression"


# ---------------------------------------------------------------------------
# Validação temporal e prevenção de vazamento
# ---------------------------------------------------------------------------


def test_runner_preserves_requested_validation_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.validation_windows == EXPECTED_VALIDATION_WINDOWS


def test_runner_returns_row_count_for_each_validation_window(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert len(report.validation_row_counts) == len(EXPECTED_VALIDATION_WINDOWS)

    assert all(count > 0 for count in report.validation_row_counts)


def test_runner_uses_expanding_validation_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert len(report.validation_row_counts) == 2

    assert all(count > 0 for count in report.validation_row_counts)


def test_runner_keeps_holdout_after_validation(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.holdout_train_end < report.holdout_test_start

    assert report.holdout_test_start >= pd.Timestamp(EXPECTED_HOLDOUT[0])

    assert report.holdout_test_end <= (
        pd.Timestamp(EXPECTED_HOLDOUT[1])
        + pd.Timedelta(days=1)
        - pd.Timedelta(nanoseconds=1)
    )


def test_runner_does_not_train_on_holdout_records(
    completed_experiment,
):
    report = completed_experiment["report"]

    latest_allowed_training_time = (
        pd.Timestamp(DEFAULT_PREPARATION_HOLDOUT_TRAIN_END)
        + pd.Timedelta(days=1)
        - pd.Timedelta(nanoseconds=1)
    )

    assert report.holdout_train_end <= latest_allowed_training_time

    assert report.holdout_test_start >= pd.Timestamp(DEFAULT_PREPARATION_HOLDOUT_START)


def test_runner_reports_positive_train_and_holdout_sizes(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.holdout_train_rows > 0
    assert report.holdout_test_rows > 0

    assert report.holdout_train_rows > report.holdout_test_rows


def test_runner_uses_requested_holdout_interval(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.holdout_test_start >= pd.Timestamp(EXPECTED_HOLDOUT[0])

    assert report.holdout_test_end <= (
        pd.Timestamp(EXPECTED_HOLDOUT[1])
        + pd.Timedelta(days=1)
        - pd.Timedelta(nanoseconds=1)
    )


def test_runner_reports_holdout_sample_count(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.holdout_metrics["sample_count"] == report.holdout_test_rows


def test_runner_evaluates_holdout_only_with_selected_model(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.selected_model_name in {
        result.model_name for result in report.model_results
    }

    assert report.holdout_metrics["mae"] is not None
    assert report.holdout_metrics["rmse"] is not None


# ---------------------------------------------------------------------------
# Métricas do holdout e integridade dos resultados
# ---------------------------------------------------------------------------


def test_runner_returns_expected_holdout_metrics(
    completed_experiment,
):
    report = completed_experiment["report"]

    expected_metrics = {
        "mae",
        "rmse",
        "medae",
        "r2",
        "wape",
        "sample_count",
        "mean_residual",
        "residual_std",
        "min_prediction",
        "max_prediction",
    }

    assert expected_metrics.issubset(report.holdout_metrics)


def test_runner_holdout_metrics_are_finite(
    completed_experiment,
):
    report = completed_experiment["report"]

    for value in report.holdout_metrics.values():
        if value is not None:
            assert np.isfinite(value)


def test_runner_reports_residual_diagnostics(
    completed_experiment,
):
    report = completed_experiment["report"]
    metrics = report.holdout_metrics

    assert np.isfinite(metrics["mean_residual"])
    assert np.isfinite(metrics["residual_std"])
    assert metrics["residual_std"] >= 0.0


def test_runner_reports_prediction_range(
    completed_experiment,
):
    report = completed_experiment["report"]
    metrics = report.holdout_metrics

    assert np.isfinite(metrics["min_prediction"])
    assert np.isfinite(metrics["max_prediction"])

    assert metrics["min_prediction"] <= metrics["max_prediction"]


def test_runner_returns_immutable_holdout_metrics(
    completed_experiment,
):
    report = completed_experiment["report"]

    with pytest.raises(TypeError):
        report.holdout_metrics["mae"] = 0.0


def test_runner_returns_immutable_window_metrics(
    completed_experiment,
):
    report = completed_experiment["report"]

    metrics = report.model_results[0].validation_metrics[0]

    with pytest.raises(TypeError):
        metrics["mae"] = 0.0


# ---------------------------------------------------------------------------
# Persistência no histórico
# ---------------------------------------------------------------------------


def test_runner_persists_completed_experiment(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.status is ExperimentStatus.COMPLETED
    assert record.finished_at is not None


def test_runner_persists_dataset_identity(
    completed_experiment,
    delivery_dataset: DeliveryDataset,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.config.dataset_name == DATASET_NAME
    assert record.config.dataset_fingerprint == (delivery_dataset.metadata.fingerprint)


def test_runner_persists_preparation_target_and_prediction_moment(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.config.target == PREPARATION_TIME_TARGET_NAME
    assert record.config.prediction_moment is PredictionMoment.ORDER_CREATED
    assert record.config.task_type is MLTaskType.REGRESSION


def test_runner_persists_feature_definitions(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    observed_features = tuple(feature.name for feature in record.config.features)

    assert observed_features == report.feature_names
    assert FORBIDDEN_FEATURES.isdisjoint(observed_features)


def test_runner_persists_model_selection_configuration(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)
    hyperparameters = record.config.hyperparameters

    # MLExperimentConfig preserva sequências como tuplas imutáveis.
    assert tuple(hyperparameters["candidate_models"]) == EXPECTED_MODEL_NAMES

    assert tuple(hyperparameters["baseline_models"]) == PREPARATION_BASELINE_MODEL_NAMES

    assert hyperparameters["selection_metric"] == "mean_validation_mae"

    assert tuple(hyperparameters["selection_tie_breakers"]) == (
        "mean_validation_rmse",
        "model_name",
    )

    assert report.selected_model_name in {
        *EXPECTED_MODEL_NAMES,
        *PREPARATION_BASELINE_MODEL_NAMES,
    }


def test_runner_persists_holdout_configuration(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)
    hyperparameters = record.config.hyperparameters

    assert hyperparameters["holdout_train_end"] == (
        DEFAULT_PREPARATION_HOLDOUT_TRAIN_END
    )

    assert hyperparameters["holdout_start"] == (DEFAULT_PREPARATION_HOLDOUT_START)

    assert hyperparameters["holdout_end"] == (DEFAULT_PREPARATION_HOLDOUT_END)

    assert report.holdout_test_rows > 0


def test_runner_persists_validation_and_holdout_metrics(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    selected_result = next(
        result
        for result in report.model_results
        if result.model_name == report.selected_model_name
    )

    assert record.metrics["validation_mean_mae"] == pytest.approx(
        selected_result.mean_validation_mae
    )

    assert record.metrics["validation_mean_rmse"] == pytest.approx(
        selected_result.mean_validation_rmse
    )

    assert record.metrics["holdout_mae"] == pytest.approx(report.holdout_metrics["mae"])

    assert record.metrics["holdout_rmse"] == pytest.approx(
        report.holdout_metrics["rmse"]
    )


def test_runner_persists_artifact_path_in_history(
    completed_experiment,
):
    history = completed_experiment["history"]
    report = completed_experiment["report"]

    record = history.get_experiment(report.experiment_id)

    assert record.artifact_path == report.artifact_path
    assert record.artifact_path is not None


# ---------------------------------------------------------------------------
# Persistência e recuperação do modelo
# ---------------------------------------------------------------------------


def test_runner_persists_selected_model_artifact(
    completed_experiment,
    delivery_dataset: DeliveryDataset,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)

    assert metadata.experiment_id == report.experiment_id
    assert metadata.model_name == report.selected_model_name
    assert metadata.task_type == "regression"

    assert metadata.dataset_name == DATASET_NAME
    assert metadata.dataset_fingerprint == (delivery_dataset.metadata.fingerprint)

    assert metadata.feature_names == report.feature_names


def test_runner_persists_selection_metrics_in_artifact_metadata(
    completed_experiment,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    metadata = artifacts.verify(report.experiment_id)
    hyperparameters = metadata.hyperparameters

    selected_result = next(
        result
        for result in report.model_results
        if result.model_name == report.selected_model_name
    )

    assert hyperparameters["selection_metric"] == "mean_validation_mae"

    assert hyperparameters["mean_validation_mae"] == pytest.approx(
        selected_result.mean_validation_mae
    )

    assert hyperparameters["mean_validation_rmse"] == pytest.approx(
        selected_result.mean_validation_rmse
    )


def test_runner_persists_final_pipeline_with_preprocessor(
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
    assert "regressor" in model.named_steps


def test_runner_artifact_generates_finite_predictions(
    completed_experiment,
    delivery_dataset: DeliveryDataset,
):
    artifacts = completed_experiment["artifacts"]
    report = completed_experiment["report"]

    model = artifacts.load_model(
        report.experiment_id,
        trusted=True,
    )

    features = build_preparation_feature_frame(
        delivery_dataset.orders,
        delivery_dataset.restaurants,
    )

    X = features.loc[:, list(report.feature_names)].head(20)

    predictions = np.asarray(
        model.predict(X),
        dtype=np.float64,
    )

    assert predictions.shape == (len(X),)
    assert np.isfinite(predictions).all()


def test_runner_artifact_directory_is_published(
    completed_experiment,
):
    report = completed_experiment["report"]

    artifact_directory = Path(report.artifact_path)

    assert artifact_directory.is_dir()
    assert (artifact_directory / "model.joblib").is_file()
    assert (artifact_directory / "metadata.json").is_file()


# ---------------------------------------------------------------------------
# Validação dos argumentos
# ---------------------------------------------------------------------------


def test_runner_rejects_empty_model_names(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="model_names"):
        run_preparation_time_regression_experiment(
            experiment_id="empty-models-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=(),
            verbose=False,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_unknown_model_name(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="não suportado"):
        run_preparation_time_regression_experiment(
            experiment_id="unknown-model-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("unknown_model",),
            verbose=False,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_duplicate_model_names(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="duplicatas"):
        run_preparation_time_regression_experiment(
            experiment_id="duplicate-models-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=(
                "linear_regression",
                "linear_regression",
            ),
            verbose=False,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_boolean_random_seed(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(TypeError, match="random_seed"):
        run_preparation_time_regression_experiment(
            experiment_id="invalid-seed-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("linear_regression",),
            random_seed=True,
            verbose=False,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_non_boolean_scale_numeric(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(TypeError, match="scale_numeric"):
        run_preparation_time_regression_experiment(
            experiment_id="invalid-scale-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("linear_regression",),
            scale_numeric=1,
            verbose=False,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_non_boolean_verbose(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(TypeError, match="verbose"):
        run_preparation_time_regression_experiment(
            experiment_id="invalid-verbose-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("linear_regression",),
            verbose=1,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_overlapping_validation_and_holdout(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="holdout"):
        run_preparation_time_regression_experiment(
            experiment_id="overlapping-holdout-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("linear_regression",),
            validation_windows=(
                ("2025-09-01", "2025-09-30"),
                ("2025-10-01", "2025-11-15"),
            ),
            verbose=False,
        )

    assert history.count_experiments() == 0


def test_runner_rejects_empty_validation_windows(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
):
    history, artifacts = make_stores(tmp_path)

    with pytest.raises(ValueError, match="validation_windows"):
        run_preparation_time_regression_experiment(
            experiment_id="empty-windows-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("linear_regression",),
            validation_windows=(),
            verbose=False,
        )

    assert history.count_experiments() == 0


# ---------------------------------------------------------------------------
# Ciclo de vida e tratamento de falhas
# ---------------------------------------------------------------------------


def test_runner_marks_history_as_failed_when_training_fails(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    history, artifacts = make_stores(tmp_path)

    def fail_estimator_creation(*args, **kwargs):
        raise RuntimeError("Falha simulada na criação do estimador de preparação.")

    monkeypatch.setattr(
        runner_module,
        "_build_estimator",
        fail_estimator_creation,
    )

    with pytest.raises(
        RuntimeError,
        match="Falha simulada",
    ):
        run_preparation_time_regression_experiment(
            experiment_id="failed-training-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("linear_regression",),
            verbose=False,
        )

    record = history.get_experiment("failed-training-001")

    assert record.status is ExperimentStatus.FAILED
    assert record.error_message is not None
    assert "Falha simulada" in record.error_message
    assert record.finished_at is not None


def test_runner_rolls_back_artifact_when_history_finalization_fails(
    delivery_dataset: DeliveryDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    history, artifacts = make_stores(tmp_path)

    original_finish = history.finish_experiment

    def fail_completed_experiment(result):
        if result.status is ExperimentStatus.COMPLETED:
            raise RuntimeError("Falha simulada na finalização do histórico.")

        return original_finish(result)

    monkeypatch.setattr(
        history,
        "finish_experiment",
        fail_completed_experiment,
    )

    with pytest.raises(
        RuntimeError,
        match="Falha simulada na finalização",
    ):
        run_preparation_time_regression_experiment(
            experiment_id="rollback-history-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("linear_regression",),
            verbose=False,
        )

    record = history.get_experiment("rollback-history-001")

    assert record.status is ExperimentStatus.FAILED
    assert record.finished_at is not None

    with pytest.raises(ArtifactNotFoundError):
        artifacts.load_metadata("rollback-history-001")
