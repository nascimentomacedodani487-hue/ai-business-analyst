"""Testes contratuais e de integração do executor de regressão temporal."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ai_analyst.ml import regression_runner
from ai_analyst.ml.datasets import (
    FINGERPRINT_ALGORITHM,
    TABLE_NAMES,
    DatasetMetadata,
    DeliveryDataset,
    _calculate_global_fingerprint,
)
from ai_analyst.ml.regression_runner import (
    DEFAULT_HOLDOUT_END,
    DEFAULT_HOLDOUT_START,
    DEFAULT_HOLDOUT_TRAIN_END,
    DEFAULT_VALIDATION_WINDOWS,
    run_delivery_duration_regression_experiment,
)
from ai_analyst.ml.schemas import (
    ExperimentStatus,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    PredictionMoment,
)


@dataclass(frozen=True, slots=True)
class _SavedArtifact:
    """Identificador mínimo retornado pelo store de artefatos falso."""

    experiment_id: str
    directory: Path


class _InMemoryHistoryStore:
    """Implementa o contrato de histórico utilizado pelo regression_runner."""

    def __init__(self) -> None:
        self.config: MLExperimentConfig | None = None
        self.status: ExperimentStatus | None = None
        self.finished_result: MLExperimentResult | None = None
        self.transitions: list[ExperimentStatus] = []

    def create_experiment(self, config: MLExperimentConfig) -> None:
        if self.config is not None:
            raise AssertionError("O teste tentou registrar mais de um experimento.")
        self.config = config
        self.status = ExperimentStatus.PENDING
        self.transitions.append(self.status)

    def start_experiment(self, experiment_id: str) -> None:
        assert self.config is not None
        assert experiment_id == self.config.experiment_id
        assert self.status is ExperimentStatus.PENDING
        self.status = ExperimentStatus.RUNNING
        self.transitions.append(self.status)

    def finish_experiment(self, result: MLExperimentResult) -> None:
        assert self.config is not None
        assert result.experiment_id == self.config.experiment_id
        assert self.status is ExperimentStatus.RUNNING
        self.finished_result = result
        self.status = result.status
        self.transitions.append(self.status)

    def get_experiment(self, experiment_id: str) -> SimpleNamespace:
        assert self.config is not None
        assert experiment_id == self.config.experiment_id
        assert self.status is not None
        return SimpleNamespace(status=self.status)


class _InMemoryArtifactStore:
    """Store isolado em diretório temporário para os testes do executor."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.save_calls: list[dict[str, Any]] = []
        self.rollback_calls: list[_SavedArtifact] = []

    def save_model(
        self,
        model: Any,
        *,
        experiment_id: str,
        **metadata: Any,
    ) -> _SavedArtifact:
        directory = self.root / experiment_id
        directory.mkdir(parents=True, exist_ok=False)
        self.save_calls.append(
            {
                "model": model,
                "experiment_id": experiment_id,
                **metadata,
            }
        )
        return _SavedArtifact(experiment_id=experiment_id, directory=directory)

    def rollback_model(self, metadata: _SavedArtifact) -> None:
        self.rollback_calls.append(metadata)
        metadata.directory.rmdir()


@pytest.fixture
def regression_dataset(monkeypatch: pytest.MonkeyPatch) -> DeliveryDataset:
    """Fornece uma série temporal mínima sem abrir o DuckDB de produção."""

    # O construtor do dataset exige metadados coerentes para as quatro tabelas.
    # Como o builder supervisionado é substituído neste teste, uma linha
    # placeholder por tabela é suficiente para validar o contrato estrutural.
    table_fingerprints = {
        table_name: hashlib.sha256(table_name.encode("utf-8")).hexdigest()
        for table_name in TABLE_NAMES
    }
    row_counts = {table_name: 1 for table_name in TABLE_NAMES}
    fingerprint = _calculate_global_fingerprint(
        table_fingerprints,
        FINGERPRINT_ALGORITHM,
    )
    metadata = DatasetMetadata(
        name="Synthetic Delivery Dataset",
        version="v1",
        period="2025",
        source_path="synthetic://regression-runner-test",
        fingerprint=fingerprint,
        fingerprint_algorithm=FINGERPRINT_ALGORITHM,
        table_fingerprints=table_fingerprints,
        row_counts=row_counts,
    )
    placeholder_tables = {
        table_name: pd.DataFrame({"placeholder": [0]}) for table_name in TABLE_NAMES
    }
    dataset = DeliveryDataset(_tables=placeholder_tables, metadata=metadata)

    timestamps = pd.date_range("2025-08-01", "2025-12-31", freq="D")
    signal = np.arange(len(timestamps), dtype=np.float64)
    target = 12.0 + (0.03 * signal)

    experiment_data = pd.DataFrame(
        {
            regression_runner.DEFAULT_TIME_COLUMN: timestamps,
            regression_runner.DEFAULT_TARGET_COLUMN: target,
            "signal": signal,
            "city": np.where(signal.astype(int) % 2 == 0, "São Paulo", "Campinas"),
            "vehicle": np.where(signal.astype(int) % 3 == 0, "bike", "motorcycle"),
            regression_runner.DIAGNOSTIC_RAIN_COLUMN: signal.astype(int) % 4 == 0,
        },
        index=pd.Index(
            np.arange(10_000, 10_000 + len(timestamps)),
            name="order_id",
        ),
    )

    feature_definitions = (
        FeatureDefinition(
            name="signal",
            source="orders.signal",
            available_at=PredictionMoment.RESTAURANT_DEPARTURE,
            description="Variável numérica sintética para teste do pipeline.",
        ),
    )

    def build_supervised_dataset(
        received_dataset: DeliveryDataset,
        *,
        allow_retrospective_features: bool,
    ) -> tuple[pd.DataFrame, tuple[FeatureDefinition, ...], tuple[str, ...]]:
        assert received_dataset is dataset
        assert allow_retrospective_features is False
        return (
            experiment_data.copy(deep=True),
            feature_definitions,
            ("restaurant_avg_rating",),
        )

    monkeypatch.setattr(
        regression_runner,
        "_build_supervised_dataset",
        build_supervised_dataset,
    )
    return dataset


def _run_arguments(
    dataset: DeliveryDataset,
    history_store: _InMemoryHistoryStore,
    artifact_store: _InMemoryArtifactStore,
    *,
    experiment_id: str = "regression-runner-test",
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "dataset": dataset,
        "history_store": history_store,
        "artifact_store": artifact_store,
        "model_names": ("linear_regression",),
        "random_seed": 42,
        "n_jobs": 1,
        "validation_windows": DEFAULT_VALIDATION_WINDOWS,
        "holdout_train_end": DEFAULT_HOLDOUT_TRAIN_END,
        "holdout_start": DEFAULT_HOLDOUT_START,
        "holdout_end": DEFAULT_HOLDOUT_END,
    }


def test_rejects_overlapping_validation_windows_before_registering_experiment(
    tmp_path: Path,
) -> None:
    history = _InMemoryHistoryStore()
    artifacts = _InMemoryArtifactStore(tmp_path / "artifacts")

    with pytest.raises(ValueError, match="não podem se sobrepor"):
        run_delivery_duration_regression_experiment(
            experiment_id="overlapping-windows",
            dataset=None,  # type: ignore[arg-type]
            history_store=history,  # type: ignore[arg-type]
            artifact_store=artifacts,  # type: ignore[arg-type]
            model_names=("linear_regression",),
            validation_windows=(
                ("2025-09-01", "2025-09-20"),
                ("2025-09-15", "2025-09-30"),
            ),
        )

    assert history.config is None
    assert history.transitions == []
    assert artifacts.save_calls == []


def test_runs_temporal_regression_and_persists_selected_model(
    regression_dataset: DeliveryDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = _InMemoryHistoryStore()
    artifacts = _InMemoryArtifactStore(tmp_path / "artifacts")
    holdout_prediction_calls: list[int] = []
    original_predict_finite = regression_runner._predict_finite

    def tracked_predict_finite(model: Any, X: pd.DataFrame, context: str) -> np.ndarray:
        if context == "avaliação final do holdout":
            holdout_prediction_calls.append(len(X))
        return original_predict_finite(model, X, context)

    monkeypatch.setattr(regression_runner, "_predict_finite", tracked_predict_finite)

    report = run_delivery_duration_regression_experiment(
        **_run_arguments(regression_dataset, history, artifacts)
    )

    assert report.experiment_id == "regression-runner-test"
    assert report.selected_model == "linear_regression"
    assert report.selection_metric == "mean_validation_mae"
    assert report.feature_names == ("signal",)
    assert report.excluded_features == ("restaurant_avg_rating",)
    assert report.allow_retrospective_features is False

    assert len(report.model_results) == 3
    assert {result.model_name for result in report.model_results} == {
        "mean_baseline",
        "median_baseline",
        "linear_regression",
    }
    assert len(report.validation_windows) == 4
    assert [window.test_start for window in report.validation_windows] == [
        "2025-09-01T00:00:00",
        "2025-09-16T00:00:00",
        "2025-10-01T00:00:00",
        "2025-10-16T00:00:00",
    ]
    assert report.selected_validation_metrics["mae"] == pytest.approx(0.0, abs=1e-10)
    assert report.validation_residual_diagnostics.sample_count == 61
    assert report.holdout.train_end == "2025-11-05T00:00:00"
    assert report.holdout.test_start == "2025-11-06T00:00:00"
    assert report.holdout.test_end == "2025-12-31T00:00:00"
    assert report.holdout.test_count == 56

    assert len(holdout_prediction_calls) == 1
    assert holdout_prediction_calls == [report.holdout.test_count]
    assert len(report.holdout_predictions) == report.holdout.test_count
    assert report.holdout.negative_prediction_diagnostics.negative_count == 0
    assert report.holdout.prediction_interval.calibration_sample_count == 61
    assert report.holdout.prediction_interval.nominal_coverage == pytest.approx(0.90)

    segment_dimensions = {item.dimension for item in report.holdout.segment_metrics}
    assert segment_dimensions == {"city", "vehicle", "is_raining"}
    assert all(item.sample_count > 0 for item in report.holdout.segment_metrics)

    assert history.config is not None
    assert history.config.dataset_fingerprint == regression_dataset.metadata.fingerprint
    assert history.status is ExperimentStatus.COMPLETED
    assert history.finished_result is not None
    assert history.finished_result.status is ExperimentStatus.COMPLETED
    assert history.transitions == [
        ExperimentStatus.PENDING,
        ExperimentStatus.RUNNING,
        ExperimentStatus.COMPLETED,
    ]

    assert len(artifacts.save_calls) == 1
    saved_artifact = artifacts.save_calls[0]
    assert saved_artifact["experiment_id"] == report.experiment_id
    assert saved_artifact["model_name"] == report.selected_model
    assert saved_artifact["task_type"] == "regression"
    assert saved_artifact["dataset_fingerprint"] == report.dataset_fingerprint
    assert tuple(saved_artifact["feature_names"]) == report.feature_names
    assert artifacts.rollback_calls == []
    assert Path(report.artifact_path) == artifacts.root / report.experiment_id
    assert (artifacts.root / report.experiment_id).is_dir()


def test_marks_experiment_failed_when_model_construction_fails(
    regression_dataset: DeliveryDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = _InMemoryHistoryStore()
    artifacts = _InMemoryArtifactStore(tmp_path / "artifacts")

    def fail_model_construction(model_name: str, **_: Any) -> Any:
        assert model_name in {
            "mean_baseline",
            "median_baseline",
            "linear_regression",
        }
        raise RuntimeError("falha deliberada de construção do modelo")

    monkeypatch.setattr(regression_runner, "_build_estimator", fail_model_construction)

    with pytest.raises(RuntimeError, match="falha deliberada de construção do modelo"):
        run_delivery_duration_regression_experiment(
            **_run_arguments(
                regression_dataset,
                history,
                artifacts,
                experiment_id="regression-runner-failure",
            )
        )

    assert history.config is not None
    assert history.status is ExperimentStatus.FAILED
    assert history.finished_result is not None
    assert history.finished_result.status is ExperimentStatus.FAILED
    assert "falha deliberada" in (history.finished_result.error_message or "")
    assert history.transitions == [
        ExperimentStatus.PENDING,
        ExperimentStatus.RUNNING,
        ExperimentStatus.FAILED,
    ]
    assert artifacts.save_calls == []
    assert artifacts.rollback_calls == []


def test_interval_clipping_recalculates_metrics() -> None:
    y_true = np.array([1.0, 8.0, 20.0, 35.0], dtype=np.float64)
    predictions = np.array([2.0, 6.0, 10.0, 30.0], dtype=np.float64)

    lower, upper, diagnostics = (
        regression_runner._build_nonnegative_prediction_interval(
            y_true,
            predictions,
            calibration_quantile=5.0,
            nominal_coverage=0.90,
            calibration_sample_count=100,
        )
    )

    np.testing.assert_allclose(lower, [0.0, 1.0, 5.0, 25.0])
    np.testing.assert_allclose(upper, [7.0, 11.0, 15.0, 35.0])
    assert np.all(lower >= 0.0)
    assert diagnostics.negative_lower_bound_count == 0
    assert diagnostics.lower_bound_clipped_count == 1
    assert diagnostics.holdout_sample_count == 4
    assert diagnostics.holdout_coverage == pytest.approx(0.75)
    assert diagnostics.mean_width == pytest.approx(9.25)
    assert diagnostics.median_width == pytest.approx(10.0)
    assert diagnostics.p90_width == pytest.approx(10.0)
    assert diagnostics.method.endswith("lower_bound_clipped_at_zero")


def test_interval_without_clipping_preserves_bounds() -> None:
    y_true = np.array([12.0, 18.0, 25.0], dtype=np.float64)
    predictions = np.array([12.0, 18.0, 25.0], dtype=np.float64)

    lower, upper, diagnostics = (
        regression_runner._build_nonnegative_prediction_interval(
            y_true,
            predictions,
            calibration_quantile=3.0,
            nominal_coverage=0.90,
            calibration_sample_count=80,
        )
    )

    np.testing.assert_allclose(lower, [9.0, 15.0, 22.0])
    np.testing.assert_allclose(upper, [15.0, 21.0, 28.0])
    assert diagnostics.negative_lower_bound_count == 0
    assert diagnostics.lower_bound_clipped_count == 0
    assert diagnostics.holdout_coverage == pytest.approx(1.0)
    assert diagnostics.mean_width == pytest.approx(6.0)


@pytest.mark.parametrize(
    ("y_true", "predictions", "calibration_quantile", "message"),
    [
        ([0.0, 2.0], [1.0, 2.0], 1.0, "estritamente positivo"),
        ([1.0, 2.0], [1.0], 1.0, "vetores unidimensionais alinhados"),
        ([1.0, 2.0], [1.0, 2.0], -1.0, "finito e não negativo"),
    ],
)
def test_prediction_interval_rejects_invalid_inputs(
    y_true: list[float],
    predictions: list[float],
    calibration_quantile: float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        regression_runner._build_nonnegative_prediction_interval(
            np.asarray(y_true, dtype=np.float64),
            np.asarray(predictions, dtype=np.float64),
            calibration_quantile=calibration_quantile,
            nominal_coverage=0.90,
            calibration_sample_count=10,
        )


def test_public_alias_points_to_the_same_executor() -> None:
    assert regression_runner.run_delivery_regression_experiment is (
        run_delivery_duration_regression_experiment
    )
