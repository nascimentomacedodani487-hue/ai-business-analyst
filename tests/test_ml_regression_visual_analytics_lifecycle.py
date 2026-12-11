"""Testes do ciclo de vida da integração de Visual Analytics na regressão."""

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
from ai_analyst.ml.history import ExperimentNotFoundError
from ai_analyst.ml.regression_runner import (
    DEFAULT_HOLDOUT_END,
    DEFAULT_HOLDOUT_START,
    DEFAULT_HOLDOUT_TRAIN_END,
    DEFAULT_VALIDATION_WINDOWS,
    RegressionFeatureImportanceResult,
    RegressionFeatureImportanceWindowResult,
    run_delivery_duration_regression_experiment,
)
from ai_analyst.ml.report_artifacts import (
    ReportArtifactMetadata,
    ReportArtifactNotFoundError,
    ReportArtifactStore,
)
from ai_analyst.ml.schemas import (
    ExperimentStatus,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    PredictionMoment,
)
from ai_analyst.ml.visual_analytics import (
    EvaluationSplit,
    VisualAnalyticsReport,
)


@dataclass(frozen=True, slots=True)
class _SavedArtifact:
    """Metadados mínimos do artefato de modelo utilizado nos testes."""

    experiment_id: str
    directory: Path
    artifact_sha256: str


class _InMemoryHistoryStore:
    """Histórico controlado para testar os estados da execução."""

    def __init__(self) -> None:
        self.config: MLExperimentConfig | None = None
        self.status: ExperimentStatus | None = None
        self.finished_result: MLExperimentResult | None = None
        self.finished_explainability: Any = None
        self.transitions: list[ExperimentStatus] = []
        self.fail_completed_finalization = False

    def create_experiment(self, config: MLExperimentConfig) -> None:
        if self.config is not None:
            raise AssertionError("Já existe um experimento registrado.")

        self.config = config
        self.status = ExperimentStatus.PENDING
        self.transitions.append(self.status)

    def start_experiment(self, experiment_id: str) -> None:
        assert self.config is not None
        assert experiment_id == self.config.experiment_id
        assert self.status is ExperimentStatus.PENDING

        self.status = ExperimentStatus.RUNNING
        self.transitions.append(self.status)

    def finish_experiment(
        self,
        result: MLExperimentResult,
        *,
        explainability: Any = None,
    ) -> None:
        assert self.config is not None
        assert result.experiment_id == self.config.experiment_id
        assert self.status is ExperimentStatus.RUNNING

        if (
            result.status is ExperimentStatus.COMPLETED
            and self.fail_completed_finalization
        ):
            raise RuntimeError("falha deliberada na finalização do histórico")

        self.finished_result = result
        self.finished_explainability = explainability
        self.status = result.status
        self.transitions.append(self.status)

    def get_experiment(self, experiment_id: str) -> SimpleNamespace:
        if self.config is None or experiment_id != self.config.experiment_id:
            raise ExperimentNotFoundError(experiment_id)

        assert self.status is not None
        return SimpleNamespace(status=self.status)


class _InMemoryArtifactStore:
    """Armazenamento simplificado de modelos para o ciclo de vida."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.save_calls: list[dict[str, Any]] = []
        self.saved_artifacts: list[_SavedArtifact] = []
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

        artifact_sha256 = hashlib.sha256(
            f"test-artifact:{experiment_id}".encode("utf-8")
        ).hexdigest()

        saved = _SavedArtifact(
            experiment_id=experiment_id,
            directory=directory,
            artifact_sha256=artifact_sha256,
        )

        self.save_calls.append(
            {
                "model": model,
                "experiment_id": experiment_id,
                **metadata,
            }
        )
        self.saved_artifacts.append(saved)

        return saved

    def rollback_model(self, metadata: _SavedArtifact) -> None:
        self.rollback_calls.append(metadata)
        metadata.directory.rmdir()


@pytest.fixture
def regression_dataset(monkeypatch: pytest.MonkeyPatch) -> DeliveryDataset:
    """Cria dataset sintético mínimo com splits temporais determinísticos."""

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
        source_path="synthetic://visual-analytics-lifecycle-test",
        fingerprint=fingerprint,
        fingerprint_algorithm=FINGERPRINT_ALGORITHM,
        table_fingerprints=table_fingerprints,
        row_counts=row_counts,
    )

    placeholder_tables = {
        table_name: pd.DataFrame({"placeholder": [0]}) for table_name in TABLE_NAMES
    }

    dataset = DeliveryDataset(
        _tables=placeholder_tables,
        metadata=metadata,
    )

    timestamps = pd.date_range(
        "2025-08-01",
        "2025-12-31",
        freq="D",
    )
    signal = np.arange(len(timestamps), dtype=np.float64)
    target = 12.0 + (0.03 * signal)

    experiment_data = pd.DataFrame(
        {
            regression_runner.DEFAULT_TIME_COLUMN: timestamps,
            regression_runner.DEFAULT_TARGET_COLUMN: target,
            "signal": signal,
            "city": np.where(
                signal.astype(int) % 2 == 0,
                "São Paulo",
                "Campinas",
            ),
            "vehicle": np.where(
                signal.astype(int) % 3 == 0,
                "bike",
                "motorcycle",
            ),
            regression_runner.DIAGNOSTIC_RAIN_COLUMN: (signal.astype(int) % 4 == 0),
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
            description="Variável numérica sintética para testes.",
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
    monkeypatch.setattr(
        regression_runner,
        "_resolve_code_version",
        lambda: None,
    )

    return dataset


@pytest.fixture
def history_store() -> _InMemoryHistoryStore:
    return _InMemoryHistoryStore()


@pytest.fixture
def artifact_store(tmp_path: Path) -> _InMemoryArtifactStore:
    return _InMemoryArtifactStore(tmp_path / "artifacts")


@pytest.fixture
def report_store(tmp_path: Path) -> ReportArtifactStore:
    return ReportArtifactStore(tmp_path / "reports")


@pytest.fixture
def fast_temporal_importance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Substitui o cálculo custoso por resultados determinísticos válidos."""

    def calculate_importance(
        selected_model_name: str,
        validation_splits: Any,
        *,
        feature_names: tuple[str, ...],
        **_: Any,
    ) -> tuple[RegressionFeatureImportanceResult, ...]:
        results = []

        for feature_name in feature_names:
            windows = tuple(
                RegressionFeatureImportanceWindowResult(
                    feature_name=feature_name,
                    window_index=index,
                    train_start=pd.Timestamp(split.train_start).isoformat(),
                    train_end=pd.Timestamp(split.train_end).isoformat(),
                    test_start=pd.Timestamp(split.test_start).isoformat(),
                    test_end=pd.Timestamp(split.test_end).isoformat(),
                    mean_importance=0.5,
                    standard_deviation=0.0,
                    positive_repeat_rate=1.0,
                    rank=1,
                    repeat_importances=(0.5,) * 10,
                )
                for index, split in enumerate(validation_splits, start=1)
            )

            results.append(
                RegressionFeatureImportanceResult(
                    feature_name=feature_name,
                    mean_importance=0.5,
                    temporal_standard_deviation=0.0,
                    mean_within_window_standard_deviation=0.0,
                    minimum_window_importance=0.5,
                    maximum_window_importance=0.5,
                    positive_window_rate=1.0,
                    mean_rank=1.0,
                    rank_standard_deviation=0.0,
                    windows=windows,
                )
            )

        assert selected_model_name
        return tuple(results)

    monkeypatch.setattr(
        regression_runner,
        "_calculate_temporal_permutation_importance",
        calculate_importance,
    )


def _run_arguments(
    dataset: DeliveryDataset,
    history: _InMemoryHistoryStore,
    artifacts: _InMemoryArtifactStore,
    reports: ReportArtifactStore,
    *,
    experiment_id: str,
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "dataset": dataset,
        "history_store": history,
        "artifact_store": artifacts,
        "report_store": reports,
        "model_names": ("linear_regression",),
        "random_seed": 42,
        "n_jobs": 1,
        "validation_windows": DEFAULT_VALIDATION_WINDOWS,
        "holdout_train_end": DEFAULT_HOLDOUT_TRAIN_END,
        "holdout_start": DEFAULT_HOLDOUT_START,
        "holdout_end": DEFAULT_HOLDOUT_END,
        "verbose": False,
    }


def _visual_report_directory(
    store: ReportArtifactStore,
    experiment_id: str,
) -> Path:
    return store.root / "visual_analytics" / experiment_id


class TestRegressionVisualAnalyticsLifecycle:
    """Testes da publicação coordenada dos artefatos e do histórico."""

    def test_completes_experiment_after_model_and_visual_report_are_persisted(
        self,
        regression_dataset,
        history_store,
        artifact_store,
        report_store,
        fast_temporal_importance,
    ):
        experiment_id = "visual-lifecycle-success"

        report = run_delivery_duration_regression_experiment(
            **_run_arguments(
                regression_dataset,
                history_store,
                artifact_store,
                report_store,
                experiment_id=experiment_id,
            )
        )

        assert history_store.status is ExperimentStatus.COMPLETED
        assert history_store.finished_result is not None
        assert history_store.finished_result.status is ExperimentStatus.COMPLETED

        assert len(artifact_store.saved_artifacts) == 1
        assert artifact_store.rollback_calls == []
        assert artifact_store.saved_artifacts[0].directory.is_dir()

        assert isinstance(report.visual_analytics, VisualAnalyticsReport)
        assert isinstance(
            report.visual_analytics_metadata,
            ReportArtifactMetadata,
        )

        metadata = report.visual_analytics_metadata
        assert metadata.report_type == "visual_analytics"
        assert metadata.report_id == experiment_id

        report_directory = _visual_report_directory(
            report_store,
            experiment_id,
        )

        assert report_directory.is_dir()

        verified_metadata = report_store.verify(
            "visual_analytics",
            experiment_id,
        )
        loaded_report = report_store.load_visual_analytics_report(experiment_id)

        assert verified_metadata == metadata
        assert loaded_report == report.visual_analytics
        assert len(loaded_report.observations) == report.holdout.test_count

        assert all(
            observation.split is EvaluationSplit.HOLDOUT
            for observation in loaded_report.observations
        )

        assert history_store.transitions == [
            ExperimentStatus.PENDING,
            ExperimentStatus.RUNNING,
            ExperimentStatus.COMPLETED,
        ]

    def test_rolls_back_model_when_visual_report_persistence_fails(
        self,
        regression_dataset,
        history_store,
        artifact_store,
        report_store,
        fast_temporal_importance,
        monkeypatch,
    ):
        experiment_id = "visual-lifecycle-save-failure"

        def fail_visual_persistence(
            report: VisualAnalyticsReport,
            *,
            report_id: str | None = None,
        ) -> ReportArtifactMetadata:
            assert isinstance(report, VisualAnalyticsReport)
            assert report.experiment_id == experiment_id
            assert report_id == experiment_id

            raise RuntimeError("falha deliberada na persistência visual")

        monkeypatch.setattr(
            report_store,
            "save_visual_analytics_report",
            fail_visual_persistence,
        )

        with pytest.raises(
            RuntimeError,
            match="falha deliberada na persistência visual",
        ):
            run_delivery_duration_regression_experiment(
                **_run_arguments(
                    regression_dataset,
                    history_store,
                    artifact_store,
                    report_store,
                    experiment_id=experiment_id,
                )
            )

        assert history_store.status is ExperimentStatus.FAILED
        assert history_store.finished_result is not None
        assert history_store.finished_result.status is ExperimentStatus.FAILED
        assert "persistência visual" in (
            history_store.finished_result.error_message or ""
        )

        assert history_store.transitions == [
            ExperimentStatus.PENDING,
            ExperimentStatus.RUNNING,
            ExperimentStatus.FAILED,
        ]

        assert len(artifact_store.saved_artifacts) == 1
        assert len(artifact_store.rollback_calls) == 1

        assert not artifact_store.saved_artifacts[0].directory.exists()
        assert not _visual_report_directory(report_store, experiment_id).exists()

    def test_rolls_back_visual_report_and_model_when_history_finalization_fails(
        self,
        regression_dataset,
        history_store,
        artifact_store,
        report_store,
        fast_temporal_importance,
    ):
        experiment_id = "visual-lifecycle-history-failure"
        history_store.fail_completed_finalization = True

        with pytest.raises(
            RuntimeError,
            match="falha deliberada na finalização do histórico",
        ):
            run_delivery_duration_regression_experiment(
                **_run_arguments(
                    regression_dataset,
                    history_store,
                    artifact_store,
                    report_store,
                    experiment_id=experiment_id,
                )
            )

        assert history_store.status is ExperimentStatus.FAILED
        assert history_store.finished_result is not None
        assert history_store.finished_result.status is ExperimentStatus.FAILED
        assert "finalização do histórico" in (
            history_store.finished_result.error_message or ""
        )

        assert history_store.transitions == [
            ExperimentStatus.PENDING,
            ExperimentStatus.RUNNING,
            ExperimentStatus.FAILED,
        ]

        assert len(artifact_store.saved_artifacts) == 1
        assert len(artifact_store.rollback_calls) == 1

        assert not artifact_store.saved_artifacts[0].directory.exists()

        report_directory = _visual_report_directory(
            report_store,
            experiment_id,
        )
        assert not report_directory.exists()

        with pytest.raises(ReportArtifactNotFoundError):
            report_store.verify(
                "visual_analytics",
                experiment_id,
            )

    def test_preserves_both_artifacts_after_successful_finalization(
        self,
        regression_dataset,
        history_store,
        artifact_store,
        report_store,
        fast_temporal_importance,
    ):
        experiment_id = "visual-lifecycle-preservation"

        report = run_delivery_duration_regression_experiment(
            **_run_arguments(
                regression_dataset,
                history_store,
                artifact_store,
                report_store,
                experiment_id=experiment_id,
            )
        )

        model_directory = artifact_store.root / experiment_id
        report_directory = _visual_report_directory(
            report_store,
            experiment_id,
        )

        assert report.artifact_path == str(model_directory)
        assert model_directory.is_dir()
        assert report_directory.is_dir()

        assert report.visual_analytics_metadata is not None
        assert report.visual_analytics_metadata.report_id == experiment_id

        assert history_store.finished_result is not None
        assert history_store.finished_result.artifact_path == str(model_directory)
        assert history_store.status is ExperimentStatus.COMPLETED

        assert artifact_store.rollback_calls == []

    def test_visual_report_is_saved_before_history_completion(
        self,
        regression_dataset,
        history_store,
        artifact_store,
        report_store,
        fast_temporal_importance,
        monkeypatch,
    ):
        experiment_id = "visual-lifecycle-order"

        original_save = report_store.save_visual_analytics_report
        original_finish = history_store.finish_experiment
        observed_order: list[str] = []

        def tracked_save(
            report: VisualAnalyticsReport,
            *,
            report_id: str | None = None,
        ) -> ReportArtifactMetadata:
            observed_order.append("visual_report_saved")
            return original_save(report, report_id=report_id)

        def tracked_finish(
            result: MLExperimentResult,
            *,
            explainability: Any = None,
        ) -> None:
            if result.status is ExperimentStatus.COMPLETED:
                observed_order.append("history_completed")
                assert _visual_report_directory(
                    report_store,
                    experiment_id,
                ).is_dir()

            original_finish(
                result,
                explainability=explainability,
            )

        monkeypatch.setattr(
            report_store,
            "save_visual_analytics_report",
            tracked_save,
        )
        monkeypatch.setattr(
            history_store,
            "finish_experiment",
            tracked_finish,
        )

        run_delivery_duration_regression_experiment(
            **_run_arguments(
                regression_dataset,
                history_store,
                artifact_store,
                report_store,
                experiment_id=experiment_id,
            )
        )

        assert observed_order == [
            "visual_report_saved",
            "history_completed",
        ]
        assert history_store.status is ExperimentStatus.COMPLETED
