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
from ai_analyst.ml.explainability import (
    MLExplainabilityReport,
    SelectionDirection,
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
    """Identificador retornado pelo store de artefatos falso."""

    experiment_id: str
    directory: Path
    artifact_sha256: str


class _InMemoryHistoryStore:
    """Implementa o contrato de histórico utilizado pelo regression_runner."""

    def __init__(self) -> None:
        self.config: MLExperimentConfig | None = None
        self.status: ExperimentStatus | None = None
        self.finished_result: MLExperimentResult | None = None
        self.finished_explainability: MLExplainabilityReport | None = None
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

    def finish_experiment(
        self,
        result: MLExperimentResult,
        *,
        explainability: MLExplainabilityReport | None = None,
    ) -> None:
        assert self.config is not None
        assert result.experiment_id == self.config.experiment_id
        assert self.status is ExperimentStatus.RUNNING

        if explainability is not None:
            assert isinstance(explainability, MLExplainabilityReport)
            assert explainability.experiment_id == result.experiment_id

        self.finished_result = result
        self.finished_explainability = explainability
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

        self.save_calls.append(
            {
                "model": model,
                "experiment_id": experiment_id,
                **metadata,
            }
        )

        # Hash determinístico de teste para validar a propagação da
        # proveniência. A integridade dos bytes reais é coberta pelos
        # testes específicos do ArtifactStore de produção.
        artifact_sha256 = hashlib.sha256(
            f"test-artifact:{experiment_id}".encode("utf-8")
        ).hexdigest()

        saved_artifact = _SavedArtifact(
            experiment_id=experiment_id,
            directory=directory,
            artifact_sha256=artifact_sha256,
        )

        self.saved_artifacts.append(saved_artifact)
        return saved_artifact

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


def _make_feature_importance_split(
    *,
    window_index: int = 1,
    random_seed: int = 2026,
) -> SimpleNamespace:
    """Cria um split sintético com uma feature informativa e outra ruído."""

    rng = np.random.default_rng(random_seed)

    train_size = 100
    validation_size = 30

    train_signal = np.linspace(-2.0, 2.0, train_size)
    train_signal += rng.normal(0.0, 0.04, train_size)

    train_noise = rng.normal(0.0, 1.0, train_size)

    train_target = 15.0 + (4.5 * train_signal) + rng.normal(0.0, 0.02, train_size)

    validation_signal = np.linspace(-1.8, 1.8, validation_size)
    validation_signal += rng.normal(0.0, 0.04, validation_size)

    validation_noise = rng.normal(0.0, 1.0, validation_size)

    validation_target = (
        15.0 + (4.5 * validation_signal) + rng.normal(0.0, 0.02, validation_size)
    )

    train = pd.DataFrame(
        {
            "signal": train_signal,
            "noise": train_noise,
            regression_runner.DEFAULT_TARGET_COLUMN: train_target,
        }
    )

    test = pd.DataFrame(
        {
            "signal": validation_signal,
            "noise": validation_noise,
            regression_runner.DEFAULT_TARGET_COLUMN: validation_target,
        }
    )

    test_start = pd.Timestamp("2025-04-01") + pd.Timedelta(days=(window_index - 1) * 30)
    test_end = test_start + pd.Timedelta(days=validation_size - 1)

    return SimpleNamespace(
        train=train,
        test=test,
        train_start=pd.Timestamp("2025-01-01"),
        train_end=test_start - pd.Timedelta(days=1),
        test_start=test_start,
        test_end=test_end,
        train_size=train_size,
        test_size=validation_size,
    )


# ---------------------------------------------------------------------------
# Validação de configuração e integração do executor
# ---------------------------------------------------------------------------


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
    assert artifacts.saved_artifacts == []


def test_runs_temporal_regression_and_persists_selected_model(
    regression_dataset: DeliveryDataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = _InMemoryHistoryStore()
    artifacts = _InMemoryArtifactStore(tmp_path / "artifacts")
    holdout_prediction_calls: list[int] = []
    importance_calls: list[tuple[str, tuple[tuple[str, str], ...]]] = []

    original_predict_finite = regression_runner._predict_finite
    original_importance = regression_runner._calculate_temporal_permutation_importance

    def tracked_predict_finite(
        model: Any,
        X: pd.DataFrame,
        context: str,
    ) -> np.ndarray:
        if context == "avaliação final do holdout":
            holdout_prediction_calls.append(len(X))

        return original_predict_finite(model, X, context)

    def tracked_importance(
        selected_model_name: str,
        validation_splits: Any,
        **kwargs: Any,
    ) -> Any:
        observed_windows = tuple(
            (
                pd.Timestamp(split.test_start).isoformat(),
                pd.Timestamp(split.test_end).isoformat(),
            )
            for split in validation_splits
        )

        # O helper recebe apenas os splits de validação. Nenhuma janela
        # pode alcançar o início do holdout.
        assert all(
            pd.Timestamp(split.test_end) < pd.Timestamp(DEFAULT_HOLDOUT_START)
            for split in validation_splits
        )

        importance_calls.append((selected_model_name, observed_windows))

        return original_importance(
            selected_model_name,
            validation_splits,
            **kwargs,
        )

    monkeypatch.setattr(
        regression_runner,
        "_predict_finite",
        tracked_predict_finite,
    )
    monkeypatch.setattr(
        regression_runner,
        "_calculate_temporal_permutation_importance",
        tracked_importance,
    )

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
    assert report.selected_validation_metrics["mae"] == pytest.approx(
        0.0,
        abs=1e-10,
    )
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

    # Contrato da importância temporal por permutação.
    assert report.feature_importance_model == report.selected_model
    assert report.feature_importance_method == "temporal_permutation"
    assert report.feature_importance_scoring == "neg_mean_absolute_error"
    assert report.feature_importance_repeats == 10

    assert len(report.feature_importance) == len(report.feature_names)

    signal_importance = report.feature_importance[0]

    assert signal_importance.feature_name == "signal"
    assert len(signal_importance.windows) == len(report.validation_windows)

    for index, window in enumerate(signal_importance.windows, start=1):
        assert window.window_index == index
        assert len(window.repeat_importances) == 10
        assert window.standard_deviation >= 0
        assert 0.0 <= window.positive_repeat_rate <= 1.0
        assert window.rank == 1

    assert signal_importance.temporal_standard_deviation >= 0
    assert signal_importance.mean_within_window_standard_deviation >= 0
    assert 0.0 <= signal_importance.positive_window_rate <= 1.0
    assert signal_importance.mean_rank == pytest.approx(1.0)
    assert signal_importance.rank_standard_deviation == pytest.approx(0.0)

    assert len(importance_calls) == 1
    assert importance_calls[0][0] == report.selected_model
    assert len(importance_calls[0][1]) == len(report.validation_windows)

    # Cada elemento é um par (test_start, test_end).
    for _, window_end in importance_calls[0][1]:
        assert pd.Timestamp(window_end) < pd.Timestamp(DEFAULT_HOLDOUT_START)

    # Diagnósticos estruturados separados por split.
    assert len(report.diagnostics) == 2

    diagnostics_by_id = {
        diagnostic.diagnostic_id: diagnostic for diagnostic in report.diagnostics
    }

    assert set(diagnostics_by_id) == {
        "regression-validation-residual-analysis",
        "regression-holdout-residual-analysis",
    }

    validation_diagnostic = diagnostics_by_id["regression-validation-residual-analysis"]
    holdout_diagnostic = diagnostics_by_id["regression-holdout-residual-analysis"]

    assert validation_diagnostic.sample_count == 61
    assert holdout_diagnostic.sample_count == report.holdout.test_count
    assert validation_diagnostic.segments
    assert holdout_diagnostic.segments

    # Explainability: seleção, importância, diagnósticos e evidências.
    explainability = report.explainability

    assert explainability is not None
    assert isinstance(explainability, MLExplainabilityReport)
    assert explainability.experiment_id == report.experiment_id

    assert explainability.selection.selected_model == report.selected_model
    assert explainability.selection.metric_name == "mean_validation_mae"
    assert explainability.selection.direction is SelectionDirection.MINIMIZE
    assert explainability.selection.window_count == len(report.validation_windows)
    assert {
        candidate.model_name for candidate in explainability.selection.candidates
    } == {
        "mean_baseline",
        "median_baseline",
        "linear_regression",
    }

    assert explainability.feature_importance is not None
    assert explainability.feature_importance.method == "temporal_permutation"
    assert explainability.feature_importance.scoring == "neg_mean_absolute_error"
    assert (
        explainability.feature_importance.evaluated_on
        == "selected_model_temporal_validation_windows_only"
    )
    assert explainability.feature_importance.repeats == 10
    assert explainability.feature_importance.random_seed == 42
    assert len(explainability.feature_importance.features) == 1
    assert explainability.feature_importance.features[0].feature_name == "signal"

    assert len(explainability.diagnostics) == 2
    assert explainability.evidence
    assert explainability.limitations

    # Proveniência e integridade referencial do artefato.
    assert explainability.provenance.experiment_id == report.experiment_id
    assert explainability.provenance.dataset_fingerprint == report.dataset_fingerprint
    assert (
        explainability.provenance.dataset_version == regression_dataset.metadata.version
    )
    assert explainability.provenance.model_version == "1.0.0"
    assert explainability.provenance.parent_experiment_id is None
    assert explainability.provenance.artifact_path == report.artifact_path

    assert len(artifacts.saved_artifacts) == 1
    saved_artifact_metadata = artifacts.saved_artifacts[0]

    assert len(saved_artifact_metadata.artifact_sha256) == 64
    assert all(
        character in "0123456789abcdef"
        for character in saved_artifact_metadata.artifact_sha256
    )
    assert (
        explainability.provenance.artifact_sha256
        == saved_artifact_metadata.artifact_sha256
    )

    # Histórico: configuração, status, transições e Explainability.
    assert history.config is not None
    assert history.config.dataset_fingerprint == regression_dataset.metadata.fingerprint
    assert (
        history.config.hyperparameters["feature_importance"]["method"]
        == "temporal_permutation"
    )
    assert (
        history.config.hyperparameters["feature_importance"]["scoring"]
        == "neg_mean_absolute_error"
    )
    assert history.config.hyperparameters["feature_importance"]["n_repeats"] == 10

    assert history.status is ExperimentStatus.COMPLETED
    assert history.finished_result is not None
    assert history.finished_result.status is ExperimentStatus.COMPLETED
    assert history.finished_explainability is explainability
    assert history.transitions == [
        ExperimentStatus.PENDING,
        ExperimentStatus.RUNNING,
        ExperimentStatus.COMPLETED,
    ]

    # Persistência do modelo selecionado.
    assert len(artifacts.save_calls) == 1

    saved_artifact = artifacts.save_calls[0]

    assert saved_artifact["experiment_id"] == report.experiment_id
    assert saved_artifact["model_name"] == report.selected_model
    assert saved_artifact["task_type"] == "regression"
    assert saved_artifact["dataset_fingerprint"] == report.dataset_fingerprint
    assert tuple(saved_artifact["feature_names"]) == report.feature_names
    assert saved_artifact["hyperparameters"]["feature_importance"]["n_repeats"] == 10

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

    monkeypatch.setattr(
        regression_runner,
        "_build_estimator",
        fail_model_construction,
    )

    with pytest.raises(
        RuntimeError,
        match="falha deliberada de construção do modelo",
    ):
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
    assert artifacts.saved_artifacts == []
    assert artifacts.rollback_calls == []


# ---------------------------------------------------------------------------
# Testes diretos da importância temporal por permutação
# ---------------------------------------------------------------------------


def test_temporal_permutation_importance_returns_window_statistics() -> None:
    splits = (
        _make_feature_importance_split(window_index=1),
        _make_feature_importance_split(
            window_index=2,
            random_seed=2027,
        ),
    )

    results = regression_runner._calculate_temporal_permutation_importance(
        "linear_regression",
        splits,
        feature_names=("signal", "noise"),
        random_seed=42,
        n_jobs=1,
        scale_numeric=True,
        model_params={},
        verbose=False,
    )

    assert len(results) == 2
    assert {result.feature_name for result in results} == {"signal", "noise"}

    by_name = {result.feature_name: result for result in results}

    signal = by_name["signal"]
    noise = by_name["noise"]

    assert len(signal.windows) == 2
    assert len(noise.windows) == 2

    for result in results:
        assert result.temporal_standard_deviation >= 0
        assert result.mean_within_window_standard_deviation >= 0
        assert 0.0 <= result.positive_window_rate <= 1.0
        assert result.rank_standard_deviation >= 0

        for window in result.windows:
            assert len(window.repeat_importances) == 10
            assert window.standard_deviation >= 0
            assert 0.0 <= window.positive_repeat_rate <= 1.0
            assert window.window_index in {1, 2}

            assert window.mean_importance == pytest.approx(
                np.mean(window.repeat_importances)
            )
            assert window.standard_deviation == pytest.approx(
                np.std(window.repeat_importances, ddof=0)
            )
            assert window.positive_repeat_rate == pytest.approx(
                np.mean(np.asarray(window.repeat_importances) > 0)
            )

    # A feature diretamente relacionada ao target deve superar o ruído
    # independente neste conjunto sintético controlado.
    assert signal.mean_importance > noise.mean_importance
    assert signal.mean_rank < noise.mean_rank
    assert signal.positive_window_rate == pytest.approx(1.0)
    assert signal.mean_rank == pytest.approx(1.0)


def test_temporal_permutation_importance_is_reproducible() -> None:
    splits = (
        _make_feature_importance_split(window_index=1),
        _make_feature_importance_split(
            window_index=2,
            random_seed=2027,
        ),
    )

    arguments = {
        "selected_model_name": "linear_regression",
        "validation_splits": splits,
        "feature_names": ("signal", "noise"),
        "random_seed": 123,
        "n_jobs": 1,
        "scale_numeric": True,
        "model_params": {},
        "verbose": False,
    }

    first = regression_runner._calculate_temporal_permutation_importance(**arguments)
    second = regression_runner._calculate_temporal_permutation_importance(**arguments)

    first_by_name = {result.feature_name: result for result in first}
    second_by_name = {result.feature_name: result for result in second}

    assert first_by_name.keys() == second_by_name.keys()

    for feature_name in first_by_name:
        first_windows = first_by_name[feature_name].windows
        second_windows = second_by_name[feature_name].windows

        assert len(first_windows) == len(second_windows)

        for first_window, second_window in zip(
            first_windows,
            second_windows,
            strict=True,
        ):
            assert first_window.repeat_importances == second_window.repeat_importances
            assert first_window.mean_importance == second_window.mean_importance
            assert first_window.rank == second_window.rank


def test_temporal_permutation_importance_uses_expected_scoring_and_repetitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = _make_feature_importance_split(window_index=1)
    captured_calls: list[dict[str, Any]] = []

    def fake_permutation_importance(
        estimator: Any,
        X: pd.DataFrame,
        y: np.ndarray,
        **kwargs: Any,
    ) -> SimpleNamespace:
        assert len(X) == len(y)

        captured_calls.append(
            {
                "features": tuple(X.columns),
                "sample_count": len(X),
                **kwargs,
            }
        )

        return SimpleNamespace(
            importances=np.vstack(
                (
                    np.linspace(0.5, 1.0, 10),
                    np.linspace(-0.1, 0.1, 10),
                )
            )
        )

    monkeypatch.setattr(
        regression_runner,
        "permutation_importance",
        fake_permutation_importance,
    )

    results = regression_runner._calculate_temporal_permutation_importance(
        "linear_regression",
        (split,),
        feature_names=("signal", "noise"),
        random_seed=77,
        n_jobs=1,
        scale_numeric=True,
        model_params={},
        verbose=False,
    )

    assert len(captured_calls) == 1
    call = captured_calls[0]

    assert call["features"] == ("signal", "noise")
    assert call["sample_count"] == len(split.test)
    assert call["scoring"] == "neg_mean_absolute_error"
    assert call["n_repeats"] == 10
    assert call["random_state"] == 77
    assert call["n_jobs"] == 1

    by_name = {result.feature_name: result for result in results}

    assert by_name["signal"].mean_importance == pytest.approx(0.75)
    assert by_name["noise"].mean_importance == pytest.approx(0.0)
    assert by_name["signal"].windows[0].rank == 1
    assert by_name["noise"].windows[0].rank == 2


def test_temporal_permutation_importance_rejects_empty_splits() -> None:
    with pytest.raises(ValueError, match="pelo menos uma janela"):
        regression_runner._calculate_temporal_permutation_importance(
            "linear_regression",
            (),
            feature_names=("signal",),
            random_seed=42,
            n_jobs=1,
            scale_numeric=True,
            model_params={},
            verbose=False,
        )


def test_temporal_permutation_importance_rejects_invalid_result_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = _make_feature_importance_split(window_index=1)

    def fake_permutation_importance(
        estimator: Any,
        X: pd.DataFrame,
        y: np.ndarray,
        **kwargs: Any,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            importances=np.zeros((1, 10), dtype=np.float64),
        )

    monkeypatch.setattr(
        regression_runner,
        "permutation_importance",
        fake_permutation_importance,
    )

    with pytest.raises(ValueError, match="formato inesperado"):
        regression_runner._calculate_temporal_permutation_importance(
            "linear_regression",
            (split,),
            feature_names=("signal", "noise"),
            random_seed=42,
            n_jobs=1,
            scale_numeric=True,
            model_params={},
            verbose=False,
        )


def test_temporal_permutation_importance_rejects_non_finite_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split = _make_feature_importance_split(window_index=1)

    def fake_permutation_importance(
        estimator: Any,
        X: pd.DataFrame,
        y: np.ndarray,
        **kwargs: Any,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            importances=np.full((2, 10), np.nan, dtype=np.float64),
        )

    monkeypatch.setattr(
        regression_runner,
        "permutation_importance",
        fake_permutation_importance,
    )

    with pytest.raises(ValueError, match="não finitos"):
        regression_runner._calculate_temporal_permutation_importance(
            "linear_regression",
            (split,),
            feature_names=("signal", "noise"),
            random_seed=42,
            n_jobs=1,
            scale_numeric=True,
            model_params={},
            verbose=False,
        )


# ---------------------------------------------------------------------------
# Intervalos de predição
# ---------------------------------------------------------------------------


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
        (
            [1.0, 2.0],
            [1.0],
            1.0,
            "vetores unidimensionais alinhados",
        ),
        (
            [1.0, 2.0],
            [1.0, 2.0],
            -1.0,
            "finito e não negativo",
        ),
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


# ---------------------------------------------------------------------------
# Contrato público
# ---------------------------------------------------------------------------


def test_public_alias_points_to_the_same_executor() -> None:
    assert regression_runner.run_delivery_regression_experiment is (
        run_delivery_duration_regression_experiment
    )
