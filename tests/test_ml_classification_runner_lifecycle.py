"""Testes de ciclo de vida do executor de classificação."""

from pathlib import Path

import pytest

import ai_analyst.ml.classification_runner as runner_module
from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.artifacts import ArtifactStore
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
from ai_analyst.ml.schemas import ExperimentStatus

EXPERIMENT_ID = "classification-report-failure-001"
FINALIZATION_EXPERIMENT_ID = "classification-finalization-failure-001"


def make_delivery_dataset(n_orders: int = 10_000) -> DeliveryDataset:
    """Cria um dataset sintético reproduzível para os testes."""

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
        source_path="synthetic://classification-lifecycle-tests",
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


def test_runner_marks_experiment_failed_when_report_construction_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Uma falha na montagem do relatório não pode deixar status COMPLETED."""

    dataset = make_delivery_dataset()

    history = ExperimentHistoryStore(
        tmp_path / "history.sqlite3",
    )

    artifacts = ArtifactStore(
        tmp_path / "artifacts",
    )

    def fail_report_construction(*args, **kwargs):
        raise RuntimeError("Falha simulada na montagem do relatório.")

    monkeypatch.setattr(
        runner_module,
        "ClassificationExperimentReport",
        fail_report_construction,
    )

    with pytest.raises(
        RuntimeError,
        match="Falha simulada na montagem do relatório",
    ):
        run_cancellation_classification_experiment(
            experiment_id=EXPERIMENT_ID,
            dataset=dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            random_seed=42,
            n_jobs=1,
        )

    record = history.get_experiment(EXPERIMENT_ID)

    assert record.status is ExperimentStatus.FAILED
    assert record.error_message is not None
    assert "Falha simulada na montagem do relatório" in record.error_message
    assert record.finished_at is not None

    artifact_directory = artifacts.root / EXPERIMENT_ID

    assert not artifact_directory.exists()


def test_runner_rolls_back_artifact_when_history_finalization_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Uma falha na finalização SQLite deve remover o artefato recém-publicado."""

    dataset = make_delivery_dataset()

    history = ExperimentHistoryStore(
        tmp_path / "history.sqlite3",
    )

    artifacts = ArtifactStore(
        tmp_path / "artifacts",
    )

    original_finish_experiment = history.finish_experiment

    def fail_completed_finalization(result, *args, **kwargs):
        if result.status is ExperimentStatus.COMPLETED:
            raise RuntimeError("Falha simulada na finalização do histórico.")

        return original_finish_experiment(result, *args, **kwargs)

    monkeypatch.setattr(
        history,
        "finish_experiment",
        fail_completed_finalization,
    )

    with pytest.raises(
        RuntimeError,
        match="Falha simulada na finalização do histórico",
    ):
        run_cancellation_classification_experiment(
            experiment_id=FINALIZATION_EXPERIMENT_ID,
            dataset=dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=("dummy_classifier",),
            random_seed=42,
            n_jobs=1,
        )

    record = history.get_experiment(FINALIZATION_EXPERIMENT_ID)

    assert record.status is ExperimentStatus.FAILED
    assert record.error_message is not None
    assert "Falha simulada na finalização do histórico" in record.error_message
    assert record.finished_at is not None

    artifact_directory = artifacts.root / FINALIZATION_EXPERIMENT_ID

    assert not artifact_directory.exists()
