"""Testes de persistência de explicabilidade no histórico SQLite de ML."""

import json
import sqlite3
from datetime import datetime, timezone

import pytest

from ai_analyst.ml.explainability import (
    ExplainabilityProvenance,
    ExplanationEvidence,
    MLExplainabilityReport,
    ModelSelectionExplanation,
    SelectionDirection,
)
from ai_analyst.ml.history import (
    HISTORY_SCHEMA_VERSION,
    ExperimentHistoryStore,
    ExperimentNotFoundError,
    ExperimentStateError,
    HistoryIntegrityError,
    HistorySchemaError,
    _config_to_dict,
)
from ai_analyst.ml.schemas import (
    ExperimentStatus,
    FeatureAvailabilityMode,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    MLTaskType,
    PredictionMoment,
)

FINGERPRINT = "a" * 64


# ---------------------------------------------------------------------------
# Dados auxiliares
# ---------------------------------------------------------------------------


def make_config(
    experiment_id: str = "experiment-001",
    *,
    task_type: MLTaskType = MLTaskType.CLASSIFICATION,
) -> MLExperimentConfig:
    """Cria uma configuração reproduzível de experimento."""

    target = (
        "is_canceled" if task_type is MLTaskType.CLASSIFICATION else "delivery_minutes"
    )

    return MLExperimentConfig(
        experiment_id=experiment_id,
        name=f"Experimento {experiment_id}",
        task_type=task_type,
        dataset_name="Synthetic Delivery Dataset",
        dataset_fingerprint=FINGERPRINT,
        target=target,
        prediction_moment=PredictionMoment.ORDER_CREATED,
        features=(
            FeatureDefinition(
                name="items_total",
                source="orders.items_total",
                available_at=PredictionMoment.ORDER_CREATED,
            ),
            FeatureDefinition(
                name="city",
                source="orders.city",
                available_at=PredictionMoment.ORDER_CREATED,
                availability_mode=FeatureAvailabilityMode.OPERATIONAL,
            ),
        ),
        algorithm="logistic_regression",
        random_seed=42,
        generator_version="synthetic-delivery-v1",
        code_version="test-code-v1",
        hyperparameters={
            "C": 1.0,
            "max_iter": 500,
        },
        allow_retrospective_features=False,
        dataset_version="v2",
        model_version="1.0.0",
        parent_experiment_id=None,
    )


def make_result(
    experiment_id: str = "experiment-001",
    *,
    status: ExperimentStatus = ExperimentStatus.COMPLETED,
    metrics: dict | None = None,
) -> MLExperimentResult:
    """Cria um resultado experimental válido."""

    return MLExperimentResult(
        experiment_id=experiment_id,
        status=status,
        metrics=(
            {
                "average_precision": 0.85,
                "roc_auc": 0.91,
                "brier_score": 0.09,
            }
            if metrics is None
            else metrics
        ),
        artifact_path=f"data/ml/artifacts/{experiment_id}",
        error_message=("Falha simulada" if status is ExperimentStatus.FAILED else None),
    )


def make_selection(
    *,
    selected_model: str = "logistic_regression",
    selected_score: float = 0.85,
) -> ModelSelectionExplanation:
    """Cria uma explicação de seleção de modelos."""

    return ModelSelectionExplanation(
        selected_model=selected_model,
        metric_name="average_precision",
        direction=SelectionDirection.MAXIMIZE,
        selection_rule="Maior Average Precision média nas janelas de validação.",
        selected_score=selected_score,
        rationale="O modelo apresentou o melhor desempenho médio.",
    )


def make_evidence(
    *,
    evidence_id: str = "evidence-001",
    value: float = 0.85,
) -> ExplanationEvidence:
    """Cria uma evidência quantitativa."""

    return ExplanationEvidence(
        evidence_id=evidence_id,
        metric_name="average_precision",
        value=value,
        description="Average Precision agregada nas janelas de validação.",
        source="classification_runner",
        split="validation",
        sample_count=1000,
    )


def make_report(
    experiment_id: str = "experiment-001",
    *,
    task_type: MLTaskType = MLTaskType.CLASSIFICATION,
    dataset_fingerprint: str = FINGERPRINT,
    summary: str = "O modelo apresentou bom desempenho nas janelas de validação.",
    selected_score: float = 0.85,
) -> MLExplainabilityReport:
    """Cria um relatório de explicabilidade compatível com um experimento."""

    return MLExplainabilityReport(
        experiment_id=experiment_id,
        task_type=task_type,
        summary=summary,
        selection=make_selection(selected_score=selected_score),
        evidence=(make_evidence(value=selected_score),),
        provenance=ExplainabilityProvenance(
            experiment_id=experiment_id,
            dataset_fingerprint=dataset_fingerprint,
        ),
    )


def create_running_experiment(
    store: ExperimentHistoryStore,
    config: MLExperimentConfig | None = None,
) -> MLExperimentConfig:
    """Cria um experimento e o inicia."""

    normalized_config = config or make_config()

    store.create_experiment(normalized_config)
    store.start_experiment(normalized_config.experiment_id)

    return normalized_config


def create_completed_experiment(
    store: ExperimentHistoryStore,
    config: MLExperimentConfig | None = None,
) -> MLExperimentConfig:
    """Cria e finaliza um experimento."""

    normalized_config = config or make_config()

    create_running_experiment(
        store,
        normalized_config,
    )

    store.finish_experiment(make_result(normalized_config.experiment_id))

    return normalized_config


def create_v1_database(
    path,
    entries: tuple[
        tuple[MLExperimentConfig, str, dict],
        ...,
    ],
) -> None:
    """Cria um banco real no formato SQLite v1 para testar migração."""

    connection = sqlite3.connect(path)

    try:
        connection.execute(
            """
            CREATE TABLE experiments (
                experiment_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                task_type TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                dataset_fingerprint TEXT NOT NULL,
                target TEXT NOT NULL,
                prediction_moment TEXT NOT NULL,
                algorithm TEXT NOT NULL,
                config_json TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK (
                        status IN (
                            'pending',
                            'running',
                            'completed',
                            'failed',
                            'cancelled'
                        )
                    ),
                metrics_json TEXT NOT NULL DEFAULT '{}',
                artifact_path TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX idx_experiments_created_at
            ON experiments(created_at DESC)
            """
        )

        connection.execute(
            """
            CREATE INDEX idx_experiments_status
            ON experiments(status)
            """
        )

        connection.execute(
            """
            CREATE INDEX idx_experiments_task_type
            ON experiments(task_type)
            """
        )

        timestamp = datetime.now(timezone.utc).isoformat()

        for config, status, metrics in entries:
            config_json = json.dumps(
                _config_to_dict(config),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )

            started_at = timestamp if status != ExperimentStatus.PENDING.value else None

            finished_at = (
                timestamp
                if status
                in {
                    ExperimentStatus.COMPLETED.value,
                    ExperimentStatus.FAILED.value,
                    ExperimentStatus.CANCELLED.value,
                }
                else None
            )

            connection.execute(
                """
                INSERT INTO experiments (
                    experiment_id,
                    name,
                    task_type,
                    dataset_name,
                    dataset_fingerprint,
                    target,
                    prediction_moment,
                    algorithm,
                    config_json,
                    status,
                    metrics_json,
                    artifact_path,
                    error_message,
                    created_at,
                    updated_at,
                    started_at,
                    finished_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    config.experiment_id,
                    config.name,
                    config.task_type.value,
                    config.dataset_name,
                    config.dataset_fingerprint,
                    config.target,
                    config.prediction_moment.value,
                    config.algorithm,
                    config_json,
                    status,
                    json.dumps(metrics, sort_keys=True),
                    None,
                    None,
                    timestamp,
                    timestamp,
                    started_at,
                    finished_at,
                ),
            )

        connection.execute("PRAGMA user_version = 1")
        connection.commit()

    finally:
        connection.close()


# ---------------------------------------------------------------------------
# Inicialização e migração de schema
# ---------------------------------------------------------------------------


def test_new_database_uses_schema_version_two(tmp_path):
    path = tmp_path / "history.sqlite3"

    ExperimentHistoryStore(path)

    connection = sqlite3.connect(path)

    try:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
    finally:
        connection.close()

    assert version == 2
    assert HISTORY_SCHEMA_VERSION == 2


def test_new_database_contains_explainability_column(tmp_path):
    path = tmp_path / "history.sqlite3"

    ExperimentHistoryStore(path)

    connection = sqlite3.connect(path)

    try:
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(experiments)").fetchall()
        }
    finally:
        connection.close()

    assert "explainability_json" in columns
    assert "metrics_json" in columns
    assert "config_json" in columns


def test_new_database_does_not_reuse_metrics_column_for_explainability(
    tmp_path,
):
    path = tmp_path / "history.sqlite3"
    store = ExperimentHistoryStore(path)

    config = make_config()
    record = store.create_experiment(config)

    connection = sqlite3.connect(path)

    try:
        row = connection.execute(
            """
            SELECT metrics_json, explainability_json
            FROM experiments
            WHERE experiment_id = ?
            """,
            (config.experiment_id,),
        ).fetchone()
    finally:
        connection.close()

    assert row == ("{}", "{}")
    assert dict(record.metrics) == {}
    assert record.explainability is None


def test_v1_migration_adds_explainability_column_and_preserves_records(
    tmp_path,
):
    path = tmp_path / "history-v1.sqlite3"

    pending_config = make_config("pending-001")

    completed_config = make_config("completed-001")

    original_metrics = {
        "average_precision": 0.87,
        "roc_auc": 0.92,
    }

    create_v1_database(
        path,
        (
            (
                pending_config,
                ExperimentStatus.PENDING.value,
                {},
            ),
            (
                completed_config,
                ExperimentStatus.COMPLETED.value,
                original_metrics,
            ),
        ),
    )

    store = ExperimentHistoryStore(path)

    pending = store.get_experiment("pending-001")
    completed = store.get_experiment("completed-001")

    assert pending.status is ExperimentStatus.PENDING
    assert completed.status is ExperimentStatus.COMPLETED

    assert pending.explainability is None
    assert completed.explainability is None

    assert pending.config == pending_config
    assert completed.config == completed_config
    assert dict(completed.metrics) == original_metrics

    connection = sqlite3.connect(path)

    try:
        version = connection.execute("PRAGMA user_version").fetchone()[0]

        rows = connection.execute(
            """
            SELECT explainability_json
            FROM experiments
            ORDER BY experiment_id
            """
        ).fetchall()
    finally:
        connection.close()

    assert version == 2
    assert rows == [("{}",), ("{}",)]


def test_v1_migration_preserves_artifact_error_and_timestamps(tmp_path):
    path = tmp_path / "history-v1.sqlite3"
    config = make_config("completed-001")

    create_v1_database(
        path,
        (
            (
                config,
                ExperimentStatus.COMPLETED.value,
                {"average_precision": 0.9},
            ),
        ),
    )

    connection = sqlite3.connect(path)

    try:
        connection.execute(
            """
            UPDATE experiments
            SET
                artifact_path = ?,
                error_message = ?
            WHERE experiment_id = ?
            """,
            (
                "data/ml/artifacts/legacy",
                "Mensagem histórica",
                config.experiment_id,
            ),
        )
        connection.commit()
    finally:
        connection.close()

    record = ExperimentHistoryStore(path).get_experiment(config.experiment_id)

    assert record.artifact_path == "data/ml/artifacts/legacy"
    assert record.error_message == "Mensagem histórica"
    assert record.started_at is not None
    assert record.finished_at is not None
    assert record.explainability is None


def test_v1_migration_is_idempotent_across_reopenings(tmp_path):
    path = tmp_path / "history-v1.sqlite3"
    config = make_config()

    create_v1_database(
        path,
        (
            (
                config,
                ExperimentStatus.PENDING.value,
                {},
            ),
        ),
    )

    first_store = ExperimentHistoryStore(path)
    second_store = ExperimentHistoryStore(path)

    first = first_store.get_experiment(config.experiment_id)
    second = second_store.get_experiment(config.experiment_id)

    assert first.config == second.config
    assert second.explainability is None

    connection = sqlite3.connect(path)

    try:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
    finally:
        connection.close()

    assert version == 2


def test_v1_migration_rejects_incompatible_table_without_updating_version(
    tmp_path,
):
    path = tmp_path / "incompatible-v1.sqlite3"
    connection = sqlite3.connect(path)

    try:
        connection.execute(
            """
            CREATE TABLE experiments (
                experiment_id TEXT PRIMARY KEY,
                name TEXT NOT NULL
            )
            """
        )
        connection.execute("PRAGMA user_version = 1")
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(HistorySchemaError, match="incompatível"):
        ExperimentHistoryStore(path)

    connection = sqlite3.connect(path)

    try:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        columns = {
            row[1]
            for row in connection.execute("PRAGMA table_info(experiments)").fetchall()
        }
    finally:
        connection.close()

    assert version == 1
    assert "explainability_json" not in columns


# ---------------------------------------------------------------------------
# Finalização atômica
# ---------------------------------------------------------------------------


def test_finish_experiment_persists_explainability_atomically(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_running_experiment(store)

    result = make_result(config.experiment_id)
    report = make_report(config.experiment_id)

    record = store.finish_experiment(
        result,
        explainability=report,
    )

    assert record.status is ExperimentStatus.COMPLETED
    assert record.explainability == report
    assert dict(record.metrics) == dict(result.metrics)
    assert record.result.status is ExperimentStatus.COMPLETED


def test_finish_experiment_without_explainability_remains_compatible(
    tmp_path,
):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_running_experiment(store)

    record = store.finish_experiment(make_result(config.experiment_id))

    assert record.status is ExperimentStatus.COMPLETED
    assert record.explainability is None
    assert record.metrics["average_precision"] == 0.85


def test_finish_experiment_rejects_invalid_explainability_type(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_running_experiment(store)

    with pytest.raises(TypeError, match="MLExplainabilityReport"):
        store.finish_experiment(
            make_result(config.experiment_id),
            explainability={},
        )


def test_finish_experiment_rejects_report_for_another_experiment(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_running_experiment(store)

    report = make_report("another-experiment")

    with pytest.raises(ValueError, match="identificador"):
        store.finish_experiment(
            make_result(config.experiment_id),
            explainability=report,
        )

    record = store.get_experiment(config.experiment_id)

    assert record.status is ExperimentStatus.RUNNING
    assert record.explainability is None


def test_finish_experiment_rejects_incompatible_task_type(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_running_experiment(store)

    report = make_report(
        config.experiment_id,
        task_type=MLTaskType.REGRESSION,
    )

    with pytest.raises(ValueError, match="tipo de tarefa"):
        store.finish_experiment(
            make_result(config.experiment_id),
            explainability=report,
        )

    record = store.get_experiment(config.experiment_id)

    assert record.status is ExperimentStatus.RUNNING
    assert record.explainability is None


def test_finish_experiment_rejects_incompatible_dataset_fingerprint(
    tmp_path,
):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_running_experiment(store)

    report = make_report(
        config.experiment_id,
        dataset_fingerprint="c" * 64,
    )

    with pytest.raises(ValueError, match="fingerprint"):
        store.finish_experiment(
            make_result(config.experiment_id),
            explainability=report,
        )

    record = store.get_experiment(config.experiment_id)

    assert record.status is ExperimentStatus.RUNNING
    assert record.explainability is None


# ---------------------------------------------------------------------------
# Salvamento posterior à finalização
# ---------------------------------------------------------------------------


def test_save_explainability_persists_report(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)
    report = make_report(config.experiment_id)

    record = store.save_explainability(
        config.experiment_id,
        report,
    )

    assert record.explainability == report
    assert record.status is ExperimentStatus.COMPLETED


def test_save_explainability_survives_store_reopening(tmp_path):
    path = tmp_path / "history.sqlite3"

    first_store = ExperimentHistoryStore(path)
    config = create_completed_experiment(first_store)

    report = make_report(config.experiment_id)

    first_store.save_explainability(
        config.experiment_id,
        report,
    )

    second_store = ExperimentHistoryStore(path)
    restored = second_store.get_experiment(config.experiment_id)

    assert restored.explainability == report
    assert restored.explainability.to_dict() == report.to_dict()


def test_save_explainability_can_replace_existing_report(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    original = make_report(
        config.experiment_id,
        summary="Primeira explicação.",
    )

    replacement = make_report(
        config.experiment_id,
        summary="Explicação revisada.",
        selected_score=0.91,
    )

    store.save_explainability(config.experiment_id, original)

    record = store.save_explainability(
        config.experiment_id,
        replacement,
    )

    assert record.explainability == replacement
    assert record.explainability.summary == "Explicação revisada."
    assert record.metrics["average_precision"] == 0.85


@pytest.mark.parametrize(
    "status",
    [
        ExperimentStatus.PENDING,
        ExperimentStatus.RUNNING,
        ExperimentStatus.FAILED,
        ExperimentStatus.CANCELLED,
    ],
)
def test_save_explainability_requires_completed_experiment(
    tmp_path,
    status,
):
    store = ExperimentHistoryStore(tmp_path / f"history-{status.value}.sqlite3")
    config = make_config(f"experiment-{status.value}")

    if status is ExperimentStatus.PENDING:
        store.create_experiment(config)

    elif status is ExperimentStatus.RUNNING:
        create_running_experiment(store, config)

    else:
        create_running_experiment(store, config)

        store.finish_experiment(
            make_result(
                config.experiment_id,
                status=status,
            )
        )

    with pytest.raises(ExperimentStateError, match="COMPLETED"):
        store.save_explainability(
            config.experiment_id,
            make_report(config.experiment_id),
        )


def test_save_explainability_rejects_missing_experiment(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")

    with pytest.raises(ExperimentNotFoundError):
        store.save_explainability(
            "missing-experiment",
            make_report("missing-experiment"),
        )


def test_save_explainability_rejects_wrong_report_type(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")

    with pytest.raises(TypeError, match="MLExplainabilityReport"):
        store.save_explainability(
            "experiment-001",
            {},
        )


def test_save_explainability_rejects_mismatched_report_identifier(
    tmp_path,
):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    report = make_report("another-experiment")

    with pytest.raises(ValueError, match="identificador"):
        store.save_explainability(
            config.experiment_id,
            report,
        )


def test_save_explainability_rejects_mismatched_task_type(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    report = make_report(
        config.experiment_id,
        task_type=MLTaskType.REGRESSION,
    )

    with pytest.raises(ValueError, match="tipo de tarefa"):
        store.save_explainability(
            config.experiment_id,
            report,
        )

    assert store.get_experiment(config.experiment_id).explainability is None


def test_save_explainability_rejects_mismatched_fingerprint(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    report = make_report(
        config.experiment_id,
        dataset_fingerprint="d" * 64,
    )

    with pytest.raises(ValueError, match="fingerprint"):
        store.save_explainability(
            config.experiment_id,
            report,
        )

    assert store.get_experiment(config.experiment_id).explainability is None


def test_save_explainability_does_not_change_result_metrics(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    before = store.get_experiment(config.experiment_id)

    store.save_explainability(
        config.experiment_id,
        make_report(config.experiment_id),
    )

    after = store.get_experiment(config.experiment_id)

    assert dict(after.metrics) == dict(before.metrics)
    assert after.result == before.result


# ---------------------------------------------------------------------------
# Listagem e recuperação
# ---------------------------------------------------------------------------


def test_list_experiments_includes_explainability(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    report = make_report(config.experiment_id)

    store.save_explainability(
        config.experiment_id,
        report,
    )

    records = store.list_experiments()

    assert len(records) == 1
    assert records[0].explainability == report


def test_empty_explainability_json_is_returned_as_none(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    record = store.get_experiment(config.experiment_id)

    assert record.explainability is None


def test_empty_json_object_is_returned_as_none(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    connection = sqlite3.connect(store.path)

    try:
        connection.execute(
            """
            UPDATE experiments
            SET explainability_json = '{}'
            WHERE experiment_id = ?
            """,
            (config.experiment_id,),
        )
        connection.commit()
    finally:
        connection.close()

    record = store.get_experiment(config.experiment_id)

    assert record.explainability is None


def test_explainability_report_is_immutable_after_retrieval(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    store.save_explainability(
        config.experiment_id,
        make_report(config.experiment_id),
    )

    record = store.get_experiment(config.experiment_id)

    with pytest.raises((AttributeError, TypeError)):
        record.explainability.summary = "Alterado"


# ---------------------------------------------------------------------------
# Integridade da explicabilidade persistida
# ---------------------------------------------------------------------------


def update_explainability_json(
    store: ExperimentHistoryStore,
    experiment_id: str,
    payload: str,
) -> None:
    """Altera diretamente o JSON para testar corrupção controlada."""

    connection = sqlite3.connect(store.path)

    try:
        connection.execute(
            """
            UPDATE experiments
            SET explainability_json = ?
            WHERE experiment_id = ?
            """,
            (payload, experiment_id),
        )
        connection.commit()
    finally:
        connection.close()


def test_history_rejects_invalid_explainability_json(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    update_explainability_json(
        store,
        config.experiment_id,
        "{invalid json",
    )

    with pytest.raises(HistoryIntegrityError, match="JSON inválido"):
        store.get_experiment(config.experiment_id)


def test_history_rejects_explainability_json_that_is_not_an_object(
    tmp_path,
):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    update_explainability_json(
        store,
        config.experiment_id,
        '["invalid"]',
    )

    with pytest.raises(HistoryIntegrityError, match="objeto JSON"):
        store.get_experiment(config.experiment_id)


def test_history_rejects_unknown_explainability_fields(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    update_explainability_json(
        store,
        config.experiment_id,
        json.dumps(
            {
                "schema_version": 1,
                "experiment_id": config.experiment_id,
                "task_type": "classification",
                "summary": "Resumo",
                "unexpected_field": True,
            }
        ),
    )

    with pytest.raises(HistoryIntegrityError, match="inválido"):
        store.get_experiment(config.experiment_id)


def test_history_rejects_duplicate_explainability_json_keys(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    update_explainability_json(
        store,
        config.experiment_id,
        """
        {
            "schema_version": 1,
            "experiment_id": "experiment-001",
            "experiment_id": "another-experiment",
            "task_type": "classification",
            "summary": "Resumo"
        }
        """,
    )

    with pytest.raises(HistoryIntegrityError, match="JSON inválido"):
        store.get_experiment(config.experiment_id)


def test_history_rejects_non_finite_explainability_values(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    update_explainability_json(
        store,
        config.experiment_id,
        """
        {
            "schema_version": 1,
            "experiment_id": "experiment-001",
            "task_type": "classification",
            "summary": "Resumo",
            "diagnostics": [
                {
                    "diagnostic_id": "diagnostic-001",
                    "category": "residuals",
                    "summary": "Análise de resíduos",
                    "metrics": {
                        "mae": NaN
                    }
                }
            ]
        }
        """,
    )

    with pytest.raises(HistoryIntegrityError, match="JSON inválido"):
        store.get_experiment(config.experiment_id)


def test_history_rejects_report_with_mismatched_experiment_identifier(
    tmp_path,
):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    report = make_report(config.experiment_id).to_dict()
    report["experiment_id"] = "another-experiment"
    report["provenance"]["experiment_id"] = "another-experiment"

    update_explainability_json(
        store,
        config.experiment_id,
        json.dumps(report),
    )

    with pytest.raises(HistoryIntegrityError, match="não corresponde"):
        store.get_experiment(config.experiment_id)


def test_history_rejects_report_with_mismatched_dataset_provenance(
    tmp_path,
):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")
    config = create_completed_experiment(store)

    report = make_report(config.experiment_id).to_dict()
    report["provenance"]["dataset_fingerprint"] = "e" * 64

    update_explainability_json(
        store,
        config.experiment_id,
        json.dumps(report),
    )

    with pytest.raises(HistoryIntegrityError, match="não corresponde"):
        store.get_experiment(config.experiment_id)
