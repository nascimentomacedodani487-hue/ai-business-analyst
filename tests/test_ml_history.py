"""Testes do histórico persistente de experimentos de Machine Learning."""

import json
import sqlite3
from dataclasses import FrozenInstanceError
from datetime import datetime

import numpy as np
import pytest

from ai_analyst.ml.history import (
    DEFAULT_HISTORY_PATH,
    DEFAULT_LIST_LIMIT,
    HISTORY_SCHEMA_VERSION,
    MAX_LIST_LIMIT,
    ExperimentAlreadyExistsError,
    ExperimentHistoryRecord,
    ExperimentHistoryStore,
    ExperimentNotFoundError,
    ExperimentStateError,
    HistoryIntegrityError,
    HistorySchemaError,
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
    algorithm: str = "logistic_regression",
) -> MLExperimentConfig:
    """Cria uma configuração reproduzível de experimento."""

    return MLExperimentConfig(
        experiment_id=experiment_id,
        name=f"Experimento {experiment_id}",
        task_type=task_type,
        dataset_name="Synthetic Delivery Dataset",
        dataset_fingerprint=FINGERPRINT,
        target=(
            "is_canceled"
            if task_type is MLTaskType.CLASSIFICATION
            else "delivery_minutes"
        ),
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
        algorithm=algorithm,
        random_seed=42,
        generator_version="synthetic-delivery-v1",
        code_version="test-code-v1",
        hyperparameters={
            "C": 1.0,
            "max_iter": 500,
        },
    )


def make_result(
    experiment_id: str = "experiment-001",
    *,
    status: ExperimentStatus = ExperimentStatus.COMPLETED,
    metrics: dict | None = None,
) -> MLExperimentResult:
    """Cria um resultado de experimento válido."""

    default_metrics = {
        "average_precision": 0.80,
        "roc_auc": 0.90,
        "brier_score": 0.10,
    }

    return MLExperimentResult(
        experiment_id=experiment_id,
        status=status,
        metrics=default_metrics if metrics is None else metrics,
        artifact_path="data/ml/artifacts/experiment-001",
        error_message=(
            "Erro simulado durante o treinamento"
            if status is ExperimentStatus.FAILED
            else None
        ),
    )


def create_running_experiment(
    store: ExperimentHistoryStore,
    config: MLExperimentConfig | None = None,
) -> MLExperimentConfig:
    """Cria um experimento e o transiciona para RUNNING."""

    normalized_config = config or make_config()

    store.create_experiment(normalized_config)
    store.start_experiment(normalized_config.experiment_id)

    return normalized_config


def update_database(
    store: ExperimentHistoryStore,
    query: str,
    parameters: tuple = (),
) -> None:
    """Executa uma alteração controlada no SQLite para testar integridade."""

    connection = sqlite3.connect(store.path)

    try:
        connection.execute(query, parameters)
        connection.commit()
    finally:
        connection.close()


@pytest.fixture
def history_store(tmp_path):
    """Histórico SQLite isolado em diretório temporário."""

    return ExperimentHistoryStore(tmp_path / "history.sqlite3")


@pytest.fixture
def running_experiment(history_store):
    """Experimento iniciado e pronto para receber um resultado."""

    return create_running_experiment(history_store)


# ---------------------------------------------------------------------------
# Construção do repositório
# ---------------------------------------------------------------------------


def test_store_creates_database_file(tmp_path):
    path = tmp_path / "history.sqlite3"

    ExperimentHistoryStore(path)

    assert path.is_file()


def test_store_uses_default_history_path():
    store = ExperimentHistoryStore()

    assert store.path == DEFAULT_HISTORY_PATH.resolve()


def test_store_exposes_absolute_path(tmp_path):
    store = ExperimentHistoryStore(tmp_path / "history.sqlite3")

    assert store.path.is_absolute()


def test_store_exposes_path_property(tmp_path):
    path = tmp_path / "history.sqlite3"
    store = ExperimentHistoryStore(path)

    assert store.path == path.resolve()


@pytest.mark.parametrize(
    "invalid_path",
    [
        [],
        {},
        123,
    ],
)
def test_store_rejects_invalid_path_type(invalid_path):
    with pytest.raises(TypeError, match="path"):
        ExperimentHistoryStore(invalid_path)


def test_store_rejects_empty_path():
    with pytest.raises(ValueError, match="path"):
        ExperimentHistoryStore(" ")


@pytest.mark.parametrize(
    "invalid_timeout",
    [
        0,
        -1,
        np.nan,
        np.inf,
        True,
        "10",
    ],
)
def test_store_rejects_invalid_timeout(invalid_timeout):
    with pytest.raises(ValueError, match="timeout"):
        ExperimentHistoryStore(
            "history.sqlite3",
            timeout=invalid_timeout,
        )


def test_store_accepts_positive_timeout(tmp_path):
    store = ExperimentHistoryStore(
        tmp_path / "history.sqlite3",
        timeout=5.0,
    )

    assert store.path.is_file()


def test_store_initializes_expected_schema_version(tmp_path):
    path = tmp_path / "history.sqlite3"

    ExperimentHistoryStore(path)

    connection = sqlite3.connect(path)

    try:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
    finally:
        connection.close()

    assert version == HISTORY_SCHEMA_VERSION


def test_store_rejects_future_schema_version(tmp_path):
    path = tmp_path / "history.sqlite3"

    connection = sqlite3.connect(path)

    try:
        connection.execute("PRAGMA user_version = 999")
        connection.commit()
    finally:
        connection.close()

    with pytest.raises(HistorySchemaError, match="mais recente"):
        ExperimentHistoryStore(path)


def test_store_reuses_existing_database(tmp_path):
    path = tmp_path / "history.sqlite3"

    first = ExperimentHistoryStore(path)
    first.create_experiment(make_config())

    second = ExperimentHistoryStore(path)

    assert second.count_experiments() == 1


# ---------------------------------------------------------------------------
# Criação de experimentos
# ---------------------------------------------------------------------------


def test_create_experiment_starts_with_pending_status(history_store):
    record = history_store.create_experiment(make_config())

    assert record.status is ExperimentStatus.PENDING


def test_create_experiment_preserves_configuration(history_store):
    config = make_config()

    record = history_store.create_experiment(config)

    assert record.config == config


def test_create_experiment_persists_feature_definitions(history_store):
    config = make_config()

    record = history_store.create_experiment(config)

    assert record.config.features == config.features
    assert record.config.features[0].name == "items_total"
    assert record.config.features[1].name == "city"


def test_create_experiment_preserves_hyperparameters(history_store):
    config = make_config()

    record = history_store.create_experiment(config)

    assert dict(record.config.hyperparameters) == {
        "C": 1.0,
        "max_iter": 500,
    }


def test_create_experiment_preserves_dataset_fingerprint(history_store):
    record = history_store.create_experiment(make_config())

    assert record.config.dataset_fingerprint == FINGERPRINT


def test_create_experiment_preserves_reproducibility_metadata(history_store):
    config = make_config()

    record = history_store.create_experiment(config)

    assert record.config.random_seed == 42
    assert record.config.generator_version == "synthetic-delivery-v1"
    assert record.config.code_version == "test-code-v1"


def test_create_experiment_records_timezone_aware_timestamps(history_store):
    record = history_store.create_experiment(make_config())

    created = datetime.fromisoformat(record.created_at)
    updated = datetime.fromisoformat(record.updated_at)

    assert created.tzinfo is not None
    assert updated.tzinfo is not None
    assert record.started_at is None
    assert record.finished_at is None


def test_create_experiment_initializes_empty_metrics(history_store):
    record = history_store.create_experiment(make_config())

    assert dict(record.metrics) == {}


def test_create_experiment_rejects_duplicate_identifier(history_store):
    config = make_config()

    history_store.create_experiment(config)

    with pytest.raises(ExperimentAlreadyExistsError):
        history_store.create_experiment(config)


def test_create_experiment_rejects_invalid_config(history_store):
    with pytest.raises(TypeError, match="MLExperimentConfig"):
        history_store.create_experiment({})


def test_create_experiment_supports_different_task_types(history_store):
    classification = make_config("classification-001")

    regression = make_config(
        "regression-001",
        task_type=MLTaskType.REGRESSION,
        algorithm="random_forest",
    )

    forecasting = make_config(
        "forecasting-001",
        task_type=MLTaskType.FORECASTING,
        algorithm="poisson",
    )

    history_store.create_experiment(classification)
    history_store.create_experiment(regression)
    history_store.create_experiment(forecasting)

    assert history_store.count_experiments() == 3


# ---------------------------------------------------------------------------
# Contrato ExperimentHistoryRecord
# ---------------------------------------------------------------------------


def test_history_record_exposes_result(running_experiment, history_store):
    result = make_result(running_experiment.experiment_id)

    record = history_store.finish_experiment(result)

    assert isinstance(record, ExperimentHistoryRecord)
    assert isinstance(record.result, MLExperimentResult)
    assert record.result.status is ExperimentStatus.COMPLETED


@pytest.mark.parametrize(
    "status",
    [
        ExperimentStatus.PENDING,
        ExperimentStatus.RUNNING,
    ],
)
def test_history_record_identifies_non_terminal_statuses(status):
    record = ExperimentHistoryRecord(
        config=make_config(),
        status=status,
        metrics={},
        artifact_path=None,
        error_message=None,
        created_at="2026-11-22T12:00:00+00:00",
        updated_at="2026-11-22T12:00:00+00:00",
    )

    assert record.is_terminal is False


def test_history_record_is_immutable(history_store):
    record = history_store.create_experiment(make_config())

    with pytest.raises(FrozenInstanceError):
        record.status = ExperimentStatus.RUNNING


def test_history_record_rejects_mutation_of_metrics(history_store):
    config = create_running_experiment(history_store)

    record = history_store.finish_experiment(make_result(config.experiment_id))

    with pytest.raises(TypeError):
        record.metrics["average_precision"] = 1.0


def test_history_record_rejects_finished_without_started_timestamp():
    with pytest.raises(ValueError, match="finished_at"):
        ExperimentHistoryRecord(
            config=make_config(),
            status=ExperimentStatus.COMPLETED,
            metrics={},
            artifact_path=None,
            error_message=None,
            created_at="2026-11-22T12:00:00+00:00",
            updated_at="2026-11-22T12:00:00+00:00",
            finished_at="2026-11-22T12:10:00+00:00",
        )


# ---------------------------------------------------------------------------
# Transição para RUNNING
# ---------------------------------------------------------------------------


def test_start_experiment_transitions_pending_to_running(history_store):
    history_store.create_experiment(make_config())

    record = history_store.start_experiment("experiment-001")

    assert record.status is ExperimentStatus.RUNNING


def test_start_experiment_records_started_timestamp(history_store):
    history_store.create_experiment(make_config())

    record = history_store.start_experiment("experiment-001")

    assert record.started_at is not None

    timestamp = datetime.fromisoformat(record.started_at)

    assert timestamp.tzinfo is not None


def test_start_experiment_updates_updated_timestamp(history_store):
    created = history_store.create_experiment(make_config())

    started = history_store.start_experiment("experiment-001")

    assert started.updated_at >= created.updated_at


def test_start_experiment_rejects_missing_identifier(history_store):
    with pytest.raises(ExperimentNotFoundError):
        history_store.start_experiment("missing-experiment")


def test_start_experiment_rejects_invalid_transition(history_store):
    history_store.create_experiment(make_config())
    history_store.start_experiment("experiment-001")

    with pytest.raises(
        ExperimentStateError,
        match="(?i)não é possível iniciar",
    ):
        history_store.start_experiment("experiment-001")


def test_start_experiment_rejects_empty_identifier(history_store):
    with pytest.raises(ValueError, match="experiment_id"):
        history_store.start_experiment(" ")


# ---------------------------------------------------------------------------
# Finalização de experimentos
# ---------------------------------------------------------------------------


def test_finish_experiment_transitions_running_to_completed(
    running_experiment,
    history_store,
):
    result = make_result(running_experiment.experiment_id)

    record = history_store.finish_experiment(result)

    assert record.status is ExperimentStatus.COMPLETED


def test_finish_experiment_persists_metrics(
    running_experiment,
    history_store,
):
    result = make_result(
        running_experiment.experiment_id,
        metrics={
            "average_precision": 0.85,
            "roc_auc": 0.92,
            "brier_score": 0.08,
        },
    )

    record = history_store.finish_experiment(result)

    assert dict(record.metrics) == {
        "average_precision": 0.85,
        "roc_auc": 0.92,
        "brier_score": 0.08,
    }


def test_finish_experiment_persists_artifact_path(
    running_experiment,
    history_store,
):
    result = make_result(running_experiment.experiment_id)

    record = history_store.finish_experiment(result)

    assert record.artifact_path == result.artifact_path


def test_finish_experiment_records_finished_timestamp(
    running_experiment,
    history_store,
):
    result = make_result(running_experiment.experiment_id)

    record = history_store.finish_experiment(result)

    assert record.finished_at is not None

    timestamp = datetime.fromisoformat(record.finished_at)

    assert timestamp.tzinfo is not None


def test_finish_experiment_updates_timestamp(
    running_experiment,
    history_store,
):
    started = history_store.get_experiment(running_experiment.experiment_id)

    finished = history_store.finish_experiment(
        make_result(running_experiment.experiment_id)
    )

    assert finished.updated_at >= started.updated_at


@pytest.mark.parametrize(
    "terminal_status",
    [
        ExperimentStatus.FAILED,
        ExperimentStatus.CANCELLED,
    ],
)
def test_finish_experiment_supports_failed_and_cancelled_states(
    history_store,
    terminal_status,
):
    config = create_running_experiment(
        history_store,
        make_config(f"{terminal_status.value}-001"),
    )

    result = make_result(
        config.experiment_id,
        status=terminal_status,
    )

    record = history_store.finish_experiment(result)

    assert record.status is terminal_status
    assert record.is_terminal is True


def test_finish_failed_experiment_preserves_error_message(history_store):
    config = create_running_experiment(
        history_store,
        make_config("failed-error-001"),
    )

    result = make_result(
        config.experiment_id,
        status=ExperimentStatus.FAILED,
    )

    record = history_store.finish_experiment(result)

    assert record.error_message == "Erro simulado durante o treinamento"


def test_finish_experiment_rejects_pending_result(running_experiment, history_store):
    result = MLExperimentResult(
        experiment_id=running_experiment.experiment_id,
        status=ExperimentStatus.PENDING,
    )

    with pytest.raises(ValueError, match="COMPLETED"):
        history_store.finish_experiment(result)


def test_finish_experiment_rejects_running_result(running_experiment, history_store):
    result = MLExperimentResult(
        experiment_id=running_experiment.experiment_id,
        status=ExperimentStatus.RUNNING,
    )

    with pytest.raises(ValueError, match="COMPLETED"):
        history_store.finish_experiment(result)


def test_finish_experiment_rejects_wrong_result_type(history_store):
    with pytest.raises(TypeError, match="MLExperimentResult"):
        history_store.finish_experiment({})


def test_finish_experiment_rejects_missing_experiment(history_store):
    with pytest.raises(ExperimentNotFoundError):
        history_store.finish_experiment(make_result("missing-experiment"))


def test_finish_experiment_rejects_pending_experiment(history_store):
    history_store.create_experiment(make_config())

    with pytest.raises(ExperimentStateError, match="pending"):
        history_store.finish_experiment(make_result())


def test_finish_experiment_rejects_second_finalization(
    running_experiment,
    history_store,
):
    result = make_result(running_experiment.experiment_id)

    history_store.finish_experiment(result)

    with pytest.raises(ExperimentStateError, match="completed"):
        history_store.finish_experiment(result)


# ---------------------------------------------------------------------------
# Consulta individual
# ---------------------------------------------------------------------------


def test_get_experiment_returns_created_record(history_store):
    config = make_config()

    history_store.create_experiment(config)

    record = history_store.get_experiment(config.experiment_id)

    assert record.config == config
    assert record.status is ExperimentStatus.PENDING


def test_get_experiment_raises_when_identifier_does_not_exist(history_store):
    with pytest.raises(ExperimentNotFoundError):
        history_store.get_experiment("unknown-experiment")


def test_get_experiment_rejects_empty_identifier(history_store):
    with pytest.raises(ValueError, match="experiment_id"):
        history_store.get_experiment(" ")


def test_get_experiment_persists_across_store_instances(tmp_path):
    path = tmp_path / "history.sqlite3"

    first_store = ExperimentHistoryStore(path)
    config = make_config()

    first_store.create_experiment(config)

    second_store = ExperimentHistoryStore(path)

    record = second_store.get_experiment(config.experiment_id)

    assert record.config == config
    assert record.status is ExperimentStatus.PENDING


# ---------------------------------------------------------------------------
# Listagem e filtros
# ---------------------------------------------------------------------------


def test_list_experiments_returns_empty_tuple_for_empty_history(history_store):
    records = history_store.list_experiments()

    assert records == ()


def test_list_experiments_returns_all_registered_records(history_store):
    for index in range(3):
        history_store.create_experiment(make_config(f"experiment-{index:03d}"))

    records = history_store.list_experiments()

    assert len(records) == 3
    assert all(isinstance(record, ExperimentHistoryRecord) for record in records)


def test_list_experiments_filters_by_status(history_store):
    history_store.create_experiment(make_config("pending-001"))

    completed_config = create_running_experiment(
        history_store,
        make_config("completed-001"),
    )

    history_store.finish_experiment(make_result(completed_config.experiment_id))

    records = history_store.list_experiments(status=ExperimentStatus.PENDING)

    assert len(records) == 1
    assert records[0].config.experiment_id == "pending-001"


def test_list_experiments_filters_by_task_type(history_store):
    history_store.create_experiment(make_config("classification-001"))

    history_store.create_experiment(
        make_config(
            "regression-001",
            task_type=MLTaskType.REGRESSION,
            algorithm="random_forest",
        )
    )

    records = history_store.list_experiments(task_type=MLTaskType.CLASSIFICATION)

    assert len(records) == 1
    assert records[0].config.task_type is MLTaskType.CLASSIFICATION


def test_list_experiments_accepts_string_filters(history_store):
    history_store.create_experiment(make_config())

    records = history_store.list_experiments(
        status="pending",
        task_type="classification",
    )

    assert len(records) == 1


def test_list_experiments_combines_filters(history_store):
    history_store.create_experiment(make_config("classification-001"))

    regression_config = make_config(
        "regression-001",
        task_type=MLTaskType.REGRESSION,
        algorithm="random_forest",
    )

    history_store.create_experiment(regression_config)

    history_store.start_experiment("classification-001")
    history_store.start_experiment("regression-001")

    history_store.finish_experiment(
        make_result(
            "classification-001",
            status=ExperimentStatus.COMPLETED,
        )
    )

    history_store.finish_experiment(
        make_result(
            "regression-001",
            status=ExperimentStatus.COMPLETED,
        )
    )

    records = history_store.list_experiments(
        status="completed",
        task_type="classification",
    )

    assert len(records) == 1
    assert records[0].config.experiment_id == "classification-001"


def test_list_experiments_supports_limit_and_offset(history_store):
    for index in range(5):
        history_store.create_experiment(make_config(f"experiment-{index:03d}"))

    first_page = history_store.list_experiments(
        limit=2,
        offset=0,
    )

    second_page = history_store.list_experiments(
        limit=2,
        offset=2,
    )

    assert len(first_page) == 2
    assert len(second_page) == 2

    first_ids = {record.config.experiment_id for record in first_page}
    second_ids = {record.config.experiment_id for record in second_page}

    assert first_ids.isdisjoint(second_ids)


def test_list_experiments_uses_default_limit(history_store):
    assert DEFAULT_LIST_LIMIT == 100


def test_list_experiments_rejects_zero_limit(history_store):
    with pytest.raises(ValueError, match="limit"):
        history_store.list_experiments(limit=0)


def test_list_experiments_rejects_limit_above_maximum(history_store):
    with pytest.raises(ValueError, match="limit"):
        history_store.list_experiments(limit=MAX_LIST_LIMIT + 1)


def test_list_experiments_rejects_boolean_limit(history_store):
    with pytest.raises(ValueError, match="limit"):
        history_store.list_experiments(limit=True)


def test_list_experiments_rejects_negative_offset(history_store):
    with pytest.raises(ValueError, match="offset"):
        history_store.list_experiments(offset=-1)


def test_list_experiments_rejects_boolean_offset(history_store):
    with pytest.raises(ValueError, match="offset"):
        history_store.list_experiments(offset=True)


@pytest.mark.parametrize(
    "invalid_status",
    [
        "unknown",
        "",
        "completed-invalid",
    ],
)
def test_list_experiments_rejects_invalid_status_filter(
    history_store,
    invalid_status,
):
    with pytest.raises(ValueError, match="Status inválido"):
        history_store.list_experiments(status=invalid_status)


@pytest.mark.parametrize(
    "invalid_task",
    [
        "clustering",
        "",
        "unknown",
    ],
)
def test_list_experiments_rejects_invalid_task_filter(
    history_store,
    invalid_task,
):
    with pytest.raises(ValueError, match="Tipo de tarefa inválido"):
        history_store.list_experiments(task_type=invalid_task)


# ---------------------------------------------------------------------------
# Contagem
# ---------------------------------------------------------------------------


def test_count_experiments_returns_zero_for_empty_history(history_store):
    assert history_store.count_experiments() == 0


def test_count_experiments_counts_all_records(history_store):
    for index in range(4):
        history_store.create_experiment(make_config(f"experiment-{index:03d}"))

    assert history_store.count_experiments() == 4


def test_count_experiments_filters_by_status(history_store):
    history_store.create_experiment(make_config("pending-001"))

    config = create_running_experiment(
        history_store,
        make_config("completed-001"),
    )

    history_store.finish_experiment(make_result(config.experiment_id))

    assert history_store.count_experiments(status="pending") == 1
    assert history_store.count_experiments(status="completed") == 1
    assert history_store.count_experiments(status="failed") == 0


def test_count_experiments_filters_by_task_type(history_store):
    history_store.create_experiment(make_config("classification-001"))

    history_store.create_experiment(
        make_config(
            "regression-001",
            task_type=MLTaskType.REGRESSION,
            algorithm="random_forest",
        )
    )

    assert history_store.count_experiments(task_type="classification") == 1

    assert history_store.count_experiments(task_type="regression") == 1


def test_count_experiments_combines_filters(history_store):
    history_store.create_experiment(make_config("classification-001"))

    history_store.create_experiment(
        make_config(
            "regression-001",
            task_type=MLTaskType.REGRESSION,
            algorithm="random_forest",
        )
    )

    assert (
        history_store.count_experiments(
            status="pending",
            task_type="classification",
        )
        == 1
    )


def test_count_experiments_rejects_invalid_status(history_store):
    with pytest.raises(ValueError, match="Status inválido"):
        history_store.count_experiments(status="unknown")


def test_count_experiments_rejects_invalid_task_type(history_store):
    with pytest.raises(ValueError, match="Tipo de tarefa inválido"):
        history_store.count_experiments(task_type="unknown")


# ---------------------------------------------------------------------------
# Integridade dos registros persistidos
# ---------------------------------------------------------------------------


def test_store_rejects_invalid_config_json(history_store):
    history_store.create_experiment(make_config())

    update_database(
        history_store,
        """
        UPDATE experiments
        SET config_json = ?
        WHERE experiment_id = ?
        """,
        ("{invalid json", "experiment-001"),
    )

    with pytest.raises(HistoryIntegrityError, match="JSON inválido"):
        history_store.get_experiment("experiment-001")


def test_store_rejects_invalid_metrics_json(history_store):
    history_store.create_experiment(make_config())

    update_database(
        history_store,
        """
        UPDATE experiments
        SET metrics_json = ?
        WHERE experiment_id = ?
        """,
        ("{invalid json", "experiment-001"),
    )

    with pytest.raises(HistoryIntegrityError, match="JSON inválido"):
        history_store.get_experiment("experiment-001")


def test_store_rejects_metrics_json_that_is_not_an_object(history_store):
    history_store.create_experiment(make_config())

    update_database(
        history_store,
        """
        UPDATE experiments
        SET metrics_json = ?
        WHERE experiment_id = ?
        """,
        ('["invalid"]', "experiment-001"),
    )

    with pytest.raises(HistoryIntegrityError, match="objeto JSON"):
        history_store.get_experiment("experiment-001")


def test_store_rejects_config_with_missing_fields(history_store):
    history_store.create_experiment(make_config())

    update_database(
        history_store,
        """
        UPDATE experiments
        SET config_json = ?
        WHERE experiment_id = ?
        """,
        (
            json.dumps({"experiment_id": "experiment-001"}),
            "experiment-001",
        ),
    )

    with pytest.raises(HistoryIntegrityError, match="estrutura"):
        history_store.get_experiment("experiment-001")


def test_store_rejects_config_with_mismatched_identifier(history_store):
    history_store.create_experiment(make_config())

    connection = sqlite3.connect(history_store.path)

    try:
        row = connection.execute(
            """
            SELECT config_json
            FROM experiments
            WHERE experiment_id = ?
            """,
            ("experiment-001",),
        ).fetchone()

        payload = json.loads(row[0])
        payload["experiment_id"] = "another-experiment"

        connection.execute(
            """
            UPDATE experiments
            SET config_json = ?
            WHERE experiment_id = ?
            """,
            (
                json.dumps(payload),
                "experiment-001",
            ),
        )

        connection.commit()
    finally:
        connection.close()

    with pytest.raises(HistoryIntegrityError, match="não corresponde"):
        history_store.get_experiment("experiment-001")
