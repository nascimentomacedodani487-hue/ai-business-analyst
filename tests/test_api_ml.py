import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import ai_analyst.api.ml as ml_api
from ai_analyst.api.ml import get_history_store, router
from ai_analyst.ml.history import (
    ExperimentHistoryStore,
    HistoryError,
)
from ai_analyst.ml.schemas import (
    ExperimentStatus,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    MLTaskType,
    PredictionMoment,
)


def _create_experiment_config(
    experiment_id: str,
    *,
    task_type: MLTaskType = MLTaskType.REGRESSION,
) -> MLExperimentConfig:
    """Cria uma configuração válida para os testes da API."""

    target = (
        "is_canceled" if task_type is MLTaskType.CLASSIFICATION else "prep_time_minutes"
    )

    return MLExperimentConfig(
        experiment_id=experiment_id,
        name=f"Test experiment {experiment_id}",
        task_type=task_type,
        dataset_name="Synthetic Delivery Dataset",
        dataset_fingerprint="a" * 64,
        target=target,
        prediction_moment=PredictionMoment.ORDER_CREATED,
        features=(
            FeatureDefinition(
                name="restaurant_category",
                source="orders.restaurant_category",
                available_at=PredictionMoment.ORDER_CREATED,
            ),
        ),
        algorithm="ridge",
        random_seed=42,
        hyperparameters={
            "alpha": 1.0,
            "nested": {
                "values": [1, 2],
            },
        },
    )


def _seed_experiment(
    history_store: ExperimentHistoryStore,
    experiment_id: str,
    *,
    task_type: MLTaskType = MLTaskType.REGRESSION,
    status: ExperimentStatus = ExperimentStatus.COMPLETED,
    artifact_path: str | None = None,
    error_message: str | None = None,
) -> None:
    """Cria um experimento no histórico temporário."""

    config = _create_experiment_config(
        experiment_id,
        task_type=task_type,
    )

    history_store.create_experiment(config)

    if status is ExperimentStatus.PENDING:
        return

    history_store.start_experiment(experiment_id)

    if status is ExperimentStatus.RUNNING:
        return

    history_store.finish_experiment(
        MLExperimentResult(
            experiment_id=experiment_id,
            status=status,
            metrics={
                "mae": 3.15,
                "rmse": 3.96,
                "r2": 0.57,
            },
            artifact_path=artifact_path,
            error_message=error_message,
        )
    )


@pytest.fixture
def history_store(tmp_path):
    """Cria um histórico ML isolado para cada teste."""

    return ExperimentHistoryStore(tmp_path / "test_ml_history.sqlite3")


@pytest.fixture
def api_app(history_store):
    """Cria uma aplicação independente com o router ML."""

    application = FastAPI()
    application.include_router(router)

    application.dependency_overrides[get_history_store] = lambda: history_store

    yield application

    application.dependency_overrides.clear()


@pytest.fixture
def client(api_app):
    """Disponibiliza um cliente HTTP de teste."""

    with TestClient(api_app) as test_client:
        yield test_client


def test_ml_health_reports_available_resources(
    client,
    monkeypatch,
    tmp_path,
):
    """Retorna disponibilidade quando dataset, histórico e sklearn existem."""

    dataset_path = tmp_path / "delivery.duckdb"
    dataset_path.touch()

    monkeypatch.setattr(
        ml_api,
        "DEFAULT_DB_PATH",
        dataset_path,
    )

    monkeypatch.setattr(
        ml_api,
        "find_spec",
        lambda module_name: object(),
    )

    response = client.get("/ml/health")

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "available"
    assert payload["checks"] == {
        "dataset_file": "available",
        "history_store": "available",
        "ml_dependencies": "available",
    }
    assert payload["experiment_count"] == 0


def test_ml_health_reports_degraded_when_dataset_is_missing(
    client,
    monkeypatch,
    tmp_path,
):
    """Não declara disponibilidade completa sem o dataset principal."""

    monkeypatch.setattr(
        ml_api,
        "DEFAULT_DB_PATH",
        tmp_path / "missing.duckdb",
    )

    monkeypatch.setattr(
        ml_api,
        "find_spec",
        lambda module_name: object(),
    )

    response = client.get("/ml/health")

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "degraded"
    assert payload["checks"]["dataset_file"] == "missing"
    assert payload["checks"]["history_store"] == "available"


def test_ml_health_reports_missing_optional_dependency(
    client,
    monkeypatch,
    tmp_path,
):
    """Identifica a ausência da dependência opcional de Machine Learning."""

    dataset_path = tmp_path / "delivery.duckdb"
    dataset_path.touch()

    monkeypatch.setattr(
        ml_api,
        "DEFAULT_DB_PATH",
        dataset_path,
    )

    monkeypatch.setattr(
        ml_api,
        "find_spec",
        lambda module_name: None,
    )

    response = client.get("/ml/health")

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "degraded"
    assert payload["checks"]["ml_dependencies"] == "missing"


def test_ml_health_hides_history_failure_details(
    client,
    api_app,
    monkeypatch,
    tmp_path,
):
    """Uma falha no histórico não expõe detalhes internos ao cliente."""

    class BrokenHistoryStore:
        def count_experiments(self):
            raise RuntimeError("C:/private/database/internal.sqlite3")

    dataset_path = tmp_path / "delivery.duckdb"
    dataset_path.touch()

    monkeypatch.setattr(
        ml_api,
        "DEFAULT_DB_PATH",
        dataset_path,
    )

    monkeypatch.setattr(
        ml_api,
        "find_spec",
        lambda module_name: object(),
    )

    api_app.dependency_overrides[get_history_store] = lambda: BrokenHistoryStore()

    response = client.get("/ml/health")

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "degraded"
    assert payload["checks"]["history_store"] == "unavailable"
    assert payload["experiment_count"] is None

    assert "private" not in response.text
    assert "internal.sqlite3" not in response.text


def test_list_ml_experiments_returns_empty_history(client):
    """Retorna uma coleção vazia e paginação consistente."""

    response = client.get("/ml/experiments")

    assert response.status_code == 200

    payload = response.json()

    assert payload["items"] == []
    assert payload["pagination"] == {
        "limit": 20,
        "offset": 0,
        "total": 0,
        "has_more": False,
    }
    assert payload["filters"] == {
        "status": None,
        "task_type": None,
    }


def test_list_ml_experiments_supports_pagination(
    client,
    history_store,
):
    """Aplica limite e deslocamento sem perder a contagem total."""

    for index in range(1, 5):
        _seed_experiment(
            history_store,
            f"regression-pagination-{index:03d}",
        )

    response = client.get(
        "/ml/experiments",
        params={
            "limit": 2,
            "offset": 1,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert len(payload["items"]) == 2
    assert payload["pagination"]["limit"] == 2
    assert payload["pagination"]["offset"] == 1
    assert payload["pagination"]["total"] == 4
    assert payload["pagination"]["has_more"] is True


def test_list_ml_experiments_filters_by_status_and_task_type(
    client,
    history_store,
):
    """Combina filtros de estado e tipo de experimento."""

    _seed_experiment(
        history_store,
        "regression-completed-001",
        task_type=MLTaskType.REGRESSION,
        status=ExperimentStatus.COMPLETED,
    )

    _seed_experiment(
        history_store,
        "regression-pending-001",
        task_type=MLTaskType.REGRESSION,
        status=ExperimentStatus.PENDING,
    )

    _seed_experiment(
        history_store,
        "classification-completed-001",
        task_type=MLTaskType.CLASSIFICATION,
        status=ExperimentStatus.COMPLETED,
    )

    response = client.get(
        "/ml/experiments",
        params={
            "status": "completed",
            "task_type": "regression",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert len(payload["items"]) == 1
    assert payload["pagination"]["total"] == 1

    experiment = payload["items"][0]

    assert experiment["experiment_id"] == "regression-completed-001"
    assert experiment["status"] == "completed"
    assert experiment["task_type"] == "regression"

    assert payload["filters"] == {
        "status": "completed",
        "task_type": "regression",
    }


def test_list_ml_experiments_rejects_invalid_status(client):
    """Rejeita estados não registrados no contrato do módulo."""

    response = client.get(
        "/ml/experiments",
        params={"status": "unknown"},
    )

    assert response.status_code == 422


def test_list_ml_experiments_rejects_invalid_task_type(client):
    """Rejeita tipos de tarefa não suportados."""

    response = client.get(
        "/ml/experiments",
        params={"task_type": "clustering"},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 101},
        {"offset": -1},
    ],
)
def test_list_ml_experiments_rejects_invalid_pagination(
    client,
    params,
):
    """Impede limites e deslocamentos fora do intervalo permitido."""

    response = client.get(
        "/ml/experiments",
        params=params,
    )

    assert response.status_code == 422


def test_get_ml_experiment_returns_completed_experiment(
    client,
    history_store,
):
    """Recupera configuração, métricas e metadados públicos."""

    _seed_experiment(
        history_store,
        "preparation-completed-001",
        artifact_path="C:/private/models/model.joblib",
    )

    response = client.get("/ml/experiments/preparation-completed-001")

    assert response.status_code == 200

    payload = response.json()

    assert payload["experiment_id"] == "preparation-completed-001"
    assert payload["status"] == "completed"
    assert payload["task_type"] == "regression"

    assert payload["dataset"]["name"] == "Synthetic Delivery Dataset"
    assert payload["dataset"]["fingerprint"] == "a" * 64

    assert payload["target"] == "prep_time_minutes"
    assert payload["algorithm"] == "ridge"
    assert payload["random_seed"] == 42

    assert payload["metrics"] == {
        "mae": 3.15,
        "rmse": 3.96,
        "r2": 0.57,
    }

    assert payload["artifact_registered"] is True
    assert "artifact_path" not in payload

    assert payload["hyperparameters"] == {
        "alpha": 1.0,
        "nested": {
            "values": [1, 2],
        },
    }

    assert payload["is_terminal"] is True
    assert payload["started_at"] is not None
    assert payload["finished_at"] is not None

    assert "C:/private/models" not in response.text


def test_get_ml_experiment_sanitizes_internal_error(
    client,
    history_store,
):
    """Não expõe mensagens internas de exceções armazenadas no histórico."""

    _seed_experiment(
        history_store,
        "preparation-failed-001",
        status=ExperimentStatus.FAILED,
        error_message="Internal error at C:/private/models/secret.joblib",
    )

    response = client.get("/ml/experiments/preparation-failed-001")

    assert response.status_code == 200

    payload = response.json()

    assert payload["status"] == "failed"
    assert payload["error"] == (
        "A execução não foi concluída. Detalhes internos foram omitidos por segurança."
    )

    assert "private" not in response.text
    assert "secret.joblib" not in response.text


def test_get_ml_experiment_returns_not_found(client):
    """Retorna 404 para identificadores inexistentes."""

    response = client.get("/ml/experiments/nonexistent-experiment-001")

    assert response.status_code == 404
    assert response.json()["detail"] == "Experimento não encontrado."


def test_list_ml_experiments_hides_history_errors(
    client,
    history_store,
    monkeypatch,
):
    """Não expõe caminhos ou mensagens internas do SQLite."""

    def fail_listing(**kwargs):
        raise HistoryError("Database failure at C:/private/history.sqlite3")

    monkeypatch.setattr(
        history_store,
        "list_experiments",
        fail_listing,
    )

    response = client.get("/ml/experiments")

    assert response.status_code == 500

    payload = response.json()

    assert payload["detail"] == (
        "Não foi possível consultar o histórico de experimentos."
    )

    assert "private" not in response.text
    assert "history.sqlite3" not in response.text
