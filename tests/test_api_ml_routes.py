"""Testes HTTP para submissão e acompanhamento de experimentos ML."""

from contextlib import contextmanager
from threading import Event

import pytest
from fastapi.testclient import TestClient

from ai_analyst.api.main import app
from ai_analyst.api.ml_execution import (
    ExperimentExecutionManager,
    get_execution_manager,
)


@contextmanager
def client_with_manager(**manager_kwargs):
    """Cria um cliente HTTP com um gerenciador de execução isolado."""
    manager = ExperimentExecutionManager(**manager_kwargs)

    previous_override = app.dependency_overrides.get(get_execution_manager)
    app.dependency_overrides[get_execution_manager] = lambda: manager

    try:
        with TestClient(app) as client:
            yield client, manager
    finally:
        manager.shutdown(wait=True)

        if previous_override is None:
            app.dependency_overrides.pop(get_execution_manager, None)
        else:
            app.dependency_overrides[get_execution_manager] = previous_override


def test_submit_experiment_returns_accepted_response_and_status_url(monkeypatch):
    """A API deve aceitar a solicitação e disponibilizar seu acompanhamento."""
    executed = Event()

    def fake_runner(*args, **kwargs):
        executed.set()

    monkeypatch.setattr(
        ExperimentExecutionManager,
        "_execute_runner",
        staticmethod(fake_runner),
    )

    with client_with_manager() as (client, _manager):
        response = client.post(
            "/ml/experiments",
            json={
                "experiment_type": "cancellation_classification",
                "random_seed": 42,
            },
        )

        assert response.status_code == 202

        payload = response.json()
        execution = payload["execution"]
        execution_id = execution["experiment_id"]

        assert execution_id
        assert execution["experiment_type"] == "cancellation_classification"
        assert execution["random_seed"] == 42

        assert payload["status_url"] == f"/ml/executions/{execution_id}"
        assert payload["experiment_url"] == f"/ml/experiments/{execution_id}"
        assert response.headers["location"] == payload["status_url"]

        assert executed.wait(timeout=3)

        status_response = client.get(payload["status_url"])

        assert status_response.status_code == 200

        status_payload = status_response.json()

        assert status_payload["experiment_id"] == execution_id
        assert status_payload["experiment_type"] == "cancellation_classification"
        assert status_payload["random_seed"] == 42
        assert status_payload["status"] in {
            "queued",
            "running",
            "completed",
        }


@pytest.mark.parametrize(
    "payload",
    [
        {"experiment_type": "arbitrary_python_execution"},
        {
            "experiment_type": "cancellation_classification",
            "random_seed": -1,
        },
        {
            "experiment_type": "cancellation_classification",
            "random_seed": 2**32,
        },
        {
            "experiment_type": "cancellation_classification",
            "random_seed": "42",
        },
        {
            "experiment_type": "cancellation_classification",
            "random_seed": 42,
            "custom_path": "C:/private/file.db",
        },
    ],
)
def test_submit_rejects_invalid_or_unauthorized_payload(payload):
    """A API deve rejeitar tipos, sementes e campos não autorizados."""
    with client_with_manager() as (client, _manager):
        response = client.post(
            "/ml/experiments",
            json=payload,
        )

    assert response.status_code == 422


def test_get_execution_returns_not_found_for_unknown_identifier():
    """Identificadores inexistentes não devem produzir estados fictícios."""
    with client_with_manager() as (client, _manager):
        response = client.get("/ml/executions/unknown-execution-id")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Execução não encontrada ou não disponível neste processo."
    )


def test_submit_returns_rate_limit_when_execution_capacity_is_exhausted(
    monkeypatch,
):
    """A API deve retornar 429 quando a capacidade da fila estiver esgotada."""
    started = Event()
    release = Event()

    def blocking_runner(*args, **kwargs):
        started.set()
        release.wait(timeout=5)

    monkeypatch.setattr(
        ExperimentExecutionManager,
        "_execute_runner",
        staticmethod(blocking_runner),
    )

    with client_with_manager(
        max_workers=1,
        max_queued=0,
    ) as (client, _manager):
        try:
            first_response = client.post(
                "/ml/experiments",
                json={
                    "experiment_type": "cancellation_classification",
                    "random_seed": 42,
                },
            )

            assert first_response.status_code == 202
            assert started.wait(timeout=3)

            second_response = client.post(
                "/ml/experiments",
                json={
                    "experiment_type": "delivery_duration_regression",
                    "random_seed": 42,
                },
            )

            assert second_response.status_code == 429
            assert second_response.headers["retry-after"] == "5"
            assert "Limite de execuções atingido" in (second_response.json()["detail"])

        finally:
            release.set()


def test_submit_returns_service_unavailable_when_manager_is_closed():
    """A API deve informar indisponibilidade quando o gerenciador foi encerrado."""
    with client_with_manager() as (client, manager):
        manager.shutdown(wait=True)

        response = client.post(
            "/ml/experiments",
            json={
                "experiment_type": "cancellation_classification",
                "random_seed": 42,
            },
        )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "O serviço de execução ML está temporariamente indisponível."
    )
