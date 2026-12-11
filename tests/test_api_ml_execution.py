"""Testes do gerenciador de execução de experimentos ML."""

from threading import Event
from time import monotonic

import pytest

from ai_analyst.api.ml_execution import (
    SAFE_FAILURE_MESSAGE,
    ExecutionCapacityError,
    ExecutionClosedError,
    ExecutionStatus,
    ExperimentExecutionManager,
)


def wait_for_terminal_status(
    manager: ExperimentExecutionManager,
    experiment_id: str,
    timeout: float = 5.0,
):
    """Aguarda a conclusão ou falha de uma execução assíncrona."""
    deadline = monotonic() + timeout

    while monotonic() < deadline:
        record = manager.get(experiment_id)

        if record is not None and record.status in {
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
        }:
            return record

        Event().wait(0.01)

    pytest.fail(
        f"A execução {experiment_id!r} não atingiu um estado terminal "
        f"em {timeout:.1f} segundos."
    )


def test_submit_completes_execution_and_records_metadata(monkeypatch):
    """Uma tarefa aceita deve terminar e preservar seus metadados."""
    executed = Event()

    def fake_runner(*args, **kwargs):
        executed.set()

    monkeypatch.setattr(
        ExperimentExecutionManager,
        "_execute_runner",
        staticmethod(fake_runner),
    )

    manager = ExperimentExecutionManager()

    try:
        submitted = manager.submit(
            experiment_type="cancellation_classification",
            random_seed=42,
        )

        assert submitted.experiment_id
        assert submitted.experiment_type == "cancellation_classification"
        assert submitted.random_seed == 42
        assert submitted.status in {
            ExecutionStatus.QUEUED,
            ExecutionStatus.RUNNING,
            ExecutionStatus.COMPLETED,
        }

        completed = wait_for_terminal_status(manager, submitted.experiment_id)

        assert executed.is_set()
        assert completed.status == ExecutionStatus.COMPLETED
        assert completed.error_message is None

        stored = manager.get(submitted.experiment_id)
        assert stored == completed

    finally:
        manager.shutdown(wait=True)


def test_execution_queue_rejects_tasks_above_capacity(monkeypatch):
    """O gerenciador deve aplicar o limite de execução e de fila."""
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

    manager = ExperimentExecutionManager(
        max_workers=1,
        max_queued=1,
    )

    try:
        running = manager.submit(
            experiment_type="cancellation_classification",
            random_seed=42,
        )

        assert started.wait(timeout=3), "A primeira execução não foi iniciada."

        queued = manager.submit(
            experiment_type="delivery_duration_regression",
            random_seed=42,
        )

        assert queued.status == ExecutionStatus.QUEUED

        with pytest.raises(ExecutionCapacityError):
            manager.submit(
                experiment_type="preparation_time_regression",
                random_seed=42,
            )

    finally:
        release.set()
        manager.shutdown(wait=True)

    assert wait_for_terminal_status(manager, running.experiment_id).status == (
        ExecutionStatus.COMPLETED
    )
    assert wait_for_terminal_status(manager, queued.experiment_id).status == (
        ExecutionStatus.COMPLETED
    )


def test_failed_execution_returns_sanitized_error(monkeypatch):
    """Falhas internas não devem expor detalhes técnicos ao consumidor."""
    internal_error = "sensitive database connection details"

    def failing_runner(*args, **kwargs):
        raise RuntimeError(internal_error)

    monkeypatch.setattr(
        ExperimentExecutionManager,
        "_execute_runner",
        staticmethod(failing_runner),
    )

    manager = ExperimentExecutionManager()

    try:
        submitted = manager.submit(
            experiment_type="delivery_duration_regression",
            random_seed=42,
        )

        failed = wait_for_terminal_status(manager, submitted.experiment_id)

        assert failed.status == ExecutionStatus.FAILED
        assert failed.error_message == SAFE_FAILURE_MESSAGE
        assert internal_error not in failed.error_message

    finally:
        manager.shutdown(wait=True)


def test_submit_rejects_unsupported_experiment_type():
    """Somente os tipos de experimento explicitamente autorizados são aceitos."""
    manager = ExperimentExecutionManager()

    try:
        with pytest.raises(ValueError):
            manager.submit(
                experiment_type="arbitrary_python_execution",
                random_seed=42,
            )

    finally:
        manager.shutdown(wait=True)


@pytest.mark.parametrize("random_seed", [-1, 2**32, True, "42"])
def test_submit_rejects_invalid_random_seed(random_seed):
    """A semente deve respeitar o intervalo e o tipo definidos pelo serviço."""
    manager = ExperimentExecutionManager()

    try:
        with pytest.raises((TypeError, ValueError)):
            manager.submit(
                experiment_type="cancellation_classification",
                random_seed=random_seed,
            )

    finally:
        manager.shutdown(wait=True)


def test_shutdown_rejects_new_submissions():
    """Após o encerramento, o gerenciador não deve aceitar novas tarefas."""
    manager = ExperimentExecutionManager()
    manager.shutdown(wait=True)

    with pytest.raises(ExecutionClosedError):
        manager.submit(
            experiment_type="cancellation_classification",
            random_seed=42,
        )
