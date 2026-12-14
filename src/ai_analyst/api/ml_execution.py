"""Agendamento controlado de experimentos do subsistema ML.

A execução ocorre em uma fila limitada, local ao processo da API.

Os runners existentes continuam responsáveis por criar, iniciar e finalizar
os registros persistentes no ExperimentHistoryStore, bem como por publicar
e reverter artefatos no ArtifactStore.

Esta fila não é persistente nem distribuída. Tarefas em andamento ou
aguardando execução não são recuperadas após reinicialização do processo.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from functools import lru_cache
from importlib.util import find_spec
from threading import BoundedSemaphore, Lock
from typing import Literal
from uuid import uuid4

logger = logging.getLogger(__name__)

ExperimentType = Literal[
    "cancellation_classification",
    "delivery_duration_regression",
    "preparation_time_regression",
]

DatasetVersion = Literal["v1", "v2"]

SUPPORTED_EXPERIMENT_TYPES = frozenset(
    {
        "cancellation_classification",
        "delivery_duration_regression",
        "preparation_time_regression",
    }
)

DEFAULT_DATASET_VERSION = "v1"
SUPPORTED_DATASET_VERSIONS = frozenset({"v1", "v2"})

DEFAULT_RANDOM_SEED = 42
MAX_RANDOM_SEED = 2**32 - 1

DEFAULT_MAX_WORKERS = 1
DEFAULT_MAX_QUEUED = 2
DEFAULT_MAX_RECORDS = 500
DEFAULT_LIST_LIMIT = 50
MAX_LIST_LIMIT = 100

SAFE_FAILURE_MESSAGE = (
    "Não foi possível concluir a execução. "
    "Consulte os logs internos para obter detalhes."
)


class ExecutionError(RuntimeError):
    """Erro geral do serviço de execução de experimentos."""


class ExecutionCapacityError(ExecutionError):
    """Indica que a capacidade da fila foi atingida."""


class ExecutionClosedError(ExecutionError):
    """Indica que o serviço de execução foi encerrado."""


class ExecutionNotFoundError(ExecutionError):
    """Indica que uma execução não está presente no registro local."""


class ExecutionStatus(StrEnum):
    """Estados transitórios e finais do agendamento local."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


_TERMINAL_STATUSES = frozenset(
    {
        ExecutionStatus.COMPLETED,
        ExecutionStatus.FAILED,
    }
)


@dataclass(frozen=True, slots=True)
class ExperimentExecutionRecord:
    """Representação segura do estado de um experimento agendado."""

    experiment_id: str
    experiment_type: str
    status: ExecutionStatus
    random_seed: int
    created_at: str
    updated_at: str
    error_message: str | None = None
    dataset_version: str = DEFAULT_DATASET_VERSION

    def to_dict(self) -> dict[str, str | int | None]:
        """Converte o registro para uma estrutura compatível com JSON."""

        return {
            "experiment_id": self.experiment_id,
            "experiment_type": self.experiment_type,
            "status": self.status.value,
            "random_seed": self.random_seed,
            "dataset_version": self.dataset_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "error": self.error_message,
        }


def _utc_now() -> str:
    """Retorna um timestamp ISO 8601 em UTC."""

    return datetime.now(timezone.utc).isoformat()


def _validate_experiment_type(value: str) -> str:
    """Valida o identificador público do tipo de experimento."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("'experiment_type' deve ser um texto não vazio.")

    normalized = value.strip()

    if normalized not in SUPPORTED_EXPERIMENT_TYPES:
        allowed = ", ".join(sorted(SUPPORTED_EXPERIMENT_TYPES))
        raise ValueError(
            f"Tipo de experimento não suportado. Valores permitidos: {allowed}."
        )

    return normalized


def _validate_dataset_version(value: str) -> str:
    """Valida a versão do dataset sem aceitar caminhos ou aliases."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("'dataset_version' deve ser um texto não vazio.")

    normalized = value.strip()

    if normalized not in SUPPORTED_DATASET_VERSIONS:
        allowed = ", ".join(sorted(SUPPORTED_DATASET_VERSIONS))
        raise ValueError(
            f"Versão de dataset não suportada. Valores permitidos: {allowed}."
        )

    return normalized


def _validate_random_seed(value: int) -> int:
    """Valida uma semente inteira dentro do intervalo aceito pelos runners."""

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= MAX_RANDOM_SEED
    ):
        raise ValueError(
            f"'random_seed' deve ser um inteiro entre 0 e {MAX_RANDOM_SEED}."
        )

    return value


class ExperimentExecutionManager:
    """Gerencia uma fila limitada de execuções locais de experimentos ML.

    Args:
        max_workers: Quantidade máxima de experimentos simultâneos.
        max_queued: Quantidade máxima de tarefas aguardando, além das tarefas
            em execução.
        max_records: Quantidade máxima de estados mantidos em memória.

    Notes:
        O histórico persistente dos experimentos pertence aos runners.
        Este gerenciador mantém exclusivamente o estado transitório de
        agendamento, necessário para consultar tarefas que ainda não
        criaram seu registro no SQLite.
    """

    def __init__(
        self,
        *,
        max_workers: int = DEFAULT_MAX_WORKERS,
        max_queued: int = DEFAULT_MAX_QUEUED,
        max_records: int = DEFAULT_MAX_RECORDS,
    ) -> None:
        for name, value in (
            ("max_workers", max_workers),
            ("max_queued", max_queued),
            ("max_records", max_records),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"'{name}' deve ser um inteiro.")

        if max_workers < 1:
            raise ValueError("'max_workers' deve ser pelo menos 1.")

        if max_queued < 0:
            raise ValueError("'max_queued' não pode ser negativo.")

        if max_records < 1:
            raise ValueError("'max_records' deve ser pelo menos 1.")

        self._max_workers = max_workers
        self._max_queued = max_queued
        self._max_records = max_records

        # Limita o total de tarefas executando ou aguardando.
        self._capacity = BoundedSemaphore(max_workers + max_queued)

        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="ml-experiment",
        )

        self._lock = Lock()
        self._records: OrderedDict[str, ExperimentExecutionRecord] = OrderedDict()
        self._closed = False

    def submit(
        self,
        experiment_type: ExperimentType | str,
        *,
        random_seed: int = DEFAULT_RANDOM_SEED,
        dataset_version: DatasetVersion | str = DEFAULT_DATASET_VERSION,
    ) -> ExperimentExecutionRecord:
        """Agenda uma execução e retorna seu identificador.

        O identificador é gerado pelo backend. O cliente pode selecionar
        somente versões de dataset previamente autorizadas. Caminhos,
        estimadores, hiperparâmetros e recursos internos continuam
        sob controle exclusivo do backend.

        A versão padrão permanece v1 para preservar o comportamento anterior.
        """

        normalized_type = _validate_experiment_type(experiment_type)
        normalized_seed = _validate_random_seed(random_seed)
        normalized_dataset_version = _validate_dataset_version(dataset_version)

        if not self._capacity.acquire(blocking=False):
            raise ExecutionCapacityError(
                "A fila de experimentos está cheia. Tente novamente mais tarde."
            )

        experiment_id = uuid4().hex
        now = _utc_now()

        record = ExperimentExecutionRecord(
            experiment_id=experiment_id,
            experiment_type=normalized_type,
            status=ExecutionStatus.QUEUED,
            random_seed=normalized_seed,
            created_at=now,
            updated_at=now,
            dataset_version=normalized_dataset_version,
        )

        try:
            with self._lock:
                if self._closed:
                    raise ExecutionClosedError("O serviço de execução está encerrado.")

                self._prune_records_locked()

                if len(self._records) >= self._max_records:
                    raise ExecutionCapacityError(
                        "O registro local de execuções atingiu sua capacidade."
                    )

                self._records[experiment_id] = record

            self._executor.submit(
                self._run,
                experiment_id,
                normalized_type,
                normalized_seed,
                normalized_dataset_version,
            )

        except Exception:
            with self._lock:
                self._records.pop(experiment_id, None)

            self._capacity.release()
            raise

        return record

    def get(
        self,
        experiment_id: str,
    ) -> ExperimentExecutionRecord | None:
        """Recupera um estado de execução mantido no processo atual."""

        if not isinstance(experiment_id, str) or not experiment_id.strip():
            raise ValueError("'experiment_id' deve ser um texto não vazio.")

        with self._lock:
            return self._records.get(experiment_id.strip())

    def list_recent(
        self,
        *,
        limit: int = DEFAULT_LIST_LIMIT,
    ) -> tuple[ExperimentExecutionRecord, ...]:
        """Lista os estados de agendamento mais recentes."""

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_LIST_LIMIT
        ):
            raise ValueError(f"'limit' deve ser um inteiro entre 1 e {MAX_LIST_LIMIT}.")

        with self._lock:
            records = tuple(reversed(self._records.values()))

        return records[:limit]

    def shutdown(
        self,
        *,
        wait: bool = True,
        cancel_futures: bool = False,
    ) -> None:
        """Encerra o executor e impede novas submissões."""

        if not isinstance(wait, bool):
            raise TypeError("'wait' deve ser booleano.")

        if not isinstance(cancel_futures, bool):
            raise TypeError("'cancel_futures' deve ser booleano.")

        with self._lock:
            if self._closed:
                return

            self._closed = True

        self._executor.shutdown(
            wait=wait,
            cancel_futures=cancel_futures,
        )

    def _prune_records_locked(self) -> None:
        """Remove registros terminais antigos quando o limite é atingido.

        O método deve ser chamado enquanto self._lock estiver adquirido.
        Estados QUEUED e RUNNING nunca são removidos.
        """

        while len(self._records) >= self._max_records:
            removable_id = next(
                (
                    experiment_id
                    for experiment_id, record in self._records.items()
                    if record.status in _TERMINAL_STATUSES
                ),
                None,
            )

            if removable_id is None:
                return

            self._records.pop(removable_id, None)

    def _update_record(
        self,
        experiment_id: str,
        status: ExecutionStatus,
        *,
        error_message: str | None = None,
    ) -> None:
        """Atualiza o estado transitório de uma execução."""

        with self._lock:
            current = self._records.get(experiment_id)

            if current is None:
                return

            self._records[experiment_id] = replace(
                current,
                status=status,
                updated_at=_utc_now(),
                error_message=error_message,
            )

    def _run(
        self,
        experiment_id: str,
        experiment_type: str,
        random_seed: int,
        dataset_version: str = DEFAULT_DATASET_VERSION,
    ) -> None:
        """Executa o runner escolhido usando exclusivamente recursos internos."""

        self._update_record(
            experiment_id,
            ExecutionStatus.RUNNING,
        )

        try:
            self._execute_runner(
                experiment_id,
                experiment_type,
                random_seed,
                dataset_version,
            )

        except Exception:
            logger.exception(
                "Falha durante a execução de um experimento ML.",
                extra={
                    "event": "ml_experiment_execution_failed",
                    "experiment_id": experiment_id,
                    "experiment_type": experiment_type,
                    "dataset_version": dataset_version,
                },
            )

            self._update_record(
                experiment_id,
                ExecutionStatus.FAILED,
                error_message=SAFE_FAILURE_MESSAGE,
            )

        else:
            self._update_record(
                experiment_id,
                ExecutionStatus.COMPLETED,
            )

        finally:
            self._capacity.release()

    @staticmethod
    def _execute_runner(
        experiment_id: str,
        experiment_type: str,
        random_seed: int,
        dataset_version: str = DEFAULT_DATASET_VERSION,
    ) -> None:
        """Carrega dependências e delega a execução ao runner autorizado.

        Os imports são locais para que a API continue inicializando mesmo
        quando o grupo opcional de dependências ML não estiver instalado.

        A seleção do dataset utiliza exclusivamente as versões autorizadas
        v1 e v2. O caminho do banco e o manifesto permanecem sob controle
        do loader.
        """

        normalized_dataset_version = _validate_dataset_version(dataset_version)

        if find_spec("sklearn") is None:
            raise RuntimeError(
                "O subsistema ML requer a dependência opcional scikit-learn."
            )

        from ai_analyst.ml.artifacts import ArtifactStore
        from ai_analyst.ml.datasets import load_delivery_dataset
        from ai_analyst.ml.history import ExperimentHistoryStore

        dataset = load_delivery_dataset(version=normalized_dataset_version)
        history_store = ExperimentHistoryStore()
        artifact_store = ArtifactStore()

        if experiment_type == "cancellation_classification":
            from ai_analyst.ml.classification import (
                DEFAULT_CLASSIFICATION_MODELS,
            )
            from ai_analyst.ml.classification_runner import (
                run_cancellation_classification_experiment,
            )

            run_cancellation_classification_experiment(
                experiment_id=experiment_id,
                dataset=dataset,
                history_store=history_store,
                artifact_store=artifact_store,
                model_names=DEFAULT_CLASSIFICATION_MODELS,
                random_seed=random_seed,
                n_jobs=1,
            )

            return

        if experiment_type == "delivery_duration_regression":
            from ai_analyst.ml.regression import DEFAULT_REGRESSION_MODELS
            from ai_analyst.ml.regression_runner import (
                run_delivery_duration_regression_experiment,
            )

            run_delivery_duration_regression_experiment(
                experiment_id=experiment_id,
                dataset=dataset,
                history_store=history_store,
                artifact_store=artifact_store,
                model_names=DEFAULT_REGRESSION_MODELS,
                random_seed=random_seed,
                n_jobs=1,
                allow_retrospective_features=False,
                verbose=False,
            )

            return

        if experiment_type == "preparation_time_regression":
            from ai_analyst.ml.preparation_runner import (
                DEFAULT_PREPARATION_MODEL_NAMES,
                run_preparation_time_regression_experiment,
            )

            run_preparation_time_regression_experiment(
                experiment_id=experiment_id,
                dataset=dataset,
                history_store=history_store,
                artifact_store=artifact_store,
                model_names=DEFAULT_PREPARATION_MODEL_NAMES,
                random_seed=random_seed,
                verbose=False,
            )

            return

        # Defesa adicional: o dispatcher não aceita tipos desconhecidos.
        raise ValueError(f"Tipo de experimento não autorizado: {experiment_type!r}.")


@lru_cache(maxsize=1)
def get_execution_manager() -> ExperimentExecutionManager:
    """Retorna o gerenciador compartilhado pela instância da API."""

    return ExperimentExecutionManager()


__all__ = [
    "DEFAULT_DATASET_VERSION",
    "DEFAULT_MAX_QUEUED",
    "DEFAULT_MAX_RECORDS",
    "DEFAULT_MAX_WORKERS",
    "DEFAULT_RANDOM_SEED",
    "MAX_LIST_LIMIT",
    "MAX_RANDOM_SEED",
    "SAFE_FAILURE_MESSAGE",
    "SUPPORTED_DATASET_VERSIONS",
    "SUPPORTED_EXPERIMENT_TYPES",
    "DatasetVersion",
    "ExecutionCapacityError",
    "ExecutionClosedError",
    "ExecutionError",
    "ExecutionNotFoundError",
    "ExecutionStatus",
    "ExperimentExecutionManager",
    "ExperimentExecutionRecord",
    "get_execution_manager",
]
