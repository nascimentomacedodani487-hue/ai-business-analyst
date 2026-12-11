"""Histórico persistente de experimentos de Machine Learning.

Responsabilidades:
- Registrar configurações reproduzíveis de experimentos.
- Controlar o ciclo de vida das execuções.
- Persistir métricas, explicabilidade e informações de falhas.
- Consultar experimentos individuais ou em coleções filtradas.
- Preservar configurações, features e hiperparâmetros em SQLite.
- Registrar versão do modelo e linhagem entre experimentos.

O histórico utiliza um banco SQLite independente do DuckDB original.

Estados permitidos:
PENDING -> RUNNING -> COMPLETED
                     -> FAILED
                     -> CANCELLED

Este módulo não realiza treinamento nem persistência de modelos.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator

import numpy as np

from .explainability import MLExplainabilityReport
from .schemas import (
    ExperimentStatus,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    MLTaskType,
)
from .serialization import json_safe

DEFAULT_HISTORY_PATH = Path("data") / "ml" / "history.sqlite3"

HISTORY_SCHEMA_VERSION = 2

DEFAULT_LIST_LIMIT = 100
MAX_LIST_LIMIT = 1000
DEFAULT_TIMEOUT_SECONDS = 10.0

# Estrutura exata do histórico na versão 1.
_HISTORY_TABLE_COLUMNS_V1 = frozenset(
    {
        "experiment_id",
        "name",
        "task_type",
        "dataset_name",
        "dataset_fingerprint",
        "target",
        "prediction_moment",
        "algorithm",
        "config_json",
        "status",
        "metrics_json",
        "artifact_path",
        "error_message",
        "created_at",
        "updated_at",
        "started_at",
        "finished_at",
    }
)

# Estrutura atual:
# - preserva todas as colunas anteriores;
# - adiciona explainability_json.
_HISTORY_TABLE_COLUMNS = _HISTORY_TABLE_COLUMNS_V1 | {
    "explainability_json",
}

# Primeiro formato persistido:
# - não possui dataset_version;
# - não possui model_version;
# - não possui parent_experiment_id.
_LEGACY_CONFIG_FIELDS = frozenset(
    {
        "experiment_id",
        "name",
        "task_type",
        "dataset_name",
        "dataset_fingerprint",
        "target",
        "prediction_moment",
        "features",
        "algorithm",
        "random_seed",
        "generator_version",
        "code_version",
        "hyperparameters",
        "allow_retrospective_features",
    }
)

# Segundo formato persistido:
# - possui dataset_version;
# - ainda não possui os campos de linhagem.
_INTERMEDIATE_CONFIG_FIELDS = _LEGACY_CONFIG_FIELDS | {"dataset_version"}

# Formato atual:
# - possui dataset_version;
# - possui model_version;
# - possui parent_experiment_id.
_CURRENT_CONFIG_FIELDS = _INTERMEDIATE_CONFIG_FIELDS | {
    "model_version",
    "parent_experiment_id",
}


# ---------------------------------------------------------------------------
# Exceções
# ---------------------------------------------------------------------------


class HistoryError(RuntimeError):
    """Erro geral na persistência ou consulta do histórico."""


class HistorySchemaError(HistoryError):
    """Incompatibilidade na versão do schema do histórico."""


class ExperimentAlreadyExistsError(HistoryError):
    """O identificador do experimento já está registrado."""


class ExperimentNotFoundError(HistoryError):
    """Experimento não encontrado no histórico."""


class ExperimentStateError(HistoryError):
    """Transição de estado incompatível com o ciclo de vida do experimento."""


class HistoryIntegrityError(HistoryError):
    """Registro persistido apresenta inconsistências."""


# ---------------------------------------------------------------------------
# Serialização JSON
# ---------------------------------------------------------------------------


def _json_safe(value: Any, field_name: str = "value") -> Any:
    """Preserva a interface interna e delega a normalização compartilhada."""

    return json_safe(value, field_name)


def _encode_json(value: Any, field_name: str) -> str:
    """Serializa uma estrutura em JSON determinístico."""

    normalized = _json_safe(value, field_name)

    return json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _reject_json_constant(value: str) -> Any:
    """Rejeita constantes não permitidas pelo padrão JSON."""

    raise ValueError(f"Constante JSON não permitida: {value}.")


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    """Rejeita objetos JSON que contenham chaves duplicadas."""

    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Chave JSON duplicada: {key!r}.")

        result[key] = value

    return result


def _decode_json(value: str, field_name: str) -> Any:
    """Decodifica JSON persistido e converte erros em falhas de integridade."""

    try:
        decoded = json.loads(
            value,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )

        return _json_safe(decoded, field_name)

    except (TypeError, ValueError, RecursionError) as exc:
        raise HistoryIntegrityError(
            f"O campo '{field_name}' contém JSON inválido."
        ) from exc


def _encode_explainability(report: MLExplainabilityReport) -> str:
    """Serializa um relatório de explicabilidade validado."""

    if not isinstance(report, MLExplainabilityReport):
        raise TypeError("'report' deve ser MLExplainabilityReport.")

    return _encode_json(
        report.to_dict(),
        "explainability",
    )


def _decode_explainability(value: str) -> MLExplainabilityReport | None:
    """Reconstrói um relatório e valida sua estrutura persistida.

    O objeto vazio representa um registro sem explicabilidade. Esse
    formato também é utilizado pelos registros anteriores à versão 2.
    """

    payload = _decode_json(
        value,
        "explainability_json",
    )

    if not isinstance(payload, Mapping):
        raise HistoryIntegrityError(
            "O campo 'explainability_json' deve representar um objeto JSON."
        )

    if not payload:
        return None

    try:
        return MLExplainabilityReport.from_dict(payload)

    except (TypeError, ValueError, RecursionError) as exc:
        raise HistoryIntegrityError(
            "O relatório de explicabilidade persistido é inválido."
        ) from exc


# ---------------------------------------------------------------------------
# Contrato de serialização da configuração
# ---------------------------------------------------------------------------


def _config_to_dict(config: MLExperimentConfig) -> dict[str, Any]:
    """Converte a configuração completa para uma estrutura JSON."""

    if not isinstance(config, MLExperimentConfig):
        raise TypeError("'config' deve ser MLExperimentConfig.")

    return {
        "experiment_id": config.experiment_id,
        "name": config.name,
        "task_type": config.task_type.value,
        "dataset_name": config.dataset_name,
        "dataset_fingerprint": config.dataset_fingerprint,
        "target": config.target,
        "prediction_moment": config.prediction_moment.value,
        "features": [
            {
                "name": feature.name,
                "source": feature.source,
                "available_at": feature.available_at.value,
                "availability_mode": feature.availability_mode.value,
                "description": feature.description,
            }
            for feature in config.features
        ],
        "algorithm": config.algorithm,
        "random_seed": config.random_seed,
        "generator_version": config.generator_version,
        "code_version": config.code_version,
        "hyperparameters": _json_safe(
            config.hyperparameters,
            "hyperparameters",
        ),
        "allow_retrospective_features": config.allow_retrospective_features,
        "dataset_version": config.dataset_version,
        "model_version": config.model_version,
        "parent_experiment_id": config.parent_experiment_id,
    }


def _config_from_dict(data: Mapping[str, Any]) -> MLExperimentConfig:
    """Reconstrói e valida uma configuração a partir do JSON.

    Aceita os três contratos persistidos:

    - formato legado, sem dataset_version;
    - formato intermediário, com dataset_version;
    - formato atual, com dataset_version, model_version e
      parent_experiment_id.

    Registros antigos recebem None nos campos que ainda não existiam.
    Nenhuma versão ou relação de linhagem é inferida a partir do
    fingerprint ou do nome do dataset.
    """

    if not isinstance(data, Mapping):
        raise HistoryIntegrityError("A configuração persistida não é um objeto JSON.")

    persisted_fields = set(data)

    if persisted_fields == _LEGACY_CONFIG_FIELDS:
        dataset_version = None
        model_version = None
        parent_experiment_id = None

    elif persisted_fields == _INTERMEDIATE_CONFIG_FIELDS:
        dataset_version = data["dataset_version"]
        model_version = None
        parent_experiment_id = None

    elif persisted_fields == _CURRENT_CONFIG_FIELDS:
        dataset_version = data["dataset_version"]
        model_version = data["model_version"]
        parent_experiment_id = data["parent_experiment_id"]

    else:
        missing = _CURRENT_CONFIG_FIELDS.difference(persisted_fields)
        unexpected = persisted_fields.difference(_CURRENT_CONFIG_FIELDS)

        raise HistoryIntegrityError(
            "A estrutura da configuração persistida é incompatível. "
            f"Campos ausentes: {sorted(missing)}. "
            f"Campos inesperados: {sorted(unexpected)}."
        )

    if isinstance(data["features"], (str, bytes)) or not isinstance(
        data["features"],
        list,
    ):
        raise HistoryIntegrityError(
            "A configuração persistida possui features inválidas."
        )

    expected_feature_fields = {
        "name",
        "source",
        "available_at",
        "availability_mode",
        "description",
    }

    features: list[FeatureDefinition] = []

    for item in data["features"]:
        if not isinstance(item, Mapping):
            raise HistoryIntegrityError(
                "Uma definição de feature persistida é inválida."
            )

        if set(item) != expected_feature_fields:
            raise HistoryIntegrityError(
                "Uma definição de feature possui campos incompatíveis."
            )

        try:
            features.append(
                FeatureDefinition(
                    name=item["name"],
                    source=item["source"],
                    available_at=item["available_at"],
                    availability_mode=item["availability_mode"],
                    description=item["description"],
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HistoryIntegrityError(
                "Não foi possível reconstruir uma feature persistida."
            ) from exc

    try:
        return MLExperimentConfig(
            experiment_id=data["experiment_id"],
            name=data["name"],
            task_type=data["task_type"],
            dataset_name=data["dataset_name"],
            dataset_fingerprint=data["dataset_fingerprint"],
            target=data["target"],
            prediction_moment=data["prediction_moment"],
            features=tuple(features),
            algorithm=data["algorithm"],
            random_seed=data["random_seed"],
            generator_version=data["generator_version"],
            code_version=data["code_version"],
            hyperparameters=data["hyperparameters"],
            allow_retrospective_features=data["allow_retrospective_features"],
            dataset_version=dataset_version,
            model_version=model_version,
            parent_experiment_id=parent_experiment_id,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HistoryIntegrityError(
            "A configuração do experimento persistida é inválida."
        ) from exc


def _validate_explainability_for_config(
    report: MLExplainabilityReport,
    config: MLExperimentConfig,
) -> None:
    """Valida a compatibilidade do relatório com a configuração de origem."""

    if not isinstance(report, MLExplainabilityReport):
        raise TypeError("'report' deve ser MLExplainabilityReport.")

    if not isinstance(config, MLExperimentConfig):
        raise TypeError("'config' deve ser MLExperimentConfig.")

    if report.experiment_id != config.experiment_id:
        raise ValueError("O identificador do relatório não corresponde ao experimento.")

    if report.task_type is not config.task_type:
        raise ValueError(
            "O tipo de tarefa do relatório não corresponde à configuração."
        )

    provenance = report.provenance

    if provenance is None:
        return

    if provenance.dataset_fingerprint != config.dataset_fingerprint:
        raise ValueError(
            "O fingerprint da proveniência não corresponde ao dataset do experimento."
        )

    provenance_fields = (
        ("code_version", config.code_version),
        ("generator_version", config.generator_version),
        ("dataset_version", config.dataset_version),
        ("model_version", config.model_version),
        ("parent_experiment_id", config.parent_experiment_id),
    )

    for field_name, expected_value in provenance_fields:
        actual_value = getattr(provenance, field_name)

        if actual_value is not None and actual_value != expected_value:
            raise ValueError(
                f"A proveniência '{field_name}' não corresponde "
                "à configuração do experimento."
            )


# ---------------------------------------------------------------------------
# Contrato de saída
# ---------------------------------------------------------------------------


def _normalize_timestamp(
    value: str | None,
    field_name: str,
    *,
    required: bool,
) -> str | None:
    """Valida timestamps ISO 8601 com fuso horário."""

    if value is None:
        if required:
            raise ValueError(f"'{field_name}' não pode ser None.")

        return None

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' deve ser um texto não vazio.")

    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"'{field_name}' deve representar um timestamp ISO válido."
        ) from exc

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"'{field_name}' deve possuir informação de fuso horário.")

    return timestamp.isoformat()


def _validate_persisted_lifecycle(
    status: str,
    started_at: str | None,
    finished_at: str | None,
) -> None:
    """Valida a compatibilidade entre estado e timestamps persistidos."""

    try:
        normalized_status = ExperimentStatus(status)
    except (TypeError, ValueError) as exc:
        raise HistoryIntegrityError(
            "O registro persistido possui um estado inválido."
        ) from exc

    if normalized_status is ExperimentStatus.PENDING:
        if started_at is not None or finished_at is not None:
            raise HistoryIntegrityError(
                "Um experimento PENDING não pode possuir timestamps de execução."
            )

        return

    if normalized_status is ExperimentStatus.RUNNING:
        if started_at is None:
            raise HistoryIntegrityError(
                "Um experimento RUNNING precisa possuir started_at."
            )

        if finished_at is not None:
            raise HistoryIntegrityError(
                "Um experimento RUNNING não pode possuir finished_at."
            )

        return

    if started_at is None or finished_at is None:
        raise HistoryIntegrityError(
            "Um experimento em estado final precisa possuir started_at e finished_at."
        )


@dataclass(frozen=True, slots=True)
class ExperimentHistoryRecord:
    """Registro completo de um experimento armazenado no histórico."""

    config: MLExperimentConfig
    status: ExperimentStatus
    metrics: Mapping[str, float | None]
    artifact_path: str | None
    error_message: str | None
    created_at: str
    updated_at: str
    started_at: str | None = None
    finished_at: str | None = None
    explainability: MLExplainabilityReport | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.config, MLExperimentConfig):
            raise TypeError("'config' deve ser MLExperimentConfig.")

        try:
            status = ExperimentStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ValueError("'status' inválido.") from exc

        if not isinstance(self.metrics, Mapping):
            raise TypeError("'metrics' deve ser um mapeamento.")

        if self.explainability is not None:
            _validate_explainability_for_config(
                self.explainability,
                self.config,
            )

        # Reutiliza a validação centralizada do contrato de resultados.
        result = MLExperimentResult(
            experiment_id=self.config.experiment_id,
            status=status,
            metrics=self.metrics,
            artifact_path=self.artifact_path,
            error_message=self.error_message,
        )

        object.__setattr__(self, "status", status)

        object.__setattr__(
            self,
            "metrics",
            MappingProxyType(dict(result.metrics)),
        )

        object.__setattr__(
            self,
            "artifact_path",
            result.artifact_path,
        )

        object.__setattr__(
            self,
            "error_message",
            result.error_message,
        )

        for field_name in ("created_at", "updated_at"):
            object.__setattr__(
                self,
                field_name,
                _normalize_timestamp(
                    getattr(self, field_name),
                    field_name,
                    required=True,
                ),
            )

        for field_name in ("started_at", "finished_at"):
            object.__setattr__(
                self,
                field_name,
                _normalize_timestamp(
                    getattr(self, field_name),
                    field_name,
                    required=False,
                ),
            )

        if self.finished_at is not None and self.started_at is None:
            raise ValueError("'finished_at' exige que o experimento tenha iniciado.")

    @property
    def is_terminal(self) -> bool:
        """Indica se o experimento atingiu um estado final."""

        return self.status in {
            ExperimentStatus.COMPLETED,
            ExperimentStatus.FAILED,
            ExperimentStatus.CANCELLED,
        }

    @property
    def result(self) -> MLExperimentResult:
        """Retorna o contrato de resultado associado ao registro."""

        return MLExperimentResult(
            experiment_id=self.config.experiment_id,
            status=self.status,
            metrics=self.metrics,
            artifact_path=self.artifact_path,
            error_message=self.error_message,
        )


# ---------------------------------------------------------------------------
# Utilitários de persistência
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    """Retorna o instante atual em UTC."""

    return datetime.now(timezone.utc).isoformat()


def _validate_experiment_id(experiment_id: str) -> str:
    """Valida um identificador de experimento."""

    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("'experiment_id' deve ser um texto não vazio.")

    return experiment_id.strip()


def _normalize_status_filter(
    status: ExperimentStatus | str | None,
) -> str | None:
    """Normaliza o filtro de estado."""

    if status is None:
        return None

    try:
        return ExperimentStatus(status).value
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(item.value for item in ExperimentStatus)

        raise ValueError(
            f"Status inválido: {status!r}. Valores permitidos: {allowed}."
        ) from exc


def _normalize_task_filter(
    task_type: MLTaskType | str | None,
) -> str | None:
    """Normaliza o filtro do tipo de problema."""

    if task_type is None:
        return None

    try:
        return MLTaskType(task_type).value
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(item.value for item in MLTaskType)

        raise ValueError(
            f"Tipo de tarefa inválido: {task_type!r}. Valores permitidos: {allowed}."
        ) from exc


# ---------------------------------------------------------------------------
# Repositório SQLite
# ---------------------------------------------------------------------------


class ExperimentHistoryStore:
    """Repositório SQLite de histórico e estados dos experimentos.

    O banco mantém configurações, resultados e explicabilidade em um
    armazenamento independente dos artefatos e do DuckDB original.

    Cada operação abre uma conexão própria, executa uma transação
    e fecha a conexão ao terminar.
    """

    def __init__(
        self,
        path: str | Path = DEFAULT_HISTORY_PATH,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(path, (str, Path)):
            raise TypeError("'path' deve ser uma string ou pathlib.Path.")

        if isinstance(path, str) and not path.strip():
            raise ValueError("'path' não pode estar vazio.")

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not np.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("'timeout' deve ser um número positivo e finito.")

        self._path = Path(path).expanduser().resolve()
        self._timeout = float(timeout)

        self._initialize()

    @property
    def path(self) -> Path:
        """Retorna o caminho absoluto do banco de histórico."""

        return self._path

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Gerencia uma conexão SQLite com transação e fechamento."""

        connection = sqlite3.connect(
            str(self._path),
            timeout=self._timeout,
        )

        try:
            connection.row_factory = sqlite3.Row

            connection.execute("PRAGMA foreign_keys = ON")

            busy_timeout_ms = max(
                1,
                int(round(self._timeout * 1000)),
            )

            connection.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")

            yield connection
            connection.commit()

        except Exception:
            try:
                connection.rollback()
            except sqlite3.Error:
                pass

            raise

        finally:
            connection.close()

    def _validate_existing_schema(
        self,
        connection: sqlite3.Connection,
        *,
        expected_columns: frozenset[str] = _HISTORY_TABLE_COLUMNS,
    ) -> None:
        """Verifica se a tabela existente corresponde ao schema esperado."""

        table = connection.execute(
            """
            SELECT 1
            FROM sqlite_master
            WHERE type = 'table'
              AND name = 'experiments'
            """
        ).fetchone()

        if table is None:
            raise HistorySchemaError(
                "O banco declara um schema de histórico, mas "
                "a tabela 'experiments' não existe."
            )

        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(experiments)").fetchall()
        }

        if columns != expected_columns:
            raise HistorySchemaError(
                "A estrutura da tabela 'experiments' é incompatível "
                "com a versão declarada do histórico."
            )

    def _initialize(self) -> None:
        """Cria o banco ou migra seu schema para a versão atual.

        A migração da versão 1 para a 2 é executada na mesma transação
        que adiciona a coluna de explicabilidade e atualiza user_version.
        Se alguma operação falhar, as alterações são revertidas.
        """

        self._path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        try:
            with self._connection() as connection:
                # WAL é configurado antes do início explícito da transação.
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("BEGIN IMMEDIATE")

                current_version = connection.execute("PRAGMA user_version").fetchone()[
                    0
                ]

                if current_version > HISTORY_SCHEMA_VERSION:
                    raise HistorySchemaError(
                        "O banco de histórico utiliza uma versão de schema "
                        f"mais recente: {current_version}."
                    )

                if current_version < 0 or current_version not in {
                    0,
                    1,
                    HISTORY_SCHEMA_VERSION,
                }:
                    raise HistorySchemaError(
                        "O banco de histórico utiliza uma versão de schema "
                        f"não suportada: {current_version}."
                    )

                if current_version == 0:
                    existing_table = connection.execute(
                        """
                        SELECT 1
                        FROM sqlite_master
                        WHERE type = 'table'
                          AND name = 'experiments'
                        """
                    ).fetchone()

                    if existing_table is not None:
                        raise HistorySchemaError(
                            "O banco contém uma tabela 'experiments' "
                            "sem uma versão de schema reconhecida."
                        )

                elif current_version == 1:
                    # Confirma a estrutura exata antes de executar a migração.
                    self._validate_existing_schema(
                        connection,
                        expected_columns=_HISTORY_TABLE_COLUMNS_V1,
                    )

                    connection.execute(
                        """
                        ALTER TABLE experiments
                        ADD COLUMN explainability_json TEXT NOT NULL DEFAULT '{}'
                        """
                    )

                    self._validate_existing_schema(
                        connection,
                        expected_columns=_HISTORY_TABLE_COLUMNS,
                    )

                else:
                    self._validate_existing_schema(
                        connection,
                        expected_columns=_HISTORY_TABLE_COLUMNS,
                    )

                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS experiments (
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
                        explainability_json TEXT NOT NULL DEFAULT '{}',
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
                    CREATE INDEX IF NOT EXISTS
                    idx_experiments_created_at
                    ON experiments(created_at DESC)
                    """
                )

                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                    idx_experiments_status
                    ON experiments(status)
                    """
                )

                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                    idx_experiments_task_type
                    ON experiments(task_type)
                    """
                )

                if current_version != HISTORY_SCHEMA_VERSION:
                    connection.execute(
                        f"PRAGMA user_version = {HISTORY_SCHEMA_VERSION}"
                    )

                self._validate_existing_schema(
                    connection,
                    expected_columns=_HISTORY_TABLE_COLUMNS,
                )

        except HistoryError:
            raise

        except sqlite3.Error as exc:
            raise HistoryError(
                "Não foi possível inicializar ou migrar o banco de histórico."
            ) from exc

    def _record_from_row(
        self,
        row: sqlite3.Row,
    ) -> ExperimentHistoryRecord:
        """Reconstrói um registro validado a partir de uma linha SQLite."""

        config_data = _decode_json(
            row["config_json"],
            "config_json",
        )

        metrics_data = _decode_json(
            row["metrics_json"],
            "metrics_json",
        )

        if not isinstance(metrics_data, Mapping):
            raise HistoryIntegrityError(
                "O campo 'metrics_json' deve representar um objeto JSON."
            )

        config = _config_from_dict(config_data)

        if config.experiment_id != row["experiment_id"]:
            raise HistoryIntegrityError(
                "O identificador da configuração não corresponde "
                "ao identificador do registro SQLite."
            )

        explainability = _decode_explainability(
            row["explainability_json"],
        )

        if explainability is not None:
            try:
                _validate_explainability_for_config(
                    explainability,
                    config,
                )
            except (TypeError, ValueError) as exc:
                raise HistoryIntegrityError(
                    "A explicabilidade persistida não corresponde "
                    "à configuração do experimento."
                ) from exc

        # As colunas redundantes permitem filtros SQL eficientes.
        # Elas precisam permanecer sincronizadas com config_json.
        duplicated_columns = {
            "name": config.name,
            "task_type": config.task_type.value,
            "dataset_name": config.dataset_name,
            "dataset_fingerprint": config.dataset_fingerprint,
            "target": config.target,
            "prediction_moment": config.prediction_moment.value,
            "algorithm": config.algorithm,
        }

        for column_name, expected_value in duplicated_columns.items():
            if row[column_name] != expected_value:
                raise HistoryIntegrityError(
                    f"A coluna '{column_name}' não corresponde "
                    "à configuração persistida."
                )

        _validate_persisted_lifecycle(
            row["status"],
            row["started_at"],
            row["finished_at"],
        )

        try:
            return ExperimentHistoryRecord(
                config=config,
                status=row["status"],
                metrics=metrics_data,
                artifact_path=row["artifact_path"],
                error_message=row["error_message"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
                explainability=explainability,
            )

        except (TypeError, ValueError) as exc:
            raise HistoryIntegrityError(
                "O registro persistido possui dados incompatíveis."
            ) from exc

    # -----------------------------------------------------------------------
    # Criação de experimentos
    # -----------------------------------------------------------------------

    def create_experiment(
        self,
        config: MLExperimentConfig,
    ) -> ExperimentHistoryRecord:
        """Registra um experimento inicialmente no estado PENDING."""

        if not isinstance(config, MLExperimentConfig):
            raise TypeError("'config' deve ser MLExperimentConfig.")

        normalized_config = _config_to_dict(config)
        config_json = _encode_json(normalized_config, "config")

        timestamp = _utc_now()

        try:
            with self._connection() as connection:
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
                        explainability_json,
                        artifact_path,
                        error_message,
                        created_at,
                        updated_at,
                        started_at,
                        finished_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        ExperimentStatus.PENDING.value,
                        "{}",
                        "{}",
                        None,
                        None,
                        timestamp,
                        timestamp,
                        None,
                        None,
                    ),
                )

        except sqlite3.IntegrityError as exc:
            error_name = getattr(exc, "sqlite_errorname", None)

            is_duplicate_identifier = (
                error_name == "SQLITE_CONSTRAINT_PRIMARYKEY"
                or str(exc) == "UNIQUE constraint failed: experiments.experiment_id"
            )

            if is_duplicate_identifier:
                raise ExperimentAlreadyExistsError(
                    f"O experimento '{config.experiment_id}' já existe."
                ) from exc

            raise HistoryError(
                "O registro do experimento violou uma restrição "
                "de integridade do banco."
            ) from exc

        except sqlite3.Error as exc:
            raise HistoryError(
                "Falha ao registrar o experimento no histórico."
            ) from exc

        return self.get_experiment(config.experiment_id)

    # -----------------------------------------------------------------------
    # Transições de estado
    # -----------------------------------------------------------------------

    def start_experiment(
        self,
        experiment_id: str,
    ) -> ExperimentHistoryRecord:
        """Transiciona um experimento PENDING para RUNNING."""

        normalized_id = _validate_experiment_id(experiment_id)
        timestamp = _utc_now()

        try:
            with self._connection() as connection:
                cursor = connection.execute(
                    """
                    UPDATE experiments
                    SET
                        status = ?,
                        started_at = ?,
                        updated_at = ?
                    WHERE
                        experiment_id = ?
                        AND status = ?
                    """,
                    (
                        ExperimentStatus.RUNNING.value,
                        timestamp,
                        timestamp,
                        normalized_id,
                        ExperimentStatus.PENDING.value,
                    ),
                )

                if cursor.rowcount == 0:
                    exists = connection.execute(
                        """
                        SELECT status
                        FROM experiments
                        WHERE experiment_id = ?
                        """,
                        (normalized_id,),
                    ).fetchone()

                    if exists is None:
                        raise ExperimentNotFoundError(
                            f"Experimento '{normalized_id}' não encontrado."
                        )

                    raise ExperimentStateError(
                        f"Não é possível iniciar o experimento "
                        f"'{normalized_id}' no estado '{exists['status']}'."
                    )

        except HistoryError:
            raise

        except sqlite3.Error as exc:
            raise HistoryError("Falha ao iniciar o experimento.") from exc

        return self.get_experiment(normalized_id)

    def finish_experiment(
        self,
        result: MLExperimentResult,
        *,
        explainability: MLExplainabilityReport | None = None,
    ) -> ExperimentHistoryRecord:
        """Finaliza um experimento em estado RUNNING.

        São aceitos apenas os estados finais:
        - COMPLETED
        - FAILED
        - CANCELLED

        Um relatório opcional pode ser persistido na mesma transação
        que finaliza o experimento. Quando informado, precisa pertencer
        ao mesmo experimento e ser compatível com sua configuração.
        """

        if not isinstance(result, MLExperimentResult):
            raise TypeError("'result' deve ser MLExperimentResult.")

        terminal_statuses = {
            ExperimentStatus.COMPLETED,
            ExperimentStatus.FAILED,
            ExperimentStatus.CANCELLED,
        }

        if result.status not in terminal_statuses:
            raise ValueError("'result.status' deve ser COMPLETED, FAILED ou CANCELLED.")

        normalized_id = _validate_experiment_id(result.experiment_id)

        if explainability is not None and not isinstance(
            explainability,
            MLExplainabilityReport,
        ):
            raise TypeError("'explainability' deve ser MLExplainabilityReport ou None.")

        metrics_json = _encode_json(
            dict(result.metrics),
            "metrics",
        )

        explainability_json = (
            _encode_explainability(explainability)
            if explainability is not None
            else "{}"
        )

        timestamp = _utc_now()

        try:
            with self._connection() as connection:
                if explainability is not None:
                    row = connection.execute(
                        """
                        SELECT config_json
                        FROM experiments
                        WHERE experiment_id = ?
                          AND status = ?
                        """,
                        (
                            normalized_id,
                            ExperimentStatus.RUNNING.value,
                        ),
                    ).fetchone()

                    if row is not None:
                        config_data = _decode_json(
                            row["config_json"],
                            "config_json",
                        )
                        config = _config_from_dict(config_data)

                        _validate_explainability_for_config(
                            explainability,
                            config,
                        )

                cursor = connection.execute(
                    """
                    UPDATE experiments
                    SET
                        status = ?,
                        metrics_json = ?,
                        explainability_json = ?,
                        artifact_path = ?,
                        error_message = ?,
                        updated_at = ?,
                        finished_at = ?
                    WHERE
                        experiment_id = ?
                        AND status = ?
                    """,
                    (
                        result.status.value,
                        metrics_json,
                        explainability_json,
                        result.artifact_path,
                        result.error_message,
                        timestamp,
                        timestamp,
                        normalized_id,
                        ExperimentStatus.RUNNING.value,
                    ),
                )

                if cursor.rowcount == 0:
                    exists = connection.execute(
                        """
                        SELECT status
                        FROM experiments
                        WHERE experiment_id = ?
                        """,
                        (normalized_id,),
                    ).fetchone()

                    if exists is None:
                        raise ExperimentNotFoundError(
                            f"Experimento '{normalized_id}' não encontrado."
                        )

                    raise ExperimentStateError(
                        f"Não é possível finalizar o experimento "
                        f"'{normalized_id}' no estado '{exists['status']}'."
                    )

        except HistoryError:
            raise

        except sqlite3.Error as exc:
            raise HistoryError("Falha ao finalizar o experimento.") from exc

        return self.get_experiment(normalized_id)

    # -----------------------------------------------------------------------
    # Persistência de explicabilidade
    # -----------------------------------------------------------------------

    def save_explainability(
        self,
        experiment_id: str,
        report: MLExplainabilityReport,
    ) -> ExperimentHistoryRecord:
        """Salva ou substitui a explicabilidade de um experimento concluído.

        O relatório precisa:
        - corresponder ao identificador do experimento;
        - utilizar o mesmo tipo de tarefa;
        - respeitar a proveniência da configuração, quando informada.

        A gravação e a atualização de updated_at ocorrem na mesma
        transação SQLite.
        """

        normalized_id = _validate_experiment_id(experiment_id)

        if not isinstance(report, MLExplainabilityReport):
            raise TypeError("'report' deve ser MLExplainabilityReport.")

        if report.experiment_id != normalized_id:
            raise ValueError(
                "O identificador do relatório não corresponde ao experimento."
            )

        explainability_json = _encode_explainability(report)
        timestamp = _utc_now()

        try:
            with self._connection() as connection:
                row = connection.execute(
                    """
                    SELECT
                        config_json,
                        status
                    FROM experiments
                    WHERE experiment_id = ?
                    """,
                    (normalized_id,),
                ).fetchone()

                if row is None:
                    raise ExperimentNotFoundError(
                        f"Experimento '{normalized_id}' não encontrado."
                    )

                if row["status"] != ExperimentStatus.COMPLETED.value:
                    raise ExperimentStateError(
                        "A explicabilidade só pode ser persistida "
                        "em experimentos COMPLETED."
                    )

                config_data = _decode_json(
                    row["config_json"],
                    "config_json",
                )
                config = _config_from_dict(config_data)

                _validate_explainability_for_config(
                    report,
                    config,
                )

                cursor = connection.execute(
                    """
                    UPDATE experiments
                    SET
                        explainability_json = ?,
                        updated_at = ?
                    WHERE
                        experiment_id = ?
                        AND status = ?
                    """,
                    (
                        explainability_json,
                        timestamp,
                        normalized_id,
                        ExperimentStatus.COMPLETED.value,
                    ),
                )

                if cursor.rowcount == 0:
                    raise ExperimentStateError(
                        "O experimento deixou de estar COMPLETED "
                        "durante a gravação da explicabilidade."
                    )

        except HistoryError:
            raise

        except sqlite3.Error as exc:
            raise HistoryError(
                "Falha ao salvar a explicabilidade do experimento."
            ) from exc

        return self.get_experiment(normalized_id)

    # -----------------------------------------------------------------------
    # Consultas
    # -----------------------------------------------------------------------

    def get_experiment(
        self,
        experiment_id: str,
    ) -> ExperimentHistoryRecord:
        """Retorna um experimento pelo identificador."""

        normalized_id = _validate_experiment_id(experiment_id)

        try:
            with self._connection() as connection:
                row = connection.execute(
                    """
                    SELECT *
                    FROM experiments
                    WHERE experiment_id = ?
                    """,
                    (normalized_id,),
                ).fetchone()

        except sqlite3.Error as exc:
            raise HistoryError("Falha ao consultar o experimento.") from exc

        if row is None:
            raise ExperimentNotFoundError(
                f"Experimento '{normalized_id}' não encontrado."
            )

        return self._record_from_row(row)

    def list_experiments(
        self,
        *,
        status: ExperimentStatus | str | None = None,
        task_type: MLTaskType | str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
        offset: int = 0,
    ) -> tuple[ExperimentHistoryRecord, ...]:
        """Lista experimentos com filtros opcionais.

        Os registros são ordenados do mais recente para o mais antigo.
        """

        normalized_status = _normalize_status_filter(status)
        normalized_task = _normalize_task_filter(task_type)

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_LIST_LIMIT
        ):
            raise ValueError(f"'limit' deve ser um inteiro entre 1 e {MAX_LIST_LIMIT}.")

        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("'offset' deve ser um inteiro não negativo.")

        conditions: list[str] = []
        parameters: list[Any] = []

        if normalized_status is not None:
            conditions.append("status = ?")
            parameters.append(normalized_status)

        if normalized_task is not None:
            conditions.append("task_type = ?")
            parameters.append(normalized_task)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        parameters.extend((limit, offset))

        try:
            with self._connection() as connection:
                rows = connection.execute(
                    f"""
                    SELECT *
                    FROM experiments
                    {where_clause}
                    ORDER BY created_at DESC, experiment_id ASC
                    LIMIT ?
                    OFFSET ?
                    """,
                    parameters,
                ).fetchall()

        except sqlite3.Error as exc:
            raise HistoryError("Falha ao listar os experimentos.") from exc

        return tuple(self._record_from_row(row) for row in rows)

    def count_experiments(
        self,
        *,
        status: ExperimentStatus | str | None = None,
        task_type: MLTaskType | str | None = None,
    ) -> int:
        """Retorna a quantidade de experimentos conforme os filtros."""

        normalized_status = _normalize_status_filter(status)
        normalized_task = _normalize_task_filter(task_type)

        conditions: list[str] = []
        parameters: list[Any] = []

        if normalized_status is not None:
            conditions.append("status = ?")
            parameters.append(normalized_status)

        if normalized_task is not None:
            conditions.append("task_type = ?")
            parameters.append(normalized_task)

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        try:
            with self._connection() as connection:
                row = connection.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM experiments
                    {where_clause}
                    """,
                    parameters,
                ).fetchone()

        except sqlite3.Error as exc:
            raise HistoryError("Falha ao contar os experimentos.") from exc

        return int(row[0])


__all__ = [
    "DEFAULT_HISTORY_PATH",
    "DEFAULT_LIST_LIMIT",
    "HISTORY_SCHEMA_VERSION",
    "MAX_LIST_LIMIT",
    "ExperimentAlreadyExistsError",
    "ExperimentHistoryRecord",
    "ExperimentHistoryStore",
    "ExperimentNotFoundError",
    "ExperimentStateError",
    "HistoryError",
    "HistoryIntegrityError",
    "HistorySchemaError",
]
