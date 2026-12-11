"""Rotas REST para consulta e execução controlada do subsistema ML.

Esta camada expõe disponibilidade, histórico, detalhes e submissão de
experimentos. Também disponibiliza relatórios de Visual Analytics com
paginação de observações e pontos de projeção.

A execução utiliza uma fila local limitada, sem permitir execução
arbitrária de código, acesso a caminhos fornecidos pelo cliente ou
carregamento externo de modelos.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from enum import Enum
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path as FilePath
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    Response,
)
from pydantic import BaseModel, ConfigDict, Field

from ai_analyst.api.ml_execution import (
    DEFAULT_DATASET_VERSION,
    DatasetVersion,
    ExecutionCapacityError,
    ExecutionClosedError,
    ExperimentExecutionManager,
    ExperimentType,
    get_execution_manager,
)
from ai_analyst.data.db import DEFAULT_DB_PATH
from ai_analyst.ml.history import (
    ExperimentHistoryRecord,
    ExperimentHistoryStore,
    ExperimentNotFoundError,
    HistoryError,
)
from ai_analyst.ml.report_artifacts import (
    ReportArtifactError,
    ReportArtifactMetadata,
    ReportArtifactNotFoundError,
    ReportArtifactStore,
)
from ai_analyst.ml.schemas import ExperimentStatus, MLTaskType
from ai_analyst.ml.visual_analytics import (
    EvaluationSplit,
    ProjectionPoint,
    VisualAnalyticsReport,
    VisualObservation,
    VisualProjection,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/ml",
    tags=["Machine Learning"],
)

SAFE_ERROR_DETAIL = (
    "A execução não foi concluída. Detalhes internos foram omitidos por segurança."
)

MAX_PAGE_SIZE = 100
MAX_VISUAL_ANALYTICS_PAGE_SIZE = 10_000
MAX_RANDOM_SEED = 2**32 - 1


class MLExperimentSubmissionRequest(BaseModel):
    """Contrato público para submissão de um experimento ML."""

    model_config = ConfigDict(extra="forbid")

    experiment_type: ExperimentType
    random_seed: int = Field(
        default=42,
        ge=0,
        le=MAX_RANDOM_SEED,
        strict=True,
    )
    dataset_version: DatasetVersion = DEFAULT_DATASET_VERSION


@lru_cache(maxsize=1)
def get_history_store() -> ExperimentHistoryStore:
    """Retorna o repositório padrão de histórico ML.

    O cache evita inicializar uma conexão lógica e verificar o schema
    SQLite novamente em cada requisição.

    O próprio ExperimentHistoryStore abre e fecha conexões individuais
    durante cada operação.
    """

    return ExperimentHistoryStore()


@lru_cache(maxsize=1)
def get_report_store() -> ReportArtifactStore:
    """Retorna o repositório padrão de relatórios ML.

    A dependência pode ser sobrescrita nos testes por meio do mecanismo
    de dependency_overrides do FastAPI.
    """

    return ReportArtifactStore()


def _json_safe_value(value: Any) -> Any:
    """Converte valores dos contratos internos para estruturas JSON.

    Os hiperparâmetros e relatórios podem conter MappingProxyType,
    tuplas e enums. Todos precisam ser convertidos antes da
    serialização HTTP.
    """

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, Mapping):
        return {str(key): _json_safe_value(item) for key, item in value.items()}

    if isinstance(value, (tuple, list)):
        return [_json_safe_value(item) for item in value]

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    raise TypeError("O contrato ML contém um valor incompatível com serialização JSON.")


def _serialize_experiment(
    record: ExperimentHistoryRecord,
) -> dict[str, Any]:
    """Converte um registro interno em uma resposta pública segura.

    Caminhos absolutos de artefatos e mensagens internas de exceção
    não são expostos pela API.

    A versão do dataset é obtida diretamente da configuração persistida.
    Experimentos históricos sem esse metadado retornam version=None.
    """

    config = record.config

    features = [
        {
            "name": feature.name,
            "source": feature.source,
            "available_at": feature.available_at.value,
            "availability_mode": feature.availability_mode.value,
            "description": feature.description,
        }
        for feature in config.features
    ]

    return {
        "experiment_id": config.experiment_id,
        "name": config.name,
        "task_type": config.task_type.value,
        "status": record.status.value,
        "dataset": {
            "name": config.dataset_name,
            "version": config.dataset_version,
            "fingerprint": config.dataset_fingerprint,
        },
        "target": config.target,
        "prediction_moment": config.prediction_moment.value,
        "features": features,
        "algorithm": config.algorithm,
        "random_seed": config.random_seed,
        "generator_version": config.generator_version,
        "code_version": config.code_version,
        "hyperparameters": _json_safe_value(config.hyperparameters),
        "allow_retrospective_features": config.allow_retrospective_features,
        "metrics": _json_safe_value(record.metrics),
        "artifact_registered": record.artifact_path is not None,
        "error": SAFE_ERROR_DETAIL if record.error_message else None,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "is_terminal": record.is_terminal,
    }


def _serialize_execution(record: Any) -> dict[str, Any]:
    """Converte o estado de execução em uma resposta JSON."""

    return record.to_dict()


def _raise_history_error(
    exc: Exception,
    *,
    event: str,
    public_message: str,
) -> None:
    """Registra uma falha interna sem expor detalhes ao cliente."""

    logger.exception(
        public_message,
        extra={"event": event},
    )

    raise HTTPException(
        status_code=500,
        detail=public_message,
    ) from exc


def _raise_report_artifact_error(
    exc: Exception,
    *,
    event: str,
    experiment_id: str,
) -> None:
    """Registra falhas de leitura ou integridade sem expor detalhes internos."""

    public_message = "Não foi possível recuperar o relatório de Visual Analytics."

    logger.exception(
        public_message,
        extra={
            "event": event,
            "experiment_id": experiment_id,
        },
    )

    raise HTTPException(
        status_code=500,
        detail=public_message,
    ) from exc


def _serialize_visual_field(field: Any) -> dict[str, Any]:
    """Serializa a definição de uma variável visual.

    Os metadados de disponibilidade temporal são preservados para
    permitir que consumidores da API distingam features disponíveis
    no momento da previsão de variáveis sem essa classificação.
    Campos que não são features mantêm ambos os atributos como null.
    """

    return {
        "name": field.name,
        "value_type": field.value_type.value,
        "role": field.role.value,
        "source": field.source,
        "description": field.description,
        "unit": field.unit,
        "available_at": (
            field.available_at.value if field.available_at is not None else None
        ),
        "availability_mode": (
            field.availability_mode.value
            if field.availability_mode is not None
            else None
        ),
    }


def _serialize_visual_projection_summary(
    projection: VisualProjection,
) -> dict[str, Any]:
    """Serializa os metadados de uma projeção sem incluir todos os pontos."""

    return {
        "name": projection.name,
        "method": projection.method.value,
        "dimensions": projection.dimensions,
        "point_count": len(projection.points),
        "parameters": _json_safe_value(projection.parameters),
        "explained_variance_ratio": _json_safe_value(
            projection.explained_variance_ratio
        ),
    }


def _serialize_visual_analytics_report(
    report: VisualAnalyticsReport,
    metadata: ReportArtifactMetadata,
) -> dict[str, Any]:
    """Serializa a estrutura do relatório sem incluir as observações."""

    encoding = None

    if report.encoding is not None:
        encoding = {
            "channels": {
                channel.value: field_name
                for channel, field_name in report.encoding.channels.items()
            },
            "coordinated_views": list(report.encoding.coordinated_views),
            "encoded_dimensions": report.encoding.encoded_dimensions,
        }

    return {
        "experiment_id": report.experiment_id,
        "dataset": {
            "name": report.dataset_name,
            "version": report.dataset_version,
            "fingerprint": report.dataset_fingerprint,
        },
        "created_at": report.created_at.isoformat(),
        "fields": [_serialize_visual_field(field) for field in report.fields],
        "encoding": encoding,
        "projections": [
            _serialize_visual_projection_summary(projection)
            for projection in report.projections
        ],
        "observation_count": len(report.observations),
        "metadata": _json_safe_value(report.metadata),
        "artifact": {
            "schema_version": metadata.schema_version,
            "report_type": metadata.report_type,
            "report_id": metadata.report_id,
            "report_class": metadata.report_class,
            "dataset_version": metadata.dataset_version,
            "dataset_fingerprint": metadata.dataset_fingerprint,
            "report_sha256": metadata.report_sha256,
            "report_size_bytes": metadata.report_size_bytes,
            "created_at": metadata.created_at,
            "environment": _json_safe_value(metadata.environment),
        },
    }


def _serialize_visual_observation(
    observation: VisualObservation,
) -> dict[str, Any]:
    """Serializa uma observação individual."""

    return {
        "observation_id": observation.observation_id,
        "split": observation.split.value,
        "timestamp": (
            observation.timestamp.isoformat()
            if observation.timestamp is not None
            else None
        ),
        "values": _json_safe_value(observation.values),
    }


def _serialize_projection_point(
    point: ProjectionPoint,
) -> dict[str, Any]:
    """Serializa as coordenadas de um ponto projetado."""

    return {
        "observation_id": point.observation_id,
        "coordinates": list(point.coordinates),
    }


def _load_visual_analytics_context(
    experiment_id: str,
    history_store: ExperimentHistoryStore,
    report_store: ReportArtifactStore,
) -> tuple[
    ExperimentHistoryRecord,
    VisualAnalyticsReport,
    ReportArtifactMetadata,
]:
    """Carrega e valida o relatório visual associado a um experimento.

    Regras:
    - O experimento precisa existir no histórico.
    - Apenas experimentos concluídos podem disponibilizar o relatório.
    - O relatório é reconstruído pelo repositório, que verifica seu SHA-256.
    - A identidade e a proveniência do relatório devem corresponder
      ao registro persistido do experimento.
    """

    try:
        record = history_store.get_experiment(experiment_id)

    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Experimento não encontrado.",
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Identificador de experimento inválido.",
        ) from exc

    except HistoryError as exc:
        _raise_history_error(
            exc,
            event="ml_visual_analytics_history_failed",
            public_message="Não foi possível consultar o histórico do experimento.",
        )

    if record.status != ExperimentStatus.COMPLETED:
        raise HTTPException(
            status_code=409,
            detail="O relatório visual só está disponível para experimentos concluídos.",
        )

    try:
        report = report_store.load_visual_analytics_report(experiment_id)
        metadata = report_store.load_metadata(
            "visual_analytics",
            experiment_id,
        )

    except ReportArtifactNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Relatório de Visual Analytics não encontrado para este experimento.",
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Identificador de relatório inválido.",
        ) from exc

    except (ReportArtifactError, OSError) as exc:
        _raise_report_artifact_error(
            exc,
            event="ml_visual_analytics_artifact_failed",
            experiment_id=experiment_id,
        )

    config = record.config

    provenance_matches = (
        metadata.report_type == "visual_analytics"
        and metadata.report_id == experiment_id
        and metadata.report_class == "VisualAnalyticsReport"
        and report.experiment_id == experiment_id
        and metadata.dataset_version == config.dataset_version
        and report.dataset_version == config.dataset_version
        and metadata.dataset_fingerprint.lower()
        == str(config.dataset_fingerprint).lower()
        and report.dataset_fingerprint.lower()
        == str(config.dataset_fingerprint).lower()
        and report.dataset_name == config.dataset_name
    )

    if not provenance_matches:
        logger.error(
            "A proveniência do relatório visual diverge do histórico do experimento.",
            extra={
                "event": "ml_visual_analytics_provenance_mismatch",
                "experiment_id": experiment_id,
            },
        )

        raise HTTPException(
            status_code=500,
            detail="O relatório visual não corresponde à proveniência do experimento.",
        )

    return record, report, metadata


@router.get("/health")
def get_ml_health(
    history_store: ExperimentHistoryStore = Depends(get_history_store),
):
    """Verifica a disponibilidade básica do subsistema ML.

    A verificação do dataset limita-se à existência do arquivo. Não carrega
    os registros nem recalcula fingerprints durante uma requisição
    de health check.
    """

    dataset_available = FilePath(DEFAULT_DB_PATH).expanduser().is_file()
    dependencies_available = find_spec("sklearn") is not None

    history_available = False
    experiment_count: int | None = None

    try:
        experiment_count = history_store.count_experiments()
        history_available = True

    except Exception:
        logger.exception(
            "Falha ao verificar o histórico do subsistema ML.",
            extra={"event": "ml_health_history_failed"},
        )

    checks = {
        "dataset_file": ("available" if dataset_available else "missing"),
        "history_store": ("available" if history_available else "unavailable"),
        "ml_dependencies": ("available" if dependencies_available else "missing"),
    }

    available = all(
        (
            dataset_available,
            history_available,
            dependencies_available,
        )
    )

    return {
        "status": "available" if available else "degraded",
        "checks": checks,
        "experiment_count": experiment_count,
    }


@router.post(
    "/experiments",
    status_code=202,
)
def submit_ml_experiment(
    payload: MLExperimentSubmissionRequest,
    response: Response,
    execution_manager: ExperimentExecutionManager = Depends(get_execution_manager),
):
    """Submete um experimento autorizado à fila de execução.

    O identificador é gerado pelo servidor. O cliente não pode fornecer
    caminhos, estimadores, hiperparâmetros ou código executável.

    A versão do dataset é limitada às opções autorizadas pelo backend.
    Quando omitida, utiliza v1 para preservar a compatibilidade.
    """

    try:
        execution = execution_manager.submit(
            experiment_type=payload.experiment_type,
            random_seed=payload.random_seed,
            dataset_version=payload.dataset_version,
        )

    except ExecutionCapacityError as exc:
        logger.warning(
            "Fila de execução ML sem capacidade disponível.",
            extra={
                "event": "ml_execution_capacity_reached",
                "dataset_version": payload.dataset_version,
            },
        )

        raise HTTPException(
            status_code=429,
            detail="Limite de execuções atingido. Tente novamente mais tarde.",
            headers={"Retry-After": "5"},
        ) from exc

    except ExecutionClosedError as exc:
        logger.exception(
            "O serviço de execução ML está encerrado.",
            extra={
                "event": "ml_execution_service_closed",
                "dataset_version": payload.dataset_version,
            },
        )

        raise HTTPException(
            status_code=503,
            detail="O serviço de execução ML está temporariamente indisponível.",
        ) from exc

    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail="Parâmetros de execução inválidos.",
        ) from exc

    execution_id = execution.experiment_id
    status_url = f"/ml/executions/{execution_id}"
    experiment_url = f"/ml/experiments/{execution_id}"

    response.headers["Location"] = status_url

    return {
        "execution": _serialize_execution(execution),
        "status_url": status_url,
        "experiment_url": experiment_url,
    }


@router.get("/executions/{execution_id}")
def get_ml_execution(
    execution_id: str = Path(
        min_length=1,
        max_length=128,
    ),
    execution_manager: ExperimentExecutionManager = Depends(get_execution_manager),
):
    """Consulta o estado de uma execução mantida pelo gerenciador local.

    O estado de execução é mantido em memória pelo processo da API.
    O histórico persistente do experimento fica disponível separadamente
    no endpoint de detalhes do experimento.
    """

    execution = execution_manager.get(execution_id)

    if execution is None:
        raise HTTPException(
            status_code=404,
            detail="Execução não encontrada ou não disponível neste processo.",
        )

    return _serialize_execution(execution)


@router.get("/experiments")
def list_ml_experiments(
    limit: int = Query(default=20, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
    status: ExperimentStatus | None = Query(default=None),
    task_type: MLTaskType | None = Query(default=None),
    history_store: ExperimentHistoryStore = Depends(get_history_store),
):
    """Lista experimentos ML com filtros e paginação."""

    filters = {
        "status": status,
        "task_type": task_type,
    }

    try:
        total = history_store.count_experiments(**filters)

        records = history_store.list_experiments(
            limit=limit,
            offset=offset,
            **filters,
        )

        return {
            "items": [_serialize_experiment(record) for record in records],
            "pagination": {
                "limit": limit,
                "offset": offset,
                "total": total,
                "has_more": offset + len(records) < total,
            },
            "filters": {
                "status": status.value if status is not None else None,
                "task_type": task_type.value if task_type is not None else None,
            },
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HistoryError as exc:
        _raise_history_error(
            exc,
            event="ml_experiment_list_failed",
            public_message="Não foi possível consultar o histórico de experimentos.",
        )


@router.get("/experiments/{experiment_id}")
def get_ml_experiment(
    experiment_id: str = Path(
        min_length=1,
        max_length=128,
    ),
    history_store: ExperimentHistoryStore = Depends(get_history_store),
):
    """Recupera os detalhes de um experimento ML."""

    try:
        record = history_store.get_experiment(experiment_id)

    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Experimento não encontrado.",
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except HistoryError as exc:
        _raise_history_error(
            exc,
            event="ml_experiment_retrieval_failed",
            public_message="Não foi possível recuperar o experimento.",
        )

    return _serialize_experiment(record)


@router.get("/experiments/{experiment_id}/visual-analytics")
def get_ml_visual_analytics(
    experiment_id: str = Path(
        min_length=1,
        max_length=128,
    ),
    history_store: ExperimentHistoryStore = Depends(get_history_store),
    report_store: ReportArtifactStore = Depends(get_report_store),
):
    """Recupera a estrutura e os metadados de um relatório visual.

    As observações e os pontos das projeções são disponibilizados
    em endpoints paginados separados.
    """

    _, report, metadata = _load_visual_analytics_context(
        experiment_id,
        history_store,
        report_store,
    )

    return _serialize_visual_analytics_report(
        report,
        metadata,
    )


@router.get("/experiments/{experiment_id}/visual-analytics/observations")
def get_ml_visual_analytics_observations(
    experiment_id: str = Path(
        min_length=1,
        max_length=128,
    ),
    limit: int = Query(
        default=50,
        ge=1,
        le=MAX_VISUAL_ANALYTICS_PAGE_SIZE,
    ),
    offset: int = Query(
        default=0,
        ge=0,
    ),
    split: EvaluationSplit | None = Query(default=None),
    history_store: ExperimentHistoryStore = Depends(get_history_store),
    report_store: ReportArtifactStore = Depends(get_report_store),
):
    """Recupera observações do relatório visual com paginação.

    O filtro opcional 'split' permite consultar separadamente conjuntos
    de treino, validação, holdout, teste ou origem desconhecida.

    A paginação padrão continua utilizando até 100 registros. O limite
    ampliado permite que recursos temporais do Visual Analytics carreguem
    conjuntos maiores em uma única consulta, sem alterar os limites das
    demais rotas da API.

    O relatório JSON é reconstruído integralmente pelo repositório.
    """

    _, report, _ = _load_visual_analytics_context(
        experiment_id,
        history_store,
        report_store,
    )

    observations = report.observations

    if split is not None:
        observations = tuple(
            observation for observation in observations if observation.split == split
        )

    total = len(observations)
    page = observations[offset : offset + limit]

    return {
        "experiment_id": experiment_id,
        "items": [_serialize_visual_observation(observation) for observation in page],
        "pagination": {
            "limit": limit,
            "offset": offset,
            "total": total,
            "has_more": offset + len(page) < total,
        },
        "filters": {
            "split": split.value if split is not None else None,
        },
    }


@router.get(
    "/experiments/{experiment_id}/visual-analytics/projections/{projection_name}/points"
)
def get_ml_visual_projection_points(
    experiment_id: str = Path(
        min_length=1,
        max_length=128,
    ),
    projection_name: str = Path(
        min_length=1,
        max_length=128,
    ),
    limit: int = Query(
        default=50,
        ge=1,
        le=MAX_PAGE_SIZE,
    ),
    offset: int = Query(
        default=0,
        ge=0,
    ),
    history_store: ExperimentHistoryStore = Depends(get_history_store),
    report_store: ReportArtifactStore = Depends(get_report_store),
):
    """Recupera pontos de uma projeção com paginação.

    Cada ponto mantém seu observation_id original, permitindo relacionar
    as coordenadas projetadas às observações do relatório.
    """

    _, report, _ = _load_visual_analytics_context(
        experiment_id,
        history_store,
        report_store,
    )

    projection = next(
        (item for item in report.projections if item.name == projection_name),
        None,
    )

    if projection is None:
        raise HTTPException(
            status_code=404,
            detail="Projeção não encontrada neste relatório.",
        )

    total = len(projection.points)
    page = projection.points[offset : offset + limit]

    return {
        "experiment_id": experiment_id,
        "projection": {
            "name": projection.name,
            "method": projection.method.value,
            "dimensions": projection.dimensions,
            "parameters": _json_safe_value(projection.parameters),
            "explained_variance_ratio": _json_safe_value(
                projection.explained_variance_ratio
            ),
        },
        "items": [_serialize_projection_point(point) for point in page],
        "pagination": {
            "limit": limit,
            "offset": offset,
            "total": total,
            "has_more": offset + len(page) < total,
        },
    }


__all__ = [
    "MLExperimentSubmissionRequest",
    "get_execution_manager",
    "get_history_store",
    "get_ml_experiment",
    "get_ml_execution",
    "get_ml_health",
    "get_ml_visual_analytics",
    "get_ml_visual_analytics_observations",
    "get_ml_visual_projection_points",
    "get_report_store",
    "list_ml_experiments",
    "router",
    "submit_ml_experiment",
]
