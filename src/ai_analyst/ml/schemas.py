"""Contratos e tipos compartilhados pelo módulo de Machine Learning.

Define os tipos de problema, os instantes de previsão, a disponibilidade
temporal das features e os contratos de entrada e saída dos experimentos.

Este módulo não depende de scikit-learn ou statsmodels.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Any

from .serialization import freeze_json_value, json_safe

_SUPPORTED_DATASET_VERSIONS = frozenset({"v1", "v2"})

# Versão semântica: MAJOR.MINOR.PATCH, com pré-lançamento e build opcionais.
_MODEL_VERSION_PATTERN = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)

# Mantém o mesmo padrão de identificadores utilizado pelos runners de ML.
_EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class MLTaskType(StrEnum):
    """Tipos de problema suportados pelo módulo ML."""

    REGRESSION = "regression"
    FORECASTING = "forecasting"
    CLASSIFICATION = "classification"


class PredictionMoment(StrEnum):
    """Instantes conceituais em que uma previsão pode ser realizada.

    FORECAST_ORIGIN representa o instante de corte anterior ao período
    que será previsto, não uma etapa do ciclo de vida de um pedido.
    """

    FORECAST_ORIGIN = "forecast_origin"
    ORDER_CREATED = "order_created"
    COURIER_ASSIGNED = "courier_assigned"
    RESTAURANT_DEPARTURE = "restaurant_departure"
    DELIVERY_COMPLETED = "delivery_completed"


class FeatureAvailabilityMode(StrEnum):
    """Natureza da disponibilidade de uma feature.

    OPERATIONAL: informação disponível operacionalmente no instante definido.
    CONDITIONAL: informação cuja disponibilidade depende de uma condição
        operacional que deve ser verificada durante a construção da feature.
    RETROSPECTIVE: informação disponível exclusivamente para análises
        retrospectivas, não para previsões operacionais.
    """

    OPERATIONAL = "operational"
    CONDITIONAL = "conditional"
    RETROSPECTIVE = "retrospective"


class ExperimentStatus(StrEnum):
    """Estados possíveis de uma execução experimental."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_PREDICTION_MOMENT_ORDER: dict[PredictionMoment, int] = {
    PredictionMoment.FORECAST_ORIGIN: 0,
    PredictionMoment.ORDER_CREATED: 1,
    PredictionMoment.COURIER_ASSIGNED: 2,
    PredictionMoment.RESTAURANT_DEPARTURE: 3,
    PredictionMoment.DELIVERY_COMPLETED: 4,
}


def _required_text(value: Any, field_name: str) -> str:
    """Valida e normaliza um campo textual obrigatório."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' deve ser um texto não vazio.")

    return value.strip()


def _optional_text(value: Any, field_name: str) -> str | None:
    """Valida um campo textual opcional."""

    if value is None:
        return None

    if not isinstance(value, str):
        raise TypeError(f"'{field_name}' deve ser uma string ou None.")

    normalized = value.strip()
    return normalized or None


def _optional_dataset_version(value: Any) -> str | None:
    """Valida a versão opcional do dataset associada ao experimento.

    None é permitido para manter a compatibilidade com experimentos
    históricos que não registravam explicitamente a versão do dataset.
    """

    normalized = _optional_text(value, "dataset_version")

    if normalized is not None and normalized not in _SUPPORTED_DATASET_VERSIONS:
        allowed_values = ", ".join(sorted(_SUPPORTED_DATASET_VERSIONS))
        raise ValueError(
            f"'dataset_version' inválida: {normalized!r}. "
            f"Versões permitidas: {allowed_values}."
        )

    return normalized


def _optional_model_version(value: Any) -> str | None:
    """Valida a versão semântica opcional de um modelo.

    O formato esperado é MAJOR.MINOR.PATCH, com identificadores
    opcionais de pré-lançamento e build.

    None é permitido para manter compatibilidade com experimentos
    históricos e configurações que ainda não registram versão do modelo.
    """

    normalized = _optional_text(value, "model_version")

    if normalized is not None and not _MODEL_VERSION_PATTERN.fullmatch(normalized):
        raise ValueError(
            "'model_version' deve seguir o formato semântico "
            "MAJOR.MINOR.PATCH, com pré-lançamento e build opcionais."
        )

    return normalized


def _coerce_enum(
    value: Any,
    enum_type: type[StrEnum],
    field_name: str,
) -> StrEnum:
    """Converte um valor para um enum textual ou apresenta erro explícito."""

    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        allowed_values = ", ".join(member.value for member in enum_type)
        raise ValueError(
            f"'{field_name}' inválido: {value!r}. Valores permitidos: {allowed_values}."
        ) from exc


def _normalize_mapping_keys(
    value: Mapping[str, Any],
    field_name: str,
) -> dict[str, Any]:
    """Normaliza as chaves externas de um mapeamento textual.

    Remove espaços nas extremidades e rejeita chaves vazias ou duplicadas
    após a normalização.
    """

    normalized: dict[str, Any] = {}

    for key, item in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                f"Todas as chaves de '{field_name}' devem ser textos não vazios."
            )

        normalized_key = key.strip()

        if normalized_key in normalized:
            raise ValueError(
                f"'{field_name}' contém chaves duplicadas após normalização: "
                f"'{normalized_key}'."
            )

        normalized[normalized_key] = item

    return normalized


@dataclass(frozen=True, slots=True)
class FeatureDefinition:
    """Metadados e contrato temporal de uma feature.

    Attributes:
        name: Nome da coluna ou variável.
        source: Origem dos dados utilizados para construir a feature.
        available_at: Primeiro instante em que a informação está disponível.
        availability_mode: Indica se a disponibilidade é operacional,
            condicional ou exclusivamente retrospectiva.
        description: Descrição opcional da variável.
    """

    name: str
    source: str
    available_at: PredictionMoment
    availability_mode: FeatureAvailabilityMode = FeatureAvailabilityMode.OPERATIONAL
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _required_text(self.name, "name"))
        object.__setattr__(self, "source", _required_text(self.source, "source"))

        object.__setattr__(
            self,
            "available_at",
            _coerce_enum(
                self.available_at,
                PredictionMoment,
                "available_at",
            ),
        )

        object.__setattr__(
            self,
            "availability_mode",
            _coerce_enum(
                self.availability_mode,
                FeatureAvailabilityMode,
                "availability_mode",
            ),
        )

        if not isinstance(self.description, str):
            raise TypeError("'description' deve ser uma string.")

        object.__setattr__(self, "description", self.description.strip())


def validate_feature_availability(
    features: Sequence[FeatureDefinition],
    prediction_moment: PredictionMoment,
    *,
    allow_retrospective_features: bool = False,
) -> None:
    """Impede o uso de features indisponíveis no instante de previsão.

    Features retrospectivas exigem autorização explícita. Essa autorização
    identifica um experimento retrospectivo e não transforma a feature em
    informação operacional.

    Para features condicionais, esta função valida somente o limite temporal.
    A condição operacional específica deve ser verificada durante a construção
    ou seleção da feature.
    """

    moment = _coerce_enum(
        prediction_moment,
        PredictionMoment,
        "prediction_moment",
    )

    if not isinstance(allow_retrospective_features, bool):
        raise TypeError("'allow_retrospective_features' deve ser booleano.")

    for feature in features:
        if not isinstance(feature, FeatureDefinition):
            raise TypeError(
                "Todos os elementos de 'features' devem ser FeatureDefinition."
            )

        if feature.availability_mode is FeatureAvailabilityMode.RETROSPECTIVE:
            if not allow_retrospective_features:
                raise ValueError(
                    f"A feature '{feature.name}' é retrospectiva. "
                    "Para utilizá-la, habilite explicitamente "
                    "allow_retrospective_features."
                )
            continue

        feature_order = _PREDICTION_MOMENT_ORDER[feature.available_at]
        prediction_order = _PREDICTION_MOMENT_ORDER[moment]

        if feature_order > prediction_order:
            raise ValueError(
                f"A feature '{feature.name}' só está disponível em "
                f"'{feature.available_at.value}', depois do instante de "
                f"previsão '{moment.value}'. Isso caracteriza vazamento "
                "temporal de informação."
            )


@dataclass(frozen=True, slots=True)
class MLExperimentConfig:
    """Contrato de entrada e configuração reproduzível de um experimento."""

    experiment_id: str
    name: str
    task_type: MLTaskType
    dataset_name: str
    dataset_fingerprint: str
    target: str
    prediction_moment: PredictionMoment
    features: tuple[FeatureDefinition, ...]
    algorithm: str
    random_seed: int = 42
    generator_version: str | None = None
    code_version: str | None = None
    hyperparameters: Mapping[str, Any] = field(default_factory=dict)
    allow_retrospective_features: bool = False
    dataset_version: str | None = None
    model_version: str | None = None
    parent_experiment_id: str | None = None

    def __post_init__(self) -> None:
        text_fields = (
            "experiment_id",
            "name",
            "dataset_name",
            "dataset_fingerprint",
            "target",
            "algorithm",
        )

        for field_name in text_fields:
            object.__setattr__(
                self,
                field_name,
                _required_text(getattr(self, field_name), field_name),
            )

        object.__setattr__(
            self,
            "task_type",
            _coerce_enum(self.task_type, MLTaskType, "task_type"),
        )

        object.__setattr__(
            self,
            "prediction_moment",
            _coerce_enum(
                self.prediction_moment,
                PredictionMoment,
                "prediction_moment",
            ),
        )

        object.__setattr__(
            self,
            "generator_version",
            _optional_text(self.generator_version, "generator_version"),
        )

        object.__setattr__(
            self,
            "code_version",
            _optional_text(self.code_version, "code_version"),
        )

        object.__setattr__(
            self,
            "dataset_version",
            _optional_dataset_version(self.dataset_version),
        )

        object.__setattr__(
            self,
            "model_version",
            _optional_model_version(self.model_version),
        )

        normalized_parent_id = _optional_text(
            self.parent_experiment_id,
            "parent_experiment_id",
        )

        if normalized_parent_id is not None:
            if not _EXPERIMENT_ID_PATTERN.fullmatch(normalized_parent_id):
                raise ValueError(
                    "'parent_experiment_id' deve seguir o formato "
                    "de identificador de experimento suportado."
                )

            if normalized_parent_id == self.experiment_id:
                raise ValueError(
                    "'parent_experiment_id' não pode ser igual a 'experiment_id'."
                )

        object.__setattr__(
            self,
            "parent_experiment_id",
            normalized_parent_id,
        )

        if (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, int)
            or self.random_seed < 0
        ):
            raise ValueError("'random_seed' deve ser um inteiro não negativo.")

        if not isinstance(self.allow_retrospective_features, bool):
            raise TypeError("'allow_retrospective_features' deve ser booleano.")

        if isinstance(self.features, (str, bytes, Mapping)):
            raise TypeError("'features' deve ser uma coleção de FeatureDefinition.")

        try:
            normalized_features = tuple(self.features)
        except TypeError as exc:
            raise TypeError(
                "'features' deve ser uma coleção de FeatureDefinition."
            ) from exc

        if any(
            not isinstance(feature, FeatureDefinition)
            for feature in normalized_features
        ):
            raise TypeError(
                "Todos os elementos de 'features' devem ser FeatureDefinition."
            )

        feature_names = [feature.name for feature in normalized_features]

        if len(feature_names) != len(set(feature_names)):
            raise ValueError("'features' não pode conter nomes duplicados.")

        if self.target in feature_names:
            raise ValueError(
                f"A variável-alvo '{self.target}' não pode aparecer "
                "também como feature."
            )

        object.__setattr__(self, "features", normalized_features)

        validate_feature_availability(
            normalized_features,
            self.prediction_moment,
            allow_retrospective_features=self.allow_retrospective_features,
        )

        if not isinstance(self.hyperparameters, Mapping):
            raise TypeError("'hyperparameters' deve ser um mapeamento.")

        normalized_hyperparameters = _normalize_mapping_keys(
            self.hyperparameters,
            "hyperparameters",
        )

        safe_hyperparameters = json_safe(
            normalized_hyperparameters,
            "hyperparameters",
        )

        object.__setattr__(
            self,
            "hyperparameters",
            freeze_json_value(safe_hyperparameters),
        )


@dataclass(frozen=True, slots=True)
class MLExperimentResult:
    """Contrato de saída de uma execução experimental."""

    experiment_id: str
    status: ExperimentStatus
    metrics: Mapping[str, float | None] = field(default_factory=dict)
    artifact_path: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "experiment_id",
            _required_text(self.experiment_id, "experiment_id"),
        )

        object.__setattr__(
            self,
            "status",
            _coerce_enum(self.status, ExperimentStatus, "status"),
        )

        object.__setattr__(
            self,
            "artifact_path",
            _optional_text(self.artifact_path, "artifact_path"),
        )

        object.__setattr__(
            self,
            "error_message",
            _optional_text(self.error_message, "error_message"),
        )

        if not isinstance(self.metrics, Mapping):
            raise TypeError("'metrics' deve ser um mapeamento.")

        normalized_metrics: dict[str, float | None] = {}

        for metric_name, metric_value in self.metrics.items():
            normalized_name = _required_text(metric_name, "metric_name")

            if normalized_name in normalized_metrics:
                raise ValueError(
                    "'metrics' contém nomes duplicados após normalização: "
                    f"'{normalized_name}'."
                )

            if metric_value is None:
                normalized_metrics[normalized_name] = None
                continue

            if isinstance(metric_value, bool) or not isinstance(
                metric_value,
                (int, float),
            ):
                raise TypeError(
                    f"A métrica '{normalized_name}' deve ser numérica ou None."
                )

            normalized_value = float(metric_value)

            if not isfinite(normalized_value):
                raise ValueError(f"A métrica '{normalized_name}' deve ser finita.")

            normalized_metrics[normalized_name] = normalized_value

        object.__setattr__(
            self,
            "metrics",
            freeze_json_value(normalized_metrics),
        )


__all__ = [
    "ExperimentStatus",
    "FeatureAvailabilityMode",
    "FeatureDefinition",
    "MLExperimentConfig",
    "MLExperimentResult",
    "MLTaskType",
    "PredictionMoment",
    "validate_feature_availability",
]
