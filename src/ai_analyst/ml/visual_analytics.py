"""Contratos imutáveis para Visual Analytics multidimensional em ML.

Define:
- Metadados tipados das variáveis visuais.
- Observações individuais e seus conjuntos de avaliação.
- Projeções bidimensionais e tridimensionais.
- Associação entre coordenadas projetadas e observações originais.
- Canais de codificação visual e visões coordenadas.
- Relatórios com proveniência do experimento e do dataset.

Este módulo não depende de bibliotecas de visualização ou de estimadores
de Machine Learning.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, StrEnum
from math import isfinite
from types import MappingProxyType
from typing import Any, TypeVar

from .schemas import FeatureAvailabilityMode, PredictionMoment
from .serialization import freeze_json_value, json_safe

_SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_SUPPORTED_DATASET_VERSIONS = frozenset({"v1", "v2"})

_EnumType = TypeVar("_EnumType", bound=Enum)


class VisualValueType(StrEnum):
    """Tipos de valores aceitos nas variáveis visuais."""

    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"
    DATETIME = "datetime"


class VisualFieldRole(StrEnum):
    """Papel semântico de uma variável no experimento."""

    FEATURE = "feature"
    TARGET = "target"
    PREDICTION = "prediction"
    RESIDUAL = "residual"
    IDENTIFIER = "identifier"
    METADATA = "metadata"


class EvaluationSplit(StrEnum):
    """Origem de uma observação no processo de avaliação."""

    TRAIN = "train"
    VALIDATION = "validation"
    HOLDOUT = "holdout"
    TEST = "test"
    UNKNOWN = "unknown"


class ProjectionMethod(StrEnum):
    """Métodos de projeção multidimensional suportados."""

    PCA = "pca"
    UMAP = "umap"
    TSNE = "tsne"


class VisualChannel(StrEnum):
    """Canais de codificação visual."""

    X = "x"
    Y = "y"
    Z = "z"
    COLOR = "color"
    SIZE = "size"
    SHAPE = "shape"
    OPACITY = "opacity"
    TIME = "time"


def _required_text(value: Any, field_name: str) -> str:
    """Valida e normaliza um texto obrigatório."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' deve ser um texto não vazio.")

    return value.strip()


def _optional_text(value: Any, field_name: str) -> str | None:
    """Valida e normaliza um texto opcional."""

    if value is None:
        return None

    if not isinstance(value, str):
        raise TypeError(f"'{field_name}' deve ser uma string ou None.")

    normalized = value.strip()
    return normalized or None


def _coerce_enum(
    value: Any,
    enum_type: type[_EnumType],
    field_name: str,
) -> _EnumType:
    """Converte um valor para o enum correspondente."""

    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(str(member.value) for member in enum_type)
        raise ValueError(
            f"'{field_name}' inválido: {value!r}. Valores permitidos: {allowed}."
        ) from exc


def _validate_identifier(value: Any, field_name: str) -> str:
    """Valida identificadores estáveis utilizados nos contratos."""

    normalized = _required_text(value, field_name)

    if not _IDENTIFIER_PATTERN.fullmatch(normalized):
        raise ValueError(
            f"'{field_name}' deve conter de 1 a 256 caracteres "
            "alfanuméricos, pontos, hífens, underscores ou dois-pontos."
        )

    return normalized


def _validate_sha256(value: Any, field_name: str) -> str:
    """Valida e normaliza um fingerprint SHA-256."""

    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(
            f"'{field_name}' deve conter um hash hexadecimal SHA-256 válido."
        )

    return value.lower()


def _validate_timestamp(
    value: Any,
    field_name: str,
) -> datetime:
    """Exige datetime com informação de fuso horário."""

    if not isinstance(value, datetime):
        raise TypeError(f"'{field_name}' deve ser datetime.")

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"'{field_name}' deve possuir fuso horário.")

    return value


def _normalize_numeric(
    value: Any,
    field_name: str,
) -> float:
    """Converte um número para float finito, rejeitando booleanos."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"'{field_name}' deve ser numérico.")

    normalized = float(value)

    if not isfinite(normalized):
        raise ValueError(f"'{field_name}' deve ser finito.")

    return normalized


def _normalize_field_value(
    value: Any,
    value_type: VisualValueType,
    field_name: str,
) -> Any:
    """Valida um valor individual de acordo com seu tipo declarado."""

    if value is None:
        return None

    if value_type is VisualValueType.NUMERIC:
        return _normalize_numeric(value, field_name)

    if value_type is VisualValueType.CATEGORICAL:
        if not isinstance(value, str):
            raise TypeError(f"'{field_name}' deve ser texto categórico.")

        return value

    if value_type is VisualValueType.BOOLEAN:
        if not isinstance(value, bool):
            raise TypeError(f"'{field_name}' deve ser booleano.")

        return value

    if value_type is VisualValueType.DATETIME:
        if not isinstance(value, str):
            raise TypeError(f"'{field_name}' deve ser uma data ISO 8601 em texto.")

        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                f"'{field_name}' contém uma data ISO 8601 inválida."
            ) from exc

        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"'{field_name}' deve conter uma data com fuso horário.")

        return parsed.isoformat()

    raise ValueError(f"Tipo visual não suportado: {value_type!r}.")


def _normalize_string_mapping(
    value: Mapping[str, Any],
    field_name: str,
) -> dict[str, Any]:
    """Normaliza chaves textuais e rejeita duplicidades."""

    normalized: dict[str, Any] = {}

    for key, item in value.items():
        normalized_key = _required_text(key, f"{field_name}.key")

        if normalized_key in normalized:
            raise ValueError(
                f"'{field_name}' contém chaves duplicadas após normalização: "
                f"'{normalized_key}'."
            )

        normalized[normalized_key] = item

    return normalized


@dataclass(frozen=True, slots=True)
class VisualFieldDefinition:
    """Definição semântica e tipada de uma variável visual.

    Os metadados temporais identificam quando uma feature fica disponível
    e sob qual condição de disponibilidade.

    Ambos são opcionais para permitir:
    - Campos que não representam entradas do modelo.
    - Relatórios antigos que não registravam a disponibilidade temporal.
    - Features cuja proveniência temporal ainda não foi estabelecida.

    Quando informados, os dois metadados devem estar presentes e o campo
    deve possuir o papel FEATURE.
    """

    name: str
    value_type: VisualValueType
    role: VisualFieldRole
    source: str
    description: str = ""
    unit: str | None = None
    available_at: PredictionMoment | None = None
    availability_mode: FeatureAvailabilityMode | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _required_text(self.name, "name"))
        object.__setattr__(
            self,
            "value_type",
            _coerce_enum(self.value_type, VisualValueType, "value_type"),
        )
        object.__setattr__(
            self,
            "role",
            _coerce_enum(self.role, VisualFieldRole, "role"),
        )
        object.__setattr__(
            self,
            "source",
            _required_text(self.source, "source"),
        )

        if not isinstance(self.description, str):
            raise TypeError("'description' deve ser uma string.")

        object.__setattr__(self, "description", self.description.strip())
        object.__setattr__(self, "unit", _optional_text(self.unit, "unit"))

        available_at = (
            None
            if self.available_at is None
            else _coerce_enum(
                self.available_at,
                PredictionMoment,
                "available_at",
            )
        )
        availability_mode = (
            None
            if self.availability_mode is None
            else _coerce_enum(
                self.availability_mode,
                FeatureAvailabilityMode,
                "availability_mode",
            )
        )

        if (available_at is None) != (availability_mode is None):
            raise ValueError(
                "'available_at' e 'availability_mode' devem ser informados em conjunto."
            )

        if available_at is not None and self.role is not VisualFieldRole.FEATURE:
            raise ValueError(
                "Metadados de disponibilidade temporal só podem ser "
                "informados para campos com role FEATURE."
            )

        object.__setattr__(self, "available_at", available_at)
        object.__setattr__(self, "availability_mode", availability_mode)


@dataclass(frozen=True, slots=True)
class VisualObservation:
    """Observação individual associada às variáveis do relatório."""

    observation_id: str
    split: EvaluationSplit
    values: Mapping[str, Any]
    timestamp: datetime | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "observation_id",
            _validate_identifier(self.observation_id, "observation_id"),
        )
        object.__setattr__(
            self,
            "split",
            _coerce_enum(self.split, EvaluationSplit, "split"),
        )

        if self.timestamp is not None:
            object.__setattr__(
                self,
                "timestamp",
                _validate_timestamp(self.timestamp, "timestamp"),
            )

        if not isinstance(self.values, Mapping):
            raise TypeError("'values' deve ser um mapeamento.")

        normalized = _normalize_string_mapping(self.values, "values")
        safe_values = json_safe(normalized, "values")

        for name, value in safe_values.items():
            if value is not None and isinstance(value, (dict, list)):
                raise TypeError(f"O valor de '{name}' deve ser escalar ou None.")

        object.__setattr__(
            self,
            "values",
            freeze_json_value(safe_values),
        )


@dataclass(frozen=True, slots=True)
class ProjectionPoint:
    """Coordenadas projetadas de uma observação original."""

    observation_id: str
    coordinates: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "observation_id",
            _validate_identifier(self.observation_id, "observation_id"),
        )

        if isinstance(self.coordinates, (str, bytes, Mapping)):
            raise TypeError("'coordinates' deve ser uma sequência numérica.")

        try:
            coordinates = tuple(self.coordinates)
        except TypeError as exc:
            raise TypeError("'coordinates' deve ser uma sequência numérica.") from exc

        if len(coordinates) not in (2, 3):
            raise ValueError("'coordinates' deve conter exatamente 2 ou 3 dimensões.")

        normalized = tuple(
            _normalize_numeric(value, f"coordinates[{index}]")
            for index, value in enumerate(coordinates)
        )

        object.__setattr__(self, "coordinates", normalized)


@dataclass(frozen=True, slots=True)
class VisualProjection:
    """Projeção 2D ou 3D vinculada às observações originais."""

    name: str
    method: ProjectionMethod
    points: tuple[ProjectionPoint, ...]
    parameters: Mapping[str, Any] = field(default_factory=dict)
    explained_variance_ratio: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _required_text(self.name, "name"))
        object.__setattr__(
            self,
            "method",
            _coerce_enum(self.method, ProjectionMethod, "method"),
        )

        if isinstance(self.points, (str, bytes, Mapping)):
            raise TypeError("'points' deve ser uma coleção de ProjectionPoint.")

        try:
            points = tuple(self.points)
        except TypeError as exc:
            raise TypeError(
                "'points' deve ser uma coleção de ProjectionPoint."
            ) from exc

        if not points:
            raise ValueError("'points' não pode estar vazio.")

        if any(not isinstance(point, ProjectionPoint) for point in points):
            raise TypeError("Todos os elementos de 'points' devem ser ProjectionPoint.")

        dimensions = {len(point.coordinates) for point in points}

        if len(dimensions) != 1:
            raise ValueError(
                "Todos os pontos de uma projeção devem possuir "
                "a mesma quantidade de dimensões."
            )

        observation_ids = [point.observation_id for point in points]

        if len(observation_ids) != len(set(observation_ids)):
            raise ValueError("Uma projeção não pode conter observation_id duplicado.")

        object.__setattr__(self, "points", points)

        if not isinstance(self.parameters, Mapping):
            raise TypeError("'parameters' deve ser um mapeamento.")

        normalized_parameters = _normalize_string_mapping(
            self.parameters,
            "parameters",
        )
        safe_parameters = json_safe(normalized_parameters, "parameters")

        object.__setattr__(
            self,
            "parameters",
            freeze_json_value(safe_parameters),
        )

        if self.explained_variance_ratio is not None:
            if isinstance(
                self.explained_variance_ratio,
                (str, bytes, Mapping),
            ):
                raise TypeError(
                    "'explained_variance_ratio' deve ser uma sequência numérica."
                )

            try:
                ratios = tuple(self.explained_variance_ratio)
            except TypeError as exc:
                raise TypeError(
                    "'explained_variance_ratio' deve ser uma sequência numérica."
                ) from exc

            if len(ratios) != next(iter(dimensions)):
                raise ValueError(
                    "'explained_variance_ratio' deve possuir a mesma "
                    "quantidade de componentes da projeção."
                )

            normalized_ratios = tuple(
                _normalize_numeric(value, f"explained_variance_ratio[{index}]")
                for index, value in enumerate(ratios)
            )

            if any(value < 0 or value > 1 for value in normalized_ratios):
                raise ValueError(
                    "'explained_variance_ratio' deve conter valores entre 0 e 1."
                )

            if sum(normalized_ratios) > 1.0 + 1e-9:
                raise ValueError(
                    "A soma de 'explained_variance_ratio' não pode exceder 1."
                )

            if self.method is not ProjectionMethod.PCA:
                raise ValueError("'explained_variance_ratio' só é permitido para PCA.")

            object.__setattr__(
                self,
                "explained_variance_ratio",
                normalized_ratios,
            )

    @property
    def dimensions(self) -> int:
        """Retorna a quantidade de dimensões da projeção."""

        return len(self.points[0].coordinates)


@dataclass(frozen=True, slots=True)
class VisualEncoding:
    """Associação entre variáveis reais e canais de codificação visual.

    Os canais X, Y e Z representam coordenadas espaciais. Cor, tamanho,
    forma, opacidade e tempo representam variáveis adicionais.

    'coordinated_views' registra variáveis apresentadas em visualizações
    relacionadas, sem fingir que são novos eixos espaciais.
    """

    channels: Mapping[VisualChannel, str] = field(default_factory=dict)
    coordinated_views: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.channels, Mapping):
            raise TypeError("'channels' deve ser um mapeamento.")

        normalized_channels: dict[VisualChannel, str] = {}

        for channel, field_name in self.channels.items():
            normalized_channel = _coerce_enum(
                channel,
                VisualChannel,
                "channel",
            )
            normalized_field = _required_text(
                field_name,
                f"channels.{normalized_channel.value}",
            )

            if normalized_channel in normalized_channels:
                raise ValueError(
                    f"O canal '{normalized_channel.value}' está duplicado."
                )

            normalized_channels[normalized_channel] = normalized_field

        if isinstance(self.coordinated_views, (str, bytes, Mapping)):
            raise TypeError(
                "'coordinated_views' deve ser uma sequência de nomes de variáveis."
            )

        try:
            coordinated = tuple(
                _required_text(value, "coordinated_views[]")
                for value in self.coordinated_views
            )
        except TypeError as exc:
            raise TypeError(
                "'coordinated_views' deve ser uma sequência de nomes de variáveis."
            ) from exc

        if len(coordinated) != len(set(coordinated)):
            raise ValueError(
                "'coordinated_views' não pode conter variáveis duplicadas."
            )

        object.__setattr__(
            self,
            "channels",
            MappingProxyType(normalized_channels),
        )
        object.__setattr__(self, "coordinated_views", coordinated)

    @property
    def field_names(self) -> tuple[str, ...]:
        """Retorna os nomes de variáveis usados na codificação."""

        names = list(self.channels.values())

        for name in self.coordinated_views:
            if name not in names:
                names.append(name)

        return tuple(names)

    @property
    def encoded_dimensions(self) -> int:
        """Conta variáveis distintas representadas na codificação."""

        return len(self.field_names)


@dataclass(frozen=True, slots=True)
class VisualAnalyticsReport:
    """Relatório completo de observações e projeções visuais de um experimento."""

    experiment_id: str
    dataset_name: str
    dataset_version: str
    dataset_fingerprint: str
    fields: tuple[VisualFieldDefinition, ...]
    observations: tuple[VisualObservation, ...]
    projections: tuple[VisualProjection, ...] = ()
    encoding: VisualEncoding | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now().astimezone())
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "experiment_id",
            _validate_identifier(self.experiment_id, "experiment_id"),
        )
        object.__setattr__(
            self,
            "dataset_name",
            _required_text(self.dataset_name, "dataset_name"),
        )

        dataset_version = _required_text(
            self.dataset_version,
            "dataset_version",
        )

        if dataset_version not in _SUPPORTED_DATASET_VERSIONS:
            raise ValueError(
                "'dataset_version' inválida. Valores permitidos: "
                f"{', '.join(sorted(_SUPPORTED_DATASET_VERSIONS))}."
            )

        object.__setattr__(self, "dataset_version", dataset_version)
        object.__setattr__(
            self,
            "dataset_fingerprint",
            _validate_sha256(
                self.dataset_fingerprint,
                "dataset_fingerprint",
            ),
        )
        object.__setattr__(
            self,
            "created_at",
            _validate_timestamp(self.created_at, "created_at"),
        )

        if isinstance(self.fields, (str, bytes, Mapping)):
            raise TypeError("'fields' deve ser uma coleção de VisualFieldDefinition.")

        if isinstance(self.observations, (str, bytes, Mapping)):
            raise TypeError("'observations' deve ser uma coleção de VisualObservation.")

        if isinstance(self.projections, (str, bytes, Mapping)):
            raise TypeError("'projections' deve ser uma coleção de VisualProjection.")

        try:
            fields = tuple(self.fields)
            observations = tuple(self.observations)
            projections = tuple(self.projections)
        except TypeError as exc:
            raise TypeError(
                "Fields, observations e projections devem ser coleções."
            ) from exc

        if not fields:
            raise ValueError("'fields' não pode estar vazio.")

        if not observations:
            raise ValueError("'observations' não pode estar vazio.")

        if any(not isinstance(item, VisualFieldDefinition) for item in fields):
            raise TypeError(
                "Todos os elementos de 'fields' devem ser VisualFieldDefinition."
            )

        if any(not isinstance(item, VisualObservation) for item in observations):
            raise TypeError(
                "Todos os elementos de 'observations' devem ser VisualObservation."
            )

        if any(not isinstance(item, VisualProjection) for item in projections):
            raise TypeError(
                "Todos os elementos de 'projections' devem ser VisualProjection."
            )

        field_names = [item.name for item in fields]

        if len(field_names) != len(set(field_names)):
            raise ValueError("'fields' não pode conter nomes duplicados.")

        field_types = {item.name: item.value_type for item in fields}
        known_fields = set(field_names)

        observation_ids = [item.observation_id for item in observations]

        if len(observation_ids) != len(set(observation_ids)):
            raise ValueError("'observations' não pode conter observation_id duplicado.")

        known_observations = set(observation_ids)

        for observation in observations:
            unknown_values = set(observation.values).difference(known_fields)

            if unknown_values:
                raise ValueError(
                    f"A observação '{observation.observation_id}' contém "
                    f"variáveis não declaradas: {sorted(unknown_values)}."
                )

            for name, value in observation.values.items():
                _normalize_field_value(
                    value,
                    field_types[name],
                    f"observations.{observation.observation_id}.{name}",
                )

        projection_names = [item.name for item in projections]

        if len(projection_names) != len(set(projection_names)):
            raise ValueError("'projections' não pode conter nomes duplicados.")

        for projection in projections:
            unknown_ids = {
                point.observation_id for point in projection.points
            }.difference(known_observations)

            if unknown_ids:
                raise ValueError(
                    f"A projeção '{projection.name}' referencia observações "
                    f"inexistentes: {sorted(unknown_ids)[:5]}."
                )

        if self.encoding is not None:
            if not isinstance(self.encoding, VisualEncoding):
                raise TypeError("'encoding' deve ser VisualEncoding ou None.")

            unknown_encoding_fields = set(self.encoding.field_names).difference(
                known_fields
            )

            if unknown_encoding_fields:
                raise ValueError(
                    "A codificação visual referencia variáveis não declaradas: "
                    f"{sorted(unknown_encoding_fields)}."
                )

        if not isinstance(self.metadata, Mapping):
            raise TypeError("'metadata' deve ser um mapeamento.")

        normalized_metadata = _normalize_string_mapping(
            self.metadata,
            "metadata",
        )
        safe_metadata = json_safe(normalized_metadata, "metadata")

        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "projections", projections)
        object.__setattr__(
            self,
            "metadata",
            freeze_json_value(safe_metadata),
        )


__all__ = [
    "EvaluationSplit",
    "ProjectionMethod",
    "ProjectionPoint",
    "VisualAnalyticsReport",
    "VisualChannel",
    "VisualEncoding",
    "VisualFieldDefinition",
    "VisualFieldRole",
    "VisualObservation",
    "VisualProjection",
    "VisualValueType",
]
