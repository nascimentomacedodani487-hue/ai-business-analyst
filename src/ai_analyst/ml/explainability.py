"""Contratos imutáveis de explicabilidade e rastreabilidade para experimentos ML."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from ai_analyst.ml.schemas import MLTaskType

EXPLAINABILITY_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SelectionDirection(str, Enum):
    """Direção de otimização utilizada na seleção de modelos."""

    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"


# ---------------------------------------------------------------------------
# Validação e normalização
# ---------------------------------------------------------------------------


def _normalize_text(
    value: Any,
    *,
    field_name: str,
    allow_none: bool = False,
) -> str | None:
    """Normaliza texto e rejeita valores vazios ou tipos incompatíveis."""

    if value is None and allow_none:
        return None

    if not isinstance(value, str):
        raise TypeError(f"{field_name} deve ser uma string.")

    normalized = value.strip()

    if not normalized:
        raise ValueError(f"{field_name} não pode ser vazio.")

    return normalized


def _normalize_enum(
    value: Any,
    enum_type: type[Enum],
    *,
    field_name: str,
) -> Enum:
    """Converte valores para enums sem aceitar valores desconhecidos."""

    if isinstance(value, enum_type):
        return value

    if not isinstance(value, str):
        raise TypeError(f"{field_name} deve ser uma string ou {enum_type.__name__}.")

    try:
        return enum_type(value)
    except ValueError as exc:
        valid_values = ", ".join(item.value for item in enum_type)
        raise ValueError(
            f"{field_name} inválido. Valores permitidos: {valid_values}."
        ) from exc


def _normalize_number(
    value: Any,
    *,
    field_name: str,
    allow_none: bool = False,
) -> float | None:
    """Converte números para float e rejeita valores não finitos."""

    if value is None and allow_none:
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} deve ser numérico.")

    normalized = float(value)

    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} deve ser finito.")

    return normalized


def _normalize_positive_int(
    value: Any,
    *,
    field_name: str,
    allow_none: bool = False,
) -> int | None:
    """Valida um inteiro estritamente positivo."""

    if value is None and allow_none:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} deve ser um inteiro.")

    if value <= 0:
        raise ValueError(f"{field_name} deve ser maior que zero.")

    return value


def _normalize_nonnegative_int(
    value: Any,
    *,
    field_name: str,
    allow_none: bool = False,
) -> int | None:
    """Valida um inteiro maior ou igual a zero."""

    if value is None and allow_none:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} deve ser um inteiro.")

    if value < 0:
        raise ValueError(f"{field_name} não pode ser negativo.")

    return value


def _normalize_rate(
    value: Any,
    *,
    field_name: str,
    allow_none: bool = True,
) -> float | None:
    """Valida uma taxa no intervalo fechado de zero a um."""

    normalized = _normalize_number(
        value,
        field_name=field_name,
        allow_none=allow_none,
    )

    if normalized is not None and not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{field_name} deve estar entre zero e um.")

    return normalized


def _freeze_json(
    value: Any,
    *,
    field_name: str,
    ancestors: set[int] | None = None,
) -> Any:
    """Valida e congela recursivamente um valor compatível com JSON."""

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} contém um número não finito.")
        return value

    if ancestors is None:
        ancestors = set()

    if isinstance(value, Mapping):
        object_id = id(value)

        if object_id in ancestors:
            raise ValueError(f"{field_name} contém uma referência circular.")

        ancestors.add(object_id)

        try:
            frozen: dict[str, Any] = {}

            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"{field_name} contém uma chave que não é string.")

                if not key.strip():
                    raise ValueError(f"{field_name} contém uma chave vazia.")

                if key in frozen:
                    raise ValueError(f"{field_name} contém chaves duplicadas: {key}.")

                frozen[key] = _freeze_json(
                    item,
                    field_name=f"{field_name}.{key}",
                    ancestors=ancestors,
                )

            return MappingProxyType(frozen)

        finally:
            ancestors.remove(object_id)

    if isinstance(value, (list, tuple)):
        object_id = id(value)

        if object_id in ancestors:
            raise ValueError(f"{field_name} contém uma referência circular.")

        ancestors.add(object_id)

        try:
            return tuple(
                _freeze_json(
                    item,
                    field_name=f"{field_name}[{index}]",
                    ancestors=ancestors,
                )
                for index, item in enumerate(value)
            )

        finally:
            ancestors.remove(object_id)

    raise TypeError(
        f"{field_name} contém valor incompatível com JSON: {type(value).__name__}."
    )


def _thaw_json(value: Any) -> Any:
    """Converte estruturas imutáveis em estruturas JSON serializáveis."""

    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}

    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]

    return value


def _normalize_json_mapping(
    value: Any,
    *,
    field_name: str,
) -> Mapping[str, Any]:
    """Valida um objeto JSON e retorna uma cópia profundamente imutável."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} deve ser um mapeamento.")

    frozen = _freeze_json(value, field_name=field_name)

    if not isinstance(frozen, Mapping):
        raise TypeError(f"{field_name} deve ser um objeto JSON.")

    return frozen


def _normalize_sequence(
    value: Any,
    *,
    field_name: str,
    item_type: type,
) -> tuple:
    """Converte uma coleção em tupla e valida os tipos de seus elementos."""

    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{field_name} deve ser uma coleção de itens.")

    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} deve ser uma lista ou tupla.")

    normalized = tuple(value)

    if not all(isinstance(item, item_type) for item in normalized):
        raise TypeError(
            f"Todos os elementos de {field_name} devem ser {item_type.__name__}."
        )

    return normalized


def _normalize_numeric_mapping(
    value: Any,
    *,
    field_name: str,
) -> Mapping[str, float]:
    """Valida e congela um mapeamento de identificadores para números."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} deve ser um mapeamento.")

    normalized: dict[str, float] = {}

    for key, item in value.items():
        normalized_key = _normalize_text(
            key,
            field_name=f"{field_name}.key",
        )

        normalized[normalized_key] = _normalize_number(
            item,
            field_name=f"{field_name}.{normalized_key}",
        )

    return MappingProxyType(normalized)


def _validated_payload(
    value: Any,
    *,
    field_name: str,
    allowed_fields: set[str],
    required_fields: set[str],
) -> dict[str, Any]:
    """Valida a estrutura de um objeto recebido durante a reconstrução."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} deve ser um objeto JSON.")

    payload = dict(value)

    if not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{field_name} contém nomes de campos inválidos.")

    unknown_fields = set(payload) - allowed_fields

    if unknown_fields:
        names = ", ".join(sorted(unknown_fields))
        raise ValueError(f"{field_name} contém campos desconhecidos: {names}.")

    missing_fields = required_fields - set(payload)

    if missing_fields:
        names = ", ".join(sorted(missing_fields))
        raise ValueError(f"{field_name} não contém campos obrigatórios: {names}.")

    return payload


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Rejeita chaves duplicadas durante a leitura de JSON."""

    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contém chave duplicada: {key}.")

        result[key] = value

    return result


def _reject_json_constant(value: str) -> None:
    """Rejeita NaN e Infinity, que não pertencem ao JSON padrão."""

    raise ValueError(f"JSON contém constante numérica inválida: {value}.")


# ---------------------------------------------------------------------------
# Evidências da seleção de modelos
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelCandidateScore:
    """Resultado quantitativo de um modelo candidato."""

    model_name: str
    score: float
    rank: int
    window_scores: Mapping[str, float] = field(default_factory=dict)
    sample_count: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "model_name",
            _normalize_text(self.model_name, field_name="model_name"),
        )
        object.__setattr__(
            self,
            "score",
            _normalize_number(self.score, field_name="score"),
        )
        object.__setattr__(
            self,
            "rank",
            _normalize_positive_int(self.rank, field_name="rank"),
        )
        object.__setattr__(
            self,
            "window_scores",
            _normalize_numeric_mapping(
                self.window_scores,
                field_name="window_scores",
            ),
        )
        object.__setattr__(
            self,
            "sample_count",
            _normalize_positive_int(
                self.sample_count,
                field_name="sample_count",
                allow_none=True,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "score": self.score,
            "rank": self.rank,
            "window_scores": dict(self.window_scores),
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelCandidateScore:
        payload = _validated_payload(
            value,
            field_name="ModelCandidateScore",
            allowed_fields={
                "model_name",
                "score",
                "rank",
                "window_scores",
                "sample_count",
            },
            required_fields={
                "model_name",
                "score",
                "rank",
            },
        )

        return cls(**payload)


@dataclass(frozen=True, slots=True)
class ModelSelectionExplanation:
    """Explica a escolha do modelo com critérios e resultados comparativos."""

    selected_model: str
    metric_name: str
    direction: SelectionDirection | str
    selection_rule: str
    selected_score: float
    rationale: str
    candidates: tuple[ModelCandidateScore, ...] = ()
    window_count: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "selected_model",
            _normalize_text(self.selected_model, field_name="selected_model"),
        )
        object.__setattr__(
            self,
            "metric_name",
            _normalize_text(self.metric_name, field_name="metric_name"),
        )
        object.__setattr__(
            self,
            "direction",
            _normalize_enum(
                self.direction,
                SelectionDirection,
                field_name="direction",
            ),
        )
        object.__setattr__(
            self,
            "selection_rule",
            _normalize_text(self.selection_rule, field_name="selection_rule"),
        )
        object.__setattr__(
            self,
            "selected_score",
            _normalize_number(
                self.selected_score,
                field_name="selected_score",
            ),
        )
        object.__setattr__(
            self,
            "rationale",
            _normalize_text(self.rationale, field_name="rationale"),
        )

        candidates = _normalize_sequence(
            self.candidates,
            field_name="candidates",
            item_type=ModelCandidateScore,
        )

        candidate_names = [candidate.model_name for candidate in candidates]

        if len(candidate_names) != len(set(candidate_names)):
            raise ValueError("candidates contém modelos duplicados.")

        selected_candidate = next(
            (
                candidate
                for candidate in candidates
                if candidate.model_name == self.selected_model
            ),
            None,
        )

        if candidates and selected_candidate is None:
            raise ValueError("O modelo selecionado deve estar presente em candidates.")

        if selected_candidate is not None and not math.isclose(
            selected_candidate.score,
            self.selected_score,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "selected_score não corresponde ao score do modelo selecionado."
            )

        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(
            self,
            "window_count",
            _normalize_positive_int(
                self.window_count,
                field_name="window_count",
                allow_none=True,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_model": self.selected_model,
            "metric_name": self.metric_name,
            "direction": self.direction.value,
            "selection_rule": self.selection_rule,
            "selected_score": self.selected_score,
            "rationale": self.rationale,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "window_count": self.window_count,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelSelectionExplanation:
        payload = _validated_payload(
            value,
            field_name="ModelSelectionExplanation",
            allowed_fields={
                "selected_model",
                "metric_name",
                "direction",
                "selection_rule",
                "selected_score",
                "rationale",
                "candidates",
                "window_count",
            },
            required_fields={
                "selected_model",
                "metric_name",
                "direction",
                "selection_rule",
                "selected_score",
                "rationale",
            },
        )

        if "candidates" in payload:
            payload["candidates"] = tuple(
                ModelCandidateScore.from_dict(item)
                if isinstance(item, Mapping)
                else item
                for item in payload["candidates"]
            )

        return cls(**payload)


# ---------------------------------------------------------------------------
# Importância e estabilidade das features
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FeatureImportanceRecord:
    """Importância agregada e estabilidade temporal de uma variável."""

    feature_name: str
    mean_importance: float
    standard_deviation: float | None = None
    positive_repeat_rate: float | None = None
    positive_window_rate: float | None = None
    mean_rank: float | None = None
    rank_standard_deviation: float | None = None
    window_importance: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "feature_name",
            _normalize_text(self.feature_name, field_name="feature_name"),
        )
        object.__setattr__(
            self,
            "mean_importance",
            _normalize_number(
                self.mean_importance,
                field_name="mean_importance",
            ),
        )

        standard_deviation = _normalize_number(
            self.standard_deviation,
            field_name="standard_deviation",
            allow_none=True,
        )

        if standard_deviation is not None and standard_deviation < 0:
            raise ValueError("standard_deviation não pode ser negativo.")

        object.__setattr__(
            self,
            "standard_deviation",
            standard_deviation,
        )
        object.__setattr__(
            self,
            "positive_repeat_rate",
            _normalize_rate(
                self.positive_repeat_rate,
                field_name="positive_repeat_rate",
            ),
        )
        object.__setattr__(
            self,
            "positive_window_rate",
            _normalize_rate(
                self.positive_window_rate,
                field_name="positive_window_rate",
            ),
        )

        mean_rank = _normalize_number(
            self.mean_rank,
            field_name="mean_rank",
            allow_none=True,
        )

        if mean_rank is not None and mean_rank < 1:
            raise ValueError("mean_rank deve ser maior ou igual a um.")

        object.__setattr__(self, "mean_rank", mean_rank)

        rank_standard_deviation = _normalize_number(
            self.rank_standard_deviation,
            field_name="rank_standard_deviation",
            allow_none=True,
        )

        if rank_standard_deviation is not None and rank_standard_deviation < 0:
            raise ValueError("rank_standard_deviation não pode ser negativo.")

        object.__setattr__(
            self,
            "rank_standard_deviation",
            rank_standard_deviation,
        )
        object.__setattr__(
            self,
            "window_importance",
            _normalize_numeric_mapping(
                self.window_importance,
                field_name="window_importance",
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "mean_importance": self.mean_importance,
            "standard_deviation": self.standard_deviation,
            "positive_repeat_rate": self.positive_repeat_rate,
            "positive_window_rate": self.positive_window_rate,
            "mean_rank": self.mean_rank,
            "rank_standard_deviation": self.rank_standard_deviation,
            "window_importance": dict(self.window_importance),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FeatureImportanceRecord:
        payload = _validated_payload(
            value,
            field_name="FeatureImportanceRecord",
            allowed_fields={
                "feature_name",
                "mean_importance",
                "standard_deviation",
                "positive_repeat_rate",
                "positive_window_rate",
                "mean_rank",
                "rank_standard_deviation",
                "window_importance",
            },
            required_fields={
                "feature_name",
                "mean_importance",
            },
        )

        return cls(**payload)


@dataclass(frozen=True, slots=True)
class FeatureImportanceExplanation:
    """Registra o método, o escopo e os resultados de importância."""

    method: str
    scoring: str
    evaluated_on: str
    features: tuple[FeatureImportanceRecord, ...]
    repeats: int | None = None
    random_seed: int | None = None
    interpretation: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "method",
            _normalize_text(self.method, field_name="method"),
        )
        object.__setattr__(
            self,
            "scoring",
            _normalize_text(self.scoring, field_name="scoring"),
        )
        object.__setattr__(
            self,
            "evaluated_on",
            _normalize_text(self.evaluated_on, field_name="evaluated_on"),
        )

        features = _normalize_sequence(
            self.features,
            field_name="features",
            item_type=FeatureImportanceRecord,
        )

        if not features:
            raise ValueError("features não pode ser vazio.")

        names = [feature.feature_name for feature in features]

        if len(names) != len(set(names)):
            raise ValueError("features contém variáveis duplicadas.")

        object.__setattr__(self, "features", features)
        object.__setattr__(
            self,
            "repeats",
            _normalize_positive_int(
                self.repeats,
                field_name="repeats",
                allow_none=True,
            ),
        )
        object.__setattr__(
            self,
            "random_seed",
            _normalize_nonnegative_int(
                self.random_seed,
                field_name="random_seed",
                allow_none=True,
            ),
        )
        object.__setattr__(
            self,
            "interpretation",
            _normalize_text(
                self.interpretation,
                field_name="interpretation",
                allow_none=True,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "scoring": self.scoring,
            "evaluated_on": self.evaluated_on,
            "features": [feature.to_dict() for feature in self.features],
            "repeats": self.repeats,
            "random_seed": self.random_seed,
            "interpretation": self.interpretation,
        }

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
    ) -> FeatureImportanceExplanation:
        payload = _validated_payload(
            value,
            field_name="FeatureImportanceExplanation",
            allowed_fields={
                "method",
                "scoring",
                "evaluated_on",
                "features",
                "repeats",
                "random_seed",
                "interpretation",
            },
            required_fields={
                "method",
                "scoring",
                "evaluated_on",
                "features",
            },
        )

        payload["features"] = tuple(
            FeatureImportanceRecord.from_dict(item)
            if isinstance(item, Mapping)
            else item
            for item in payload["features"]
        )

        return cls(**payload)


# ---------------------------------------------------------------------------
# Diagnósticos e evidências
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DiagnosticReport:
    """Diagnóstico específico da tarefa, modelo ou conjunto de validação."""

    diagnostic_id: str
    category: str
    summary: str
    metrics: Mapping[str, Any] = field(default_factory=dict)
    segments: Mapping[str, Any] = field(default_factory=dict)
    sample_count: int | None = None
    findings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "diagnostic_id",
            _normalize_text(self.diagnostic_id, field_name="diagnostic_id"),
        )
        object.__setattr__(
            self,
            "category",
            _normalize_text(self.category, field_name="category"),
        )
        object.__setattr__(
            self,
            "summary",
            _normalize_text(self.summary, field_name="summary"),
        )
        object.__setattr__(
            self,
            "metrics",
            _normalize_json_mapping(self.metrics, field_name="metrics"),
        )
        object.__setattr__(
            self,
            "segments",
            _normalize_json_mapping(self.segments, field_name="segments"),
        )
        object.__setattr__(
            self,
            "sample_count",
            _normalize_positive_int(
                self.sample_count,
                field_name="sample_count",
                allow_none=True,
            ),
        )

        if isinstance(self.findings, (str, bytes, bytearray)):
            raise TypeError("findings deve ser uma coleção de textos.")

        if not isinstance(self.findings, (tuple, list)):
            raise TypeError("findings deve ser uma lista ou tupla.")

        normalized_findings = tuple(
            _normalize_text(item, field_name="finding") for item in self.findings
        )

        object.__setattr__(self, "findings", normalized_findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnostic_id": self.diagnostic_id,
            "category": self.category,
            "summary": self.summary,
            "metrics": _thaw_json(self.metrics),
            "segments": _thaw_json(self.segments),
            "sample_count": self.sample_count,
            "findings": list(self.findings),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> DiagnosticReport:
        payload = _validated_payload(
            value,
            field_name="DiagnosticReport",
            allowed_fields={
                "diagnostic_id",
                "category",
                "summary",
                "metrics",
                "segments",
                "sample_count",
                "findings",
            },
            required_fields={
                "diagnostic_id",
                "category",
                "summary",
            },
        )

        return cls(**payload)


@dataclass(frozen=True, slots=True)
class ExplanationEvidence:
    """Evidência quantitativa ou descritiva associada a uma conclusão."""

    evidence_id: str
    metric_name: str
    value: Any
    description: str
    source: str | None = None
    split: str | None = None
    window: str | None = None
    sample_count: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evidence_id",
            _normalize_text(self.evidence_id, field_name="evidence_id"),
        )
        object.__setattr__(
            self,
            "metric_name",
            _normalize_text(self.metric_name, field_name="metric_name"),
        )
        object.__setattr__(
            self,
            "value",
            _freeze_json(self.value, field_name="value"),
        )
        object.__setattr__(
            self,
            "description",
            _normalize_text(self.description, field_name="description"),
        )
        object.__setattr__(
            self,
            "source",
            _normalize_text(
                self.source,
                field_name="source",
                allow_none=True,
            ),
        )
        object.__setattr__(
            self,
            "split",
            _normalize_text(
                self.split,
                field_name="split",
                allow_none=True,
            ),
        )
        object.__setattr__(
            self,
            "window",
            _normalize_text(
                self.window,
                field_name="window",
                allow_none=True,
            ),
        )
        object.__setattr__(
            self,
            "sample_count",
            _normalize_positive_int(
                self.sample_count,
                field_name="sample_count",
                allow_none=True,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "metric_name": self.metric_name,
            "value": _thaw_json(self.value),
            "description": self.description,
            "source": self.source,
            "split": self.split,
            "window": self.window,
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExplanationEvidence:
        payload = _validated_payload(
            value,
            field_name="ExplanationEvidence",
            allowed_fields={
                "evidence_id",
                "metric_name",
                "value",
                "description",
                "source",
                "split",
                "window",
                "sample_count",
            },
            required_fields={
                "evidence_id",
                "metric_name",
                "value",
                "description",
            },
        )

        return cls(**payload)


# ---------------------------------------------------------------------------
# Limitações metodológicas
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExplainabilityLimitation:
    """Limitação, impacto e possível mitigação de uma interpretação."""

    category: str
    description: str
    impact: str
    mitigation: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "category",
            _normalize_text(self.category, field_name="category"),
        )
        object.__setattr__(
            self,
            "description",
            _normalize_text(self.description, field_name="description"),
        )
        object.__setattr__(
            self,
            "impact",
            _normalize_text(self.impact, field_name="impact"),
        )
        object.__setattr__(
            self,
            "mitigation",
            _normalize_text(
                self.mitigation,
                field_name="mitigation",
                allow_none=True,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "description": self.description,
            "impact": self.impact,
            "mitigation": self.mitigation,
        }

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
    ) -> ExplainabilityLimitation:
        payload = _validated_payload(
            value,
            field_name="ExplainabilityLimitation",
            allowed_fields={
                "category",
                "description",
                "impact",
                "mitigation",
            },
            required_fields={
                "category",
                "description",
                "impact",
            },
        )

        return cls(**payload)


# ---------------------------------------------------------------------------
# Proveniência e linhagem
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExplainabilityProvenance:
    """Identifica as origens do experimento e do artefato explicado."""

    experiment_id: str
    dataset_fingerprint: str
    code_version: str | None = None
    generator_version: str | None = None
    dataset_version: str | None = None
    model_version: str | None = None
    parent_experiment_id: str | None = None
    artifact_path: str | None = None
    artifact_sha256: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "experiment_id",
            "dataset_fingerprint",
        ):
            object.__setattr__(
                self,
                field_name,
                _normalize_text(
                    getattr(self, field_name),
                    field_name=field_name,
                ),
            )

        for field_name in (
            "code_version",
            "generator_version",
            "dataset_version",
            "model_version",
            "parent_experiment_id",
            "artifact_path",
        ):
            object.__setattr__(
                self,
                field_name,
                _normalize_text(
                    getattr(self, field_name),
                    field_name=field_name,
                    allow_none=True,
                ),
            )

        artifact_sha256 = _normalize_text(
            self.artifact_sha256,
            field_name="artifact_sha256",
            allow_none=True,
        )

        if artifact_sha256 is not None:
            artifact_sha256 = artifact_sha256.lower()

            if re.fullmatch(r"[0-9a-f]{64}", artifact_sha256) is None:
                raise ValueError(
                    "artifact_sha256 deve conter exatamente 64 caracteres hexadecimais."
                )

        object.__setattr__(
            self,
            "artifact_sha256",
            artifact_sha256,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "code_version": self.code_version,
            "generator_version": self.generator_version,
            "dataset_version": self.dataset_version,
            "model_version": self.model_version,
            "parent_experiment_id": self.parent_experiment_id,
            "artifact_path": self.artifact_path,
            "artifact_sha256": self.artifact_sha256,
        }

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, Any],
    ) -> ExplainabilityProvenance:
        payload = _validated_payload(
            value,
            field_name="ExplainabilityProvenance",
            allowed_fields={
                "experiment_id",
                "dataset_fingerprint",
                "code_version",
                "generator_version",
                "dataset_version",
                "model_version",
                "parent_experiment_id",
                "artifact_path",
                "artifact_sha256",
            },
            required_fields={
                "experiment_id",
                "dataset_fingerprint",
            },
        )

        return cls(**payload)


# ---------------------------------------------------------------------------
# Relatório consolidado de explicabilidade
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MLExplainabilityReport:
    """Relatório estruturado de explicabilidade de um experimento."""

    experiment_id: str
    task_type: MLTaskType | str
    summary: str
    selection: ModelSelectionExplanation | None = None
    feature_importance: FeatureImportanceExplanation | None = None
    diagnostics: tuple[DiagnosticReport, ...] = ()
    evidence: tuple[ExplanationEvidence, ...] = ()
    limitations: tuple[ExplainabilityLimitation, ...] = ()
    provenance: ExplainabilityProvenance | None = None
    schema_version: int = EXPLAINABILITY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "experiment_id",
            _normalize_text(self.experiment_id, field_name="experiment_id"),
        )

        object.__setattr__(
            self,
            "task_type",
            _normalize_enum(
                self.task_type,
                MLTaskType,
                field_name="task_type",
            ),
        )

        object.__setattr__(
            self,
            "summary",
            _normalize_text(self.summary, field_name="summary"),
        )

        if self.selection is not None and not isinstance(
            self.selection,
            ModelSelectionExplanation,
        ):
            raise TypeError("selection deve ser ModelSelectionExplanation.")

        if self.feature_importance is not None and not isinstance(
            self.feature_importance,
            FeatureImportanceExplanation,
        ):
            raise TypeError("feature_importance deve ser FeatureImportanceExplanation.")

        if self.provenance is not None:
            if not isinstance(self.provenance, ExplainabilityProvenance):
                raise TypeError("provenance deve ser ExplainabilityProvenance.")

            if self.provenance.experiment_id != self.experiment_id:
                raise ValueError(
                    "provenance.experiment_id deve corresponder a experiment_id."
                )

        diagnostics = _normalize_sequence(
            self.diagnostics,
            field_name="diagnostics",
            item_type=DiagnosticReport,
        )
        evidence = _normalize_sequence(
            self.evidence,
            field_name="evidence",
            item_type=ExplanationEvidence,
        )
        limitations = _normalize_sequence(
            self.limitations,
            field_name="limitations",
            item_type=ExplainabilityLimitation,
        )

        diagnostic_ids = [diagnostic.diagnostic_id for diagnostic in diagnostics]

        if len(diagnostic_ids) != len(set(diagnostic_ids)):
            raise ValueError("diagnostics contém identificadores duplicados.")

        evidence_ids = [item.evidence_id for item in evidence]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence contém identificadores duplicados.")

        object.__setattr__(self, "diagnostics", diagnostics)
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "limitations", limitations)

        schema_version = _normalize_positive_int(
            self.schema_version,
            field_name="schema_version",
        )

        if schema_version != EXPLAINABILITY_SCHEMA_VERSION:
            raise ValueError(f"Versão de schema não suportada: {schema_version}.")

        object.__setattr__(self, "schema_version", schema_version)

        has_content = any(
            (
                self.selection is not None,
                self.feature_importance is not None,
                bool(diagnostics),
                bool(evidence),
                bool(limitations),
            )
        )

        if not has_content:
            raise ValueError("O relatório deve conter ao menos uma seção explicativa.")

    def to_dict(self) -> dict[str, Any]:
        """Retorna uma representação independente e compatível com JSON."""

        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "task_type": self.task_type.value,
            "summary": self.summary,
            "selection": (
                self.selection.to_dict() if self.selection is not None else None
            ),
            "feature_importance": (
                self.feature_importance.to_dict()
                if self.feature_importance is not None
                else None
            ),
            "diagnostics": [diagnostic.to_dict() for diagnostic in self.diagnostics],
            "evidence": [item.to_dict() for item in self.evidence],
            "limitations": [item.to_dict() for item in self.limitations],
            "provenance": (
                self.provenance.to_dict() if self.provenance is not None else None
            ),
        }

    def to_json(self) -> str:
        """Serializa o relatório em JSON determinístico."""

        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MLExplainabilityReport:
        """Reconstrói e valida um relatório a partir de um objeto JSON."""

        payload = _validated_payload(
            value,
            field_name="MLExplainabilityReport",
            allowed_fields={
                "schema_version",
                "experiment_id",
                "task_type",
                "summary",
                "selection",
                "feature_importance",
                "diagnostics",
                "evidence",
                "limitations",
                "provenance",
            },
            required_fields={
                "schema_version",
                "experiment_id",
                "task_type",
                "summary",
            },
        )

        if isinstance(payload.get("selection"), Mapping):
            payload["selection"] = ModelSelectionExplanation.from_dict(
                payload["selection"]
            )

        if isinstance(payload.get("feature_importance"), Mapping):
            payload["feature_importance"] = FeatureImportanceExplanation.from_dict(
                payload["feature_importance"]
            )

        if "diagnostics" in payload:
            payload["diagnostics"] = tuple(
                DiagnosticReport.from_dict(item) if isinstance(item, Mapping) else item
                for item in payload["diagnostics"]
            )

        if "evidence" in payload:
            payload["evidence"] = tuple(
                ExplanationEvidence.from_dict(item)
                if isinstance(item, Mapping)
                else item
                for item in payload["evidence"]
            )

        if "limitations" in payload:
            payload["limitations"] = tuple(
                ExplainabilityLimitation.from_dict(item)
                if isinstance(item, Mapping)
                else item
                for item in payload["limitations"]
            )

        if isinstance(payload.get("provenance"), Mapping):
            payload["provenance"] = ExplainabilityProvenance.from_dict(
                payload["provenance"]
            )

        return cls(**payload)

    @classmethod
    def from_json(cls, value: str) -> MLExplainabilityReport:
        """Lê JSON, rejeitando chaves duplicadas e constantes não padrão."""

        if not isinstance(value, str):
            raise TypeError("value deve ser uma string JSON.")

        if not value.strip():
            raise ValueError("value não pode ser um JSON vazio.")

        try:
            payload = json.loads(
                value,
                object_pairs_hook=_reject_duplicate_json_keys,
                parse_constant=_reject_json_constant,
            )
        except json.JSONDecodeError as exc:
            raise ValueError("JSON de explicabilidade inválido.") from exc

        if not isinstance(payload, Mapping):
            raise ValueError("O JSON de explicabilidade deve ser um objeto.")

        return cls.from_dict(payload)
