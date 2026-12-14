"""Execução reproduzível da regressão temporal de duração de entrega.

O executor compara baselines e regressores em janelas temporais expansivas,
seleciona o modelo exclusivamente com validação, calcula importância temporal
por permutação nas janelas de validação, calibra uma faixa empírica com
resíduos de validação e avalia o modelo final uma única vez no holdout.

Limitações metodológicas do Synthetic Delivery Dataset v1 e v2:
- delivery_minutes representa a duração após a saída do restaurante;
- somente pedidos efetivamente entregues possuem target conhecido;
- o dataset não registra os instantes de atribuição, preparo concluído ou saída;
- order_ts é utilizado como eixo temporal de particionamento, não como substituto
  de um timestamp real de saída;
- is_raining representa chuva realizada e só pode entrar como feature mediante
  autorização explícita para experimento retrospectivo.

Os resultados são experimentais e sintéticos. Não constituem validação de ETA
operacional completa nem evidência de desempenho em operações reais.

A importância por permutação é calculada exclusivamente nas janelas temporais
de validação do modelo selecionado. O holdout não participa do cálculo.
"""

from __future__ import annotations

import math
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from threading import Event, Thread
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .artifacts import ArtifactMetadata, ArtifactStore
from .baselines import MeanRegressor, MedianRegressor
from .datasets import DeliveryDataset, calculate_dataset_fingerprint
from .diagnostics import build_regression_diagnostic
from .explainability import (
    DiagnosticReport,
    ExplainabilityLimitation,
    ExplainabilityProvenance,
    ExplanationEvidence,
    FeatureImportanceExplanation,
    FeatureImportanceRecord,
    MLExplainabilityReport,
    ModelCandidateScore,
    ModelSelectionExplanation,
    SelectionDirection,
)
from .features import (
    build_delivery_feature_frame,
    get_delivery_feature_definitions,
)
from .history import ExperimentHistoryStore, ExperimentNotFoundError
from .metrics import calculate_regression_metrics
from .preprocessing import create_preprocessor
from .regression import DEFAULT_REGRESSION_MODELS, create_regression_model
from .report_artifacts import ReportArtifactMetadata, ReportArtifactStore
from .schemas import (
    ExperimentStatus,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    MLTaskType,
    PredictionMoment,
)
from .splitting import expanding_window_splits, temporal_train_test_split
from .targets import build_delivery_duration_target
from .visual_analytics import (
    EvaluationSplit,
    VisualAnalyticsReport,
    VisualChannel,
    VisualEncoding,
    VisualFieldDefinition,
    VisualFieldRole,
    VisualObservation,
    VisualValueType,
)

DEFAULT_VALIDATION_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2025-09-01", "2025-09-15"),
    ("2025-09-16", "2025-09-30"),
    ("2025-10-01", "2025-10-15"),
    ("2025-10-16", "2025-10-31"),
)

DEFAULT_HOLDOUT_TRAIN_END = "2025-11-05"
DEFAULT_HOLDOUT_START = "2025-11-06"
DEFAULT_HOLDOUT_END = "2025-12-31"
DEFAULT_INTERVAL_COVERAGE = 0.90
DEFAULT_TIME_COLUMN = "__ml_order_timestamp__"
DEFAULT_TARGET_COLUMN = "__ml_delivery_minutes__"
DIAGNOSTIC_RAIN_COLUMN = "__ml_diagnostic_is_raining__"
EXCLUDED_FEATURES = frozenset({"restaurant_avg_rating"})
BASELINE_MODEL_NAMES = ("mean_baseline", "median_baseline")
_EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VISUAL_OBSERVATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$")
_RANDOM_SEED_MAX = 2**32 - 1
_PROGRESS_HEARTBEAT_INTERVAL_SECONDS = 30.0

# Configuração reproduzível da importância por permutação temporal.
DEFAULT_FEATURE_IMPORTANCE_REPEATS = 10
FEATURE_IMPORTANCE_SCORING = "neg_mean_absolute_error"
FEATURE_IMPORTANCE_METHOD = "temporal_permutation"


# ---------------------------------------------------------------------------
# Contratos imutáveis do relatório
# ---------------------------------------------------------------------------


def _freeze_metrics(values: Mapping[str, Any]) -> Mapping[str, float | None]:
    if not isinstance(values, Mapping):
        raise TypeError("'metrics' deve ser um mapeamento.")

    normalized: dict[str, float | None] = {}
    for name, value in values.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Os nomes das métricas devem ser textos não vazios.")
        if value is None:
            normalized[name] = None
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"A métrica '{name}' deve ser numérica ou None.")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"A métrica '{name}' deve ser finita.")
        normalized[name] = numeric

    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True)
class ResidualDiagnostics:
    """Resumo dos resíduos, definidos como valor real menos previsão."""

    sample_count: int
    mean: float
    median: float
    standard_deviation: float
    minimum: float
    maximum: float
    mean_absolute_error: float
    median_absolute_error: float
    p90_absolute_error: float
    p95_absolute_error: float
    p99_absolute_error: float
    positive_count: int
    negative_count: int
    zero_count: int


@dataclass(frozen=True, slots=True)
class NegativePredictionDiagnostics:
    """Quantidade e proporção de previsões incompatíveis com target positivo."""

    sample_count: int
    negative_count: int
    negative_rate: float
    minimum_prediction: float


@dataclass(frozen=True, slots=True)
class PredictionIntervalDiagnostics:
    """Diagnóstico empírico da faixa calibrada em validação.

    O limite inferior é truncado em zero porque a duração é um target
    estritamente positivo. ``lower_bound_clipped_count`` informa quantos
    limites brutos precisaram desse truncamento;
    ``negative_lower_bound_count`` descreve o intervalo final apresentado.
    """

    method: str
    nominal_coverage: float
    calibration_sample_count: int
    calibration_absolute_error_quantile: float
    holdout_sample_count: int
    holdout_coverage: float
    mean_width: float
    median_width: float
    p90_width: float
    negative_lower_bound_count: int
    lower_bound_clipped_count: int = 0


@dataclass(frozen=True, slots=True)
class RegressionWindowResult:
    """Resultado de um modelo em uma janela temporal de validação."""

    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_count: int
    test_count: int
    metrics: Mapping[str, float | None]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _freeze_metrics(self.metrics))


@dataclass(frozen=True, slots=True)
class RegressionModelResult:
    """Resultado consolidado de um modelo nas janelas de validação."""

    model_name: str
    model_kind: str
    windows: tuple[RegressionWindowResult, ...]
    mean_validation_mae: float
    mean_validation_rmse: float
    mean_window_metrics: Mapping[str, float | None]
    pooled_validation_metrics: Mapping[str, float | None]

    def __post_init__(self) -> None:
        object.__setattr__(self, "windows", tuple(self.windows))
        object.__setattr__(
            self,
            "mean_window_metrics",
            _freeze_metrics(self.mean_window_metrics),
        )
        object.__setattr__(
            self,
            "pooled_validation_metrics",
            _freeze_metrics(self.pooled_validation_metrics),
        )


@dataclass(frozen=True, slots=True)
class RegressionFeatureImportanceWindowResult:
    """Importância de uma feature em uma janela de validação.

    A importância é a diferença entre o score de referência e o score após
    permutar a feature. Com scoring=neg_mean_absolute_error, valores positivos
    indicam aumento do MAE após a permutação.

    ``standard_deviation`` e ``positive_repeat_rate`` descrevem a dispersão
    entre as repetições da permutação dentro da janela.
    """

    feature_name: str
    window_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    mean_importance: float
    standard_deviation: float
    positive_repeat_rate: float
    rank: int
    repeat_importances: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("'feature_name' deve ser um texto não vazio.")

        if (
            isinstance(self.window_index, bool)
            or not isinstance(self.window_index, int)
            or self.window_index < 1
        ):
            raise ValueError("'window_index' deve ser um inteiro positivo.")

        if (
            isinstance(self.rank, bool)
            or not isinstance(self.rank, int)
            or self.rank < 1
        ):
            raise ValueError("'rank' deve ser um inteiro positivo.")

        for field_name in (
            "mean_importance",
            "standard_deviation",
            "positive_repeat_rate",
        ):
            value = float(getattr(self, field_name))

            if not math.isfinite(value):
                raise ValueError(f"'{field_name}' deve ser finito.")

            if field_name == "standard_deviation" and value < 0:
                raise ValueError("'standard_deviation' não pode ser negativo.")

            if field_name == "positive_repeat_rate" and not 0 <= value <= 1:
                raise ValueError("'positive_repeat_rate' deve estar entre 0 e 1.")

            object.__setattr__(self, field_name, value)

        normalized_repeats = tuple(float(value) for value in self.repeat_importances)

        if not normalized_repeats:
            raise ValueError("'repeat_importances' deve conter repetições.")

        if not all(math.isfinite(value) for value in normalized_repeats):
            raise ValueError("'repeat_importances' deve conter valores finitos.")

        object.__setattr__(self, "repeat_importances", normalized_repeats)


@dataclass(frozen=True, slots=True)
class RegressionFeatureImportanceResult:
    """Importância consolidada de uma feature entre janelas temporais.

    ``temporal_standard_deviation`` mede a dispersão das médias de importância
    entre janelas. ``mean_within_window_standard_deviation`` resume a dispersão
    observada nas repetições de permutação dentro de cada janela.

    ``positive_window_rate`` mede a proporção de janelas com importância média
    positiva. ``rank_standard_deviation`` mede a variação do ranking temporal;
    valores menores indicam maior estabilidade de posição.
    """

    feature_name: str
    mean_importance: float
    temporal_standard_deviation: float
    mean_within_window_standard_deviation: float
    minimum_window_importance: float
    maximum_window_importance: float
    positive_window_rate: float
    mean_rank: float
    rank_standard_deviation: float
    windows: tuple[RegressionFeatureImportanceWindowResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("'feature_name' deve ser um texto não vazio.")

        if not self.windows:
            raise ValueError("A importância consolidada deve possuir janelas.")

        finite_fields = (
            "mean_importance",
            "temporal_standard_deviation",
            "mean_within_window_standard_deviation",
            "minimum_window_importance",
            "maximum_window_importance",
            "positive_window_rate",
            "mean_rank",
            "rank_standard_deviation",
        )

        for field_name in finite_fields:
            value = float(getattr(self, field_name))

            if not math.isfinite(value):
                raise ValueError(f"'{field_name}' deve ser finito.")

            if (
                field_name
                in {
                    "temporal_standard_deviation",
                    "mean_within_window_standard_deviation",
                    "rank_standard_deviation",
                }
                and value < 0
            ):
                raise ValueError(f"'{field_name}' não pode ser negativo.")

            if field_name == "positive_window_rate" and not 0 <= value <= 1:
                raise ValueError("'positive_window_rate' deve estar entre 0 e 1.")

            object.__setattr__(self, field_name, value)

        object.__setattr__(self, "windows", tuple(self.windows))


@dataclass(frozen=True, slots=True)
class RegressionSegmentResult:
    """Métricas de holdout para um segmento categórico."""

    dimension: str
    segment: str
    sample_count: int
    metrics: Mapping[str, float | None]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _freeze_metrics(self.metrics))


@dataclass(frozen=True, slots=True)
class RegressionPrediction:
    """Previsão individual do holdout, incluindo os limites empíricos."""

    order_id: int | str
    order_timestamp: str
    city: str
    vehicle: str
    is_raining: bool
    observed_minutes: float
    predicted_minutes: float
    lower_bound_minutes: float
    upper_bound_minutes: float


@dataclass(frozen=True, slots=True)
class RegressionHoldoutResult:
    """Avaliação final única do modelo selecionado no holdout."""

    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_count: int
    test_count: int
    metrics: Mapping[str, float | None]
    residual_diagnostics: ResidualDiagnostics
    negative_prediction_diagnostics: NegativePredictionDiagnostics
    prediction_interval: PredictionIntervalDiagnostics
    segment_metrics: tuple[RegressionSegmentResult, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _freeze_metrics(self.metrics))
        object.__setattr__(self, "segment_metrics", tuple(self.segment_metrics))


@dataclass(frozen=True, slots=True)
class RegressionExperimentReport:
    """Relatório completo e imutável do experimento de duração."""

    experiment_id: str
    dataset_name: str
    dataset_version: str
    dataset_fingerprint: str
    prediction_moment: PredictionMoment
    feature_names: tuple[str, ...]
    selected_model: str
    selection_metric: str
    validation_windows: tuple[RegressionWindowResult, ...]
    model_results: tuple[RegressionModelResult, ...]
    selected_validation_metrics: Mapping[str, float | None]
    selected_pooled_validation_metrics: Mapping[str, float | None]
    validation_residual_diagnostics: ResidualDiagnostics
    validation_negative_prediction_diagnostics: NegativePredictionDiagnostics
    holdout: RegressionHoldoutResult
    holdout_predictions: tuple[RegressionPrediction, ...]
    artifact_path: str
    allow_retrospective_features: bool
    excluded_features: tuple[str, ...]
    warnings: tuple[str, ...]
    feature_importance: tuple[RegressionFeatureImportanceResult, ...] = ()
    feature_importance_model: str | None = None
    feature_importance_method: str = FEATURE_IMPORTANCE_METHOD
    feature_importance_scoring: str = FEATURE_IMPORTANCE_SCORING
    feature_importance_repeats: int = DEFAULT_FEATURE_IMPORTANCE_REPEATS
    diagnostics: tuple[DiagnosticReport, ...] = ()
    explainability: MLExplainabilityReport | None = None
    visual_analytics: VisualAnalyticsReport | None = None
    visual_analytics_metadata: ReportArtifactMetadata | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_names", tuple(self.feature_names))
        object.__setattr__(self, "validation_windows", tuple(self.validation_windows))
        object.__setattr__(self, "model_results", tuple(self.model_results))
        object.__setattr__(
            self,
            "selected_validation_metrics",
            _freeze_metrics(self.selected_validation_metrics),
        )
        object.__setattr__(
            self,
            "selected_pooled_validation_metrics",
            _freeze_metrics(self.selected_pooled_validation_metrics),
        )
        object.__setattr__(self, "holdout_predictions", tuple(self.holdout_predictions))
        object.__setattr__(self, "excluded_features", tuple(self.excluded_features))
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "feature_importance", tuple(self.feature_importance))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))

        if self.feature_importance_model is not None:
            if not isinstance(self.feature_importance_model, str):
                raise TypeError(
                    "'feature_importance_model' deve ser uma string ou None."
                )

        if (
            isinstance(self.feature_importance_repeats, bool)
            or not isinstance(self.feature_importance_repeats, int)
            or self.feature_importance_repeats <= 0
        ):
            raise ValueError("'feature_importance_repeats' deve ser positivo.")

        if not all(isinstance(item, DiagnosticReport) for item in self.diagnostics):
            raise TypeError("diagnostics deve conter somente DiagnosticReport.")

        if self.explainability is not None:
            if not isinstance(self.explainability, MLExplainabilityReport):
                raise TypeError(
                    "'explainability' deve ser MLExplainabilityReport ou None."
                )
            if self.explainability.experiment_id != self.experiment_id:
                raise ValueError(
                    "'explainability.experiment_id' deve corresponder ao experimento."
                )

        if (self.visual_analytics is None) != (self.visual_analytics_metadata is None):
            raise ValueError(
                "O relatório visual e seus metadados devem ser informados juntos."
            )

        if self.visual_analytics is not None:
            if not isinstance(self.visual_analytics, VisualAnalyticsReport):
                raise TypeError(
                    "'visual_analytics' deve ser VisualAnalyticsReport ou None."
                )

            if not isinstance(
                self.visual_analytics_metadata,
                ReportArtifactMetadata,
            ):
                raise TypeError(
                    "'visual_analytics_metadata' deve ser "
                    "ReportArtifactMetadata ou None."
                )

            if self.visual_analytics.experiment_id != self.experiment_id:
                raise ValueError(
                    "'visual_analytics.experiment_id' deve corresponder ao experimento."
                )

            if self.visual_analytics.dataset_version != self.dataset_version:
                raise ValueError(
                    "A versão do dataset do relatório visual diverge do experimento."
                )

            if self.visual_analytics.dataset_fingerprint != self.dataset_fingerprint:
                raise ValueError(
                    "O fingerprint do relatório visual diverge do experimento."
                )

            if self.visual_analytics_metadata.report_type != "visual_analytics":
                raise ValueError("Os metadados devem identificar um relatório visual.")

            if self.visual_analytics_metadata.report_id != self.experiment_id:
                raise ValueError(
                    "O identificador do relatório visual deve corresponder "
                    "ao identificador do experimento."
                )


# ---------------------------------------------------------------------------
# Validação dos argumentos
# ---------------------------------------------------------------------------


def _validate_experiment_id(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("'experiment_id' deve ser um texto não vazio.")
    normalized = value.strip()
    if not _EXPERIMENT_ID_PATTERN.fullmatch(normalized):
        raise ValueError(
            "'experiment_id' deve conter apenas letras, números, pontos, "
            "hífens e underscores, com até 128 caracteres."
        )
    return normalized


def _validate_random_seed(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("'random_seed' deve ser um inteiro.")
    if not 0 <= value <= _RANDOM_SEED_MAX:
        raise ValueError("'random_seed' deve estar entre 0 e 4294967295.")
    return value


def _validate_n_jobs(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("'n_jobs' deve ser um inteiro.")
    if value == 0:
        raise ValueError("'n_jobs' não pode ser zero.")
    return value


def _validate_interval_coverage(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError("'interval_coverage' deve ser numérico.")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0.0 < normalized < 1.0:
        raise ValueError("'interval_coverage' deve estar entre 0 e 1, exclusive.")
    return normalized


def _normalize_model_names(model_names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(model_names, (str, bytes)) or not isinstance(model_names, Sequence):
        raise TypeError("'model_names' deve ser uma sequência de nomes.")
    normalized = tuple(
        name.strip() if isinstance(name, str) else name for name in model_names
    )
    if not normalized:
        raise ValueError("Informe pelo menos um modelo candidato.")
    if any(not isinstance(name, str) or not name for name in normalized):
        raise ValueError("Todos os nomes de modelos devem ser textos não vazios.")
    if len(normalized) != len(set(normalized)):
        raise ValueError("'model_names' não pode conter nomes duplicados.")
    if set(normalized).intersection(BASELINE_MODEL_NAMES):
        raise ValueError(
            "Os baselines mean_baseline e median_baseline são incluídos "
            "automaticamente; não os informe em model_names."
        )
    return normalized


def _normalize_model_params(
    model_params: Mapping[str, Mapping[str, Any]] | None,
    model_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    if model_params is None:
        return {}
    if not isinstance(model_params, Mapping):
        raise TypeError("'model_params' deve ser um mapeamento por modelo.")

    unknown = set(model_params).difference(model_names)
    if unknown:
        raise ValueError(
            f"'model_params' contém modelos não solicitados: {sorted(unknown)}."
        )

    normalized: dict[str, dict[str, Any]] = {}
    for model_name, parameters in model_params.items():
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("As chaves de 'model_params' devem ser nomes válidos.")
        if not isinstance(parameters, Mapping):
            raise TypeError(f"Os parâmetros de '{model_name}' devem ser um mapeamento.")
        normalized[model_name] = dict(parameters)
    return normalized


def _normalize_validation_windows(
    windows: Sequence[tuple[str | date | datetime, str | date | datetime]],
) -> tuple[tuple[str, str], ...]:
    if isinstance(windows, (str, bytes)) or not isinstance(windows, Sequence):
        raise TypeError("'validation_windows' deve ser uma sequência de intervalos.")
    if not windows:
        raise ValueError("'validation_windows' deve conter pelo menos uma janela.")

    normalized: list[tuple[str, str]] = []
    previous_end: pd.Timestamp | None = None
    for index, window in enumerate(windows):
        if (
            isinstance(window, (str, bytes))
            or not isinstance(window, Sequence)
            or len(window) != 2
        ):
            raise ValueError(f"A janela {index} deve conter início e fim.")
        start = pd.Timestamp(window[0])
        end = pd.Timestamp(window[1])
        if pd.isna(start) or pd.isna(end):
            raise ValueError(f"A janela {index} contém uma data inválida.")
        if start.tzinfo is not None or end.tzinfo is not None:
            raise ValueError("As janelas devem utilizar datas sem fuso horário.")
        if start != start.normalize() or end != end.normalize():
            raise ValueError(
                "As janelas devem utilizar limites por data civil, sem horário."
            )
        if end < start:
            raise ValueError(f"A janela {index} termina antes de começar.")
        if previous_end is not None and start <= previous_end:
            raise ValueError("As janelas devem estar em ordem e não podem se sobrepor.")
        normalized.append((start.date().isoformat(), end.date().isoformat()))
        previous_end = end
    return tuple(normalized)


def _validate_holdout_separation(
    validation_windows: tuple[tuple[str, str], ...],
    holdout_train_end: str | date | datetime,
    holdout_start: str | date | datetime,
    holdout_end: str | date | datetime,
) -> tuple[str, str, str]:
    train_end = pd.Timestamp(holdout_train_end)
    test_start = pd.Timestamp(holdout_start)
    test_end = pd.Timestamp(holdout_end)
    if any(pd.isna(value) for value in (train_end, test_start, test_end)):
        raise ValueError("Os limites do holdout devem ser datas válidas.")
    if any(value.tzinfo is not None for value in (train_end, test_start, test_end)):
        raise ValueError("Os limites do holdout devem utilizar datas sem fuso horário.")
    if any(value != value.normalize() for value in (train_end, test_start, test_end)):
        raise ValueError(
            "Os limites do holdout devem utilizar datas civis, sem horário."
        )
    if train_end >= test_start:
        raise ValueError("holdout_train_end deve ser anterior a holdout_start.")
    if pd.Timestamp(validation_windows[-1][1]) >= train_end:
        raise ValueError(
            "holdout_train_end deve ser posterior ao término da última janela de validação."
        )
    if test_end < test_start:
        raise ValueError("holdout_end não pode ser anterior a holdout_start.")

    for _, window_end in validation_windows:
        if pd.Timestamp(window_end) >= test_start:
            raise ValueError(
                "O holdout não pode se sobrepor às janelas de validação; "
                "todas as janelas devem terminar antes de holdout_start."
            )

    return (
        train_end.date().isoformat(),
        test_start.date().isoformat(),
        test_end.date().isoformat(),
    )


# ---------------------------------------------------------------------------
# Construção do conjunto supervisionado e validação da identidade
# ---------------------------------------------------------------------------


def _build_supervised_dataset(
    dataset: DeliveryDataset,
    *,
    allow_retrospective_features: bool,
) -> tuple[pd.DataFrame, tuple[FeatureDefinition, ...], tuple[str, ...]]:
    if not isinstance(dataset, DeliveryDataset):
        raise TypeError("'dataset' deve ser DeliveryDataset.")

    tables = {
        "orders": dataset.orders,
        "restaurants": dataset.restaurants,
        "customers": dataset.customers,
        "couriers": dataset.couriers,
    }

    # DeliveryDataset também pode ser construído diretamente. Recalcular o
    # fingerprint aqui impede que tabelas alteradas sejam usadas com metadados
    # que identificam outro conteúdo.
    fingerprint = calculate_dataset_fingerprint(
        tables,
        algorithm=dataset.metadata.fingerprint_algorithm,
    )
    if fingerprint.sha256 != dataset.metadata.fingerprint:
        raise ValueError(
            "O conteúdo do DeliveryDataset não corresponde ao fingerprint dos metadados."
        )
    if dict(fingerprint.table_sha256) != dict(dataset.metadata.table_fingerprints):
        raise ValueError(
            "Os fingerprints das tabelas não correspondem aos metadados do dataset."
        )

    orders = tables["orders"]
    delivered_mask = orders["status"].eq("delivered")
    delivered_orders = orders.loc[delivered_mask].copy(deep=True)
    if delivered_orders.empty:
        raise ValueError("Não existem pedidos entregues para a regressão de duração.")

    target = build_delivery_duration_target(orders)
    prediction_moment = PredictionMoment.RESTAURANT_DEPARTURE
    feature_definitions = get_delivery_feature_definitions(
        prediction_moment,
        allow_retrospective_features=allow_retrospective_features,
    )

    features = build_delivery_feature_frame(
        delivered_orders,
        tables["restaurants"],
        tables["customers"],
        tables["couriers"],
        prediction_moment=prediction_moment,
        allow_retrospective_features=allow_retrospective_features,
    )

    if not features.index.equals(target.index):
        raise ValueError(
            "A ordem e a identidade das features não correspondem ao target por order_id."
        )

    # A proveniência histórica de avg_rating não está documentada o suficiente
    # para usá-la como feature deste experimento.
    excluded = tuple(name for name in EXCLUDED_FEATURES if name in features.columns)
    if excluded:
        features = features.drop(columns=list(excluded))

    if not features.columns.is_unique or features.empty:
        raise ValueError("A matriz de features possui estrutura inválida.")

    selected_definitions = tuple(
        definition
        for definition in feature_definitions
        if definition.name in features.columns
    )
    selected_names = tuple(features.columns)
    definition_names = tuple(definition.name for definition in selected_definitions)
    if set(selected_names) != set(definition_names):
        raise ValueError(
            "Nem todas as features possuem definição temporal no catálogo."
        )

    order_id_index = pd.Index(
        delivered_orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )
    if not features.index.equals(order_id_index) or not target.index.equals(
        order_id_index
    ):
        raise ValueError("A identidade dos pedidos entregues não foi preservada.")

    order_timestamps = pd.to_datetime(
        delivered_orders["order_ts"].to_numpy(copy=True),
        format="mixed",
        errors="raise",
    )
    if (
        isinstance(order_timestamps, pd.DatetimeIndex)
        and order_timestamps.tz is not None
    ):
        raise ValueError(
            "O protocolo temporal padrão espera order_ts sem fuso horário, "
            "conforme o dataset v1."
        )

    diagnostic_rain = orders.set_index("order_id")["is_raining"].reindex(features.index)
    if diagnostic_rain.isna().any():
        raise ValueError("Não foi possível alinhar is_raining aos pedidos entregues.")

    experiment_data = features.copy(deep=True)
    experiment_data[DEFAULT_TIME_COLUMN] = np.asarray(order_timestamps)
    experiment_data[DEFAULT_TARGET_COLUMN] = target.to_numpy(
        dtype=np.float64, copy=True
    )
    experiment_data[DIAGNOSTIC_RAIN_COLUMN] = diagnostic_rain.to_numpy(dtype=bool)

    if experiment_data[DEFAULT_TIME_COLUMN].isna().any():
        raise ValueError("order_ts contém datas ausentes no conjunto supervisionado.")
    if not np.isfinite(
        experiment_data[DEFAULT_TARGET_COLUMN].to_numpy(dtype=float)
    ).all():
        raise ValueError("O target contém valores não finitos.")
    if (experiment_data[DEFAULT_TARGET_COLUMN] <= 0).any():
        raise ValueError("O target de duração deve ser estritamente positivo.")

    return experiment_data, selected_definitions, excluded


# ---------------------------------------------------------------------------
# Treinamento, métricas e diagnósticos
# ---------------------------------------------------------------------------


class _SklearnBaselineAdapter(RegressorMixin, BaseEstimator):
    """Adapta as baselines internas ao contrato de estimador do scikit-learn."""

    def __init__(self, baseline_name: str) -> None:
        self.baseline_name = baseline_name

    def fit(self, X: Any, y: Any) -> _SklearnBaselineAdapter:
        if self.baseline_name == "mean_baseline":
            estimator = MeanRegressor()
        elif self.baseline_name == "median_baseline":
            estimator = MedianRegressor()
        else:
            raise ValueError(
                f"Baseline desconhecida para o adaptador: {self.baseline_name}."
            )

        estimator.fit(X, y)
        self.estimator_ = estimator
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, attributes=["estimator_"])
        predictions = np.asarray(self.estimator_.predict(X), dtype=np.float64)
        return predictions


def _emit_progress(message: str, *, enabled: bool) -> None:
    """Emite uma mensagem de progresso imediatamente no terminal."""

    if not enabled:
        return
    timestamp = datetime.now().astimezone().strftime("%H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


def _format_progress_metric(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.4f}"


def _fit_with_progress(
    model: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    label: str,
    verbose: bool,
) -> float:
    """Executa fit com heartbeat periódico sem alterar o estimador."""

    started_at = time.perf_counter()
    if not verbose:
        model.fit(X, y)
        return time.perf_counter() - started_at

    stop_event = Event()

    def emit_heartbeat() -> None:
        while not stop_event.wait(_PROGRESS_HEARTBEAT_INTERVAL_SECONDS):
            elapsed = time.perf_counter() - started_at
            _emit_progress(
                f"{label}: treinamento ainda em execução há {elapsed:.0f}s.",
                enabled=True,
            )

    heartbeat_thread = Thread(
        target=emit_heartbeat,
        name="regression-fit-progress",
        daemon=True,
    )
    heartbeat_thread.start()
    try:
        model.fit(X, y)
    finally:
        stop_event.set()
        heartbeat_thread.join()

    return time.perf_counter() - started_at


def _build_estimator(
    model_name: str,
    *,
    X_train: pd.DataFrame,
    random_seed: int,
    n_jobs: int,
    scale_numeric: bool,
    model_params: Mapping[str, Any],
) -> Pipeline:
    preprocessor = create_preprocessor(
        X_train,
        scale_numeric=scale_numeric,
    )

    if model_name in BASELINE_MODEL_NAMES:
        estimator: Any = _SklearnBaselineAdapter(baseline_name=model_name)
    else:
        estimator = create_regression_model(
            model_name,
            random_state=random_seed,
            n_jobs=n_jobs,
            model_params=model_params,
        )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def _predict_finite(model: Pipeline, X: pd.DataFrame, context: str) -> np.ndarray:
    predictions = np.asarray(model.predict(X), dtype=np.float64)
    if predictions.ndim != 1 or len(predictions) != len(X):
        raise ValueError(
            f"O modelo produziu previsões com formato inválido em {context}."
        )
    if not np.isfinite(predictions).all():
        raise ValueError(f"O modelo produziu previsões não finitas em {context}.")
    return predictions


def _metric_payload(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    calculated = calculate_regression_metrics(y_true, y_pred)
    payload: dict[str, float | None] = {}
    for name, value in calculated.items():
        if value is None:
            payload[name] = None
        else:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"A métrica '{name}' retornou valor não finito.")
            payload[name] = numeric

    absolute_errors = np.abs(np.asarray(y_true, dtype=np.float64) - y_pred)
    payload["p90_absolute_error"] = float(np.quantile(absolute_errors, 0.90))
    payload["sample_count"] = float(len(absolute_errors))
    return payload


def _mean_metric_payload(
    window_payloads: Sequence[Mapping[str, float | None]],
) -> dict[str, float | None]:
    names = tuple(window_payloads[0])
    aggregated: dict[str, float | None] = {}
    for name in names:
        values = [
            payload[name] for payload in window_payloads if payload[name] is not None
        ]
        aggregated[name] = float(np.mean(values)) if values else None
    # sample_count não é média de janelas: representa o total observado.
    aggregated["sample_count"] = float(
        sum(int(payload["sample_count"] or 0) for payload in window_payloads)
    )
    return aggregated


def _residual_diagnostics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> ResidualDiagnostics:
    residuals = np.asarray(y_true, dtype=np.float64) - np.asarray(
        y_pred, dtype=np.float64
    )
    absolute = np.abs(residuals)
    if residuals.ndim != 1 or len(residuals) == 0 or not np.isfinite(residuals).all():
        raise ValueError("Não foi possível construir diagnósticos de resíduos válidos.")
    return ResidualDiagnostics(
        sample_count=len(residuals),
        mean=float(np.mean(residuals)),
        median=float(np.median(residuals)),
        standard_deviation=float(np.std(residuals, ddof=0)),
        minimum=float(np.min(residuals)),
        maximum=float(np.max(residuals)),
        mean_absolute_error=float(np.mean(absolute)),
        median_absolute_error=float(np.median(absolute)),
        p90_absolute_error=float(np.quantile(absolute, 0.90)),
        p95_absolute_error=float(np.quantile(absolute, 0.95)),
        p99_absolute_error=float(np.quantile(absolute, 0.99)),
        positive_count=int(np.count_nonzero(residuals > 0)),
        negative_count=int(np.count_nonzero(residuals < 0)),
        zero_count=int(np.count_nonzero(residuals == 0)),
    )


def _negative_prediction_diagnostics(
    predictions: np.ndarray,
) -> NegativePredictionDiagnostics:
    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError(
            "O vetor de previsões é inválido para o diagnóstico de negativos."
        )
    count = int(np.count_nonzero(values < 0))
    return NegativePredictionDiagnostics(
        sample_count=len(values),
        negative_count=count,
        negative_rate=float(count / len(values)),
        minimum_prediction=float(np.min(values)),
    )


def _build_nonnegative_prediction_interval(
    y_true: np.ndarray,
    predictions: np.ndarray,
    *,
    calibration_quantile: float,
    nominal_coverage: float,
    calibration_sample_count: int,
) -> tuple[np.ndarray, np.ndarray, PredictionIntervalDiagnostics]:
    """Constrói o intervalo empírico e impede limites inferiores negativos.

    A calibração continua sendo o quantil dos erros absolutos de validação.
    Somente o limite inferior é truncado em zero; cobertura e largura são
    recalculadas usando exatamente os limites que serão apresentados.
    """

    actual = np.asarray(y_true, dtype=np.float64)
    predicted = np.asarray(predictions, dtype=np.float64)
    if actual.ndim != 1 or predicted.ndim != 1 or actual.shape != predicted.shape:
        raise ValueError(
            "Target e previsões devem ser vetores unidimensionais alinhados."
        )
    if actual.size == 0:
        raise ValueError("O holdout deve conter observações para calibrar o intervalo.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError(
            "Target e previsões do intervalo devem conter valores finitos."
        )
    if np.any(actual <= 0):
        raise ValueError("O target de duração deve ser estritamente positivo.")

    quantile = float(calibration_quantile)
    coverage = float(nominal_coverage)
    if not math.isfinite(quantile) or quantile < 0:
        raise ValueError("O quantil de calibração deve ser finito e não negativo.")
    if not math.isfinite(coverage) or not 0.0 < coverage < 1.0:
        raise ValueError("A cobertura nominal deve estar entre 0 e 1, exclusive.")
    if (
        isinstance(calibration_sample_count, bool)
        or not isinstance(calibration_sample_count, int)
        or calibration_sample_count <= 0
    ):
        raise ValueError("calibration_sample_count deve ser um inteiro positivo.")

    raw_lower_bounds = predicted - quantile
    lower_bounds = np.maximum(raw_lower_bounds, 0.0)
    upper_bounds = predicted + quantile
    if np.any(upper_bounds < lower_bounds):
        raise ValueError(
            "O limite superior ficou abaixo do limite inferior após truncar em zero; "
            "verifique previsões pontuais negativas extremas."
        )

    interval_widths = upper_bounds - lower_bounds
    interval_covered = (actual >= lower_bounds) & (actual <= upper_bounds)
    diagnostics = PredictionIntervalDiagnostics(
        method=(
            "pooled_temporal_validation_absolute_error_quantile_higher_"
            "lower_bound_clipped_at_zero"
        ),
        nominal_coverage=coverage,
        calibration_sample_count=calibration_sample_count,
        calibration_absolute_error_quantile=quantile,
        holdout_sample_count=len(actual),
        holdout_coverage=float(np.mean(interval_covered)),
        mean_width=float(np.mean(interval_widths)),
        median_width=float(np.median(interval_widths)),
        p90_width=float(np.quantile(interval_widths, 0.90)),
        negative_lower_bound_count=int(np.count_nonzero(lower_bounds < 0)),
        lower_bound_clipped_count=int(np.count_nonzero(raw_lower_bounds < 0)),
    )
    return lower_bounds, upper_bounds, diagnostics


def _segment_diagnostics(
    holdout: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[RegressionSegmentResult, ...]:
    segment_columns = (
        ("city", "city"),
        ("vehicle", "vehicle"),
        ("is_raining", DIAGNOSTIC_RAIN_COLUMN),
    )
    results: list[RegressionSegmentResult] = []
    for dimension, column in segment_columns:
        if column not in holdout.columns:
            raise ValueError(f"A coluna de segmentação '{column}' não está disponível.")
        values = holdout[column].reset_index(drop=True)
        for segment_value in sorted(
            values.dropna().unique(), key=lambda value: str(value)
        ):
            mask = values.eq(segment_value).to_numpy(dtype=bool)
            if not mask.any():
                continue
            metrics = _metric_payload(y_true[mask], y_pred[mask])
            label = (
                str(bool(segment_value))
                if dimension == "is_raining"
                else str(segment_value)
            )
            results.append(
                RegressionSegmentResult(
                    dimension=dimension,
                    segment=label,
                    sample_count=int(mask.sum()),
                    metrics=metrics,
                )
            )
    return tuple(results)


def _format_timestamp(value: Any) -> str:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError("Um limite temporal do split é inválido.")
    return timestamp.isoformat()


def _window_report(
    split: Any, metrics: Mapping[str, float | None]
) -> RegressionWindowResult:
    return RegressionWindowResult(
        train_start=_format_timestamp(split.train_start),
        train_end=_format_timestamp(split.train_end),
        test_start=_format_timestamp(split.test_start),
        test_end=_format_timestamp(split.test_end),
        train_count=int(split.train_size),
        test_count=int(split.test_size),
        metrics=metrics,
    )


# ---------------------------------------------------------------------------
# Feature importance temporal por permutação
# ---------------------------------------------------------------------------


def _calculate_temporal_permutation_importance(
    selected_model_name: str,
    validation_splits: Sequence[Any],
    *,
    feature_names: tuple[str, ...],
    random_seed: int,
    n_jobs: int,
    scale_numeric: bool,
    model_params: Mapping[str, Any],
    verbose: bool,
) -> tuple[RegressionFeatureImportanceResult, ...]:
    """Calcula importância por permutação em cada janela de validação.

    O modelo selecionado é reajustado em cada split usando somente o treino
    anterior à janela. A permutação é avaliada exclusivamente na respectiva
    janela de validação.

    A função recebe apenas ``validation_splits``. Não recebe o holdout e,
    portanto, não pode utilizá-lo acidentalmente para calcular importância.

    Scoring:
        neg_mean_absolute_error

    Interpretação:
        A importância corresponde à diferença entre o score original e o
        score após permutar uma feature. Valores positivos indicam piora do
        MAE após a permutação, na escala original de minutos.

    Estabilidade:
        - dispersão entre repetições dentro de cada janela;
        - dispersão da importância média entre janelas;
        - taxa de janelas com importância média positiva;
        - média e desvio-padrão do ranking entre janelas.
    """

    if not validation_splits:
        raise ValueError(
            "A importância temporal exige pelo menos uma janela de validação."
        )

    if not feature_names or len(feature_names) != len(set(feature_names)):
        raise ValueError(
            "A importância temporal exige nomes de features não vazios e únicos."
        )

    window_results_by_feature: dict[
        str, list[RegressionFeatureImportanceWindowResult]
    ] = {feature_name: [] for feature_name in feature_names}

    for window_index, split in enumerate(validation_splits, start=1):
        X_train = split.train.loc[:, list(feature_names)]
        y_train = split.train[DEFAULT_TARGET_COLUMN].to_numpy(dtype=np.float64)
        X_validation = split.test.loc[:, list(feature_names)]
        y_validation = split.test[DEFAULT_TARGET_COLUMN].to_numpy(dtype=np.float64)

        if X_validation.empty or len(y_validation) == 0:
            raise ValueError(
                f"A janela {window_index} não possui observações de validação "
                "para calcular importância."
            )

        _emit_progress(
            f"Importância temporal: janela {window_index}/"
            f"{len(validation_splits)}; modelo={selected_model_name}; "
            f"treino={len(X_train):,}; validação={len(X_validation):,}.",
            enabled=verbose,
        )

        estimator = _build_estimator(
            selected_model_name,
            X_train=X_train,
            random_seed=random_seed,
            n_jobs=n_jobs,
            scale_numeric=scale_numeric,
            model_params=model_params,
        )

        fit_elapsed = _fit_with_progress(
            estimator,
            X_train,
            y_train,
            label=(
                f"Treinamento para feature importance de {selected_model_name}, "
                f"janela {window_index}/{len(validation_splits)}"
            ),
            verbose=verbose,
        )

        _emit_progress(
            f"Modelo reajustado para importância na janela {window_index} "
            f"em {fit_elapsed:.1f}s. Executando "
            f"{DEFAULT_FEATURE_IMPORTANCE_REPEATS} permutações por feature.",
            enabled=verbose,
        )

        try:
            permutation_result = permutation_importance(
                estimator,
                X_validation,
                y_validation,
                scoring=FEATURE_IMPORTANCE_SCORING,
                n_repeats=DEFAULT_FEATURE_IMPORTANCE_REPEATS,
                random_state=random_seed,
                n_jobs=n_jobs,
            )
        except Exception as exc:
            raise RuntimeError(
                "Falha ao calcular importância por permutação "
                f"na janela temporal {window_index}."
            ) from exc

        repeat_values = np.asarray(
            permutation_result.importances,
            dtype=np.float64,
        )

        expected_shape = (
            len(feature_names),
            DEFAULT_FEATURE_IMPORTANCE_REPEATS,
        )

        if repeat_values.shape != expected_shape:
            raise ValueError(
                "A matriz de importâncias retornada possui formato inesperado: "
                f"{repeat_values.shape}; esperado: {expected_shape}."
            )

        if not np.isfinite(repeat_values).all():
            raise ValueError(
                "A importância por permutação retornou valores não finitos."
            )

        window_means = np.mean(repeat_values, axis=1)
        window_standard_deviations = np.std(repeat_values, axis=1, ddof=0)
        positive_repeat_rates = np.mean(repeat_values > 0, axis=1)

        ranking_indices = sorted(
            range(len(feature_names)),
            key=lambda index: (
                -float(window_means[index]),
                feature_names[index],
            ),
        )
        ranks_by_index = {
            feature_index: rank
            for rank, feature_index in enumerate(ranking_indices, start=1)
        }

        for feature_index, feature_name in enumerate(feature_names):
            feature_repeats = tuple(
                float(value) for value in repeat_values[feature_index]
            )

            window_result = RegressionFeatureImportanceWindowResult(
                feature_name=feature_name,
                window_index=window_index,
                train_start=_format_timestamp(split.train_start),
                train_end=_format_timestamp(split.train_end),
                test_start=_format_timestamp(split.test_start),
                test_end=_format_timestamp(split.test_end),
                mean_importance=float(window_means[feature_index]),
                standard_deviation=float(window_standard_deviations[feature_index]),
                positive_repeat_rate=float(positive_repeat_rates[feature_index]),
                rank=ranks_by_index[feature_index],
                repeat_importances=feature_repeats,
            )

            window_results_by_feature[feature_name].append(window_result)

        _emit_progress(
            f"Importância temporal da janela {window_index} concluída; "
            f"features avaliadas={len(feature_names)}.",
            enabled=verbose,
        )

    consolidated: list[RegressionFeatureImportanceResult] = []

    for feature_name in feature_names:
        window_results = tuple(window_results_by_feature[feature_name])

        window_means = np.asarray(
            [result.mean_importance for result in window_results],
            dtype=np.float64,
        )
        within_window_standard_deviations = np.asarray(
            [result.standard_deviation for result in window_results],
            dtype=np.float64,
        )
        window_ranks = np.asarray(
            [result.rank for result in window_results],
            dtype=np.float64,
        )

        consolidated.append(
            RegressionFeatureImportanceResult(
                feature_name=feature_name,
                mean_importance=float(np.mean(window_means)),
                temporal_standard_deviation=float(np.std(window_means, ddof=0)),
                mean_within_window_standard_deviation=float(
                    np.mean(within_window_standard_deviations)
                ),
                minimum_window_importance=float(np.min(window_means)),
                maximum_window_importance=float(np.max(window_means)),
                positive_window_rate=float(np.mean(window_means > 0)),
                mean_rank=float(np.mean(window_ranks)),
                rank_standard_deviation=float(np.std(window_ranks, ddof=0)),
                windows=window_results,
            )
        )

    # Maior importância média primeiro. O nome é o desempate determinístico.
    consolidated.sort(
        key=lambda result: (
            -result.mean_importance,
            result.feature_name,
        )
    )

    return tuple(consolidated)


# ---------------------------------------------------------------------------
# Registros de previsão e Visual Analytics
# ---------------------------------------------------------------------------


def _prediction_records(
    holdout: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[RegressionPrediction, ...]:
    ids = holdout.index.tolist()
    timestamps = holdout[DEFAULT_TIME_COLUMN].tolist()
    cities = holdout["city"].tolist()
    vehicles = holdout["vehicle"].tolist()
    raining = holdout[DIAGNOSTIC_RAIN_COLUMN].tolist()

    records: list[RegressionPrediction] = []
    for index, order_id in enumerate(ids):
        if isinstance(order_id, np.integer):
            normalized_id: int | str = int(order_id)
        elif isinstance(order_id, (str, int)) and not isinstance(order_id, bool):
            normalized_id = order_id
        else:
            normalized_id = str(order_id)
        records.append(
            RegressionPrediction(
                order_id=normalized_id,
                order_timestamp=_format_timestamp(timestamps[index]),
                city=str(cities[index]),
                vehicle=str(vehicles[index]),
                is_raining=bool(raining[index]),
                observed_minutes=float(y_true[index]),
                predicted_minutes=float(y_pred[index]),
                lower_bound_minutes=float(lower[index]),
                upper_bound_minutes=float(upper[index]),
            )
        )
    return tuple(records)


def _infer_visual_feature_type(series: pd.Series) -> VisualValueType:
    """Infere o tipo visual pela representação real da coluna de entrada."""

    if not isinstance(series, pd.Series):
        raise TypeError("Cada feature visual deve ser uma pandas.Series.")

    dtype = series.dtype

    if isinstance(dtype, pd.CategoricalDtype):
        return VisualValueType.CATEGORICAL

    if pd.api.types.is_bool_dtype(dtype):
        return VisualValueType.BOOLEAN

    if pd.api.types.is_complex_dtype(dtype):
        raise TypeError(
            f"A feature '{series.name}' possui valores complexos não suportados."
        )

    if pd.api.types.is_numeric_dtype(dtype):
        numeric_values = pd.to_numeric(series.dropna(), errors="raise").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(numeric_values).all():
            raise ValueError(
                f"A feature numérica '{series.name}' contém valores não finitos."
            )
        return VisualValueType.NUMERIC

    if pd.api.types.is_datetime64_any_dtype(dtype):
        return VisualValueType.DATETIME

    if isinstance(dtype, pd.StringDtype):
        return VisualValueType.CATEGORICAL

    non_missing = series.dropna()
    if non_missing.empty:
        raise TypeError(
            f"Não é possível inferir o tipo visual da feature '{series.name}': "
            "todos os valores estão ausentes e o dtype não é informativo."
        )

    inferred = pd.api.types.infer_dtype(non_missing, skipna=True)

    if inferred == "boolean":
        return VisualValueType.BOOLEAN

    if inferred in {"integer", "floating", "mixed-integer-float", "decimal"}:
        numeric_values = pd.to_numeric(non_missing, errors="raise").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(numeric_values).all():
            raise ValueError(
                f"A feature numérica '{series.name}' contém valores não finitos."
            )
        return VisualValueType.NUMERIC

    if inferred in {"string", "unicode"}:
        return VisualValueType.CATEGORICAL

    if inferred in {"datetime", "datetime64"}:
        return VisualValueType.DATETIME

    raise TypeError(
        f"A feature '{series.name}' possui tipo visual não suportado "
        f"ou valores de tipos mistos: {inferred}."
    )


def _normalize_visual_feature_value(
    value: Any,
    *,
    value_type: VisualValueType,
    feature_name: str,
) -> str | int | float | bool | None:
    """Converte um escalar da matriz HOLDOUT para o contrato JSON visual."""

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return None

    if isinstance(value, np.generic):
        value = value.item()

    if value_type is VisualValueType.NUMERIC:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"A feature numérica '{feature_name}' contém um valor não numérico."
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(
                f"A feature numérica '{feature_name}' contém um valor não finito."
            )
        return int(value) if isinstance(value, (int, np.integer)) else numeric

    if value_type is VisualValueType.BOOLEAN:
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(
                f"A feature booleana '{feature_name}' contém um valor não booleano."
            )
        return bool(value)

    if value_type is VisualValueType.CATEGORICAL:
        if not isinstance(value, str):
            value = str(value)
        return value

    if value_type is VisualValueType.DATETIME:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            raise ValueError(
                f"A feature temporal '{feature_name}' deve conter timestamps "
                "com fuso horário explícito; nenhum fuso será atribuído."
            )
        return timestamp.isoformat()

    raise TypeError(
        f"A feature '{feature_name}' possui tipo visual não suportado: {value_type}."
    )


def _align_visual_holdout_features(
    predictions: Sequence[RegressionPrediction],
    holdout_features: pd.DataFrame,
    feature_definitions: Sequence[FeatureDefinition],
) -> tuple[pd.DataFrame, tuple[FeatureDefinition, ...]]:
    """Valida e alinha features HOLDOUT pela chave explícita order_id."""

    if not isinstance(holdout_features, pd.DataFrame):
        raise TypeError("'holdout_features' deve ser uma pandas.DataFrame.")

    if holdout_features.empty or len(holdout_features.columns) == 0:
        raise ValueError("A matriz HOLDOUT de features não pode estar vazia.")

    if holdout_features.index.nlevels != 1 or holdout_features.index.name != "order_id":
        raise ValueError(
            "O índice de 'holdout_features' deve identificar cada pedido por order_id."
        )

    if not holdout_features.index.is_unique or holdout_features.index.hasnans:
        raise ValueError(
            "A matriz HOLDOUT deve possuir order_id únicos e não ausentes."
        )

    if not holdout_features.columns.is_unique:
        raise ValueError("A matriz HOLDOUT contém nomes de features duplicados.")

    if any(
        not isinstance(name, str) or not name.strip()
        for name in holdout_features.columns
    ):
        raise ValueError(
            "Todos os nomes das features HOLDOUT devem ser textos válidos."
        )

    if isinstance(feature_definitions, (str, bytes)) or not isinstance(
        feature_definitions, Sequence
    ):
        raise TypeError(
            "'feature_definitions' deve ser uma sequência de FeatureDefinition."
        )

    definitions = tuple(feature_definitions)
    if not definitions:
        raise ValueError(
            "O catálogo deve fornecer definições para as features HOLDOUT."
        )

    if not all(isinstance(item, FeatureDefinition) for item in definitions):
        raise TypeError("Todas as definições visuais devem ser FeatureDefinition.")

    definition_names = tuple(item.name for item in definitions)
    if len(definition_names) != len(set(definition_names)):
        raise ValueError("O catálogo contém definições de features duplicadas.")

    column_names = tuple(holdout_features.columns)
    if set(column_names) != set(definition_names):
        raise ValueError(
            "As colunas da matriz HOLDOUT devem corresponder exatamente às "
            "features definidas no catálogo."
        )

    reserved_names = {
        "order_id",
        "order_timestamp",
        "observed_minutes",
        "predicted_minutes",
        "residual_minutes",
        "absolute_error_minutes",
        "lower_bound_minutes",
        "upper_bound_minutes",
    }
    conflicts = reserved_names.intersection(definition_names)
    if conflicts:
        raise ValueError(
            "O catálogo contém nomes de features reservados pelo relatório visual: "
            f"{sorted(conflicts)}."
        )

    prediction_ids = tuple(prediction.order_id for prediction in predictions)
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("As previsões HOLDOUT contêm order_id duplicados.")

    feature_ids = tuple(holdout_features.index.tolist())
    if set(feature_ids) != set(prediction_ids):
        raise ValueError(
            "Os order_id da matriz HOLDOUT devem corresponder exatamente aos "
            "order_id das previsões individuais."
        )

    aligned = holdout_features.loc[list(prediction_ids), list(definition_names)].copy(
        deep=False
    )
    return aligned, definitions


def _build_visual_analytics_report(
    *,
    experiment_id: str,
    dataset_name: str,
    dataset_version: str,
    dataset_fingerprint: str,
    predictions: Sequence[RegressionPrediction],
    holdout_features: pd.DataFrame | None = None,
    feature_definitions: Sequence[FeatureDefinition] | None = None,
) -> VisualAnalyticsReport:
    """Constrói o relatório visual a partir das previsões individuais do holdout.

    O relatório preserva o ID original de cada pedido em ``order_id``.
    ``observation_id`` utiliza o mesmo identificador quando ele é compatível
    com o contrato visual; para identificadores externos incompatíveis,
    utiliza um identificador interno estável, mantendo o valor original
    no campo ``order_id``.

    ``order_timestamp`` permanece como texto categórico porque o dataset
    fornece ``order_ts`` sem fuso horário. Não se atribui um timezone
    artificial nem se interpreta esse valor como timestamp de saída.

    O relatório não cria projeções PCA, UMAP ou t-SNE. As coordenadas dessas
    projeções precisam ser calculadas por um processo explícito e separado.
    """

    if not predictions:
        raise ValueError("O relatório visual exige pelo menos uma previsão individual.")

    base_fields = (
        VisualFieldDefinition(
            name="order_id",
            value_type=VisualValueType.CATEGORICAL,
            role=VisualFieldRole.IDENTIFIER,
            source="dataset.orders.order_id",
            description="Identificador original do pedido, preservado como texto.",
        ),
        VisualFieldDefinition(
            name="order_timestamp",
            value_type=VisualValueType.CATEGORICAL,
            role=VisualFieldRole.METADATA,
            source="dataset.orders.order_ts",
            description=(
                "Timestamp original de criação do pedido em texto ISO sem fuso "
                "horário. É uma referência de particionamento, não o instante "
                "de saída do restaurante ou de disponibilidade para inferência."
            ),
        ),
        VisualFieldDefinition(
            name="observed_minutes",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.TARGET,
            source="dataset.orders.delivery_minutes",
            description=("Duração observada após a saída do restaurante, em minutos."),
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="predicted_minutes",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.PREDICTION,
            source="model.holdout_predictions",
            description="Duração prevista pelo modelo selecionado, em minutos.",
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="residual_minutes",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.RESIDUAL,
            source="evaluation.holdout_residuals",
            description=(
                "Resíduo definido como duração observada menos duração prevista."
            ),
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="absolute_error_minutes",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.METADATA,
            source="evaluation.holdout_absolute_error",
            description="Valor absoluto do resíduo, em minutos.",
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="lower_bound_minutes",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.PREDICTION,
            source="model.prediction_interval",
            description=(
                "Limite inferior empírico do intervalo, calibrado em validação "
                "e truncado em zero."
            ),
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="upper_bound_minutes",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.PREDICTION,
            source="model.prediction_interval",
            description="Limite superior empírico do intervalo, em minutos.",
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="city",
            value_type=VisualValueType.CATEGORICAL,
            role=VisualFieldRole.METADATA,
            source="dataset.orders.city",
            description="Cidade associada ao pedido.",
        ),
        VisualFieldDefinition(
            name="vehicle",
            value_type=VisualValueType.CATEGORICAL,
            role=VisualFieldRole.METADATA,
            source="dataset.orders.vehicle",
            description="Tipo de veículo associado à entrega.",
        ),
        VisualFieldDefinition(
            name="is_raining",
            value_type=VisualValueType.BOOLEAN,
            role=VisualFieldRole.METADATA,
            source="dataset.orders.is_raining",
            description=(
                "Chuva realizada registrada no dataset; variável retrospectiva."
            ),
        ),
    )

    aligned_features: pd.DataFrame | None = None
    normalized_feature_definitions: tuple[FeatureDefinition, ...] = ()
    feature_types: dict[str, VisualValueType] = {}
    feature_fields: dict[str, VisualFieldDefinition] = {}

    if (holdout_features is None) != (feature_definitions is None):
        raise ValueError(
            "'holdout_features' e 'feature_definitions' devem ser informados juntos."
        )

    if holdout_features is not None and feature_definitions is not None:
        aligned_features, normalized_feature_definitions = (
            _align_visual_holdout_features(
                predictions,
                holdout_features,
                feature_definitions,
            )
        )

        for definition in normalized_feature_definitions:
            value_type = _infer_visual_feature_type(aligned_features[definition.name])
            feature_types[definition.name] = value_type
            feature_fields[definition.name] = VisualFieldDefinition(
                name=definition.name,
                value_type=value_type,
                role=VisualFieldRole.FEATURE,
                source=definition.source,
                description=definition.description,
                available_at=definition.available_at,
                availability_mode=definition.availability_mode,
            )

    # Quando uma dimensão do relatório também é entrada do modelo, sua definição
    # temporal como feature prevalece, sem criar campos duplicados.
    fields_list: list[VisualFieldDefinition] = []
    for base_field in base_fields:
        fields_list.append(feature_fields.pop(base_field.name, base_field))
    fields_list.extend(feature_fields.values())
    fields = tuple(fields_list)

    observations: list[VisualObservation] = []

    for index, prediction in enumerate(predictions, start=1):
        original_order_id = str(prediction.order_id)

        if _VISUAL_OBSERVATION_ID_PATTERN.fullmatch(original_order_id):
            observation_id = original_order_id
        else:
            observation_id = f"observation-{index:08d}"

        residual = float(prediction.observed_minutes) - float(
            prediction.predicted_minutes
        )

        values = {
            "order_id": original_order_id,
            "order_timestamp": prediction.order_timestamp,
            "observed_minutes": float(prediction.observed_minutes),
            "predicted_minutes": float(prediction.predicted_minutes),
            "residual_minutes": residual,
            "absolute_error_minutes": abs(residual),
            "lower_bound_minutes": float(prediction.lower_bound_minutes),
            "upper_bound_minutes": float(prediction.upper_bound_minutes),
            "city": prediction.city,
            "vehicle": prediction.vehicle,
            "is_raining": prediction.is_raining,
        }

        if aligned_features is not None:
            feature_row = aligned_features.iloc[index - 1]
            for feature_name, value_type in feature_types.items():
                values[feature_name] = _normalize_visual_feature_value(
                    feature_row[feature_name],
                    value_type=value_type,
                    feature_name=feature_name,
                )

        observations.append(
            VisualObservation(
                observation_id=observation_id,
                split=EvaluationSplit.HOLDOUT,
                values=values,
            )
        )

    encoding = VisualEncoding(
        channels={
            VisualChannel.X: "observed_minutes",
            VisualChannel.Y: "predicted_minutes",
            VisualChannel.COLOR: "city",
            VisualChannel.SIZE: "absolute_error_minutes",
            VisualChannel.SHAPE: "vehicle",
            VisualChannel.TIME: "order_timestamp",
        },
        coordinated_views=(
            "residual_minutes",
            "is_raining",
            "lower_bound_minutes",
            "upper_bound_minutes",
        ),
    )

    return VisualAnalyticsReport(
        experiment_id=experiment_id,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        dataset_fingerprint=dataset_fingerprint,
        fields=fields,
        observations=tuple(observations),
        encoding=encoding,
        metadata={
            "analysis_scope": "holdout_individual_predictions",
            "evaluation_split": EvaluationSplit.HOLDOUT.value,
            "selected_model_predictions": True,
            "model_input_feature_names": tuple(
                definition.name for definition in normalized_feature_definitions
            ),
            "model_input_feature_count": len(normalized_feature_definitions),
            "target_semantics": ("delivery_minutes_after_restaurant_departure"),
            "residual_definition": "observed_minutes_minus_predicted_minutes",
            "temporal_reference": ("order_ts_timezone_naive_partitioning_proxy"),
            "temporal_reference_has_timezone": False,
            "is_raining_semantics": "realized_weather_retrospective",
            "interval_calibration": (
                "pooled_temporal_validation_absolute_error_quantile"
            ),
            "interval_lower_bound_policy": "clip_at_zero",
            "projection_status": "not_generated",
            "projection_note": (
                "PCA, UMAP and t-SNE coordinates are not fabricated; "
                "projection generation is a separate operation."
            ),
        },
    )


def _history_metrics(report: RegressionExperimentReport) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {
        "selected_model_mean_validation_mae": report.selected_validation_metrics.get(
            "mae"
        ),
        "selected_model_mean_validation_rmse": report.selected_validation_metrics.get(
            "rmse"
        ),
        "selected_model_pooled_validation_mae": report.selected_pooled_validation_metrics.get(
            "mae"
        ),
        "selected_model_pooled_validation_rmse": report.selected_pooled_validation_metrics.get(
            "rmse"
        ),
        "holdout_mae": report.holdout.metrics.get("mae"),
        "holdout_rmse": report.holdout.metrics.get("rmse"),
        "holdout_medae": report.holdout.metrics.get("medae"),
        "holdout_r2": report.holdout.metrics.get("r2"),
        "holdout_wape": report.holdout.metrics.get("wape"),
        "holdout_p90_absolute_error": report.holdout.metrics.get("p90_absolute_error"),
        "interval_nominal_coverage": report.holdout.prediction_interval.nominal_coverage,
        "interval_holdout_coverage": report.holdout.prediction_interval.holdout_coverage,
        "interval_calibration_quantile": report.holdout.prediction_interval.calibration_absolute_error_quantile,
        "interval_mean_width": report.holdout.prediction_interval.mean_width,
        "interval_negative_lower_bound_count": float(
            report.holdout.prediction_interval.negative_lower_bound_count
        ),
        "interval_lower_bound_clipped_count": float(
            report.holdout.prediction_interval.lower_bound_clipped_count
        ),
        "holdout_negative_prediction_count": float(
            report.holdout.negative_prediction_diagnostics.negative_count
        ),
        "holdout_negative_prediction_rate": report.holdout.negative_prediction_diagnostics.negative_rate,
        "validation_residual_mean": report.validation_residual_diagnostics.mean,
        "validation_residual_p90_absolute_error": report.validation_residual_diagnostics.p90_absolute_error,
        "holdout_residual_mean": report.holdout.residual_diagnostics.mean,
        "holdout_residual_p90_absolute_error": report.holdout.residual_diagnostics.p90_absolute_error,
    }

    for model in report.model_results:
        prefix = f"model_{model.model_name}"
        metrics[f"{prefix}_mean_validation_mae"] = model.mean_validation_mae
        metrics[f"{prefix}_mean_validation_rmse"] = model.mean_validation_rmse
        for index, window in enumerate(model.windows, start=1):
            for metric_name, value in window.metrics.items():
                if metric_name == "sample_count":
                    continue
                metrics[f"{prefix}_window_{index}_{metric_name}"] = value

    for index, importance in enumerate(report.feature_importance, start=1):
        prefix = f"feature_importance_{index:02d}"

        metrics[f"{prefix}_mean"] = importance.mean_importance
        metrics[f"{prefix}_temporal_std"] = importance.temporal_standard_deviation
        metrics[f"{prefix}_within_window_std"] = (
            importance.mean_within_window_standard_deviation
        )
        metrics[f"{prefix}_positive_window_rate"] = importance.positive_window_rate
        metrics[f"{prefix}_mean_rank"] = importance.mean_rank
        metrics[f"{prefix}_rank_std"] = importance.rank_standard_deviation

        for window in importance.windows:
            window_prefix = f"{prefix}_window_{window.window_index}"
            metrics[f"{window_prefix}_mean"] = window.mean_importance
            metrics[f"{window_prefix}_std"] = window.standard_deviation
            metrics[f"{window_prefix}_positive_repeat_rate"] = (
                window.positive_repeat_rate
            )
            metrics[f"{window_prefix}_rank"] = float(window.rank)

    for segment in report.holdout.segment_metrics:
        prefix = f"segment_{segment.dimension}_{segment.segment}"
        metrics[f"{prefix}_sample_count"] = float(segment.sample_count)
        for metric_name, value in segment.metrics.items():
            if metric_name != "sample_count":
                metrics[f"{prefix}_{metric_name}"] = value

    return metrics


# ---------------------------------------------------------------------------
# Explainability e diagnósticos estruturados
# ---------------------------------------------------------------------------


def _string_labels(values: pd.Series) -> np.ndarray:
    """Converte rótulos categóricos alinhados em strings não vazias."""

    normalized = values.astype(str).to_numpy(dtype=object)
    if normalized.ndim != 1 or not len(normalized):
        raise ValueError("A segmentação de diagnósticos contém rótulos inválidos.")
    if any(not value.strip() for value in normalized):
        raise ValueError("A segmentação de diagnósticos contém rótulos vazios.")
    return normalized


def _build_regression_diagnostics(
    *,
    validation_splits: Sequence[Any],
    validation_y_true: np.ndarray,
    validation_y_pred: np.ndarray,
    holdout_frame: pd.DataFrame,
    holdout_y_true: np.ndarray,
    holdout_y_pred: np.ndarray,
) -> tuple[DiagnosticReport, ...]:
    """Constrói diagnósticos separados para validação e holdout.

    A validação contém métricas globais, por cidade e por janela temporal.
    O holdout é descrito separadamente e não participa da seleção, da
    importância por permutação ou do treinamento.
    """

    validation_city_labels: list[str] = []
    validation_window_labels: list[str] = []

    for window_index, split in enumerate(validation_splits, start=1):
        window_label = (
            f"window_{window_index:02d}:"
            f"{_format_timestamp(split.test_start)}.."
            f"{_format_timestamp(split.test_end)}"
        )
        validation_city_labels.extend(_string_labels(split.test["city"]).tolist())
        validation_window_labels.extend([window_label] * len(split.test))

    if len(validation_city_labels) != len(validation_y_true):
        raise ValueError(
            "Os rótulos de cidade da validação não correspondem às previsões."
        )

    if len(validation_window_labels) != len(validation_y_true):
        raise ValueError(
            "Os rótulos de janela da validação não correspondem às previsões."
        )

    validation_diagnostic = build_regression_diagnostic(
        validation_y_true,
        validation_y_pred,
        diagnostic_id="regression-validation-residual-analysis",
        segments={
            "city": validation_city_labels,
            "validation_window": validation_window_labels,
        },
    )

    holdout_segments = {
        "city": _string_labels(holdout_frame["city"]),
        "vehicle": _string_labels(holdout_frame["vehicle"]),
        "is_raining": _string_labels(holdout_frame[DIAGNOSTIC_RAIN_COLUMN]),
    }

    holdout_diagnostic = build_regression_diagnostic(
        holdout_y_true,
        holdout_y_pred,
        diagnostic_id="regression-holdout-residual-analysis",
        segments=holdout_segments,
    )

    return validation_diagnostic, holdout_diagnostic


def _build_model_selection_explanation(
    *,
    model_results: Sequence[RegressionModelResult],
    selected_result: RegressionModelResult,
) -> ModelSelectionExplanation:
    """Explica a seleção com os mesmos critérios determinísticos do runner."""

    ranked_results = sorted(
        model_results,
        key=lambda result: (
            result.mean_validation_mae,
            result.mean_validation_rmse,
            result.model_name,
        ),
    )

    candidates: list[ModelCandidateScore] = []

    for rank, result in enumerate(ranked_results, start=1):
        window_scores = {
            f"window_{index:02d}": float(window.metrics["mae"])
            for index, window in enumerate(result.windows, start=1)
            if window.metrics.get("mae") is not None
        }

        candidates.append(
            ModelCandidateScore(
                model_name=result.model_name,
                score=result.mean_validation_mae,
                rank=rank,
                window_scores=window_scores,
                sample_count=sum(window.test_count for window in result.windows),
            )
        )

    return ModelSelectionExplanation(
        selected_model=selected_result.model_name,
        metric_name="mean_validation_mae",
        direction=SelectionDirection.MINIMIZE,
        selection_rule=(
            "Menor média simples do MAE entre as janelas temporais de validação; "
            "desempate pelo menor RMSE médio e, por fim, pelo nome do modelo "
            "em ordem lexicográfica."
        ),
        selected_score=selected_result.mean_validation_mae,
        rationale=(
            f"O modelo '{selected_result.model_name}' apresentou o menor "
            f"MAE médio de validação ({selected_result.mean_validation_mae:.6f}), "
            "aplicando os mesmos critérios de desempate registrados no experimento. "
            "As métricas do holdout não participam desta decisão."
        ),
        candidates=tuple(candidates),
        window_count=len(selected_result.windows),
    )


def _build_feature_importance_explanation(
    *,
    feature_importance: Sequence[RegressionFeatureImportanceResult],
    random_seed: int,
) -> FeatureImportanceExplanation:
    """Converte a importância temporal do runner para o contrato comum."""

    records: list[FeatureImportanceRecord] = []

    for result in feature_importance:
        window_importance = {
            (
                f"window_{window.window_index:02d}:"
                f"{window.test_start[:10]}..{window.test_end[:10]}"
            ): window.mean_importance
            for window in result.windows
        }

        positive_repeat_rate = float(
            np.mean([window.positive_repeat_rate for window in result.windows])
        )

        records.append(
            FeatureImportanceRecord(
                feature_name=result.feature_name,
                mean_importance=result.mean_importance,
                # O desvio padrão principal do contrato representa a variação
                # temporal entre janelas; a variação dentro das janelas será
                # registrada separadamente nas evidências.
                standard_deviation=result.temporal_standard_deviation,
                positive_repeat_rate=positive_repeat_rate,
                positive_window_rate=result.positive_window_rate,
                mean_rank=result.mean_rank,
                rank_standard_deviation=result.rank_standard_deviation,
                window_importance=window_importance,
            )
        )

    if not records:
        raise ValueError(
            "Não é possível explicar a importância sem features avaliadas."
        )

    return FeatureImportanceExplanation(
        method=FEATURE_IMPORTANCE_METHOD,
        scoring=FEATURE_IMPORTANCE_SCORING,
        evaluated_on="selected_model_temporal_validation_windows_only",
        features=tuple(records),
        repeats=DEFAULT_FEATURE_IMPORTANCE_REPEATS,
        random_seed=random_seed,
        interpretation=(
            "Valores positivos indicam aumento do MAE após a permutação. "
            "A importância mede dependência preditiva associativa do modelo, "
            "não efeito causal. O desvio padrão principal representa variação "
            "entre janelas; a dispersão entre repetições dentro de cada janela "
            "é preservada nas evidências quantitativas."
        ),
    )


def _build_explainability_evidence(
    *,
    selected_result: RegressionModelResult,
    model_results: Sequence[RegressionModelResult],
    feature_importance: Sequence[RegressionFeatureImportanceResult],
    validation_diagnostic: DiagnosticReport,
    holdout_diagnostic: DiagnosticReport,
    holdout_result: RegressionHoldoutResult,
    validation_sample_count: int,
) -> tuple[ExplanationEvidence, ...]:
    """Reúne evidências quantitativas com identificação explícita do split."""

    evidence: list[ExplanationEvidence] = []

    evidence.append(
        ExplanationEvidence(
            evidence_id="selection_validation_mean_mae",
            metric_name="mean_validation_mae",
            value=selected_result.mean_validation_mae,
            description=(
                "Média simples do MAE das janelas temporais do modelo selecionado."
            ),
            source="model_selection",
            split="validation",
            sample_count=validation_sample_count,
        )
    )

    evidence.append(
        ExplanationEvidence(
            evidence_id="selection_validation_mean_rmse",
            metric_name="mean_validation_rmse",
            value=selected_result.mean_validation_rmse,
            description=(
                "Média simples do RMSE das janelas temporais do modelo selecionado."
            ),
            source="model_selection",
            split="validation",
            sample_count=validation_sample_count,
        )
    )

    evidence.append(
        ExplanationEvidence(
            evidence_id="selection_validation_pooled_mae",
            metric_name="pooled_validation_mae",
            value=selected_result.pooled_validation_metrics.get("mae"),
            description=(
                "MAE agregado sobre as observações concatenadas das janelas "
                "de validação do modelo selecionado."
            ),
            source="selected_model.pooled_validation_metrics",
            split="validation",
            sample_count=validation_sample_count,
        )
    )

    evidence.append(
        ExplanationEvidence(
            evidence_id="selection_validation_pooled_rmse",
            metric_name="pooled_validation_rmse",
            value=selected_result.pooled_validation_metrics.get("rmse"),
            description=(
                "RMSE agregado sobre as observações concatenadas das janelas "
                "de validação do modelo selecionado."
            ),
            source="selected_model.pooled_validation_metrics",
            split="validation",
            sample_count=validation_sample_count,
        )
    )

    for model in model_results:
        for index, window in enumerate(model.windows, start=1):
            evidence.append(
                ExplanationEvidence(
                    evidence_id=(
                        f"candidate_{model.model_name}_window_{index:02d}_mae"
                    ),
                    metric_name="validation_window_mae",
                    value=window.metrics.get("mae"),
                    description=(
                        f"MAE do modelo '{model.model_name}' na janela "
                        f"{window.test_start} a {window.test_end}."
                    ),
                    source=f"model_results.{model.model_name}",
                    split="validation",
                    window=f"{window.test_start}..{window.test_end}",
                    sample_count=window.test_count,
                )
            )

    validation_diagnostic_metrics = validation_diagnostic.metrics
    holdout_diagnostic_metrics = holdout_diagnostic.metrics

    for split_name, diagnostic_metrics, diagnostic_sample_count in (
        (
            "validation",
            validation_diagnostic_metrics,
            validation_diagnostic.sample_count,
        ),
        (
            "holdout",
            holdout_diagnostic_metrics,
            holdout_diagnostic.sample_count,
        ),
    ):
        for metric_name in (
            "mae",
            "rmse",
            "wape",
            "mean_residual",
            "median_residual",
            "p90_absolute_error",
            "p95_absolute_error",
            "max_absolute_error",
            "anomaly_count",
            "anomaly_rate",
            "anomaly_detection_method",
        ):
            if metric_name not in diagnostic_metrics:
                continue

            evidence.append(
                ExplanationEvidence(
                    evidence_id=f"{split_name}_diagnostic_{metric_name}",
                    metric_name=metric_name,
                    value=diagnostic_metrics[metric_name],
                    description=(
                        f"Diagnóstico de regressão do split {split_name}; "
                        f"métrica '{metric_name}'."
                    ),
                    source=f"{split_name}_residual_diagnostic",
                    split=split_name,
                    sample_count=diagnostic_sample_count,
                )
            )

    holdout_metric_descriptions = {
        "mae": "Erro absoluto médio observado no holdout.",
        "rmse": "Raiz do erro quadrático médio observada no holdout.",
        "medae": "Mediana do erro absoluto observado no holdout.",
        "r2": "Coeficiente de determinação observado no holdout.",
        "wape": "Erro percentual absoluto ponderado observado no holdout.",
        "p90_absolute_error": "Percentil 90 do erro absoluto observado no holdout.",
    }

    for metric_name, description in holdout_metric_descriptions.items():
        evidence.append(
            ExplanationEvidence(
                evidence_id=f"holdout_metric_{metric_name}",
                metric_name=metric_name,
                value=holdout_result.metrics.get(metric_name),
                description=description,
                source="holdout.metrics",
                split="holdout",
                sample_count=holdout_result.test_count,
            )
        )

    interval = holdout_result.prediction_interval

    evidence.extend(
        (
            ExplanationEvidence(
                evidence_id="interval_nominal_coverage",
                metric_name="interval_nominal_coverage",
                value=interval.nominal_coverage,
                description=(
                    "Cobertura nominal configurada para o intervalo empírico."
                ),
                source="prediction_interval",
                split="validation_calibration",
                sample_count=interval.calibration_sample_count,
            ),
            ExplanationEvidence(
                evidence_id="interval_calibration_quantile",
                metric_name="interval_calibration_absolute_error_quantile",
                value=interval.calibration_absolute_error_quantile,
                description=(
                    "Quantil dos erros absolutos agrupados da validação usado "
                    "para calibrar a faixa empírica."
                ),
                source="prediction_interval",
                split="validation",
                sample_count=interval.calibration_sample_count,
            ),
            ExplanationEvidence(
                evidence_id="interval_holdout_coverage",
                metric_name="interval_holdout_coverage",
                value=interval.holdout_coverage,
                description=(
                    "Cobertura observada no holdout, registrada apenas como "
                    "diagnóstico retrospectivo."
                ),
                source="prediction_interval",
                split="holdout",
                sample_count=interval.holdout_sample_count,
            ),
            ExplanationEvidence(
                evidence_id="interval_holdout_mean_width",
                metric_name="interval_holdout_mean_width",
                value=interval.mean_width,
                description="Largura média da faixa apresentada no holdout.",
                source="prediction_interval",
                split="holdout",
                sample_count=interval.holdout_sample_count,
            ),
        )
    )

    for importance in feature_importance:
        evidence.append(
            ExplanationEvidence(
                evidence_id=f"feature_importance_{importance.feature_name}",
                metric_name="temporal_permutation_importance",
                value={
                    "mean_importance": importance.mean_importance,
                    "temporal_standard_deviation": (
                        importance.temporal_standard_deviation
                    ),
                    "mean_within_window_standard_deviation": (
                        importance.mean_within_window_standard_deviation
                    ),
                    "minimum_window_importance": (importance.minimum_window_importance),
                    "maximum_window_importance": (importance.maximum_window_importance),
                    "positive_window_rate": importance.positive_window_rate,
                    "mean_rank": importance.mean_rank,
                    "rank_standard_deviation": importance.rank_standard_deviation,
                },
                description=(
                    f"Importância temporal por permutação da feature "
                    f"'{importance.feature_name}' no modelo selecionado."
                ),
                source="temporal_permutation_importance",
                split="validation",
                sample_count=validation_sample_count,
            )
        )

        for window in importance.windows:
            evidence.append(
                ExplanationEvidence(
                    evidence_id=(
                        f"feature_importance_{importance.feature_name}_"
                        f"window_{window.window_index:02d}"
                    ),
                    metric_name="window_permutation_importance",
                    value={
                        "mean_importance": window.mean_importance,
                        "standard_deviation": window.standard_deviation,
                        "positive_repeat_rate": window.positive_repeat_rate,
                        "rank": window.rank,
                    },
                    description=(
                        f"Importância da feature '{importance.feature_name}' "
                        f"na janela {window.test_start} a {window.test_end}."
                    ),
                    source="temporal_permutation_importance.window",
                    split="validation",
                    window=f"{window.test_start}..{window.test_end}",
                    sample_count=next(
                        (
                            item.test_count
                            for item in selected_result.windows
                            if item.test_start == window.test_start
                            and item.test_end == window.test_end
                        ),
                        None,
                    ),
                )
            )

    return tuple(evidence)


def _build_explainability_limitations(
    *,
    allow_retrospective_features: bool,
) -> tuple[ExplainabilityLimitation, ...]:
    """Registra limitações metodológicas específicas da regressão de duração."""

    limitations = [
        ExplainabilityLimitation(
            category="synthetic_data",
            description=(
                "O experimento utiliza o Synthetic Delivery Dataset; os dados "
                "não representam uma amostra observacional de uma operação real."
            ),
            impact=(
                "As métricas e explicações não demonstram desempenho, "
                "generalização ou impacto operacional em produção."
            ),
            mitigation=(
                "Revalidar o protocolo com dados operacionais representativos, "
                "governança de dados e monitoramento temporal."
            ),
        ),
        ExplainabilityLimitation(
            category="target_semantics",
            description=(
                "delivery_minutes representa a duração após a saída do restaurante. "
                "O dataset não registra os instantes de atribuição, preparo concluído "
                "ou saída."
            ),
            impact=(
                "O target não corresponde ao ciclo completo do pedido nem a um ETA "
                "operacional iniciado no momento da compra."
            ),
            mitigation=(
                "Coletar timestamps operacionais confiáveis e definir explicitamente "
                "o instante de inferência e o horizonte previsto."
            ),
        ),
        ExplainabilityLimitation(
            category="temporal_proxy",
            description=(
                "order_ts é utilizado como eixo de particionamento temporal e não "
                "comprova o instante real de disponibilidade das features."
            ),
            impact=(
                "A separação temporal reduz vazamento entre períodos, mas não prova "
                "que todas as features estariam disponíveis no momento real da previsão."
            ),
            mitigation=(
                "Adicionar timestamps de disponibilidade e validar a linhagem "
                "temporal de cada variável."
            ),
        ),
        ExplainabilityLimitation(
            category="target_selection",
            description=(
                "Somente pedidos efetivamente entregues possuem delivery_minutes "
                "conhecido e entram no conjunto supervisionado."
            ),
            impact=(
                "Os resultados descrevem pedidos entregues e não estimam a duração "
                "de pedidos cancelados nem corrigem eventual viés de seleção."
            ),
            mitigation=(
                "Definir objetivos específicos para cancelamentos e avaliar "
                "conjuntamente seleção, censura e duração quando aplicável."
            ),
        ),
        ExplainabilityLimitation(
            category="permutation_association",
            description=(
                "A importância por permutação mede a dependência preditiva do modelo "
                "em relação às features avaliadas; não identifica efeitos causais."
            ),
            impact=(
                "Features correlacionadas podem compartilhar ou mascarar importância, "
                "e a permutação pode produzir combinações pouco realistas."
            ),
            mitigation=(
                "Complementar a análise com conhecimento de domínio, desenho causal "
                "apropriado e avaliações de sensibilidade."
            ),
        ),
        ExplainabilityLimitation(
            category="temporal_stability_scope",
            description=(
                "A estabilidade de importância é estimada nas janelas de validação "
                "configuradas e no período sintético disponível."
            ),
            impact=(
                "Não garante estabilidade em outras estações, regiões ou mudanças "
                "de processo."
            ),
            mitigation=(
                "Ampliar o histórico temporal e monitorar deriva de dados, "
                "desempenho e importância em períodos futuros."
            ),
        ),
        ExplainabilityLimitation(
            category="interval_calibration",
            description=(
                "O intervalo é calibrado por quantil empírico dos erros absolutos "
                "de validação agrupados; as observações temporais podem ser dependentes."
            ),
            impact=(
                "A cobertura nominal não constitui garantia estatística formal. "
                "A cobertura do holdout é somente uma observação retrospectiva."
            ),
            mitigation=(
                "Avaliar calibração temporal em períodos independentes e considerar "
                "métodos adequados à dependência e à possível deriva."
            ),
        ),
        ExplainabilityLimitation(
            category="retrospective_rain_diagnostic",
            description=(
                "A segmentação diagnóstica por is_raining utiliza chuva realizada, "
                "inclusive no holdout."
            ),
            impact=(
                "Essa segmentação é retrospectiva e não comprova que a informação "
                "meteorológica estaria disponível no instante de decisão."
            ),
            mitigation=(
                "Usar previsões meteorológicas arquivadas com seus timestamps "
                "de emissão e disponibilidade para uma avaliação operacional."
            ),
        ),
    ]

    if allow_retrospective_features:
        limitations.append(
            ExplainabilityLimitation(
                category="retrospective_features",
                description=(
                    "O experimento foi autorizado a incluir features retrospectivas."
                ),
                impact=(
                    "Parte da informação utilizada pode não estar disponível no "
                    "momento operacional de inferência."
                ),
                mitigation=(
                    "Comparar com um protocolo estritamente point-in-time e "
                    "restringir a inferência a features disponíveis no instante definido."
                ),
            )
        )

    return tuple(limitations)


def _build_ml_explainability_report(
    *,
    experiment_id: str,
    dataset: DeliveryDataset,
    code_version: str | None,
    model_version: str,
    parent_experiment_id: str | None,
    selected_result: RegressionModelResult,
    model_results: Sequence[RegressionModelResult],
    feature_importance: Sequence[RegressionFeatureImportanceResult],
    diagnostics: tuple[DiagnosticReport, ...],
    holdout_result: RegressionHoldoutResult,
    validation_sample_count: int,
    random_seed: int,
    artifact_path: str,
    artifact_metadata: ArtifactMetadata,
    allow_retrospective_features: bool,
) -> MLExplainabilityReport:
    """Consolida seleção, importância, diagnósticos, evidências e proveniência."""

    if len(diagnostics) != 2:
        raise ValueError(
            "A Explainability de regressão exige diagnósticos de validação e holdout."
        )

    validation_diagnostic, holdout_diagnostic = diagnostics

    selection = _build_model_selection_explanation(
        model_results=model_results,
        selected_result=selected_result,
    )

    feature_importance_explanation = _build_feature_importance_explanation(
        feature_importance=feature_importance,
        random_seed=random_seed,
    )

    evidence = _build_explainability_evidence(
        selected_result=selected_result,
        model_results=model_results,
        feature_importance=feature_importance,
        validation_diagnostic=validation_diagnostic,
        holdout_diagnostic=holdout_diagnostic,
        holdout_result=holdout_result,
        validation_sample_count=validation_sample_count,
    )

    provenance = ExplainabilityProvenance(
        experiment_id=experiment_id,
        dataset_fingerprint=dataset.metadata.fingerprint,
        code_version=code_version,
        generator_version=dataset.metadata.generator_version,
        dataset_version=dataset.metadata.version,
        model_version=model_version,
        parent_experiment_id=parent_experiment_id,
        artifact_path=artifact_path,
        artifact_sha256=artifact_metadata.artifact_sha256,
    )

    limitations = _build_explainability_limitations(
        allow_retrospective_features=allow_retrospective_features,
    )

    return MLExplainabilityReport(
        experiment_id=experiment_id,
        task_type=MLTaskType.REGRESSION,
        summary=(
            f"Regressão temporal de duração de entrega. O modelo "
            f"'{selected_result.model_name}' foi selecionado por menor MAE médio "
            "nas janelas de validação. A importância por permutação foi calculada "
            "somente nas janelas de validação; os diagnósticos do holdout são "
            "retrospectivos e não influenciam a seleção."
        ),
        selection=selection,
        feature_importance=feature_importance_explanation,
        diagnostics=diagnostics,
        evidence=evidence,
        limitations=limitations,
        provenance=provenance,
    )


# ---------------------------------------------------------------------------
# Tratamento de falhas e interrupções do histórico
# ---------------------------------------------------------------------------


def _mark_history_failed(
    history_store: ExperimentHistoryStore,
    experiment_id: str,
    original_error: Exception,
) -> Exception | None:
    """Tenta concluir como FAILED sem sobrescrever estados terminais."""

    try:
        record = history_store.get_experiment(experiment_id)
        if record.status in {
            ExperimentStatus.COMPLETED,
            ExperimentStatus.FAILED,
            ExperimentStatus.CANCELLED,
        }:
            return None
        if record.status is ExperimentStatus.PENDING:
            history_store.start_experiment(experiment_id)
        history_store.finish_experiment(
            MLExperimentResult(
                experiment_id=experiment_id,
                status=ExperimentStatus.FAILED,
                metrics={},
                artifact_path=None,
                error_message=f"{type(original_error).__name__}: {original_error}",
            )
        )
    except Exception as history_error:  # pragma: no cover - cenário de falha secundária
        return history_error
    return None


def _mark_history_cancelled(
    history_store: ExperimentHistoryStore,
    experiment_id: str,
) -> Exception | None:
    """Registra cancelamento explícito quando o usuário interrompe com Ctrl+C."""

    try:
        record = history_store.get_experiment(experiment_id)
        if record.status in {
            ExperimentStatus.COMPLETED,
            ExperimentStatus.FAILED,
            ExperimentStatus.CANCELLED,
        }:
            return None
        if record.status is ExperimentStatus.PENDING:
            history_store.start_experiment(experiment_id)
        history_store.finish_experiment(
            MLExperimentResult(
                experiment_id=experiment_id,
                status=ExperimentStatus.CANCELLED,
                metrics={},
                artifact_path=None,
                error_message="Execução interrompida pelo usuário (KeyboardInterrupt).",
            )
        )
    except Exception as history_error:  # pragma: no cover - falha secundária
        return history_error
    return None


# ---------------------------------------------------------------------------
# Linhagem e reprodutibilidade do código
# ---------------------------------------------------------------------------


def _resolve_code_version() -> str | None:
    """Retorna a revisão Git e sinaliza quando a árvore de trabalho está suja.

    A execução não falha quando o projeto é executado fora de um checkout Git.
    Nesse caso, o histórico mantém ``code_version=None`` em vez de inventar
    uma identificação de código.
    """

    repository_root = Path(__file__).resolve().parents[3]

    try:
        revision_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=3.0,
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=repository_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=3.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    revision = revision_result.stdout.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        return None

    working_tree_suffix = "-dirty" if status_result.stdout.strip() else ""
    return f"git:{revision}{working_tree_suffix}"


def _validate_parent_experiment(
    history_store: ExperimentHistoryStore,
    *,
    parent_experiment_id: str | None,
    experiment_id: str,
    dataset_name: str,
    target: str,
    prediction_moment: PredictionMoment,
) -> str | None:
    """Valida a existência e a compatibilidade sem depender do arquivo pai.

    A linhagem é persistida pelo identificador do experimento. O artefato pai
    não precisa continuar no disco para que o vínculo histórico permaneça
    válido; sua remoção não apaga nem invalida o registro do experimento.
    """

    if parent_experiment_id is None:
        return None

    normalized_parent_id = _validate_experiment_id(parent_experiment_id)
    if normalized_parent_id == experiment_id:
        raise ValueError("Um experimento não pode ser seu próprio experimento pai.")

    try:
        parent_record = history_store.get_experiment(normalized_parent_id)
    except ExperimentNotFoundError as exc:
        raise ValueError(
            f"O experimento pai '{normalized_parent_id}' não existe no histórico."
        ) from exc

    if parent_record.status is not ExperimentStatus.COMPLETED:
        raise ValueError(
            "O experimento pai precisa estar concluído (COMPLETED) "
            "para estabelecer a linhagem."
        )

    # A referência histórica precisa comprovar que o experimento pai publicou
    # um artefato. Não verificamos a existência física do arquivo: a linhagem
    # deve permanecer consultável mesmo após a remoção do binário.
    if (
        not isinstance(parent_record.artifact_path, str)
        or not parent_record.artifact_path.strip()
    ):
        raise ValueError(
            "O experimento pai não possui uma referência histórica válida de artefato."
        )

    parent_config = parent_record.config
    if parent_config.task_type is not MLTaskType.REGRESSION:
        raise ValueError("O experimento pai precisa pertencer à tarefa de regressão.")

    if parent_config.dataset_name != dataset_name:
        raise ValueError(
            "O experimento pai utiliza um dataset diferente do experimento filho."
        )

    if parent_config.target != target:
        raise ValueError("O experimento pai utiliza uma variável-alvo incompatível.")

    if parent_config.prediction_moment is not prediction_moment:
        raise ValueError(
            "O experimento pai utiliza um instante de previsão incompatível."
        )

    return normalized_parent_id


# ---------------------------------------------------------------------------
# Executor público
# ---------------------------------------------------------------------------


def run_delivery_duration_regression_experiment(
    *,
    experiment_id: str,
    dataset: DeliveryDataset,
    history_store: ExperimentHistoryStore | None = None,
    artifact_store: ArtifactStore | None = None,
    report_store: ReportArtifactStore | None = None,
    model_names: Sequence[str] = DEFAULT_REGRESSION_MODELS,
    random_seed: int = 42,
    n_jobs: int = 1,
    validation_windows: Sequence[
        tuple[str | date | datetime, str | date | datetime]
    ] = DEFAULT_VALIDATION_WINDOWS,
    holdout_train_end: str | date | datetime = DEFAULT_HOLDOUT_TRAIN_END,
    holdout_start: str | date | datetime = DEFAULT_HOLDOUT_START,
    holdout_end: str | date | datetime = DEFAULT_HOLDOUT_END,
    model_params: Mapping[str, Mapping[str, Any]] | None = None,
    scale_numeric: bool = True,
    interval_coverage: float = DEFAULT_INTERVAL_COVERAGE,
    allow_retrospective_features: bool = False,
    model_version: str = "1.0.0",
    parent_experiment_id: str | None = None,
    verbose: bool = True,
) -> RegressionExperimentReport:
    """Executa comparação temporal, seleção, importância e holdout.

    A seleção utiliza a média simples do MAE das janelas de validação
    (cada janela recebe o mesmo peso). Empates são resolvidos por RMSE médio
    e, por fim, pelo nome do modelo em ordem lexicográfica.

    A importância temporal por permutação é calculada para o modelo selecionado,
    em cada janela de validação, utilizando neg_mean_absolute_error e dez
    repetições. O processo não utiliza os dados do holdout.

    O holdout é separado antes do treinamento, mas seus rótulos não são
    consultados durante a comparação, a seleção ou o cálculo de importância.
    O modelo selecionado é reajustado com todo o período até holdout_train_end
    e realiza uma única chamada predict() sobre o holdout.

    Os intervalos são faixas empíricas simétricas calibradas pelo quantil
    configurado dos erros absolutos agrupados das janelas de validação. Como
    os dados são temporais e dependentes, a cobertura não é uma garantia
    estatística formal.

    ``model_version`` identifica semanticamente a versão do modelo persistido.
    ``parent_experiment_id`` vincula o experimento a uma execução anterior
    compatível, preservando a linhagem mesmo que o artefato pai seja removido.

    A importância por permutação é uma medida associativa de dependência do
    modelo, não uma explicação causal. A estabilidade entre janelas descreve
    a consistência observada dentro do período de validação configurado.

    O relatório de Visual Analytics é construído a partir das previsões
    individuais do holdout e persistido separadamente do modelo. Ele não
    participa da seleção, do treinamento ou da avaliação do estimador.

    Quando ``report_store`` não é informado, o armazenamento visual é criado
    em um diretório ``reports`` irmão do diretório de artefatos de modelos.

    Quando ``verbose=True`` (padrão), imprime o início e o fim de cada ajuste,
    com modelo, janela, contagem de amostras e duração. Use ``verbose=False``
    para suprimir essas mensagens.
    """

    if not isinstance(verbose, bool):
        raise TypeError("'verbose' deve ser booleano.")

    experiment_started_at = time.perf_counter()
    _emit_progress(
        f"Iniciando experimento '{experiment_id}' e validando configuração.",
        enabled=verbose,
    )
    normalized_id = _validate_experiment_id(experiment_id)
    if parent_experiment_id is not None:
        parent_experiment_id = _validate_experiment_id(parent_experiment_id)
        if parent_experiment_id == normalized_id:
            raise ValueError("Um experimento não pode ser seu próprio experimento pai.")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("'model_version' deve ser uma versão semântica não vazia.")
    model_version = model_version.strip()
    seed = _validate_random_seed(random_seed)
    jobs = _validate_n_jobs(n_jobs)
    coverage = _validate_interval_coverage(interval_coverage)
    if not isinstance(scale_numeric, bool):
        raise TypeError("'scale_numeric' deve ser booleano.")
    if not isinstance(allow_retrospective_features, bool):
        raise TypeError("'allow_retrospective_features' deve ser booleano.")
    if report_store is not None and not isinstance(
        report_store,
        ReportArtifactStore,
    ):
        raise TypeError("'report_store' deve ser ReportArtifactStore ou None.")

    candidates = _normalize_model_names(model_names)
    params_by_model = _normalize_model_params(model_params, candidates)
    windows = _normalize_validation_windows(validation_windows)
    train_end, test_start, test_end = _validate_holdout_separation(
        windows,
        holdout_train_end,
        holdout_start,
        holdout_end,
    )

    # Validar os nomes, dependências opcionais e parâmetros antes de registrar
    # o experimento evita criar execuções FAILED por erros de configuração.
    _emit_progress(
        f"Validando {len(candidates)} modelos candidatos e seus parâmetros.",
        enabled=verbose,
    )
    for model_name in candidates:
        create_regression_model(
            model_name,
            random_state=seed,
            n_jobs=jobs,
            model_params=params_by_model.get(model_name),
        )

    _emit_progress(
        "Configuração dos modelos validada. Montando o conjunto supervisionado.",
        enabled=verbose,
    )
    experiment_data, feature_definitions, excluded_features = _build_supervised_dataset(
        dataset,
        allow_retrospective_features=allow_retrospective_features,
    )
    feature_names = tuple(definition.name for definition in feature_definitions)
    if not feature_names:
        raise ValueError("O catálogo não forneceu features para o experimento.")

    _emit_progress(
        f"Dataset supervisionado preparado: {len(experiment_data):,} linhas, "
        f"{len(feature_names)} features e {len(windows)} janelas de validação.",
        enabled=verbose,
    )
    validation_splits = expanding_window_splits(
        experiment_data,
        time_column=DEFAULT_TIME_COLUMN,
        test_windows=windows,
    )
    holdout_split = temporal_train_test_split(
        experiment_data,
        time_column=DEFAULT_TIME_COLUMN,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
    )

    for split in validation_splits:
        if split.test_end >= holdout_split.test_start:
            raise ValueError("Uma janela de validação alcançou o período do holdout.")

    history = history_store or ExperimentHistoryStore()
    artifacts = artifact_store or ArtifactStore()

    reports = (
        report_store
        if report_store is not None
        else ReportArtifactStore(root=artifacts.root.parent / "reports")
    )

    normalized_parent_id = _validate_parent_experiment(
        history,
        parent_experiment_id=parent_experiment_id,
        experiment_id=normalized_id,
        dataset_name=dataset.metadata.name,
        target="delivery_minutes",
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
    )
    code_version = _resolve_code_version()
    published_path = artifacts.root / normalized_id
    if published_path.exists() or published_path.is_symlink():
        raise ValueError(
            f"O identificador '{normalized_id}' já possui um diretório de artefato."
        )

    feature_importance_configuration = {
        "method": FEATURE_IMPORTANCE_METHOD,
        "scoring": FEATURE_IMPORTANCE_SCORING,
        "n_repeats": DEFAULT_FEATURE_IMPORTANCE_REPEATS,
        "random_seed": seed,
        "scope": "selected_model_temporal_validation_windows_only",
        "aggregation": [
            "mean_importance_across_windows",
            "temporal_standard_deviation",
            "mean_within_window_standard_deviation",
            "positive_window_rate",
            "mean_rank",
            "rank_standard_deviation",
        ],
    }

    config = MLExperimentConfig(
        experiment_id=normalized_id,
        name="Regressão temporal da duração de entrega",
        task_type=MLTaskType.REGRESSION,
        dataset_name=dataset.metadata.name,
        dataset_fingerprint=dataset.metadata.fingerprint,
        target="delivery_minutes",
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
        features=feature_definitions,
        algorithm="temporal_regression_model_selection",
        random_seed=seed,
        generator_version=dataset.metadata.generator_version,
        code_version=code_version,
        model_version=model_version,
        parent_experiment_id=normalized_parent_id,
        dataset_version=dataset.metadata.version,
        hyperparameters={
            "candidate_models": list(candidates),
            "baseline_models": list(BASELINE_MODEL_NAMES),
            "model_params": params_by_model,
            "validation_windows": [list(window) for window in windows],
            "selection_metric": "mean_validation_mae",
            "selection_tie_breakers": ["mean_validation_rmse", "model_name"],
            "holdout_train_end": train_end,
            "holdout_start": test_start,
            "holdout_end": test_end,
            "scale_numeric": scale_numeric,
            "interval_method": "pooled_temporal_validation_absolute_error_quantile_higher",
            "interval_coverage": coverage,
            "allow_retrospective_features": allow_retrospective_features,
            "excluded_features": list(excluded_features),
            "feature_importance": feature_importance_configuration,
        },
        allow_retrospective_features=allow_retrospective_features,
    )

    history.create_experiment(config)
    artifact_metadata: ArtifactMetadata | None = None
    visual_analytics_metadata: ReportArtifactMetadata | None = None

    try:
        history.start_experiment(normalized_id)

        model_results: list[RegressionModelResult] = []
        prediction_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        model_order = (*BASELINE_MODEL_NAMES, *candidates)
        total_models = len(model_order)
        total_validation_fits = total_models * len(validation_splits)
        completed_validation_fits = 0

        _emit_progress(
            f"Validação temporal iniciada: {total_models} modelos, "
            f"{len(validation_splits)} janelas e {total_validation_fits} ajustes "
            "de validação previstos, além do ajuste final do holdout.",
            enabled=verbose,
        )
        _emit_progress(
            f"Holdout reservado: treino={len(holdout_split.train):,} linhas até "
            f"{_format_timestamp(holdout_split.train_end)}; teste="
            f"{len(holdout_split.test):,} linhas de "
            f"{_format_timestamp(holdout_split.test_start)} a "
            f"{_format_timestamp(holdout_split.test_end)}.",
            enabled=verbose,
        )

        for model_index, model_name in enumerate(model_order, start=1):
            model_started_at = time.perf_counter()
            window_results: list[RegressionWindowResult] = []
            window_payloads: list[dict[str, float | None]] = []
            pooled_y_true: list[np.ndarray] = []
            pooled_y_pred: list[np.ndarray] = []

            _emit_progress(
                f"Modelo {model_index}/{total_models}: {model_name} — iniciando.",
                enabled=verbose,
            )

            for window_index, split in enumerate(validation_splits, start=1):
                X_train = split.train.loc[:, list(feature_names)]
                y_train = split.train[DEFAULT_TARGET_COLUMN].to_numpy(dtype=np.float64)
                X_test = split.test.loc[:, list(feature_names)]
                y_test = split.test[DEFAULT_TARGET_COLUMN].to_numpy(dtype=np.float64)
                fit_number = completed_validation_fits + 1
                window_started_at = time.perf_counter()

                _emit_progress(
                    f"Ajuste {fit_number}/{total_validation_fits} — "
                    f"{model_name}, janela {window_index}/{len(validation_splits)}. "
                    f"Treino: {len(X_train):,}; validação: {len(X_test):,}; "
                    f"período: {_format_timestamp(split.test_start)} a "
                    f"{_format_timestamp(split.test_end)}. Preparando pipeline.",
                    enabled=verbose,
                )
                pipeline_started_at = time.perf_counter()
                model = _build_estimator(
                    model_name,
                    X_train=X_train,
                    random_seed=seed,
                    n_jobs=jobs,
                    scale_numeric=scale_numeric,
                    model_params=params_by_model.get(model_name, {}),
                )
                _emit_progress(
                    f"Pipeline de {model_name}, janela {window_index}, preparado em "
                    f"{time.perf_counter() - pipeline_started_at:.1f}s. Iniciando fit.",
                    enabled=verbose,
                )
                fit_elapsed = _fit_with_progress(
                    model,
                    X_train,
                    y_train,
                    label=(
                        f"Treinamento de {model_name}, janela "
                        f"{window_index}/{len(validation_splits)}"
                    ),
                    verbose=verbose,
                )

                _emit_progress(
                    f"Fit concluído para {model_name}, janela {window_index}, "
                    f"em {fit_elapsed:.1f}s. Calculando previsões de validação.",
                    enabled=verbose,
                )
                predict_started_at = time.perf_counter()
                y_pred = _predict_finite(
                    model,
                    X_test,
                    f"validação {window_index} do modelo {model_name}",
                )
                predict_elapsed = time.perf_counter() - predict_started_at
                payload = _metric_payload(y_test, y_pred)
                window_payloads.append(payload)
                window_results.append(_window_report(split, payload))
                pooled_y_true.append(y_test.copy())
                pooled_y_pred.append(y_pred.copy())
                completed_validation_fits += 1

                _emit_progress(
                    f"Concluído {completed_validation_fits}/{total_validation_fits}: "
                    f"{model_name}, janela {window_index}/{len(validation_splits)}. "
                    f"MAE={_format_progress_metric(payload.get('mae'))}; "
                    f"RMSE={_format_progress_metric(payload.get('rmse'))}; "
                    f"fit={fit_elapsed:.1f}s; predict={predict_elapsed:.1f}s; "
                    f"tempo total da janela={time.perf_counter() - window_started_at:.1f}s.",
                    enabled=verbose,
                )

            all_y_true = np.concatenate(pooled_y_true)
            all_y_pred = np.concatenate(pooled_y_pred)
            mean_payload = _mean_metric_payload(window_payloads)
            pooled_payload = _metric_payload(all_y_true, all_y_pred)
            mean_mae = mean_payload.get("mae")
            mean_rmse = mean_payload.get("rmse")
            if mean_mae is None or mean_rmse is None:
                raise ValueError(
                    f"O modelo '{model_name}' não produziu MAE/RMSE válidos."
                )

            model_kind = (
                "baseline" if model_name in BASELINE_MODEL_NAMES else "candidate"
            )
            model_results.append(
                RegressionModelResult(
                    model_name=model_name,
                    model_kind=model_kind,
                    windows=tuple(window_results),
                    mean_validation_mae=float(mean_mae),
                    mean_validation_rmse=float(mean_rmse),
                    mean_window_metrics=mean_payload,
                    pooled_validation_metrics=pooled_payload,
                )
            )
            prediction_cache[model_name] = (all_y_true, all_y_pred)
            _emit_progress(
                f"Modelo {model_index}/{total_models} concluído: {model_name}. "
                f"MAE médio={mean_mae:.4f}; RMSE médio={mean_rmse:.4f}; "
                f"tempo do modelo={time.perf_counter() - model_started_at:.1f}s.",
                enabled=verbose,
            )

        _emit_progress(
            "Validação temporal concluída. Selecionando o modelo exclusivamente "
            "pelas métricas das janelas de validação.",
            enabled=verbose,
        )
        # Seleção utiliza exclusivamente os resultados das janelas de validação.
        selected_result = min(
            model_results,
            key=lambda result: (
                result.mean_validation_mae,
                result.mean_validation_rmse,
                result.model_name,
            ),
        )
        selected_model_name = selected_result.model_name
        validation_y_true, validation_y_pred = prediction_cache[selected_model_name]

        _emit_progress(
            f"Modelo selecionado: {selected_model_name}. Calculando importância "
            "temporal por permutação exclusivamente nas janelas de validação.",
            enabled=verbose,
        )
        feature_importance_results = _calculate_temporal_permutation_importance(
            selected_model_name,
            validation_splits,
            feature_names=feature_names,
            random_seed=seed,
            n_jobs=jobs,
            scale_numeric=scale_numeric,
            model_params=params_by_model.get(selected_model_name, {}),
            verbose=verbose,
        )

        _emit_progress(
            f"Importância temporal concluída: {len(feature_importance_results)} "
            "features consolidadas. Iniciando calibração dos resíduos de validação.",
            enabled=verbose,
        )

        validation_residuals = validation_y_true - validation_y_pred
        absolute_validation_residuals = np.abs(validation_residuals)
        calibration_quantile = float(
            np.quantile(
                absolute_validation_residuals,
                coverage,
                method="higher",
            )
        )
        if not math.isfinite(calibration_quantile):
            raise ValueError("O quantil de calibração do intervalo não é finito.")

        # Reajuste final até o último dia anterior ao holdout. y_test ainda não
        # foi consultado; a primeira e única predição no holdout ocorre abaixo.
        final_X_train = holdout_split.train.loc[:, list(feature_names)]
        final_y_train = holdout_split.train[DEFAULT_TARGET_COLUMN].to_numpy(
            dtype=np.float64
        )
        final_X_test = holdout_split.test.loc[:, list(feature_names)]
        _emit_progress(
            f"Modelo selecionado: {selected_model_name}. Iniciando ajuste final "
            f"com {len(final_X_train):,} linhas; holdout reservado com "
            f"{len(final_X_test):,} linhas.",
            enabled=verbose,
        )
        final_pipeline_started_at = time.perf_counter()
        final_model = _build_estimator(
            selected_model_name,
            X_train=final_X_train,
            random_seed=seed,
            n_jobs=jobs,
            scale_numeric=scale_numeric,
            model_params=params_by_model.get(selected_model_name, {}),
        )
        _emit_progress(
            f"Pipeline final preparado em "
            f"{time.perf_counter() - final_pipeline_started_at:.1f}s. "
            "Iniciando fit final.",
            enabled=verbose,
        )
        final_fit_elapsed = _fit_with_progress(
            final_model,
            final_X_train,
            final_y_train,
            label=f"Treinamento final de {selected_model_name}",
            verbose=verbose,
        )
        _emit_progress(
            f"Fit final concluído em {final_fit_elapsed:.1f}s. "
            "Iniciando a única predição do holdout.",
            enabled=verbose,
        )

        # Única chamada de predict() para o conjunto de holdout.
        holdout_predict_started_at = time.perf_counter()
        holdout_predictions = _predict_finite(
            final_model,
            final_X_test,
            "avaliação final do holdout",
        )
        _emit_progress(
            f"Predição do holdout concluída em "
            f"{time.perf_counter() - holdout_predict_started_at:.1f}s. "
            "Calculando métricas e diagnósticos.",
            enabled=verbose,
        )
        holdout_y_true = holdout_split.test[DEFAULT_TARGET_COLUMN].to_numpy(
            dtype=np.float64
        )
        holdout_metrics = _metric_payload(holdout_y_true, holdout_predictions)
        _emit_progress(
            f"Métricas do holdout calculadas: "
            f"MAE={_format_progress_metric(holdout_metrics.get('mae'))}; "
            f"RMSE={_format_progress_metric(holdout_metrics.get('rmse'))}; "
            f"amostras={len(holdout_y_true):,}.",
            enabled=verbose,
        )
        lower_bounds, upper_bounds, interval_diagnostics = (
            _build_nonnegative_prediction_interval(
                holdout_y_true,
                holdout_predictions,
                calibration_quantile=calibration_quantile,
                nominal_coverage=coverage,
                calibration_sample_count=len(absolute_validation_residuals),
            )
        )

        holdout_result = RegressionHoldoutResult(
            train_start=_format_timestamp(holdout_split.train_start),
            train_end=_format_timestamp(holdout_split.train_end),
            test_start=_format_timestamp(holdout_split.test_start),
            test_end=_format_timestamp(holdout_split.test_end),
            train_count=int(holdout_split.train_size),
            test_count=int(holdout_split.test_size),
            metrics=holdout_metrics,
            residual_diagnostics=_residual_diagnostics(
                holdout_y_true,
                holdout_predictions,
            ),
            negative_prediction_diagnostics=_negative_prediction_diagnostics(
                holdout_predictions,
            ),
            prediction_interval=interval_diagnostics,
            segment_metrics=_segment_diagnostics(
                holdout_split.test,
                holdout_y_true,
                holdout_predictions,
            ),
        )

        prediction_records = _prediction_records(
            holdout_split.test,
            holdout_y_true,
            holdout_predictions,
            lower_bounds,
            upper_bounds,
        )

        warnings = [
            "O target delivery_minutes existe somente para pedidos entregues.",
            "delivery_minutes representa a duração após a saída do restaurante; "
            "o dataset não registra os timestamps de atribuição, preparo concluído ou saída.",
            "order_ts é utilizado como eixo de particionamento temporal e não comprova "
            "o instante operacional de inferência.",
            "A cobertura do intervalo é empírica e observada no holdout; não é garantia "
            "estatística formal para dados temporais dependentes.",
            "Os limites inferiores do intervalo são truncados em zero para respeitar "
            "a não negatividade da duração; a cobertura e a largura usam os limites finais.",
            "A segmentação por is_raining utiliza chuva realizada e é retrospectiva; "
            "não representa disponibilidade de previsão meteorológica no instante da decisão.",
            "A importância por permutação é calculada para o modelo selecionado, "
            "separadamente nas janelas de validação, com neg_mean_absolute_error "
            "e dez repetições por feature.",
            "A importância por permutação mede dependência preditiva do modelo, "
            "não efeito causal. A estabilidade observada é limitada às janelas "
            "de validação configuradas.",
            "O holdout não é utilizado para calcular importância por permutação.",
            "Os dados e resultados pertencem a um dataset sintético.",
            "O relatório de Visual Analytics contém observações individuais do holdout; "
            "não participa da seleção nem do treinamento.",
            "order_timestamp no relatório visual preserva order_ts sem fuso horário; "
            "não representa o instante de saída do restaurante.",
        ]
        if allow_retrospective_features:
            warnings.append(
                "O modelo inclui features retrospectivas; seus resultados não representam "
                "disponibilidade operacional em tempo real."
            )

        artifact_hyperparameters = {
            "selected_model": selected_model_name,
            "selection_metric": "mean_validation_mae",
            "mean_validation_mae": selected_result.mean_validation_mae,
            "mean_validation_rmse": selected_result.mean_validation_rmse,
            "validation_windows": [list(window) for window in windows],
            "holdout_train_end": train_end,
            "holdout_start": test_start,
            "holdout_end": test_end,
            "scale_numeric": scale_numeric,
            "model_params": params_by_model.get(selected_model_name, {}),
            "interval_method": interval_diagnostics.method,
            "interval_lower_bound_policy": "clip_at_zero",
            "interval_nominal_coverage": coverage,
            "interval_calibration_quantile": calibration_quantile,
            "allow_retrospective_features": allow_retrospective_features,
            "feature_importance": feature_importance_configuration,
        }
        _emit_progress(
            "Persistindo modelo final e metadados do experimento.",
            enabled=verbose,
        )
        artifact_metadata = artifacts.save_model(
            final_model,
            experiment_id=normalized_id,
            model_name=selected_model_name,
            task_type="regression",
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            dataset_fingerprint=dataset.metadata.fingerprint,
            feature_names=feature_names,
            hyperparameters=artifact_hyperparameters,
            random_seed=seed,
            model_version=model_version,
            parent_experiment_id=normalized_parent_id,
        )
        artifact_path = str(artifacts.root / normalized_id)

        diagnostics = _build_regression_diagnostics(
            validation_splits=validation_splits,
            validation_y_true=validation_y_true,
            validation_y_pred=validation_y_pred,
            holdout_frame=holdout_split.test,
            holdout_y_true=holdout_y_true,
            holdout_y_pred=holdout_predictions,
        )

        explainability_report = _build_ml_explainability_report(
            experiment_id=normalized_id,
            dataset=dataset,
            code_version=code_version,
            model_version=model_version,
            parent_experiment_id=normalized_parent_id,
            selected_result=selected_result,
            model_results=model_results,
            feature_importance=feature_importance_results,
            diagnostics=diagnostics,
            holdout_result=holdout_result,
            validation_sample_count=len(validation_y_true),
            random_seed=seed,
            artifact_path=artifact_path,
            artifact_metadata=artifact_metadata,
            allow_retrospective_features=allow_retrospective_features,
        )

        visual_analytics_report = _build_visual_analytics_report(
            experiment_id=normalized_id,
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            dataset_fingerprint=dataset.metadata.fingerprint,
            predictions=prediction_records,
            holdout_features=final_X_test,
            feature_definitions=feature_definitions,
        )

        _emit_progress(
            f"Persistindo relatório de Visual Analytics com "
            f"{len(visual_analytics_report.observations):,} observações individuais.",
            enabled=verbose,
        )
        visual_analytics_metadata = reports.save_visual_analytics_report(
            visual_analytics_report,
            report_id=normalized_id,
        )

        report = RegressionExperimentReport(
            experiment_id=normalized_id,
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            dataset_fingerprint=dataset.metadata.fingerprint,
            prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
            feature_names=feature_names,
            selected_model=selected_model_name,
            selection_metric="mean_validation_mae",
            validation_windows=tuple(selected_result.windows),
            model_results=tuple(model_results),
            selected_validation_metrics=selected_result.mean_window_metrics,
            selected_pooled_validation_metrics=selected_result.pooled_validation_metrics,
            validation_residual_diagnostics=_residual_diagnostics(
                validation_y_true,
                validation_y_pred,
            ),
            validation_negative_prediction_diagnostics=_negative_prediction_diagnostics(
                validation_y_pred,
            ),
            holdout=holdout_result,
            holdout_predictions=prediction_records,
            artifact_path=artifact_path,
            allow_retrospective_features=allow_retrospective_features,
            excluded_features=excluded_features,
            warnings=tuple(warnings),
            feature_importance=feature_importance_results,
            feature_importance_model=selected_model_name,
            feature_importance_method=FEATURE_IMPORTANCE_METHOD,
            feature_importance_scoring=FEATURE_IMPORTANCE_SCORING,
            feature_importance_repeats=DEFAULT_FEATURE_IMPORTANCE_REPEATS,
            diagnostics=diagnostics,
            explainability=explainability_report,
            visual_analytics=visual_analytics_report,
            visual_analytics_metadata=visual_analytics_metadata,
        )

        # O experimento só é marcado como COMPLETED depois que o modelo,
        # o relatório visual e o relatório principal foram construídos.
        history.finish_experiment(
            MLExperimentResult(
                experiment_id=normalized_id,
                status=ExperimentStatus.COMPLETED,
                metrics=_history_metrics(report),
                artifact_path=artifact_path,
                error_message=None,
            ),
            explainability=explainability_report,
        )
        _emit_progress(
            f"Experimento concluído em {time.perf_counter() - experiment_started_at:.1f}s. "
            f"Modelo={selected_model_name}; artefato={artifact_path}; "
            f"relatório_visual={visual_analytics_metadata.report_id}.",
            enabled=verbose,
        )
        return report

    except KeyboardInterrupt as exc:
        visual_report_rollback_error: Exception | None = None
        artifact_rollback_error: Exception | None = None

        if visual_analytics_metadata is not None:
            try:
                reports.rollback_report(visual_analytics_metadata)
            except Exception as cleanup_error:  # pragma: no cover - falha secundária
                visual_report_rollback_error = cleanup_error

        if artifact_metadata is not None:
            try:
                artifacts.rollback_model(artifact_metadata)
            except Exception as cleanup_error:  # pragma: no cover - falha secundária
                artifact_rollback_error = cleanup_error

        history_error = _mark_history_cancelled(history, normalized_id)
        _emit_progress(
            "Execução interrompida pelo usuário. O histórico será marcado como CANCELLED.",
            enabled=verbose,
        )

        if (
            visual_report_rollback_error is not None
            or artifact_rollback_error is not None
            or history_error is not None
        ):
            details = []
            if visual_report_rollback_error is not None:
                details.append(
                    f"rollback do relatório visual: {visual_report_rollback_error}"
                )
            if artifact_rollback_error is not None:
                details.append(f"rollback do artefato: {artifact_rollback_error}")
            if history_error is not None:
                details.append(f"finalização do histórico: {history_error}")

            raise RuntimeError(
                "A execução foi interrompida; também ocorreram falhas secundárias: "
                + "; ".join(details)
            ) from exc
        raise

    except Exception as exc:
        _emit_progress(
            f"FALHA após {time.perf_counter() - experiment_started_at:.1f}s: "
            f"{type(exc).__name__}: {exc}",
            enabled=verbose,
        )

        visual_report_rollback_error: Exception | None = None
        artifact_rollback_error: Exception | None = None

        if visual_analytics_metadata is not None:
            try:
                reports.rollback_report(visual_analytics_metadata)
            except Exception as cleanup_error:  # pragma: no cover - falha secundária
                visual_report_rollback_error = cleanup_error

        if artifact_metadata is not None:
            try:
                artifacts.rollback_model(artifact_metadata)
            except Exception as cleanup_error:  # pragma: no cover - falha secundária
                artifact_rollback_error = cleanup_error

        history_error = _mark_history_failed(history, normalized_id, exc)

        if (
            visual_report_rollback_error is not None
            or artifact_rollback_error is not None
            or history_error is not None
        ):
            details = []
            if visual_report_rollback_error is not None:
                details.append(
                    f"rollback do relatório visual: {visual_report_rollback_error}"
                )
            if artifact_rollback_error is not None:
                details.append(f"rollback do artefato: {artifact_rollback_error}")
            if history_error is not None:
                details.append(f"finalização do histórico: {history_error}")

            raise RuntimeError(
                f"O experimento falhou ({exc}); também ocorreram falhas secundárias: "
                + "; ".join(details)
            ) from exc
        raise


# Alias conciso para chamadas existentes ou futuras.
run_delivery_regression_experiment = run_delivery_duration_regression_experiment


__all__ = [
    "BASELINE_MODEL_NAMES",
    "DEFAULT_FEATURE_IMPORTANCE_REPEATS",
    "DEFAULT_HOLDOUT_END",
    "DEFAULT_HOLDOUT_START",
    "DEFAULT_HOLDOUT_TRAIN_END",
    "DEFAULT_INTERVAL_COVERAGE",
    "DEFAULT_VALIDATION_WINDOWS",
    "FEATURE_IMPORTANCE_METHOD",
    "FEATURE_IMPORTANCE_SCORING",
    "NegativePredictionDiagnostics",
    "PredictionIntervalDiagnostics",
    "RegressionExperimentReport",
    "RegressionFeatureImportanceResult",
    "RegressionFeatureImportanceWindowResult",
    "RegressionHoldoutResult",
    "RegressionModelResult",
    "RegressionPrediction",
    "RegressionSegmentResult",
    "RegressionWindowResult",
    "ResidualDiagnostics",
    "run_delivery_duration_regression_experiment",
    "run_delivery_regression_experiment",
]
