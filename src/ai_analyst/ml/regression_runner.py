"""Execução reproduzível da regressão temporal de duração de entrega.

O executor compara baselines e regressores em janelas temporais expansivas,
seleciona o modelo exclusivamente com validação, calibra uma faixa empírica
com resíduos de validação e avalia o modelo final uma única vez no holdout.

Limitações metodológicas do Synthetic Delivery Dataset v1:
- delivery_minutes representa a duração após a saída do restaurante;
- somente pedidos efetivamente entregues possuem target conhecido;
- o dataset não registra os instantes de atribuição, preparo concluído ou saída;
- order_ts é utilizado como eixo temporal de particionamento, não como substituto
  de um timestamp real de saída;
- is_raining representa chuva realizada e só pode entrar como feature mediante
  autorização explícita para experimento retrospectivo.

Os resultados são experimentais e sintéticos. Não constituem validação de ETA
operacional completa nem evidência de desempenho em operações reais.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from threading import Event, Thread
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .artifacts import ArtifactMetadata, ArtifactStore
from .baselines import MeanRegressor, MedianRegressor
from .datasets import DeliveryDataset, calculate_dataset_fingerprint
from .features import (
    build_delivery_feature_frame,
    get_delivery_feature_definitions,
)
from .history import ExperimentHistoryStore
from .metrics import calculate_regression_metrics
from .preprocessing import create_preprocessor
from .regression import DEFAULT_REGRESSION_MODELS, create_regression_model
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
_RANDOM_SEED_MAX = 2**32 - 1
_PROGRESS_HEARTBEAT_INTERVAL_SECONDS = 30.0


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
        if isinstance(order_id, (np.integer,)):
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

    for segment in report.holdout.segment_metrics:
        prefix = f"segment_{segment.dimension}_{segment.segment}"
        metrics[f"{prefix}_sample_count"] = float(segment.sample_count)
        for metric_name, value in segment.metrics.items():
            if metric_name != "sample_count":
                metrics[f"{prefix}_{metric_name}"] = value

    return metrics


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
# Executor público
# ---------------------------------------------------------------------------


def run_delivery_duration_regression_experiment(
    *,
    experiment_id: str,
    dataset: DeliveryDataset,
    history_store: ExperimentHistoryStore | None = None,
    artifact_store: ArtifactStore | None = None,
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
    verbose: bool = True,
) -> RegressionExperimentReport:
    """Executa comparação temporal, seleção, holdout e persistência do modelo.

    A seleção utiliza a média simples do MAE das janelas de validação
    (cada janela recebe o mesmo peso). Empates são resolvidos por RMSE médio
    e, por fim, pelo nome do modelo em ordem lexicográfica.

    O holdout é separado antes do treinamento, mas seus rótulos não são
    consultados durante a comparação ou a seleção. O modelo selecionado é
    reajustado com todo o período até holdout_train_end e realiza uma única
    chamada predict() sobre o holdout.

    Os intervalos são faixas empíricas simétricas calibradas pelo quantil
    configurado dos erros absolutos agrupados das janelas de validação. Como
    os dados são temporais e dependentes, a cobertura não é uma garantia
    estatística formal.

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
    seed = _validate_random_seed(random_seed)
    jobs = _validate_n_jobs(n_jobs)
    coverage = _validate_interval_coverage(interval_coverage)
    if not isinstance(scale_numeric, bool):
        raise TypeError("'scale_numeric' deve ser booleano.")
    if not isinstance(allow_retrospective_features, bool):
        raise TypeError("'allow_retrospective_features' deve ser booleano.")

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
    published_path = artifacts.root / normalized_id
    if published_path.exists() or published_path.is_symlink():
        raise ValueError(
            f"O identificador '{normalized_id}' já possui um diretório de artefato."
        )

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
        generator_version=None,
        code_version=None,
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
        },
        allow_retrospective_features=allow_retrospective_features,
    )

    history.create_experiment(config)
    artifact_metadata: ArtifactMetadata | None = None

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
            "o dataset v1 não registra os timestamps de atribuição, preparo concluído ou saída.",
            "order_ts é utilizado como eixo de particionamento temporal e não comprova "
            "o instante operacional de inferência.",
            "A cobertura do intervalo é empírica e observada no holdout; não é garantia "
            "estatística formal para dados temporais dependentes.",
            "Os limites inferiores do intervalo são truncados em zero para respeitar "
            "a não negatividade da duração; a cobertura e a largura usam os limites finais.",
            "A segmentação por is_raining utiliza chuva realizada e é retrospectiva; "
            "não representa disponibilidade de previsão meteorológica no instante da decisão.",
            "Os dados e resultados pertencem a um dataset sintético.",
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
        )
        artifact_path = str(artifacts.root / normalized_id)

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
        )

        history.finish_experiment(
            MLExperimentResult(
                experiment_id=normalized_id,
                status=ExperimentStatus.COMPLETED,
                metrics=_history_metrics(report),
                artifact_path=artifact_path,
                error_message=None,
            )
        )
        _emit_progress(
            f"Experimento concluído em {time.perf_counter() - experiment_started_at:.1f}s. "
            f"Modelo={selected_model_name}; artefato={artifact_path}.",
            enabled=verbose,
        )
        return report

    except KeyboardInterrupt as exc:
        rollback_error: Exception | None = None
        if artifact_metadata is not None:
            try:
                artifacts.rollback_model(artifact_metadata)
            except Exception as cleanup_error:  # pragma: no cover - falha secundária
                rollback_error = cleanup_error

        history_error = _mark_history_cancelled(history, normalized_id)
        _emit_progress(
            "Execução interrompida pelo usuário. O histórico será marcado como CANCELLED.",
            enabled=verbose,
        )
        if rollback_error is not None or history_error is not None:
            details = []
            if rollback_error is not None:
                details.append(f"rollback do artefato: {rollback_error}")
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
        rollback_error: Exception | None = None
        if artifact_metadata is not None:
            try:
                artifacts.rollback_model(artifact_metadata)
            except Exception as cleanup_error:  # pragma: no cover - falha secundária
                rollback_error = cleanup_error

        history_error = _mark_history_failed(history, normalized_id, exc)
        if rollback_error is not None or history_error is not None:
            details = []
            if rollback_error is not None:
                details.append(f"rollback do artefato: {rollback_error}")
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
    "DEFAULT_HOLDOUT_END",
    "DEFAULT_HOLDOUT_START",
    "DEFAULT_HOLDOUT_TRAIN_END",
    "DEFAULT_INTERVAL_COVERAGE",
    "DEFAULT_VALIDATION_WINDOWS",
    "NegativePredictionDiagnostics",
    "PredictionIntervalDiagnostics",
    "RegressionExperimentReport",
    "RegressionHoldoutResult",
    "RegressionModelResult",
    "RegressionPrediction",
    "RegressionSegmentResult",
    "RegressionWindowResult",
    "ResidualDiagnostics",
    "run_delivery_duration_regression_experiment",
    "run_delivery_regression_experiment",
]
