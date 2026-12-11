"""Execução e comparação temporal de modelos de previsão de demanda.

O runner compara:
- Seasonal Naive: repetição do último padrão semanal por cidade.
- City Weekday Mean: média histórica por cidade e dia da semana.
- Poisson GLM: regressão de contagem com distribuição Poisson.
- Negative Binomial NB2: regressão de contagem com diferentes valores de alpha.

A avaliação utiliza janelas temporais expansivas. Cada candidato é ajustado
exclusivamente com o histórico disponível antes de sua respectiva janela.

A seleção utiliza a média da métrica escolhida entre as janelas de validação.
O alpha da Binomial Negativa é selecionado pelo mesmo procedimento, sem acesso
aos valores reais das janelas antes de sua avaliação.

A importância temporal por permutação é calculada para o modelo selecionado,
utilizando permutações restritas das variáveis de entrada originais:
- date: permutação global dos dias, preservando o calendário futuro;
- city: permutação das cidades dentro de cada dia, preservando a unicidade
  das combinações cidade-data.

A importância é avaliada pelo aumento do MAE nas janelas de validação.

A Explainability registra:
- regra e evidências da seleção do modelo;
- importância temporal e estabilidade das variáveis date e city;
- diagnósticos de erro segmentados por cidade e janela;
- limitações metodológicas;
- fingerprint do painel de entrada e revisão do código, quando disponível.

Este módulo não executa um holdout final nem persiste experimentos ou modelos.
Essas responsabilidades permanecem separadas da avaliação comparativa.

Todos os diagnósticos de previsão são retrospectivos e utilizam exclusivamente
as janelas de validação. Não representam uma avaliação independente de holdout.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from .diagnostics import build_forecasting_diagnostic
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
from .forecasting import (
    CountDispersionReport,
    NegativeBinomialDemandRegressor,
    PoissonDemandRegressor,
)
from .forecasting_baselines import (
    CITY_WEEKDAY_MEAN_MODEL_NAME,
    SEASONAL_NAIVE_MODEL_NAME,
    CityWeekdayMeanDemandBaseline,
    SeasonalNaiveDemandBaseline,
)
from .metrics import calculate_regression_metrics
from .schemas import MLTaskType
from .splitting import expanding_window_splits

POISSON_DEMAND_MODEL_NAME = "poisson_glm"
NEGATIVE_BINOMIAL_MODEL_PREFIX = "negative_binomial_alpha_"

DEFAULT_NEGATIVE_BINOMIAL_ALPHAS: tuple[float, ...] = (
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
)

DEFAULT_SELECTION_METRIC = "mae"

SUPPORTED_SELECTION_METRICS = frozenset(
    {
        "mae",
        "rmse",
        "medae",
        "wape",
        "r2",
    }
)

DEFAULT_FORECASTING_FEATURE_IMPORTANCE_REPEATS = 10
DEFAULT_FORECASTING_FEATURE_IMPORTANCE_RANDOM_SEED = 42

FORECASTING_FEATURE_IMPORTANCE_METHOD = "constrained_grouped_temporal_permutation"
FORECASTING_FEATURE_IMPORTANCE_SCORING = "neg_mean_absolute_error"

FORECASTING_IMPORTANCE_DATE_FEATURE = "date"
FORECASTING_IMPORTANCE_CITY_FEATURE = "city"

FORECASTING_VALIDATION_DIAGNOSTIC_ID = "forecasting-validation-error-analysis"

ModelFactory = Callable[[], Any]


# ---------------------------------------------------------------------------
# Contratos imutáveis dos resultados
# ---------------------------------------------------------------------------


def _freeze_metrics(
    values: Mapping[str, Any],
) -> Mapping[str, float | None]:
    """Valida e congela um conjunto de métricas numéricas."""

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
            value,
            (int, float, np.integer, np.floating),
        ):
            raise TypeError(f"A métrica '{name}' deve ser numérica ou None.")

        numeric = float(value)

        if not math.isfinite(numeric):
            raise ValueError(f"A métrica '{name}' deve ser finita.")

        normalized[name] = numeric

    return MappingProxyType(normalized)


def _freeze_hyperparameters(
    values: Mapping[str, Any],
) -> Mapping[str, float | int | str | bool | None]:
    """Valida e congela os hiperparâmetros de um modelo."""

    if not isinstance(values, Mapping):
        raise TypeError("'hyperparameters' deve ser um mapeamento.")

    normalized: dict[str, float | int | str | bool | None] = {}

    for name, value in values.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Os nomes dos hiperparâmetros devem ser válidos.")

        if value is None or isinstance(value, (str, bool, int)):
            normalized[name] = value
            continue

        if isinstance(value, (float, np.floating)):
            numeric = float(value)

            if not math.isfinite(numeric):
                raise ValueError(
                    f"O hiperparâmetro '{name}' deve possuir valor finito."
                )

            normalized[name] = numeric
            continue

        raise TypeError(f"O hiperparâmetro '{name}' possui um tipo não suportado.")

    return MappingProxyType(normalized)


@dataclass(frozen=True, slots=True)
class ForecastingWindowResult:
    """Resultado de um modelo em uma janela de validação."""

    window_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_count: int
    test_count: int
    metrics: Mapping[str, float | None]

    def __post_init__(self) -> None:
        if self.window_index < 1:
            raise ValueError("'window_index' deve ser positivo.")

        if self.train_count <= 0 or self.test_count <= 0:
            raise ValueError("As partições de treino e teste devem ser não vazias.")

        object.__setattr__(
            self,
            "metrics",
            _freeze_metrics(self.metrics),
        )


@dataclass(frozen=True, slots=True)
class ForecastingModelResult:
    """Resultado consolidado de um candidato nas janelas de validação."""

    model_name: str
    model_family: str
    hyperparameters: Mapping[str, float | int | str | bool | None]
    windows: tuple[ForecastingWindowResult, ...]
    mean_window_metrics: Mapping[str, float | None]
    pooled_validation_metrics: Mapping[str, float | None]
    selection_score: float

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("'model_name' deve ser um texto não vazio.")

        if not isinstance(self.model_family, str) or not self.model_family.strip():
            raise ValueError("'model_family' deve ser um texto não vazio.")

        if not self.windows:
            raise ValueError("O modelo deve possuir resultados de validação.")

        if not math.isfinite(float(self.selection_score)):
            raise ValueError("'selection_score' deve ser finito.")

        object.__setattr__(self, "windows", tuple(self.windows))
        object.__setattr__(
            self,
            "hyperparameters",
            _freeze_hyperparameters(self.hyperparameters),
        )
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
class ForecastingDispersionResult:
    """Diagnóstico de dispersão de Poisson associado a uma janela."""

    window_index: int
    train_end: str
    test_start: str
    test_end: str
    report: CountDispersionReport

    def __post_init__(self) -> None:
        if self.window_index < 1:
            raise ValueError("'window_index' deve ser positivo.")

        if not isinstance(self.report, CountDispersionReport):
            raise TypeError("'report' deve ser um CountDispersionReport.")


@dataclass(frozen=True, slots=True)
class ForecastingFeatureImportanceWindowResult:
    """Importância de uma variável de entrada em uma janela temporal.

    A importância é a diferença entre o MAE após a permutação e o MAE
    original da mesma janela.

    Valores positivos indicam que a permutação prejudicou o modelo.
    Valores próximos de zero indicam pouca sensibilidade à variável
    perturbada naquela janela.
    """

    feature_name: str
    window_index: int
    validation_start: str
    validation_end: str
    baseline_mae: float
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
            "baseline_mae",
            "mean_importance",
            "standard_deviation",
            "positive_repeat_rate",
        ):
            value = float(getattr(self, field_name))

            if not math.isfinite(value):
                raise ValueError(f"'{field_name}' deve ser finito.")

            if field_name == "baseline_mae" and value < 0:
                raise ValueError("'baseline_mae' não pode ser negativo.")

            if field_name == "standard_deviation" and value < 0:
                raise ValueError("'standard_deviation' não pode ser negativo.")

            if field_name == "positive_repeat_rate" and not 0 <= value <= 1:
                raise ValueError("'positive_repeat_rate' deve estar entre 0 e 1.")

            object.__setattr__(self, field_name, value)

        normalized_repeats = tuple(float(value) for value in self.repeat_importances)

        if not normalized_repeats:
            raise ValueError("'repeat_importances' não pode estar vazio.")

        if not all(math.isfinite(value) for value in normalized_repeats):
            raise ValueError("'repeat_importances' deve conter valores finitos.")

        object.__setattr__(self, "repeat_importances", normalized_repeats)


@dataclass(frozen=True, slots=True)
class ForecastingFeatureImportanceResult:
    """Importância consolidada de uma variável entre janelas temporais."""

    feature_name: str
    mean_importance: float
    temporal_standard_deviation: float
    mean_within_window_standard_deviation: float
    minimum_window_importance: float
    maximum_window_importance: float
    positive_window_rate: float
    mean_rank: float
    rank_standard_deviation: float
    windows: tuple[ForecastingFeatureImportanceWindowResult, ...]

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
class ForecastingExperimentReport:
    """Relatório imutável da comparação temporal de modelos de demanda."""

    selected_model: str
    selected_model_family: str
    selection_metric: str
    selection_score: float
    model_results: tuple[ForecastingModelResult, ...]
    poisson_dispersion: tuple[ForecastingDispersionResult, ...]
    validation_window_count: int
    input_row_count: int
    validation_row_count: int
    data_start: str
    data_end: str
    feature_importance: tuple[ForecastingFeatureImportanceResult, ...] = ()
    feature_importance_model: str | None = None
    feature_importance_method: str = FORECASTING_FEATURE_IMPORTANCE_METHOD
    feature_importance_scoring: str = FORECASTING_FEATURE_IMPORTANCE_SCORING
    feature_importance_repeats: int = DEFAULT_FORECASTING_FEATURE_IMPORTANCE_REPEATS
    diagnostics: tuple[DiagnosticReport, ...] = ()
    explainability: MLExplainabilityReport | None = None

    def __post_init__(self) -> None:
        if not self.model_results:
            raise ValueError("O relatório deve possuir resultados de modelos.")

        if self.validation_window_count < 1:
            raise ValueError("'validation_window_count' deve ser positivo.")

        if self.input_row_count <= 0 or self.validation_row_count <= 0:
            raise ValueError("O relatório deve possuir observações válidas.")

        if not math.isfinite(float(self.selection_score)):
            raise ValueError("'selection_score' deve ser finito.")

        model_names = [result.model_name for result in self.model_results]

        if len(model_names) != len(set(model_names)):
            raise ValueError("O relatório contém nomes de modelos duplicados.")

        if self.selected_model not in model_names:
            raise ValueError("'selected_model' não está presente no relatório.")

        if (
            isinstance(self.feature_importance_repeats, bool)
            or not isinstance(self.feature_importance_repeats, int)
            or self.feature_importance_repeats <= 0
        ):
            raise ValueError("'feature_importance_repeats' deve ser positivo.")

        if self.feature_importance_model is not None:
            if self.feature_importance_model != self.selected_model:
                raise ValueError(
                    "A importância temporal deve pertencer ao modelo selecionado."
                )

        normalized_importance = tuple(self.feature_importance)
        normalized_diagnostics = tuple(self.diagnostics)

        if not all(
            isinstance(item, ForecastingFeatureImportanceResult)
            for item in normalized_importance
        ):
            raise TypeError(
                "feature_importance deve conter somente "
                "ForecastingFeatureImportanceResult."
            )

        if not all(
            isinstance(item, DiagnosticReport) for item in normalized_diagnostics
        ):
            raise TypeError("diagnostics deve conter somente DiagnosticReport.")

        if self.explainability is not None:
            if not isinstance(self.explainability, MLExplainabilityReport):
                raise TypeError(
                    "'explainability' deve ser MLExplainabilityReport ou None."
                )

            if self.explainability.task_type is not MLTaskType.FORECASTING:
                raise ValueError(
                    "A Explainability deve pertencer à tarefa de forecasting."
                )

        object.__setattr__(self, "model_results", tuple(self.model_results))
        object.__setattr__(
            self,
            "poisson_dispersion",
            tuple(self.poisson_dispersion),
        )
        object.__setattr__(self, "feature_importance", normalized_importance)
        object.__setattr__(self, "diagnostics", normalized_diagnostics)

    @property
    def selected_model_result(self) -> ForecastingModelResult:
        """Retorna o resultado completo do modelo selecionado."""

        return next(
            result
            for result in self.model_results
            if result.model_name == self.selected_model
        )


@dataclass(frozen=True, slots=True)
class _ModelSpecification:
    """Configuração interna de um candidato de previsão."""

    name: str
    family: str
    hyperparameters: Mapping[str, Any]
    factory: ModelFactory


@dataclass(frozen=True, slots=True)
class _ForecastingValidationObservation:
    """Previsões de referência de uma janela usadas nos diagnósticos."""

    actual: tuple[float, ...]
    predictions: tuple[float, ...]
    city_labels: tuple[str, ...]
    validation_window_label: str

    def __post_init__(self) -> None:
        if not self.actual or len(self.actual) != len(self.predictions):
            raise ValueError(
                "Os valores reais e as previsões de diagnóstico devem estar alinhados."
            )

        if len(self.city_labels) != len(self.actual):
            raise ValueError("Os rótulos de cidade não estão alinhados às previsões.")

        if not self.validation_window_label.strip():
            raise ValueError("O rótulo da janela de validação não pode estar vazio.")

        actual = tuple(float(value) for value in self.actual)
        predictions = tuple(float(value) for value in self.predictions)

        if not all(math.isfinite(value) for value in actual):
            raise ValueError("Os valores reais de diagnóstico devem ser finitos.")

        if not all(math.isfinite(value) for value in predictions):
            raise ValueError("As previsões de diagnóstico devem ser finitas.")

        object.__setattr__(self, "actual", actual)
        object.__setattr__(self, "predictions", predictions)
        object.__setattr__(self, "city_labels", tuple(self.city_labels))


# ---------------------------------------------------------------------------
# Validação da configuração e dos dados
# ---------------------------------------------------------------------------


def _validate_positive_integer(
    value: Any,
    name: str,
) -> int:
    """Valida uma configuração inteira positiva."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise ValueError(f"'{name}' deve ser um inteiro positivo.")

    normalized = int(value)

    if normalized <= 0:
        raise ValueError(f"'{name}' deve ser um inteiro positivo.")

    return normalized


def _validate_random_seed(value: Any) -> int:
    """Valida uma semente inteira não negativa."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise ValueError("'feature_importance_random_seed' deve ser um inteiro.")

    normalized = int(value)

    if not 0 <= normalized < 2**32:
        raise ValueError(
            "'feature_importance_random_seed' deve estar entre 0 e 4294967295."
        )

    return normalized


def _validate_positive_float(
    value: Any,
    name: str,
) -> float:
    """Valida uma configuração numérica positiva e finita."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError(f"'{name}' deve ser positivo e finito.")

    normalized = float(value)

    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"'{name}' deve ser positivo e finito.")

    return normalized


def _normalize_alpha_candidates(
    values: Sequence[float],
) -> tuple[float, ...]:
    """Valida os candidatos de dispersão da distribuição NB2."""

    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("'negative_binomial_alphas' deve ser uma sequência.")

    if not values:
        raise ValueError("Informe pelo menos um candidato de alpha.")

    normalized = tuple(_validate_positive_float(value, "alpha") for value in values)

    if len(normalized) != len(set(normalized)):
        raise ValueError("Os candidatos de alpha não podem possuir duplicatas.")

    names = [
        f"{NEGATIVE_BINOMIAL_MODEL_PREFIX}{format(alpha, '.12g')}"
        for alpha in normalized
    ]

    if len(names) != len(set(names)):
        raise ValueError("Os nomes dos candidatos de alpha devem ser únicos.")

    return normalized


def _normalize_daily_dates(
    values: pd.Series,
    date_column: str,
) -> pd.Series:
    """Valida datas explícitas e garante que representem dias completos."""

    if pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise ValueError(
            f"A coluna '{date_column}' não pode conter datas numéricas ou booleanas."
        )

    if (
        pd.api.types.is_object_dtype(values.dtype)
        or pd.api.types.is_string_dtype(values.dtype)
        or isinstance(values.dtype, pd.CategoricalDtype)
    ):
        allowed_types = (
            str,
            date,
            datetime,
            pd.Timestamp,
            np.datetime64,
        )

        invalid_values = [
            value
            for value in values.dropna().tolist()
            if not isinstance(value, allowed_types)
        ]

        if invalid_values:
            raise ValueError(
                f"A coluna '{date_column}' contém tipos incompatíveis com datas."
            )

    try:
        dates = pd.to_datetime(
            values,
            errors="raise",
            format="mixed",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"A coluna '{date_column}' contém datas inválidas.") from exc

    if not isinstance(dates, pd.Series):
        dates = pd.Series(
            dates,
            index=values.index,
            name=date_column,
        )

    if not pd.api.types.is_datetime64_any_dtype(dates.dtype):
        raise ValueError(
            f"A coluna '{date_column}' deve possuir um formato datetime consistente."
        )

    if dates.isna().any():
        raise ValueError(f"A coluna '{date_column}' contém datas ausentes.")

    normalized = dates.dt.normalize()

    if not dates.equals(normalized):
        raise ValueError(
            f"A coluna '{date_column}' deve representar datas diárias "
            "normalizadas, sem horários."
        )

    return normalized


def _normalize_city_values(
    values: pd.Series,
    city_column: str,
) -> pd.Series:
    """Garante identificadores de cidade não vazios e consistentes."""

    invalid_values = [
        value
        for value in values.tolist()
        if not isinstance(value, str) or not value.strip()
    ]

    if invalid_values:
        raise ValueError(
            f"A coluna '{city_column}' deve conter nomes de cidade não vazios."
        )

    return values


def _normalize_count_values(
    values: pd.Series,
    target_column: str,
) -> np.ndarray:
    """Valida a variável-alvo como contagem inteira não negativa."""

    if pd.api.types.is_bool_dtype(values.dtype) or any(
        isinstance(value, (bool, np.bool_)) for value in values.to_numpy(dtype=object)
    ):
        raise ValueError(
            f"A variável-alvo '{target_column}' não pode conter booleanos."
        )

    try:
        target = pd.to_numeric(
            values,
            errors="raise",
        ).to_numpy(dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"A variável-alvo '{target_column}' deve conter números."
        ) from exc

    if not np.isfinite(target).all():
        raise ValueError(
            f"A variável-alvo '{target_column}' deve conter valores finitos."
        )

    if np.any(target < 0):
        raise ValueError(
            f"A variável-alvo '{target_column}' não pode conter valores negativos."
        )

    if not np.allclose(target, np.round(target), rtol=0, atol=1e-8):
        raise ValueError(
            f"A variável-alvo '{target_column}' deve conter contagens inteiras."
        )

    return target


def _validate_daily_panel(
    dataframe: pd.DataFrame,
    *,
    date_column: str,
    city_column: str,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Valida o painel diário e retorna uma cópia com índice sequencial."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("'dataframe' deve ser um pandas.DataFrame.")

    if dataframe.empty:
        raise ValueError("'dataframe' não pode estar vazio.")

    if not dataframe.columns.is_unique:
        raise ValueError("'dataframe' não pode possuir colunas duplicadas.")

    required_columns = (
        date_column,
        city_column,
        target_column,
    )

    missing_columns = set(required_columns) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            "O painel não possui as colunas obrigatórias: "
            f"{', '.join(sorted(missing_columns))}."
        )

    if (
        not isinstance(date_column, str)
        or not date_column.strip()
        or not isinstance(city_column, str)
        or not city_column.strip()
        or not isinstance(target_column, str)
        or not target_column.strip()
    ):
        raise ValueError("Os nomes das colunas devem ser textos não vazios.")

    if len(set(required_columns)) != len(required_columns):
        raise ValueError(
            "As colunas de data, cidade e target devem possuir nomes distintos."
        )

    prepared = dataframe.copy(deep=True).reset_index(drop=True)

    dates = _normalize_daily_dates(
        prepared[date_column],
        date_column,
    )

    cities = _normalize_city_values(
        prepared[city_column],
        city_column,
    )

    target = _normalize_count_values(
        prepared[target_column],
        target_column,
    )

    keys = pd.MultiIndex.from_arrays(
        [
            cities.to_numpy(),
            dates.to_numpy(),
        ],
        names=[city_column, date_column],
    )

    if keys.has_duplicates:
        raise ValueError(
            "O painel deve possuir somente uma observação por cidade e data."
        )

    daily_frame = pd.DataFrame(
        {
            "city": cities.to_numpy(),
            "date": dates.to_numpy(),
        }
    )

    for city, group in daily_frame.groupby(
        "city",
        sort=False,
        observed=True,
    ):
        city_dates = group["date"].sort_values(kind="stable")

        expected_dates = pd.date_range(
            start=city_dates.iloc[0],
            end=city_dates.iloc[-1],
            freq="D",
        )

        if len(city_dates) != len(expected_dates) or not city_dates.reset_index(
            drop=True
        ).equals(pd.Series(expected_dates)):
            raise ValueError(f"A cidade '{city}' possui lacunas no calendário diário.")

    prepared[target_column] = target

    return prepared, dates


# ---------------------------------------------------------------------------
# Métricas e agregação dos resultados
# ---------------------------------------------------------------------------


def _metric_payload(
    actual: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float | None]:
    """Calcula métricas de regressão e um diagnóstico de erro absoluto."""

    actual_values = np.asarray(actual, dtype=np.float64)
    prediction_values = np.asarray(predictions, dtype=np.float64)

    if actual_values.ndim != 1 or prediction_values.ndim != 1:
        raise ValueError("Valores reais e previsões devem ser vetores.")

    if len(actual_values) == 0 or len(actual_values) != len(prediction_values):
        raise ValueError(
            "Valores reais e previsões devem possuir o mesmo tamanho não vazio."
        )

    if not np.isfinite(actual_values).all():
        raise ValueError("Os valores reais contêm valores não finitos.")

    if not np.isfinite(prediction_values).all():
        raise ValueError("As previsões contêm valores não finitos.")

    calculated = calculate_regression_metrics(
        actual_values,
        prediction_values,
    )

    if not isinstance(calculated, Mapping):
        raise TypeError("calculate_regression_metrics deve retornar um mapeamento.")

    payload: dict[str, float | None] = {}

    for name, value in calculated.items():
        if value is None:
            payload[name] = None
            continue

        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):
            raise TypeError(f"A métrica '{name}' deve ser numérica ou None.")

        numeric = float(value)

        if not math.isfinite(numeric):
            raise ValueError(f"A métrica '{name}' retornou valor não finito.")

        payload[name] = numeric

    absolute_errors = np.abs(actual_values - prediction_values)

    payload["p90_absolute_error"] = float(np.quantile(absolute_errors, 0.90))
    payload["sample_count"] = float(len(absolute_errors))

    return payload


def _mean_window_metrics(
    windows: Sequence[ForecastingWindowResult],
) -> dict[str, float | None]:
    """Calcula a média simples das métricas entre janelas."""

    if not windows:
        raise ValueError("Não é possível agregar uma sequência vazia de janelas.")

    metric_names = sorted(
        {
            name
            for window in windows
            for name in window.metrics
            if name != "sample_count"
        }
    )

    result: dict[str, float | None] = {}

    for name in metric_names:
        values = [
            window.metrics[name]
            for window in windows
            if window.metrics.get(name) is not None
        ]

        result[name] = float(np.mean(values)) if values else None

    return result


def _build_model_result(
    *,
    specification: _ModelSpecification,
    windows: Sequence[ForecastingWindowResult],
    actual_values: Sequence[np.ndarray],
    prediction_values: Sequence[np.ndarray],
    selection_metric: str,
) -> ForecastingModelResult:
    """Consolida resultados por janela e métricas agrupadas."""

    mean_metrics = _mean_window_metrics(windows)

    pooled_actual = np.concatenate(actual_values)
    pooled_predictions = np.concatenate(prediction_values)

    pooled_metrics = _metric_payload(
        pooled_actual,
        pooled_predictions,
    )

    selection_score = mean_metrics.get(selection_metric)

    if selection_score is None:
        raise ValueError(
            f"O modelo '{specification.name}' não produziu "
            f"a métrica de seleção '{selection_metric}'."
        )

    return ForecastingModelResult(
        model_name=specification.name,
        model_family=specification.family,
        hyperparameters=specification.hyperparameters,
        windows=tuple(windows),
        mean_window_metrics=mean_metrics,
        pooled_validation_metrics=pooled_metrics,
        selection_score=float(selection_score),
    )


def _format_timestamp(value: Any) -> str:
    """Normaliza um limite temporal para uma representação ISO."""

    return pd.Timestamp(value).isoformat()


# ---------------------------------------------------------------------------
# Fingerprint e revisão do código
# ---------------------------------------------------------------------------


def _calculate_forecasting_input_fingerprint(
    dataframe: pd.DataFrame,
    *,
    date_column: str,
    city_column: str,
    target_column: str,
) -> str:
    """Calcula SHA-256 determinístico do painel efetivamente avaliado.

    O fingerprint inclui somente as três colunas usadas pelo runner:
    data, cidade e target. Colunas adicionais não utilizadas pelos modelos
    não alteram a identidade do conjunto efetivamente avaliado.

    As colunas já foram normalizadas e validadas por _validate_daily_panel.
    """

    selected = dataframe.loc[
        :,
        [
            date_column,
            city_column,
            target_column,
        ],
    ].copy(deep=True)

    schema = [
        {
            "name": str(column),
            "dtype": str(selected[column].dtype),
        }
        for column in selected.columns
    ]

    row_hashes = pd.util.hash_pandas_object(
        selected,
        index=False,
        categorize=True,
    ).to_numpy(dtype=np.uint64, copy=False)

    digest = hashlib.sha256()

    digest.update(
        json.dumps(
            schema,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    digest.update(row_hashes.tobytes())

    return digest.hexdigest()


def _resolve_forecasting_code_version() -> str | None:
    """Identifica a revisão Git e sinaliza alterações locais.

    A execução continua disponível fora de um checkout Git. Nesse caso,
    retorna None em vez de inventar uma revisão de código.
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


# ---------------------------------------------------------------------------
# Seleção explicável e evidências quantitativas
# ---------------------------------------------------------------------------


def _model_selection_key(
    result: ForecastingModelResult,
    *,
    selection_metric: str,
) -> tuple[float, float, str]:
    """Retorna a mesma chave determinística utilizada na seleção oficial."""

    score = result.selection_score
    mae = result.mean_window_metrics.get("mae")

    secondary_score = float(mae) if mae is not None else float("inf")

    primary_score = -score if selection_metric == "r2" else score

    return (
        primary_score,
        secondary_score,
        result.model_name,
    )


def _build_forecasting_selection_explanation(
    *,
    model_results: Sequence[ForecastingModelResult],
    selected_result: ForecastingModelResult,
    selection_metric: str,
) -> ModelSelectionExplanation:
    """Explica a seleção com os mesmos critérios determinísticos do runner."""

    if selection_metric == "r2":
        direction = SelectionDirection.MAXIMIZE
        primary_rule = "maior média simples de R2 entre as janelas"
    else:
        direction = SelectionDirection.MINIMIZE
        primary_rule = (
            f"menor média simples de {selection_metric.upper()} entre as janelas"
        )

    ranked_results = sorted(
        model_results,
        key=lambda result: _model_selection_key(
            result,
            selection_metric=selection_metric,
        ),
    )

    candidates: list[ModelCandidateScore] = []

    for rank, result in enumerate(ranked_results, start=1):
        window_scores = {
            f"window_{window.window_index:02d}": float(window.metrics[selection_metric])
            for window in result.windows
            if window.metrics.get(selection_metric) is not None
        }

        candidates.append(
            ModelCandidateScore(
                model_name=result.model_name,
                score=result.selection_score,
                rank=rank,
                window_scores=window_scores,
                sample_count=sum(window.test_count for window in result.windows),
            )
        )

    selection_rule = (
        f"{primary_rule}; desempate pelo menor MAE médio entre as janelas "
        "e, por fim, pelo nome do modelo em ordem lexicográfica."
    )

    rationale = (
        f"O modelo '{selected_result.model_name}' foi selecionado com "
        f"{selection_metric.upper()} médio de "
        f"{selected_result.selection_score:.6f}. "
        "A decisão utiliza somente as janelas temporais de validação. "
        "O MAE médio e o nome do modelo são usados como critérios "
        "determinísticos de desempate."
    )

    return ModelSelectionExplanation(
        selected_model=selected_result.model_name,
        metric_name=selection_metric,
        direction=direction,
        selection_rule=selection_rule,
        selected_score=selected_result.selection_score,
        rationale=rationale,
        candidates=tuple(candidates),
        window_count=len(selected_result.windows),
    )


def _build_forecasting_feature_importance_explanation(
    *,
    feature_importance: Sequence[ForecastingFeatureImportanceResult],
    random_seed: int,
    repeats: int,
) -> FeatureImportanceExplanation:
    """Converte a importância temporal de forecasting para o contrato comum."""

    records: list[FeatureImportanceRecord] = []

    for result in feature_importance:
        window_importance = {
            (
                f"window_{window.window_index:02d}:"
                f"{window.validation_start[:10]}.."
                f"{window.validation_end[:10]}"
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
        method=FORECASTING_FEATURE_IMPORTANCE_METHOD,
        scoring=FORECASTING_FEATURE_IMPORTANCE_SCORING,
        evaluated_on="selected_model_temporal_validation_windows_only",
        features=tuple(records),
        repeats=repeats,
        random_seed=random_seed,
        interpretation=(
            "A importância corresponde ao aumento do MAE após permutação "
            "restrita das entradas originais. Valores positivos indicam "
            "deterioração do erro. date é permutada globalmente na janela; "
            "city é permutada dentro de cada data. O desvio padrão principal "
            "representa variação entre janelas; a dispersão entre repetições "
            "dentro de cada janela permanece nas evidências quantitativas. "
            "A importância mede dependência preditiva associativa, não efeito causal."
        ),
    )


def _build_forecasting_evidence(
    *,
    selected_result: ForecastingModelResult,
    model_results: Sequence[ForecastingModelResult],
    feature_importance: Sequence[ForecastingFeatureImportanceResult],
    diagnostics: Sequence[DiagnosticReport],
    validation_row_count: int,
) -> tuple[ExplanationEvidence, ...]:
    """Reúne métricas, seleção, diagnósticos e importância por split."""

    evidence: list[ExplanationEvidence] = []

    evidence.append(
        ExplanationEvidence(
            evidence_id="selection_validation_score",
            metric_name=selected_result.model_name,
            value=selected_result.selection_score,
            description=(
                "Média simples da métrica configurada entre as janelas "
                "de validação do modelo selecionado."
            ),
            source="model_selection",
            split="validation",
            sample_count=validation_row_count,
        )
    )

    for metric_name in (
        "mae",
        "rmse",
        "medae",
        "wape",
        "r2",
    ):
        value = selected_result.mean_window_metrics.get(metric_name)

        if value is None:
            continue

        evidence.append(
            ExplanationEvidence(
                evidence_id=f"selected_model_mean_validation_{metric_name}",
                metric_name=f"mean_validation_{metric_name}",
                value=value,
                description=(
                    f"Média simples de {metric_name.upper()} entre as janelas "
                    "de validação do modelo selecionado."
                ),
                source="selected_model.mean_window_metrics",
                split="validation",
                sample_count=validation_row_count,
            )
        )

    for metric_name in (
        "mae",
        "rmse",
        "medae",
        "wape",
        "r2",
    ):
        value = selected_result.pooled_validation_metrics.get(metric_name)

        if value is None:
            continue

        evidence.append(
            ExplanationEvidence(
                evidence_id=f"selected_model_pooled_validation_{metric_name}",
                metric_name=f"pooled_validation_{metric_name}",
                value=value,
                description=(
                    f"{metric_name.upper()} calculado sobre todas as "
                    "observações concatenadas das janelas de validação."
                ),
                source="selected_model.pooled_validation_metrics",
                split="validation",
                sample_count=validation_row_count,
            )
        )

    for model in model_results:
        for window in model.windows:
            value = window.metrics.get(
                model_results[0].windows[0].metrics.keys().__iter__().__next__()
            )

            selection_metric_value = window.metrics.get("mae")

            evidence.append(
                ExplanationEvidence(
                    evidence_id=(
                        f"candidate_{model.model_name}_"
                        f"window_{window.window_index:02d}_selection"
                    ),
                    metric_name="candidate_validation_window_mae",
                    value=selection_metric_value,
                    description=(
                        f"MAE do candidato '{model.model_name}' na janela "
                        f"{window.test_start} a {window.test_end}. "
                        "O resultado é descritivo e não altera a seleção."
                    ),
                    source=f"model_results.{model.model_name}",
                    split="validation",
                    window=f"{window.test_start}..{window.test_end}",
                    sample_count=window.test_count,
                )
            )

            if model.selection_score is not None:
                evidence.append(
                    ExplanationEvidence(
                        evidence_id=(
                            f"candidate_{model.model_name}_"
                            f"window_{window.window_index:02d}_"
                            "configured_metric"
                        ),
                        metric_name="candidate_validation_configured_metric",
                        value=window.metrics.get("sample_count") if False else None,
                        description=(
                            f"Avaliação do candidato '{model.model_name}' "
                            f"na janela {window.test_start} a {window.test_end}."
                        ),
                        source=f"model_results.{model.model_name}",
                        split="validation",
                        window=f"{window.test_start}..{window.test_end}",
                        sample_count=window.test_count,
                    )
                )

    for diagnostic in diagnostics:
        for metric_name, value in diagnostic.metrics.items():
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                continue

            numeric = float(value)

            if not math.isfinite(numeric):
                continue

            evidence.append(
                ExplanationEvidence(
                    evidence_id=(
                        f"validation_diagnostic_{diagnostic.diagnostic_id}_"
                        f"{metric_name}"
                    ),
                    metric_name=str(metric_name),
                    value=numeric,
                    description=(
                        f"Diagnóstico de forecasting no split de validação; "
                        f"métrica '{metric_name}'."
                    ),
                    source="forecasting_validation_diagnostic",
                    split="validation",
                    sample_count=diagnostic.sample_count,
                )
            )

    window_sample_counts: dict[tuple[str, str], int] = {}

    selected_window_results = selected_result.windows

    for window in selected_window_results:
        window_sample_counts[
            (
                window.test_start,
                window.test_end,
            )
        ] = window.test_count

    for importance in feature_importance:
        evidence.append(
            ExplanationEvidence(
                evidence_id=f"feature_importance_{importance.feature_name}",
                metric_name="constrained_temporal_permutation_importance",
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
                    f"Importância temporal por permutação restrita da variável "
                    f"'{importance.feature_name}' no modelo selecionado."
                ),
                source="constrained_temporal_permutation_importance",
                split="validation",
                sample_count=validation_row_count,
            )
        )

        for window in importance.windows:
            sample_count = window_sample_counts.get(
                (
                    window.validation_start,
                    window.validation_end,
                )
            )

            evidence.append(
                ExplanationEvidence(
                    evidence_id=(
                        f"feature_importance_{importance.feature_name}_"
                        f"window_{window.window_index:02d}"
                    ),
                    metric_name="window_constrained_permutation_importance",
                    value={
                        "baseline_mae": window.baseline_mae,
                        "mean_importance": window.mean_importance,
                        "standard_deviation": window.standard_deviation,
                        "positive_repeat_rate": window.positive_repeat_rate,
                        "rank": window.rank,
                    },
                    description=(
                        f"Importância de '{importance.feature_name}' na janela "
                        f"{window.validation_start} a {window.validation_end}."
                    ),
                    source="constrained_temporal_permutation_importance.window",
                    split="validation",
                    window=(f"{window.validation_start}..{window.validation_end}"),
                    sample_count=sample_count,
                )
            )

    return tuple(evidence)


def _build_forecasting_explainability_limitations(
    *,
    selection_metric: str,
    selected_result: ForecastingModelResult,
) -> tuple[ExplainabilityLimitation, ...]:
    """Registra limitações específicas da comparação temporal de demanda."""

    limitations = [
        ExplainabilityLimitation(
            category="validation_only_assessment",
            description=(
                "Este runner realiza comparação por janelas temporais de "
                "validação e não executa uma avaliação final independente "
                "em holdout."
            ),
            impact=(
                "As métricas e os diagnósticos apresentados não constituem "
                "uma estimativa independente de generalização após a seleção."
            ),
            mitigation=(
                "Reservar um período cronológico posterior, não utilizado "
                "na comparação, para avaliação final independente."
            ),
        ),
        ExplainabilityLimitation(
            category="daily_panel_granularity",
            description=(
                "O problema é representado por contagens diárias por cidade. "
                "A estrutura não descreve eventos intradiários nem a sequência "
                "individual de pedidos."
            ),
            impact=(
                "A previsão não representa demanda por hora, minuto ou "
                "pedido individual."
            ),
            mitigation=(
                "Definir a granularidade temporal conforme a decisão operacional "
                "e avaliar agregações intradiárias quando os dados permitirem."
            ),
        ),
        ExplainabilityLimitation(
            category="restricted_input_scope",
            description=(
                "Os modelos deste runner utilizam data e cidade como entradas "
                "originais. Não são incorporadas variáveis externas como "
                "feriados, campanhas, clima ou eventos locais."
            ),
            impact=(
                "A previsão pode não capturar choques de demanda e fatores "
                "externos que não estejam representados pelo calendário e pela cidade."
            ),
            mitigation=(
                "Adicionar variáveis externas somente após validar sua "
                "disponibilidade temporal e sua cobertura histórica."
            ),
        ),
        ExplainabilityLimitation(
            category="constrained_permutation",
            description=(
                "A permutação preserva a estrutura do painel: datas são "
                "permutadas globalmente e cidades dentro de cada dia."
            ),
            impact=(
                "A perturbação preserva a validade das chaves cidade-data, "
                "mas pode alterar relações temporais e combinações que refletem "
                "o processo gerador dos dados."
            ),
            mitigation=(
                "Interpretar a importância como sensibilidade associativa do "
                "modelo e complementar com análises de domínio e sensibilidade."
            ),
        ),
        ExplainabilityLimitation(
            category="permutation_association",
            description=(
                "A importância por permutação mede a dependência preditiva "
                "do modelo em relação a date e city; não identifica efeitos causais."
            ),
            impact=(
                "A importância observada não representa o impacto de uma "
                "intervenção sobre a demanda."
            ),
            mitigation=(
                "Utilizar desenho causal apropriado caso a pergunta de negócio "
                "envolva efeitos de intervenção."
            ),
        ),
        ExplainabilityLimitation(
            category="temporal_stability_scope",
            description=(
                "A estabilidade é estimada nas janelas de validação configuradas "
                "e no histórico disponível no painel."
            ),
            impact=(
                "A estabilidade observada não garante desempenho em outras "
                "estações, cidades, calendários ou mudanças operacionais."
            ),
            mitigation=(
                "Ampliar a cobertura temporal e monitorar deriva de demanda, "
                "erro e importância em períodos futuros."
            ),
        ),
        ExplainabilityLimitation(
            category="candidate_search_scope",
            description=(
                "A seleção compara duas baselines, um GLM Poisson e candidatos "
                "Negative Binomial NB2 com os valores de alpha configurados."
            ),
            impact=(
                "O modelo selecionado é o melhor dentro do conjunto de candidatos "
                "avaliados, não necessariamente entre todas as abordagens possíveis."
            ),
            mitigation=(
                "Ampliar o espaço de modelos e hiperparâmetros por experimentos "
                "controlados, preservando a separação temporal."
            ),
        ),
        ExplainabilityLimitation(
            category="selection_metric",
            description=(
                f"A seleção prioriza {selection_metric.upper()} médio entre "
                "as janelas; o MAE médio e o nome do modelo são usados como "
                "desempates."
            ),
            impact=(
                "Uma única métrica principal pode não representar todos os "
                "custos operacionais de superprevisão e subprevisão."
            ),
            mitigation=(
                "Associar a avaliação a custos de estoque, capacidade, "
                "dimensionamento e perda de atendimento quando esses custos "
                "forem formalmente definidos."
            ),
        ),
    ]

    if selected_result.model_family == "negative_binomial":
        limitations.append(
            ExplainabilityLimitation(
                category="negative_binomial_alpha_selection",
                description=(
                    "O alpha do modelo Negative Binomial foi selecionado "
                    "entre os candidatos configurados usando as mesmas janelas "
                    "temporais de validação."
                ),
                impact=(
                    "O alpha selecionado depende do conjunto de candidatos "
                    "e dos períodos de validação disponíveis."
                ),
                mitigation=(
                    "Avaliar a sensibilidade da seleção a uma grade mais ampla "
                    "e a períodos temporais independentes."
                ),
            )
        )

    return tuple(limitations)


def _build_forecasting_explainability_report(
    *,
    model_results: Sequence[ForecastingModelResult],
    selected_result: ForecastingModelResult,
    feature_importance: Sequence[ForecastingFeatureImportanceResult],
    diagnostics: Sequence[DiagnosticReport],
    selection_metric: str,
    validation_row_count: int,
    dataset_fingerprint: str,
    code_version: str | None,
    random_seed: int,
    importance_repeats: int,
) -> MLExplainabilityReport:
    """Consolida seleção, importância, diagnósticos e proveniência."""

    if len(diagnostics) != 1:
        raise ValueError(
            "A Explainability de forecasting exige um diagnóstico "
            "consolidado das janelas de validação."
        )

    if not re.fullmatch(r"[0-9a-f]{64}", dataset_fingerprint):
        raise ValueError("O fingerprint do painel de forecasting é inválido.")

    selection = _build_forecasting_selection_explanation(
        model_results=model_results,
        selected_result=selected_result,
        selection_metric=selection_metric,
    )

    feature_importance_explanation = _build_forecasting_feature_importance_explanation(
        feature_importance=feature_importance,
        random_seed=random_seed,
        repeats=importance_repeats,
    )

    evidence = _build_forecasting_evidence(
        selected_result=selected_result,
        model_results=model_results,
        feature_importance=feature_importance,
        diagnostics=diagnostics,
        validation_row_count=validation_row_count,
    )

    experiment_id = f"forecasting-{dataset_fingerprint[:24]}"

    provenance = ExplainabilityProvenance(
        experiment_id=experiment_id,
        dataset_fingerprint=dataset_fingerprint,
        code_version=code_version,
        generator_version=None,
        dataset_version=None,
        model_version=None,
        parent_experiment_id=None,
        artifact_path=None,
        artifact_sha256=None,
    )

    limitations = _build_forecasting_explainability_limitations(
        selection_metric=selection_metric,
        selected_result=selected_result,
    )

    return MLExplainabilityReport(
        experiment_id=experiment_id,
        task_type=MLTaskType.FORECASTING,
        summary=(
            f"Comparação temporal de demanda. O modelo "
            f"'{selected_result.model_name}' foi selecionado por "
            f"{selection_metric.upper()} médio de "
            f"{selected_result.selection_score:.6f} nas janelas de validação. "
            "A importância por permutação restrita foi calculada somente "
            "para o modelo selecionado e nas mesmas janelas. "
            "Os diagnósticos são retrospectivos e não substituem uma "
            "avaliação independente em holdout."
        ),
        selection=selection,
        feature_importance=feature_importance_explanation,
        diagnostics=tuple(diagnostics),
        evidence=evidence,
        limitations=limitations,
        provenance=provenance,
    )


# ---------------------------------------------------------------------------
# Diagnósticos de validação
# ---------------------------------------------------------------------------


def _build_forecasting_validation_diagnostics(
    observations: Sequence[_ForecastingValidationObservation],
) -> tuple[DiagnosticReport, ...]:
    """Constrói diagnóstico agregado, segmentado por cidade e janela."""

    if not observations:
        raise ValueError(
            "Os diagnósticos de forecasting exigem previsões de validação."
        )

    actual_values = np.concatenate(
        [np.asarray(item.actual, dtype=np.float64) for item in observations]
    )

    prediction_values = np.concatenate(
        [np.asarray(item.predictions, dtype=np.float64) for item in observations]
    )

    city_labels = np.concatenate(
        [np.asarray(item.city_labels, dtype=object) for item in observations]
    )

    validation_window_labels = np.concatenate(
        [
            np.asarray(
                [item.validation_window_label] * len(item.actual),
                dtype=object,
            )
            for item in observations
        ]
    )

    if not (
        len(actual_values)
        == len(prediction_values)
        == len(city_labels)
        == len(validation_window_labels)
    ):
        raise ValueError(
            "Os valores, as cidades e as janelas dos diagnósticos "
            "não possuem alinhamento."
        )

    diagnostic = build_forecasting_diagnostic(
        actual_values,
        prediction_values,
        city_labels=city_labels,
        validation_window_labels=validation_window_labels,
        diagnostic_id=FORECASTING_VALIDATION_DIAGNOSTIC_ID,
    )

    return (diagnostic,)


# ---------------------------------------------------------------------------
# Previsões e permutações restritas
# ---------------------------------------------------------------------------


def _validated_candidate_predictions(
    model: Any,
    future_frame: pd.DataFrame,
    *,
    expected_index: pd.Index,
    model_name: str,
    window_index: int,
) -> np.ndarray:
    """Executa predict e valida o alinhamento das previsões."""

    raw_predictions = model.predict(future_frame)

    if not isinstance(raw_predictions, pd.Series):
        raise TypeError(
            f"O modelo '{model_name}' deve retornar um pandas.Series em predict()."
        )

    if not raw_predictions.index.is_unique:
        raise ValueError(
            f"O modelo '{model_name}' retornou índices duplicados "
            f"na janela {window_index}."
        )

    predictions = raw_predictions.reindex(expected_index)

    if predictions.isna().any():
        raise ValueError(
            f"O modelo '{model_name}' não retornou previsões "
            f"para todas as observações da janela {window_index}."
        )

    prediction_array = predictions.to_numpy(dtype=np.float64)

    if prediction_array.ndim != 1 or len(prediction_array) != len(expected_index):
        raise ValueError(
            f"O modelo '{model_name}' retornou previsões "
            f"com formato inválido na janela {window_index}."
        )

    if not np.isfinite(prediction_array).all():
        raise ValueError(
            f"O modelo '{model_name}' retornou previsões não finitas "
            f"na janela {window_index}."
        )

    if np.any(prediction_array < 0):
        raise ValueError(
            f"O modelo '{model_name}' retornou previsões negativas "
            f"na janela {window_index}."
        )

    return prediction_array


def _permute_forecasting_input(
    future_frame: pd.DataFrame,
    *,
    feature_name: str,
    date_column: str,
    city_column: str,
    random_generator: np.random.Generator,
) -> pd.DataFrame:
    """Permuta uma variável mantendo a validade do painel de previsão.

    date:
        Aplica uma permutação bijetiva às datas distintas da janela inteira.
        A mesma substituição é aplicada a todas as cidades. Assim, cada
        cidade mantém uma ocorrência por data e todas as datas continuam
        pertencendo ao horizonte futuro.

    city:
        Permuta as cidades somente dentro de cada data. Isso mantém o dia
        fixo, preserva o conjunto de cidades daquele dia e evita duplicatas
        de cidade-data.

    A função não recebe nem modifica o target.
    """

    if not future_frame.index.is_unique:
        raise ValueError("A permutação exige índices únicos no conjunto de previsão.")

    if feature_name not in {date_column, city_column}:
        raise ValueError(f"Variável de permutação não suportada: {feature_name!r}.")

    permuted = future_frame.copy(deep=True)

    if feature_name == date_column:
        unique_dates = pd.Index(
            pd.unique(future_frame[date_column]),
        )

        if unique_dates.empty:
            raise ValueError("Não existem datas disponíveis para permutação.")

        date_positions = unique_dates.get_indexer(
            future_frame[date_column],
        )

        if np.any(date_positions < 0):
            raise ValueError(
                "Não foi possível mapear todas as datas da janela de validação."
            )

        shuffled_dates = random_generator.permutation(
            unique_dates.to_numpy(),
        )

        permuted[date_column] = shuffled_dates[date_positions]

    else:
        for positions in future_frame.groupby(
            date_column,
            sort=False,
            observed=True,
        ).indices.values():
            city_values = future_frame.iloc[positions][city_column].to_numpy(
                copy=True,
            )

            shuffled_cities = random_generator.permutation(city_values)

            row_labels = future_frame.index.take(positions)

            permuted.loc[row_labels, city_column] = shuffled_cities

    return permuted


# ---------------------------------------------------------------------------
# Importância temporal por permutação agrupada
# ---------------------------------------------------------------------------


def _calculate_temporal_group_permutation_importance(
    specification: _ModelSpecification,
    splits: Sequence[Any],
    *,
    date_column: str,
    city_column: str,
    target_column: str,
    repeats: int,
    random_seed: int,
    diagnostic_collector: list[_ForecastingValidationObservation] | None = None,
) -> tuple[ForecastingFeatureImportanceResult, ...]:
    """Calcula importância por permutação restrita nas janelas de validação.

    O modelo selecionado é reajustado separadamente em cada janela. A
    importância é calculada pela diferença entre o MAE após a permutação
    e o MAE original da mesma janela.

    O método trabalha sobre as entradas originais date e city, portanto
    é compatível com os GLMs e com as baselines customizadas.

    Nenhum target é permutado. Nenhuma observação do horizonte de validação
    participa do ajuste do modelo. As perturbações preservam as restrições
    temporais e a unicidade das chaves do painel.

    Quando diagnostic_collector é informado, as previsões originais de cada
    janela são reutilizadas nos diagnósticos de forecasting. Isso evita
    repetir o treinamento e a previsão exclusivamente para construir
    o relatório de Explainability.
    """

    if not splits:
        raise ValueError(
            "A importância temporal exige pelo menos uma janela de validação."
        )

    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats <= 0:
        raise ValueError("'repeats' deve ser um inteiro positivo.")

    if date_column == city_column:
        raise ValueError("As colunas de data e cidade precisam ser distintas.")

    feature_names = (
        FORECASTING_IMPORTANCE_DATE_FEATURE,
        FORECASTING_IMPORTANCE_CITY_FEATURE,
    )

    window_results_by_feature: dict[
        str, list[ForecastingFeatureImportanceWindowResult]
    ] = {feature_name: [] for feature_name in feature_names}

    random_generator = np.random.default_rng(random_seed)

    for window_index, split in enumerate(splits, start=1):
        train = split.train
        test = split.test

        future_frame = test[
            [
                date_column,
                city_column,
            ]
        ].copy(deep=True)

        actual = test[target_column].to_numpy(dtype=np.float64)

        if future_frame.empty or len(actual) == 0:
            raise ValueError(
                f"A janela {window_index} não possui observações para importância."
            )

        if not np.isfinite(actual).all():
            raise ValueError(
                f"A janela {window_index} contém valores reais não finitos."
            )

        if not future_frame.index.is_unique:
            raise ValueError(f"A janela {window_index} possui índices duplicados.")

        model = specification.factory()

        try:
            model.fit(train)

            baseline_predictions = _validated_candidate_predictions(
                model,
                future_frame,
                expected_index=test.index,
                model_name=specification.name,
                window_index=window_index,
            )

        except Exception as exc:
            raise RuntimeError(
                f"Falha ao preparar o modelo '{specification.name}' "
                f"para a importância na janela {window_index}."
            ) from exc

        baseline_mae = float(np.mean(np.abs(actual - baseline_predictions)))

        if not math.isfinite(baseline_mae):
            raise ValueError(f"O MAE original da janela {window_index} não é finito.")

        # Reutiliza exatamente as previsões de referência do modelo
        # selecionado. O diagnóstico não exige outro treinamento nem
        # uma chamada adicional de predict().
        if diagnostic_collector is not None:
            window_label = (
                f"window_{window_index:02d}:"
                f"{_format_timestamp(split.test_start)}.."
                f"{_format_timestamp(split.test_end)}"
            )

            diagnostic_collector.append(
                _ForecastingValidationObservation(
                    actual=tuple(float(value) for value in actual),
                    predictions=tuple(float(value) for value in baseline_predictions),
                    city_labels=tuple(
                        str(value) for value in test[city_column].tolist()
                    ),
                    validation_window_label=window_label,
                )
            )

        means_by_feature: dict[str, float] = {}
        deviations_by_feature: dict[str, float] = {}
        positive_rates_by_feature: dict[str, float] = {}
        repetitions_by_feature: dict[str, tuple[float, ...]] = {}

        for feature_name in feature_names:
            repeat_importances: list[float] = []

            for _ in range(repeats):
                permuted_frame = _permute_forecasting_input(
                    future_frame,
                    feature_name=feature_name,
                    date_column=date_column,
                    city_column=city_column,
                    random_generator=random_generator,
                )

                try:
                    permuted_predictions = _validated_candidate_predictions(
                        model,
                        permuted_frame,
                        expected_index=test.index,
                        model_name=specification.name,
                        window_index=window_index,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Falha ao avaliar a permutação de '{feature_name}' "
                        f"para o modelo '{specification.name}' "
                        f"na janela {window_index}."
                    ) from exc

                permuted_mae = float(np.mean(np.abs(actual - permuted_predictions)))

                importance = permuted_mae - baseline_mae

                if not math.isfinite(importance):
                    raise ValueError(
                        f"A permutação de '{feature_name}' produziu "
                        "importância não finita."
                    )

                repeat_importances.append(float(importance))

            repeat_array = np.asarray(
                repeat_importances,
                dtype=np.float64,
            )

            means_by_feature[feature_name] = float(np.mean(repeat_array))
            deviations_by_feature[feature_name] = float(np.std(repeat_array, ddof=0))
            positive_rates_by_feature[feature_name] = float(np.mean(repeat_array > 0))
            repetitions_by_feature[feature_name] = tuple(
                float(value) for value in repeat_array
            )

        ranked_features = sorted(
            feature_names,
            key=lambda feature_name: (
                -means_by_feature[feature_name],
                feature_name,
            ),
        )

        ranks = {
            feature_name: rank
            for rank, feature_name in enumerate(ranked_features, start=1)
        }

        for feature_name in feature_names:
            window_results_by_feature[feature_name].append(
                ForecastingFeatureImportanceWindowResult(
                    feature_name=feature_name,
                    window_index=window_index,
                    validation_start=_format_timestamp(split.test_start),
                    validation_end=_format_timestamp(split.test_end),
                    baseline_mae=baseline_mae,
                    mean_importance=means_by_feature[feature_name],
                    standard_deviation=deviations_by_feature[feature_name],
                    positive_repeat_rate=positive_rates_by_feature[feature_name],
                    rank=ranks[feature_name],
                    repeat_importances=repetitions_by_feature[feature_name],
                )
            )

    consolidated: list[ForecastingFeatureImportanceResult] = []

    for feature_name in feature_names:
        window_results = tuple(window_results_by_feature[feature_name])

        window_means = np.asarray(
            [result.mean_importance for result in window_results],
            dtype=np.float64,
        )

        within_window_deviations = np.asarray(
            [result.standard_deviation for result in window_results],
            dtype=np.float64,
        )

        window_ranks = np.asarray(
            [result.rank for result in window_results],
            dtype=np.float64,
        )

        consolidated.append(
            ForecastingFeatureImportanceResult(
                feature_name=feature_name,
                mean_importance=float(np.mean(window_means)),
                temporal_standard_deviation=float(np.std(window_means, ddof=0)),
                mean_within_window_standard_deviation=float(
                    np.mean(within_window_deviations)
                ),
                minimum_window_importance=float(np.min(window_means)),
                maximum_window_importance=float(np.max(window_means)),
                positive_window_rate=float(np.mean(window_means > 0)),
                mean_rank=float(np.mean(window_ranks)),
                rank_standard_deviation=float(np.std(window_ranks, ddof=0)),
                windows=window_results,
            )
        )

    consolidated.sort(
        key=lambda result: (
            -result.mean_importance,
            result.feature_name,
        )
    )

    return tuple(consolidated)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class DemandForecastingRunner:
    """Executa comparação de modelos com validação temporal expansiva.

    A seleção ocorre pela média da métrica escolhida entre as janelas.
    As métricas agrupadas também são disponibilizadas no relatório, mas não
    substituem a média por janela durante a seleção.

    A configuração padrão usa MAE, pois representa o erro absoluto médio
    em quantidade de pedidos e é diretamente interpretável para a operação.

    A importância temporal por permutação restrita das entradas date e city
    é calculada para o modelo selecionado, em cada janela de validação.

    O relatório também reúne explicação da seleção, diagnósticos de erro,
    evidências quantitativas, limitações e proveniência do painel de entrada.

    O runner não executa holdout final, persistência ou histórico.
    """

    def __init__(
        self,
        *,
        date_column: str = "date",
        city_column: str = "city",
        target_column: str = "orders",
        negative_binomial_alphas: Sequence[float] = DEFAULT_NEGATIVE_BINOMIAL_ALPHAS,
        selection_metric: str = DEFAULT_SELECTION_METRIC,
        max_iter: int = 100,
        tolerance: float = 1e-8,
        feature_importance_repeats: int = (
            DEFAULT_FORECASTING_FEATURE_IMPORTANCE_REPEATS
        ),
        feature_importance_random_seed: int = (
            DEFAULT_FORECASTING_FEATURE_IMPORTANCE_RANDOM_SEED
        ),
    ) -> None:
        if selection_metric not in SUPPORTED_SELECTION_METRICS:
            raise ValueError(
                "'selection_metric' deve ser uma das métricas suportadas: "
                f"{', '.join(sorted(SUPPORTED_SELECTION_METRICS))}."
            )

        if (
            not isinstance(date_column, str)
            or not date_column.strip()
            or not isinstance(city_column, str)
            or not city_column.strip()
            or not isinstance(target_column, str)
            or not target_column.strip()
        ):
            raise ValueError("Os nomes das colunas devem ser textos não vazios.")

        if len({date_column, city_column, target_column}) != 3:
            raise ValueError("As colunas de data, cidade e target devem ser distintas.")

        self.date_column = date_column
        self.city_column = city_column
        self.target_column = target_column
        self.negative_binomial_alphas = _normalize_alpha_candidates(
            negative_binomial_alphas
        )
        self.selection_metric = selection_metric
        self.max_iter = _validate_positive_integer(max_iter, "max_iter")
        self.tolerance = _validate_positive_float(tolerance, "tolerance")
        self.feature_importance_repeats = _validate_positive_integer(
            feature_importance_repeats,
            "feature_importance_repeats",
        )
        self.feature_importance_random_seed = _validate_random_seed(
            feature_importance_random_seed,
        )

    def _build_model_specifications(self) -> tuple[_ModelSpecification, ...]:
        """Cria a lista determinística de candidatos."""

        specifications: list[_ModelSpecification] = [
            _ModelSpecification(
                name=SEASONAL_NAIVE_MODEL_NAME,
                family="baseline",
                hyperparameters={},
                factory=lambda: SeasonalNaiveDemandBaseline(
                    date_column=self.date_column,
                    city_column=self.city_column,
                    target_column=self.target_column,
                ),
            ),
            _ModelSpecification(
                name=CITY_WEEKDAY_MEAN_MODEL_NAME,
                family="baseline",
                hyperparameters={},
                factory=lambda: CityWeekdayMeanDemandBaseline(
                    date_column=self.date_column,
                    city_column=self.city_column,
                    target_column=self.target_column,
                ),
            ),
            _ModelSpecification(
                name=POISSON_DEMAND_MODEL_NAME,
                family="poisson",
                hyperparameters={
                    "max_iter": self.max_iter,
                    "tolerance": self.tolerance,
                },
                factory=lambda: PoissonDemandRegressor(
                    date_column=self.date_column,
                    city_column=self.city_column,
                    target_column=self.target_column,
                    max_iter=self.max_iter,
                    tolerance=self.tolerance,
                ),
            ),
        ]

        for alpha in self.negative_binomial_alphas:
            alpha_label = format(alpha, ".12g")

            specifications.append(
                _ModelSpecification(
                    name=f"{NEGATIVE_BINOMIAL_MODEL_PREFIX}{alpha_label}",
                    family="negative_binomial",
                    hyperparameters={
                        "alpha": alpha,
                        "max_iter": self.max_iter,
                        "tolerance": self.tolerance,
                    },
                    factory=lambda selected_alpha=alpha: (
                        NegativeBinomialDemandRegressor(
                            date_column=self.date_column,
                            city_column=self.city_column,
                            target_column=self.target_column,
                            alpha=selected_alpha,
                            max_iter=self.max_iter,
                            tolerance=self.tolerance,
                        )
                    ),
                )
            )

        return tuple(specifications)

    def _validate_training_window(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        *,
        window_index: int,
    ) -> None:
        """Valida histórico suficiente e cidades conhecidas."""

        train_cities = set(train[self.city_column].unique())
        test_cities = set(test[self.city_column].unique())

        unknown_cities = test_cities - train_cities

        if unknown_cities:
            raise ValueError(
                f"A janela {window_index} possui cidades sem histórico: "
                f"{', '.join(sorted(unknown_cities))}."
            )

        history_sizes = train.groupby(
            self.city_column,
            observed=True,
        )[self.date_column].nunique()

        insufficient_cities = history_sizes[history_sizes < 7]

        if not insufficient_cities.empty:
            cities = ", ".join(sorted(insufficient_cities.index.tolist()))

            raise ValueError(
                f"A janela {window_index} não possui pelo menos sete dias "
                f"de histórico para: {cities}."
            )

    def _evaluate_candidate(
        self,
        specification: _ModelSpecification,
        splits: Sequence[Any],
        *,
        window_count: int,
    ) -> tuple[
        ForecastingModelResult,
        tuple[ForecastingDispersionResult, ...],
    ]:
        """Ajusta e avalia um candidato em todas as janelas temporais."""

        window_results: list[ForecastingWindowResult] = []
        actual_values: list[np.ndarray] = []
        prediction_values: list[np.ndarray] = []
        dispersion_results: list[ForecastingDispersionResult] = []

        for window_index, split in enumerate(splits, start=1):
            train = split.train
            test = split.test

            self._validate_training_window(
                train,
                test,
                window_index=window_index,
            )

            model = specification.factory()

            future_frame = test[
                [
                    self.date_column,
                    self.city_column,
                ]
            ]

            actual = test[self.target_column].to_numpy(dtype=np.float64)

            try:
                model.fit(train)
                prediction_array = _validated_candidate_predictions(
                    model,
                    future_frame,
                    expected_index=test.index,
                    model_name=specification.name,
                    window_index=window_index,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Falha ao avaliar '{specification.name}' "
                    f"na janela {window_index} "
                    f"({split.test_start} até {split.test_end})."
                ) from exc

            metrics = _metric_payload(
                actual,
                prediction_array,
            )

            window_result = ForecastingWindowResult(
                window_index=window_index,
                train_start=_format_timestamp(split.train_start),
                train_end=_format_timestamp(split.train_end),
                test_start=_format_timestamp(split.test_start),
                test_end=_format_timestamp(split.test_end),
                train_count=split.train_size,
                test_count=split.test_size,
                metrics=metrics,
            )

            window_results.append(window_result)
            actual_values.append(actual.copy())
            prediction_values.append(prediction_array.copy())

            if specification.family == "poisson":
                dispersion_report = getattr(
                    model,
                    "dispersion_report_",
                    None,
                )

                if not isinstance(dispersion_report, CountDispersionReport):
                    raise RuntimeError(
                        "O modelo Poisson não disponibilizou "
                        "seu diagnóstico de dispersão."
                    )

                dispersion_results.append(
                    ForecastingDispersionResult(
                        window_index=window_index,
                        train_end=_format_timestamp(split.train_end),
                        test_start=_format_timestamp(split.test_start),
                        test_end=_format_timestamp(split.test_end),
                        report=dispersion_report,
                    )
                )

        if len(window_results) != window_count:
            raise RuntimeError(
                f"O modelo '{specification.name}' não completou "
                "todas as janelas de validação."
            )

        result = _build_model_result(
            specification=specification,
            windows=window_results,
            actual_values=actual_values,
            prediction_values=prediction_values,
            selection_metric=self.selection_metric,
        )

        return result, tuple(dispersion_results)

    def _calculate_selected_feature_importance(
        self,
        specification: _ModelSpecification,
        splits: Sequence[Any],
        *,
        diagnostic_collector: (list[_ForecastingValidationObservation] | None) = None,
    ) -> tuple[ForecastingFeatureImportanceResult, ...]:
        """Calcula importância e, opcionalmente, coleta previsões de referência."""

        return _calculate_temporal_group_permutation_importance(
            specification,
            splits,
            date_column=self.date_column,
            city_column=self.city_column,
            target_column=self.target_column,
            repeats=self.feature_importance_repeats,
            random_seed=self.feature_importance_random_seed,
            diagnostic_collector=diagnostic_collector,
        )

    def _select_model(
        self,
        results: Sequence[ForecastingModelResult],
    ) -> ForecastingModelResult:
        """Seleciona o melhor candidato sem consultar dados externos."""

        if not results:
            raise ValueError("Nenhum candidato foi avaliado.")

        return min(
            results,
            key=lambda result: _model_selection_key(
                result,
                selection_metric=self.selection_metric,
            ),
        )

    def run(
        self,
        dataframe: pd.DataFrame,
        *,
        test_windows: Sequence[tuple[str | date | datetime, str | date | datetime]],
    ) -> ForecastingExperimentReport:
        """Executa a comparação temporal dos modelos de demanda.

        Args:
            dataframe: Painel diário com data, cidade e contagem de pedidos.
            test_windows: Janelas cronológicas de validação no formato
                (data_inicial, data_final). As janelas devem estar em ordem
                cronológica e não podem se sobrepor.

        Returns:
            Relatório imutável com métricas por janela, métricas agrupadas,
            diagnóstico de dispersão Poisson, modelo selecionado, importância
            temporal das entradas date e city, diagnósticos segmentados e
            Explainability.

        Raises:
            TypeError: Para estruturas de dados incompatíveis.
            ValueError: Para dados ou janelas temporais inválidos.
            RuntimeError: Quando um modelo falha durante a avaliação.
        """

        prepared, dates = _validate_daily_panel(
            dataframe,
            date_column=self.date_column,
            city_column=self.city_column,
            target_column=self.target_column,
        )

        splits = expanding_window_splits(
            prepared,
            time_column=self.date_column,
            test_windows=test_windows,
        )

        if not splits:
            raise ValueError("A validação deve possuir pelo menos uma janela.")

        specifications = self._build_model_specifications()

        model_results: list[ForecastingModelResult] = []
        poisson_dispersion: tuple[ForecastingDispersionResult, ...] = ()

        validation_row_count = sum(split.test_size for split in splits)

        for specification in specifications:
            result, dispersion_results = self._evaluate_candidate(
                specification,
                splits,
                window_count=len(splits),
            )

            model_results.append(result)

            if specification.family == "poisson":
                poisson_dispersion = dispersion_results

        selected = self._select_model(model_results)

        selected_specification = next(
            specification
            for specification in specifications
            if specification.name == selected.model_name
        )

        # As previsões de referência calculadas nesta etapa são reutilizadas
        # pelos diagnósticos. Não é necessário reajustar novamente o modelo.
        diagnostic_observations: list[_ForecastingValidationObservation] = []

        feature_importance = self._calculate_selected_feature_importance(
            selected_specification,
            splits,
            diagnostic_collector=diagnostic_observations,
        )

        diagnostics = _build_forecasting_validation_diagnostics(
            diagnostic_observations,
        )

        dataset_fingerprint = _calculate_forecasting_input_fingerprint(
            prepared,
            date_column=self.date_column,
            city_column=self.city_column,
            target_column=self.target_column,
        )

        code_version = _resolve_forecasting_code_version()

        explainability = _build_forecasting_explainability_report(
            model_results=model_results,
            selected_result=selected,
            feature_importance=feature_importance,
            diagnostics=diagnostics,
            selection_metric=self.selection_metric,
            validation_row_count=validation_row_count,
            dataset_fingerprint=dataset_fingerprint,
            code_version=code_version,
            random_seed=self.feature_importance_random_seed,
            importance_repeats=self.feature_importance_repeats,
        )

        return ForecastingExperimentReport(
            selected_model=selected.model_name,
            selected_model_family=selected.model_family,
            selection_metric=self.selection_metric,
            selection_score=selected.selection_score,
            model_results=tuple(model_results),
            poisson_dispersion=poisson_dispersion,
            validation_window_count=len(splits),
            input_row_count=len(prepared),
            validation_row_count=validation_row_count,
            data_start=_format_timestamp(dates.min()),
            data_end=_format_timestamp(dates.max()),
            feature_importance=feature_importance,
            feature_importance_model=selected.model_name,
            feature_importance_method=FORECASTING_FEATURE_IMPORTANCE_METHOD,
            feature_importance_scoring=FORECASTING_FEATURE_IMPORTANCE_SCORING,
            feature_importance_repeats=self.feature_importance_repeats,
            diagnostics=diagnostics,
            explainability=explainability,
        )


__all__ = [
    "DEFAULT_FORECASTING_FEATURE_IMPORTANCE_RANDOM_SEED",
    "DEFAULT_FORECASTING_FEATURE_IMPORTANCE_REPEATS",
    "DEFAULT_NEGATIVE_BINOMIAL_ALPHAS",
    "DEFAULT_SELECTION_METRIC",
    "FORECASTING_FEATURE_IMPORTANCE_METHOD",
    "FORECASTING_FEATURE_IMPORTANCE_SCORING",
    "FORECASTING_IMPORTANCE_CITY_FEATURE",
    "FORECASTING_IMPORTANCE_DATE_FEATURE",
    "FORECASTING_VALIDATION_DIAGNOSTIC_ID",
    "NEGATIVE_BINOMIAL_MODEL_PREFIX",
    "POISSON_DEMAND_MODEL_NAME",
    "SUPPORTED_SELECTION_METRICS",
    "DemandForecastingRunner",
    "ForecastingDispersionResult",
    "ForecastingExperimentReport",
    "ForecastingFeatureImportanceResult",
    "ForecastingFeatureImportanceWindowResult",
    "ForecastingModelResult",
    "ForecastingWindowResult",
]
