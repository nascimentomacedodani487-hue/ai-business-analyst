"""Orquestração de experimentos temporais de classificação de cancelamentos.

Responsabilidades:
- Construir o conjunto supervisionado de cancelamentos.
- Respeitar a disponibilidade temporal das features.
- Comparar classificadores em janelas temporais expansivas.
- Selecionar o modelo pela Average Precision.
- Selecionar o threshold exclusivamente na validação.
- Diagnosticar a estabilidade do threshold entre janelas.
- Diagnosticar a calibração em cada janela e no holdout.
- Calcular importância de features por permutação nas janelas de validação.
- Diagnosticar a estabilidade da importância e dos rankings entre janelas.
- Permitir perfis baseline e experimental de engenharia de features.
- Avaliar uma única vez no holdout final.
- Registrar métricas e configurações no histórico SQLite.
- Persistir o pipeline final e seus metadados.

Os thresholds ótimos individuais por janela são diagnósticos
exploratórios. Não substituem o threshold global selecionado.

A importância por permutação é calculada somente nas janelas de
validação. Não é utilizada para selecionar o modelo, o threshold
ou para modificar a avaliação final no holdout.

O perfil experimental de cancelamentos adiciona features derivadas
disponíveis em ORDER_CREATED. Seu uso é opcional e o baseline permanece
como padrão.

O módulo não disponibiliza endpoints de inferência e não modifica
o dataset original.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from ai_analyst.ml.artifacts import (
    ArtifactAlreadyExistsError,
    ArtifactNotFoundError,
    ArtifactStore,
)
from ai_analyst.ml.classification import (
    DEFAULT_CLASSIFICATION_MODELS,
    create_classification_model,
    get_classification_model_catalog,
)
from ai_analyst.ml.datasets import DeliveryDataset
from ai_analyst.ml.features import (
    build_delivery_feature_frame,
    get_delivery_feature_definitions,
)
from ai_analyst.ml.history import ExperimentHistoryStore
from ai_analyst.ml.metrics import (
    calculate_calibration_curve,
    calculate_classification_metrics,
    predict_labels_from_probabilities,
)
from ai_analyst.ml.preprocessing import create_preprocessor
from ai_analyst.ml.schemas import (
    ExperimentStatus,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    MLTaskType,
    PredictionMoment,
    validate_feature_availability,
)
from ai_analyst.ml.splitting import (
    TemporalSplit,
    expanding_window_splits,
    temporal_train_test_split,
)
from ai_analyst.ml.targets import build_cancellation_target

__all__ = [
    "ClassificationCalibrationCurve",
    "ClassificationExperimentError",
    "ClassificationExperimentReport",
    "ClassificationFeatureImportance",
    "ClassificationFeatureImportanceStability",
    "ClassificationHoldoutResult",
    "ClassificationModelResult",
    "ClassificationThresholdWindowDiagnostic",
    "ClassificationWindowFeatureImportance",
    "ClassificationWindowResult",
    "run_cancellation_classification_experiment",
]


# ---------------------------------------------------------------------------
# Configuração metodológica
# ---------------------------------------------------------------------------


TIME_COLUMN = "__ml_split_timestamp__"
TARGET_COLUMN = "is_canceled"

EXCLUDED_FEATURES = frozenset(
    {
        # A disponibilidade histórica desta variável ainda não foi
        # comprovada, apesar de constar como operacional no catálogo.
        "restaurant_avg_rating",
    }
)

DEFAULT_VALIDATION_WINDOWS = (
    ("2025-09-01", "2025-09-30"),
    ("2025-10-01", "2025-10-31"),
)

DEFAULT_HOLDOUT_START = "2025-11-01"
DEFAULT_HOLDOUT_END = "2025-12-31"

# Perfis de features registrados no histórico e nos metadados dos artefatos.
BASELINE_FEATURE_PROFILE = "baseline"
CANCELLATION_FEATURE_PROFILE = "cancellation_engineered"

# A grade anterior começava em 0.05. Como o melhor threshold observado
# atingiu esse limite, ampliamos a busca para cobrir todo o intervalo
# [0, 1], com resolução de 0.001.
#
# Esta grade continua sendo aplicada exclusivamente às previsões de
# validação. O holdout não participa da seleção.
DEFAULT_THRESHOLD_CANDIDATES = tuple(
    float(value)
    for value in np.round(
        np.arange(0.0, 1.0001, 0.001),
        3,
    )
)

DEFAULT_CALIBRATION_N_BINS = 10
CALIBRATION_BINNING_STRATEGY = "uniform"

THRESHOLD_SELECTION_STRATEGY = "global_validation_oof_f1"
THRESHOLD_WINDOW_DIAGNOSTIC_STRATEGY = "per_window_best_f1_exploratory"

THRESHOLD_TIE_BREAK_STRATEGY = "closest_to_0.5_then_lower"

DEFAULT_PERMUTATION_IMPORTANCE_REPEATS = 10
PERMUTATION_IMPORTANCE_METHOD = "permutation"
PERMUTATION_IMPORTANCE_SCORING = "average_precision"

EXPERIMENT_CODE_VERSION = "0.1.0"

# Fallback de compatibilidade para manifestos v1 que não registram
# generator_version nos metadados do DatasetMetadata.
GENERATOR_VERSION = "synthetic-delivery-v1"

_EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


# ---------------------------------------------------------------------------
# Exceções
# ---------------------------------------------------------------------------


class ClassificationExperimentError(RuntimeError):
    """Erro durante a preparação ou execução de um experimento de classificação."""


# ---------------------------------------------------------------------------
# Utilitários de imutabilidade e representação
# ---------------------------------------------------------------------------


def _immutable_metrics(
    metrics: Mapping[str, float | int | None],
) -> Mapping[str, float | int | None]:
    """Retorna uma cópia imutável das métricas."""

    if not isinstance(metrics, Mapping):
        raise TypeError("'metrics' deve ser um mapeamento.")

    normalized: dict[str, float | int | None] = {}

    for name, value in metrics.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Os nomes das métricas devem ser textos não vazios.")

        if value is None:
            normalized[name] = None
            continue

        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"A métrica '{name}' não pode ser booleana.")

        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"A métrica '{name}' deve ser numérica.")

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            raise ValueError(f"A métrica '{name}' deve possuir valor finito.")

        if isinstance(value, (int, np.integer)):
            normalized[name] = int(value)
        else:
            normalized[name] = numeric_value

    return MappingProxyType(normalized)


def _format_timestamp(value: Any) -> str:
    """Representa timestamps sem perder sua informação temporal."""

    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):
        raise ValueError("Os timestamps do experimento não podem ser nulos.")

    return timestamp.isoformat(timespec="seconds")


def _normalize_day(value: Any, field_name: str) -> str:
    """Valida e normaliza uma fronteira de data civil."""

    if isinstance(value, bool):
        raise ValueError(f"'{field_name}' deve representar uma data válida.")

    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"'{field_name}' deve representar uma data válida.") from exc

    if pd.isna(timestamp):
        raise ValueError(f"'{field_name}' deve representar uma data válida.")

    if timestamp.tzinfo is not None:
        raise ValueError(f"'{field_name}' não pode possuir fuso horário.")

    if timestamp != timestamp.normalize():
        raise ValueError(f"'{field_name}' deve representar um dia civil.")

    return timestamp.strftime("%Y-%m-%d")


def _validate_experiment_id(experiment_id: str) -> str:
    """Valida um identificador seguro para histórico e artefatos."""

    if not isinstance(experiment_id, str):
        raise ValueError("'experiment_id' deve ser um texto.")

    normalized = experiment_id.strip()

    if _EXPERIMENT_ID_PATTERN.fullmatch(normalized) is None:
        raise ValueError(
            "'experiment_id' deve conter de 1 a 128 caracteres "
            "alfanuméricos, pontos, hífens ou underscores, "
            "começando por um caractere alfanumérico."
        )

    return normalized


def _validate_random_seed(random_seed: int) -> int:
    """Valida a seed reproduzível aceita pelos estimadores."""

    if (
        isinstance(random_seed, bool)
        or not isinstance(random_seed, (int, np.integer))
        or not 0 <= random_seed < 2**32
    ):
        raise ValueError("'random_seed' deve ser um inteiro entre 0 e 2**32 - 1.")

    return int(random_seed)


def _validate_n_jobs(n_jobs: int) -> int:
    """Valida a configuração de paralelismo."""

    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
        raise TypeError("'n_jobs' deve ser um inteiro.")

    if n_jobs == 0:
        raise ValueError("'n_jobs' não pode ser zero.")

    return n_jobs


def _validate_calibration_n_bins(n_bins: int) -> int:
    """Valida a quantidade de faixas do diagnóstico de calibração."""

    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(
        n_bins,
        (int, np.integer),
    ):
        raise TypeError("'calibration_n_bins' deve ser um inteiro.")

    normalized = int(n_bins)

    if normalized < 1:
        raise ValueError("'calibration_n_bins' deve ser maior ou igual a 1.")

    return normalized


def _validate_permutation_repeats(repeats: int) -> int:
    """Valida a quantidade de repetições da importância por permutação."""

    if isinstance(repeats, (bool, np.bool_)) or not isinstance(
        repeats,
        (int, np.integer),
    ):
        raise TypeError("'permutation_repeats' deve ser um inteiro.")

    normalized = int(repeats)

    if normalized < 1:
        raise ValueError("'permutation_repeats' deve ser maior ou igual a 1.")

    return normalized


def _validate_threshold_candidates(
    candidates: Sequence[float],
) -> tuple[float, ...]:
    """Valida os thresholds que podem ser escolhidos na validação."""

    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise ValueError("'threshold_candidates' deve ser uma sequência de números.")

    if not candidates:
        raise ValueError("'threshold_candidates' não pode estar vazio.")

    normalized: list[float] = []

    for candidate in candidates:
        if isinstance(candidate, (bool, np.bool_)):
            raise ValueError("Os candidatos de threshold não podem ser booleanos.")

        if not isinstance(candidate, (int, float, np.integer, np.floating)):
            raise ValueError("Os candidatos de threshold devem ser numéricos.")

        threshold = float(candidate)

        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "Cada candidato de threshold deve ser finito e estar entre 0 e 1."
            )

        normalized.append(threshold)

    if len(normalized) != len(set(normalized)):
        raise ValueError("Os candidatos de threshold não podem possuir duplicatas.")

    return tuple(sorted(normalized))


def _normalize_windows(
    validation_windows: Sequence[tuple[Any, Any]],
    holdout_start: Any,
    holdout_end: Any,
) -> tuple[tuple[tuple[str, str], ...], str, str]:
    """Valida as janelas de validação e a separação do holdout."""

    if (
        isinstance(validation_windows, (str, bytes))
        or not isinstance(validation_windows, Sequence)
        or not validation_windows
    ):
        raise ValueError("'validation_windows' deve conter pelo menos uma janela.")

    windows: list[tuple[str, str]] = []

    for index, window in enumerate(validation_windows):
        if (
            isinstance(window, (str, bytes))
            or not isinstance(window, Sequence)
            or len(window) != 2
        ):
            raise ValueError(f"A janela de validação {index} deve conter início e fim.")

        start = _normalize_day(window[0], f"validation_windows[{index}].start")
        end = _normalize_day(window[1], f"validation_windows[{index}].end")

        if start > end:
            raise ValueError(
                f"A janela de validação {index} possui intervalo invertido."
            )

        windows.append((start, end))

    for previous, current in zip(windows, windows[1:]):
        previous_end = pd.Timestamp(previous[1])
        current_start = pd.Timestamp(current[0])

        if current_start <= previous_end:
            raise ValueError(
                "As janelas de validação devem ser cronológicas e não sobrepostas."
            )

    normalized_holdout_start = _normalize_day(
        holdout_start,
        "holdout_start",
    )

    normalized_holdout_end = _normalize_day(
        holdout_end,
        "holdout_end",
    )

    if normalized_holdout_start > normalized_holdout_end:
        raise ValueError("O intervalo do holdout está invertido.")

    if pd.Timestamp(windows[-1][1]) >= pd.Timestamp(normalized_holdout_start):
        raise ValueError(
            "O holdout deve começar depois do término de todas as janelas de validação."
        )

    return (
        tuple(windows),
        normalized_holdout_start,
        normalized_holdout_end,
    )


def _validate_model_names(
    model_names: Sequence[str],
) -> tuple[str, ...]:
    """Valida nomes, duplicações e suporte a probabilidades."""

    if isinstance(model_names, (str, bytes)) or not isinstance(
        model_names,
        Sequence,
    ):
        raise TypeError("'model_names' deve ser uma sequência de nomes.")

    if not model_names:
        raise ValueError("'model_names' deve possuir pelo menos um modelo.")

    normalized: list[str] = []

    for name in model_names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Todos os nomes dos modelos devem ser textos não vazios.")

        normalized.append(name.strip())

    if len(normalized) != len(set(normalized)):
        raise ValueError("Os nomes dos modelos não podem possuir modelos duplicados.")

    available_names = {
        specification.name for specification in get_classification_model_catalog()
    }

    unknown_names = set(normalized) - available_names

    if unknown_names:
        raise ValueError(
            f"Modelo(s) desconhecido(s): {', '.join(sorted(unknown_names))}."
        )

    # O SVC é intencionalmente construído sem probability=True.
    # Sua decision_function não substitui probabilidades calibradas
    # exigidas pelo protocolo de avaliação deste executor.
    unsupported_models = {"svc"}.intersection(normalized)

    if unsupported_models:
        raise ValueError(
            "O executor exige estimadores com predict_proba. "
            f"Modelos incompatíveis: {', '.join(sorted(unsupported_models))}."
        )

    return tuple(normalized)


def _validate_model_parameters(
    model_params: Mapping[str, Mapping[str, Any]] | None,
    model_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Valida e copia as sobrescritas de parâmetros por modelo."""

    if model_params is None:
        return {}

    if not isinstance(model_params, Mapping):
        raise TypeError("'model_params' deve ser um mapeamento.")

    normalized: dict[str, dict[str, Any]] = {}

    unknown_models = set(model_params) - set(model_names)

    if unknown_models:
        raise ValueError(
            "Existem parâmetros para modelos que não serão executados: "
            + ", ".join(sorted(map(str, unknown_models)))
        )

    for model_name, parameters in model_params.items():
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("As chaves de 'model_params' devem ser nomes válidos.")

        if not isinstance(parameters, Mapping):
            raise TypeError(f"Os parâmetros de '{model_name}' devem ser um mapeamento.")

        normalized[model_name] = dict(parameters)

    return normalized


# ---------------------------------------------------------------------------
# Resultados imutáveis
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClassificationCalibrationCurve:
    """Curva de calibração imutável de uma partição."""

    bin_lower_bounds: tuple[float, ...]
    bin_upper_bounds: tuple[float, ...]
    mean_predicted_probability: tuple[float | None, ...]
    observed_positive_rate: tuple[float | None, ...]
    sample_count: tuple[int, ...]

    def __post_init__(self) -> None:
        lower_bounds = tuple(float(value) for value in self.bin_lower_bounds)
        upper_bounds = tuple(float(value) for value in self.bin_upper_bounds)

        mean_probabilities = tuple(self.mean_predicted_probability)
        observed_rates = tuple(self.observed_positive_rate)

        counts: list[int] = []

        for value in self.sample_count:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value,
                (int, np.integer),
            ):
                raise TypeError("As contagens das faixas devem ser inteiros.")

            normalized_count = int(value)

            if normalized_count < 0:
                raise ValueError("As contagens das faixas não podem ser negativas.")

            counts.append(normalized_count)

        normalized_counts = tuple(counts)

        lengths = {
            len(lower_bounds),
            len(upper_bounds),
            len(mean_probabilities),
            len(observed_rates),
            len(normalized_counts),
        }

        if len(lengths) != 1 or not lower_bounds:
            raise ValueError(
                "Todos os vetores da curva de calibração devem possuir "
                "o mesmo tamanho não vazio."
            )

        normalized_means: list[float | None] = []
        normalized_observed: list[float | None] = []

        for index, (lower, upper, mean_probability, observed_rate, count) in enumerate(
            zip(
                lower_bounds,
                upper_bounds,
                mean_probabilities,
                observed_rates,
                normalized_counts,
                strict=True,
            )
        ):
            if not math.isfinite(lower) or not math.isfinite(upper):
                raise ValueError("Os limites das faixas devem ser finitos.")

            if not 0.0 <= lower < upper <= 1.0:
                raise ValueError(
                    f"Os limites da faixa {index} devem estar no intervalo [0, 1]."
                )

            if count == 0:
                if mean_probability is not None or observed_rate is not None:
                    raise ValueError(
                        "Faixas vazias devem possuir médias e frequências None."
                    )

                normalized_means.append(None)
                normalized_observed.append(None)
                continue

            if mean_probability is None or observed_rate is None:
                raise ValueError(
                    "Faixas não vazias devem possuir médias e frequências."
                )

            if isinstance(mean_probability, (bool, np.bool_)) or isinstance(
                observed_rate,
                (bool, np.bool_),
            ):
                raise TypeError("As probabilidades da curva não podem ser booleanas.")

            normalized_mean = float(mean_probability)
            normalized_rate = float(observed_rate)

            if not math.isfinite(normalized_mean) or not 0.0 <= normalized_mean <= 1.0:
                raise ValueError(
                    "As probabilidades médias devem ser finitas e estar em [0, 1]."
                )

            if not math.isfinite(normalized_rate) or not 0.0 <= normalized_rate <= 1.0:
                raise ValueError(
                    "As frequências observadas devem ser finitas e estar em [0, 1]."
                )

            normalized_means.append(normalized_mean)
            normalized_observed.append(normalized_rate)

        object.__setattr__(self, "bin_lower_bounds", lower_bounds)
        object.__setattr__(self, "bin_upper_bounds", upper_bounds)
        object.__setattr__(
            self,
            "mean_predicted_probability",
            tuple(normalized_means),
        )
        object.__setattr__(
            self,
            "observed_positive_rate",
            tuple(normalized_observed),
        )
        object.__setattr__(self, "sample_count", normalized_counts)


@dataclass(frozen=True, slots=True)
class ClassificationThresholdWindowDiagnostic:
    """Diagnóstico de threshold aplicado a uma janela de validação.

    selected_threshold_metrics descreve o desempenho do threshold global
    escolhido com todas as previsões de validação.

    window_optimal_threshold e window_optimal_metrics descrevem o melhor
    threshold encontrado isoladamente naquela janela. São diagnósticos
    exploratórios e não substituem o threshold global do experimento.
    """

    test_start: str
    test_end: str
    sample_count: int
    actual_positive_rate: float
    selected_threshold: float
    selected_threshold_metrics: Mapping[str, float | int | None]
    window_optimal_threshold: float
    window_optimal_metrics: Mapping[str, float | int | None]

    def __post_init__(self) -> None:
        if self.sample_count <= 0:
            raise ValueError("'sample_count' deve ser positivo.")

        actual_rate = float(self.actual_positive_rate)

        if not math.isfinite(actual_rate) or not 0.0 <= actual_rate <= 1.0:
            raise ValueError("'actual_positive_rate' deve estar em [0, 1].")

        for name, threshold in (
            ("selected_threshold", self.selected_threshold),
            ("window_optimal_threshold", self.window_optimal_threshold),
        ):
            if isinstance(threshold, (bool, np.bool_)):
                raise TypeError(f"'{name}' não pode ser booleano.")

            normalized_threshold = float(threshold)

            if (
                not math.isfinite(normalized_threshold)
                or not 0.0 <= normalized_threshold <= 1.0
            ):
                raise ValueError(f"'{name}' deve ser finito e estar em [0, 1].")

            object.__setattr__(self, name, normalized_threshold)

        object.__setattr__(self, "actual_positive_rate", actual_rate)
        object.__setattr__(
            self,
            "selected_threshold_metrics",
            _immutable_metrics(self.selected_threshold_metrics),
        )
        object.__setattr__(
            self,
            "window_optimal_metrics",
            _immutable_metrics(self.window_optimal_metrics),
        )


@dataclass(frozen=True, slots=True)
class ClassificationFeatureImportance:
    """Importância de uma feature calculada por permutação."""

    feature_name: str
    mean_importance: float
    std_importance: float
    repeat_importances: tuple[float, ...]
    rank: int

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("'feature_name' deve ser um texto não vazio.")

        if isinstance(self.rank, (bool, np.bool_)) or not isinstance(
            self.rank,
            (int, np.integer),
        ):
            raise TypeError("'rank' deve ser um inteiro.")

        normalized_rank = int(self.rank)

        if normalized_rank < 1:
            raise ValueError("'rank' deve ser maior ou igual a 1.")

        normalized_mean = float(self.mean_importance)
        normalized_std = float(self.std_importance)

        if not math.isfinite(normalized_mean):
            raise ValueError("'mean_importance' deve ser finita.")

        if not math.isfinite(normalized_std) or normalized_std < 0.0:
            raise ValueError("'std_importance' deve ser finita e não negativa.")

        repeats = tuple(float(value) for value in self.repeat_importances)

        if not repeats:
            raise ValueError("'repeat_importances' não pode estar vazio.")

        if not all(math.isfinite(value) for value in repeats):
            raise ValueError("As importâncias das repetições devem ser finitas.")

        expected_mean = float(np.mean(repeats))
        expected_std = float(np.std(repeats))

        if not math.isclose(
            normalized_mean,
            expected_mean,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "'mean_importance' não corresponde à média das repetições."
            )

        if not math.isclose(
            normalized_std,
            expected_std,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "'std_importance' não corresponde ao desvio das repetições."
            )

        object.__setattr__(self, "feature_name", self.feature_name.strip())
        object.__setattr__(self, "mean_importance", normalized_mean)
        object.__setattr__(self, "std_importance", normalized_std)
        object.__setattr__(self, "repeat_importances", repeats)
        object.__setattr__(self, "rank", normalized_rank)


@dataclass(frozen=True, slots=True)
class ClassificationWindowFeatureImportance:
    """Importância por permutação calculada em uma janela de validação."""

    test_start: str
    test_end: str
    sample_count: int
    baseline_score: float
    features: tuple[ClassificationFeatureImportance, ...]

    def __post_init__(self) -> None:
        if isinstance(self.sample_count, (bool, np.bool_)) or not isinstance(
            self.sample_count,
            (int, np.integer),
        ):
            raise TypeError("'sample_count' deve ser um inteiro.")

        normalized_count = int(self.sample_count)

        if normalized_count <= 0:
            raise ValueError("'sample_count' deve ser positivo.")

        baseline_score = float(self.baseline_score)

        if not math.isfinite(baseline_score):
            raise ValueError("'baseline_score' deve ser finito.")

        normalized_features = tuple(self.features)

        if not normalized_features:
            raise ValueError("'features' não pode estar vazio.")

        if any(
            not isinstance(item, ClassificationFeatureImportance)
            for item in normalized_features
        ):
            raise TypeError(
                "Todos os elementos de 'features' devem ser "
                "ClassificationFeatureImportance."
            )

        feature_names = [item.feature_name for item in normalized_features]

        if len(feature_names) != len(set(feature_names)):
            raise ValueError("'features' não pode conter nomes duplicados.")

        observed_ranks = sorted(item.rank for item in normalized_features)

        if observed_ranks != list(range(1, len(normalized_features) + 1)):
            raise ValueError("'features' deve possuir rankings completos e únicos.")

        object.__setattr__(self, "sample_count", normalized_count)
        object.__setattr__(self, "baseline_score", baseline_score)
        object.__setattr__(self, "features", normalized_features)


@dataclass(frozen=True, slots=True)
class ClassificationFeatureImportanceStability:
    """Resumo da estabilidade de importância e ranking entre janelas."""

    feature_name: str
    mean_importance: float
    std_importance: float
    min_importance: float
    max_importance: float
    importance_range: float
    mean_rank: float
    rank_std: float
    rank_range: float
    positive_windows: int
    window_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ValueError("'feature_name' deve ser um texto não vazio.")

        numeric_names = (
            "mean_importance",
            "std_importance",
            "min_importance",
            "max_importance",
            "importance_range",
            "mean_rank",
            "rank_std",
            "rank_range",
        )

        for name in numeric_names:
            value = float(getattr(self, name))

            if not math.isfinite(value):
                raise ValueError(f"'{name}' deve ser finito.")

            object.__setattr__(self, name, value)

        if self.std_importance < 0.0:
            raise ValueError("'std_importance' não pode ser negativa.")

        if self.importance_range < 0.0:
            raise ValueError("'importance_range' não pode ser negativa.")

        if self.rank_std < 0.0 or self.rank_range < 0.0:
            raise ValueError(
                "As medidas de dispersão do ranking não podem ser negativas."
            )

        for name, value in (
            ("positive_windows", self.positive_windows),
            ("window_count", self.window_count),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value,
                (int, np.integer),
            ):
                raise TypeError(f"'{name}' deve ser um inteiro.")

            object.__setattr__(self, name, int(value))

        if self.window_count <= 0:
            raise ValueError("'window_count' deve ser positivo.")

        if not 0 <= self.positive_windows <= self.window_count:
            raise ValueError(
                "'positive_windows' deve estar entre zero e 'window_count'."
            )

        object.__setattr__(self, "feature_name", self.feature_name.strip())


@dataclass(frozen=True, slots=True)
class ClassificationWindowResult:
    """Resultado de uma janela de validação temporal."""

    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_count: int
    test_count: int
    train_positive_count: int
    test_positive_count: int
    train_prevalence: float
    test_prevalence: float
    metrics: Mapping[str, float | int | None]
    calibration_curve: ClassificationCalibrationCurve

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _immutable_metrics(self.metrics))

        if not isinstance(self.calibration_curve, ClassificationCalibrationCurve):
            raise TypeError(
                "'calibration_curve' deve ser uma ClassificationCalibrationCurve."
            )


@dataclass(frozen=True, slots=True)
class ClassificationModelResult:
    """Resultado consolidado de um classificador nas janelas de validação."""

    model_name: str
    windows: tuple[ClassificationWindowResult, ...]
    mean_average_precision: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "windows", tuple(self.windows))

        if not math.isfinite(float(self.mean_average_precision)):
            raise ValueError("'mean_average_precision' deve ser finita.")


@dataclass(frozen=True, slots=True)
class ClassificationHoldoutResult:
    """Resultado da avaliação final no período intocado."""

    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_count: int
    test_count: int
    train_positive_count: int
    test_positive_count: int
    train_prevalence: float
    test_prevalence: float
    metrics: Mapping[str, float | int | None]
    calibration_curve: ClassificationCalibrationCurve

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _immutable_metrics(self.metrics))

        if not isinstance(self.calibration_curve, ClassificationCalibrationCurve):
            raise TypeError(
                "'calibration_curve' deve ser uma ClassificationCalibrationCurve."
            )


@dataclass(frozen=True, slots=True)
class ClassificationExperimentReport:
    """Relatório final e imutável do experimento de classificação."""

    experiment_id: str
    dataset_fingerprint: str
    feature_names: tuple[str, ...]
    model_results: tuple[ClassificationModelResult, ...]
    selected_model: str
    selected_threshold: float
    threshold_metric: str
    calibration_n_bins: int
    calibration_binning_strategy: str
    validation_metrics: Mapping[str, float | int | None]
    validation_calibration_curve: ClassificationCalibrationCurve
    threshold_window_diagnostics: tuple[
        ClassificationThresholdWindowDiagnostic,
        ...,
    ]
    threshold_stability_metrics: Mapping[str, float | int | None]
    feature_importance_method: str
    feature_importance_scoring: str
    feature_importance_repeats: int
    feature_importance_random_seed: int
    feature_importance_by_window: tuple[ClassificationWindowFeatureImportance, ...]
    feature_importance_stability: tuple[ClassificationFeatureImportanceStability, ...]
    holdout: ClassificationHoldoutResult
    artifact_path: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_names", tuple(self.feature_names))
        object.__setattr__(self, "model_results", tuple(self.model_results))
        object.__setattr__(
            self,
            "validation_metrics",
            _immutable_metrics(self.validation_metrics),
        )
        object.__setattr__(
            self,
            "threshold_window_diagnostics",
            tuple(self.threshold_window_diagnostics),
        )
        object.__setattr__(
            self,
            "threshold_stability_metrics",
            _immutable_metrics(self.threshold_stability_metrics),
        )
        object.__setattr__(
            self,
            "feature_importance_by_window",
            tuple(self.feature_importance_by_window),
        )
        object.__setattr__(
            self,
            "feature_importance_stability",
            tuple(self.feature_importance_stability),
        )

        if not isinstance(
            self.validation_calibration_curve,
            ClassificationCalibrationCurve,
        ):
            raise TypeError(
                "'validation_calibration_curve' deve ser uma "
                "ClassificationCalibrationCurve."
            )

        if not self.threshold_window_diagnostics:
            raise ValueError("'threshold_window_diagnostics' não pode estar vazio.")

        if any(
            not isinstance(item, ClassificationThresholdWindowDiagnostic)
            for item in self.threshold_window_diagnostics
        ):
            raise TypeError(
                "Os diagnósticos temporais devem ser "
                "ClassificationThresholdWindowDiagnostic."
            )

        if self.feature_importance_method != PERMUTATION_IMPORTANCE_METHOD:
            raise ValueError("'feature_importance_method' inválido.")

        if self.feature_importance_scoring != PERMUTATION_IMPORTANCE_SCORING:
            raise ValueError("'feature_importance_scoring' inválido.")

        normalized_repeats = _validate_permutation_repeats(
            self.feature_importance_repeats
        )
        normalized_seed = _validate_random_seed(self.feature_importance_random_seed)

        object.__setattr__(
            self,
            "feature_importance_repeats",
            normalized_repeats,
        )
        object.__setattr__(
            self,
            "feature_importance_random_seed",
            normalized_seed,
        )

        if not self.feature_importance_by_window:
            raise ValueError("'feature_importance_by_window' não pode estar vazio.")

        if not self.feature_importance_stability:
            raise ValueError("'feature_importance_stability' não pode estar vazio.")

        if any(
            not isinstance(item, ClassificationWindowFeatureImportance)
            for item in self.feature_importance_by_window
        ):
            raise TypeError(
                "As importâncias por janela devem ser "
                "ClassificationWindowFeatureImportance."
            )

        if any(
            not isinstance(item, ClassificationFeatureImportanceStability)
            for item in self.feature_importance_stability
        ):
            raise TypeError(
                "Os resumos de estabilidade devem ser "
                "ClassificationFeatureImportanceStability."
            )

        expected_features = set(self.feature_names)

        for window in self.feature_importance_by_window:
            observed_features = {item.feature_name for item in window.features}

            if observed_features != expected_features:
                raise ValueError(
                    "As features das janelas de importância devem corresponder "
                    "às features do relatório."
                )

        stability_features = {
            item.feature_name for item in self.feature_importance_stability
        }

        if stability_features != expected_features:
            raise ValueError(
                "As features de estabilidade devem corresponder "
                "às features do relatório."
            )


# ---------------------------------------------------------------------------
# Preparação supervisionada
# ---------------------------------------------------------------------------


def _build_supervised_dataset(
    dataset: DeliveryDataset,
    *,
    include_cancellation_features: bool = False,
) -> tuple[pd.DataFrame, tuple[str, ...], tuple[FeatureDefinition, ...]]:
    """Constrói X, y e metadados temporais sem utilizar features futuras.

    O perfil baseline permanece como padrão.

    Quando include_cancellation_features=True, acrescenta as cinco
    features derivadas do perfil experimental de cancelamentos.

    EXCLUDED_FEATURES continua sendo aplicado aos dois perfis. Assim,
    features cuja disponibilidade histórica não foi comprovada não
    entram na matriz preditora.
    """

    if not isinstance(dataset, DeliveryDataset):
        raise TypeError("'dataset' deve ser um DeliveryDataset.")

    if not isinstance(include_cancellation_features, bool):
        raise TypeError("'include_cancellation_features' deve ser booleano.")

    orders = dataset.orders
    restaurants = dataset.restaurants
    customers = dataset.customers

    prediction_moment = PredictionMoment.ORDER_CREATED

    definitions = get_delivery_feature_definitions(
        prediction_moment,
        allow_retrospective_features=False,
        include_cancellation_features=include_cancellation_features,
    )

    selected_definitions = tuple(
        definition
        for definition in definitions
        if definition.name not in EXCLUDED_FEATURES
    )

    if not selected_definitions:
        raise ClassificationExperimentError(
            "O catálogo não disponibilizou features para ORDER_CREATED."
        )

    validate_feature_availability(
        selected_definitions,
        prediction_moment,
        allow_retrospective_features=False,
    )

    feature_names = tuple(definition.name for definition in selected_definitions)

    features = build_delivery_feature_frame(
        orders,
        restaurants,
        customers,
        prediction_moment=prediction_moment,
        allow_retrospective_features=False,
        include_cancellation_features=include_cancellation_features,
    )

    missing_features = set(feature_names) - set(features.columns)

    if missing_features:
        raise ClassificationExperimentError(
            "A matriz de features não contém todas as colunas declaradas: "
            + ", ".join(sorted(missing_features))
        )

    if features.index.has_duplicates:
        raise ClassificationExperimentError(
            "A matriz de features contém order_id duplicados."
        )

    target = build_cancellation_target(orders)

    if not features.index.equals(target.index):
        raise ClassificationExperimentError(
            "As features e o target possuem índices ou ordenação incompatíveis."
        )

    order_timestamps = (
        orders.set_index("order_id").loc[features.index, "order_ts"].rename(TIME_COLUMN)
    )

    timestamps = pd.Series(
        order_timestamps.to_numpy(copy=True),
        index=features.index.copy(),
        name=TIME_COLUMN,
    )

    selected_features = features.loc[:, list(feature_names)].copy()

    supervised = pd.concat(
        [
            timestamps,
            selected_features,
            target,
        ],
        axis=1,
    )

    if supervised.isna().all(axis=1).any():
        raise ClassificationExperimentError(
            "O conjunto supervisionado contém linhas sem informações."
        )

    if not supervised.index.is_unique:
        raise ClassificationExperimentError(
            "O conjunto supervisionado possui order_id duplicados."
        )

    return supervised, feature_names, selected_definitions


# ---------------------------------------------------------------------------
# Validação das partições
# ---------------------------------------------------------------------------


def _validate_binary_partition(
    target: pd.Series,
    *,
    partition_name: str,
) -> tuple[int, int, float]:
    """Exige as duas classes e retorna sua distribuição."""

    values = target.to_numpy()

    unique_values = set(np.unique(values).tolist())

    if unique_values != {0, 1}:
        raise ClassificationExperimentError(
            f"A partição '{partition_name}' precisa conter as classes 0 e 1. "
            f"Classes encontradas: {sorted(unique_values)}."
        )

    positive_count = int(np.count_nonzero(values == 1))
    negative_count = int(np.count_nonzero(values == 0))

    if positive_count == 0 or negative_count == 0:
        raise ClassificationExperimentError(
            f"A partição '{partition_name}' não possui as duas classes."
        )

    prevalence = positive_count / len(values)

    return positive_count, negative_count, prevalence


def _extract_features_and_target(
    dataframe: pd.DataFrame,
    feature_names: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa preditores e target sem utilizar metadados temporais."""

    X = dataframe.loc[:, list(feature_names)].copy()
    y = dataframe[TARGET_COLUMN].copy()

    if not X.index.equals(y.index):
        raise ClassificationExperimentError("Os índices de X e y ficaram desalinhados.")

    return X, y


def _build_pipeline(
    model_name: str,
    X_train: pd.DataFrame,
    *,
    random_seed: int,
    n_jobs: int,
    model_params: Mapping[str, Any] | None,
) -> Pipeline:
    """Cria um pipeline independente e ajustável para uma partição."""

    preprocessor = create_preprocessor(
        X_train,
        scale_numeric=True,
    )

    estimator = create_classification_model(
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


def _positive_class_probabilities(
    model: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:
    """Extrai probabilidades finitas da classe positiva."""

    if not hasattr(model, "predict_proba"):
        raise ClassificationExperimentError(
            "O classificador selecionado não implementa predict_proba."
        )

    probabilities = np.asarray(model.predict_proba(X), dtype=np.float64)
    classes = np.asarray(model.classes_)

    positive_indices = np.flatnonzero(classes == 1)

    if positive_indices.size != 1:
        raise ClassificationExperimentError(
            "Não foi possível identificar a probabilidade da classe positiva."
        )

    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ClassificationExperimentError(
            "O estimador retornou uma matriz de probabilidades incompatível."
        )

    positive_probabilities = probabilities[:, int(positive_indices[0])]

    if not np.isfinite(positive_probabilities).all():
        raise ClassificationExperimentError(
            "O classificador retornou probabilidades não finitas."
        )

    if (positive_probabilities < 0.0).any() or (positive_probabilities > 1.0).any():
        raise ClassificationExperimentError(
            "O classificador retornou probabilidades fora do intervalo [0, 1]."
        )

    return positive_probabilities


def _calculate_metrics(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
    calibration_n_bins: int,
) -> dict[str, float | int | None]:
    """Calcula métricas de classificação a partir das probabilidades."""

    predictions = predict_labels_from_probabilities(
        probabilities,
        threshold=threshold,
        positive_label=1,
        negative_label=0,
    )

    return calculate_classification_metrics(
        y_true,
        predictions,
        y_probability=probabilities,
        positive_label=1,
        negative_label=0,
        calibration_n_bins=calibration_n_bins,
    )


def _calculate_threshold_operating_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> dict[str, float | int | None]:
    """Calcula métricas de operação para um threshold em uma partição."""

    predictions = predict_labels_from_probabilities(
        probabilities,
        threshold=threshold,
        positive_label=1,
        negative_label=0,
    )

    metrics = calculate_classification_metrics(
        y_true,
        predictions,
        positive_label=1,
        negative_label=0,
    )

    predicted_positive_count = int(np.count_nonzero(predictions == 1))

    return {
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "f1": metrics["f1"],
        "predicted_positive_count": predicted_positive_count,
        "predicted_positive_rate": predicted_positive_count / len(predictions),
    }


def _build_calibration_curve(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    *,
    calibration_n_bins: int,
) -> ClassificationCalibrationCurve:
    """Constrói uma curva de calibração imutável."""

    curve = calculate_calibration_curve(
        y_true,
        probabilities,
        n_bins=calibration_n_bins,
        positive_label=1,
        negative_label=0,
    )

    return ClassificationCalibrationCurve(
        bin_lower_bounds=curve["bin_lower_bounds"],
        bin_upper_bounds=curve["bin_upper_bounds"],
        mean_predicted_probability=curve["mean_predicted_probability"],
        observed_positive_rate=curve["observed_positive_rate"],
        sample_count=curve["sample_count"],
    )


# ---------------------------------------------------------------------------
# Treinamento e avaliação temporal
# ---------------------------------------------------------------------------


def _evaluate_model_on_validation(
    model_name: str,
    splits: tuple[TemporalSplit, ...],
    windows: tuple[tuple[str, str], ...],
    feature_names: tuple[str, ...],
    *,
    random_seed: int,
    n_jobs: int,
    model_params: Mapping[str, Any] | None,
    calibration_n_bins: int,
) -> tuple[
    ClassificationModelResult,
    np.ndarray,
    np.ndarray,
    tuple[Pipeline, ...],
]:
    """Avalia um modelo em todas as janelas expansivas.

    Os pipelines já ajustados são retornados para permitir que a importância
    por permutação seja calculada posteriormente apenas para o modelo
    selecionado, sem retreinar os modelos das janelas.
    """

    window_results: list[ClassificationWindowResult] = []
    validation_targets: list[np.ndarray] = []
    validation_probabilities: list[np.ndarray] = []
    average_precision_scores: list[float] = []
    fitted_pipelines: list[Pipeline] = []

    for split, requested_window in zip(splits, windows, strict=True):
        X_train, y_train = _extract_features_and_target(
            split.train,
            feature_names,
        )

        X_test, y_test = _extract_features_and_target(
            split.test,
            feature_names,
        )

        train_positive_count, _, train_prevalence = _validate_binary_partition(
            y_train,
            partition_name=f"{model_name} / treino",
        )

        test_positive_count, _, test_prevalence = _validate_binary_partition(
            y_test,
            partition_name=f"{model_name} / validação",
        )

        pipeline = _build_pipeline(
            model_name,
            X_train,
            random_seed=random_seed,
            n_jobs=n_jobs,
            model_params=model_params,
        )

        pipeline.fit(X_train, y_train)

        probabilities = _positive_class_probabilities(
            pipeline,
            X_test,
        )

        metrics = _calculate_metrics(
            y_test,
            probabilities,
            threshold=0.5,
            calibration_n_bins=calibration_n_bins,
        )

        calibration_curve = _build_calibration_curve(
            y_test,
            probabilities,
            calibration_n_bins=calibration_n_bins,
        )

        average_precision = metrics.get("average_precision")

        if average_precision is None:
            raise ClassificationExperimentError(
                "Average Precision não pôde ser calculada para "
                f"'{model_name}' na janela {requested_window}."
            )

        average_precision_scores.append(float(average_precision))

        validation_targets.append(y_test.to_numpy(copy=True))
        validation_probabilities.append(probabilities.copy())
        fitted_pipelines.append(pipeline)

        window_results.append(
            ClassificationWindowResult(
                train_start=_format_timestamp(split.train_start),
                train_end=_format_timestamp(split.train_end),
                test_start=requested_window[0],
                test_end=requested_window[1],
                train_count=len(y_train),
                test_count=len(y_test),
                train_positive_count=train_positive_count,
                test_positive_count=test_positive_count,
                train_prevalence=train_prevalence,
                test_prevalence=test_prevalence,
                metrics=metrics,
                calibration_curve=calibration_curve,
            )
        )

    if not average_precision_scores:
        raise ClassificationExperimentError(
            f"Nenhuma janela válida foi avaliada para '{model_name}'."
        )

    mean_average_precision = float(np.mean(average_precision_scores))

    if not math.isfinite(mean_average_precision):
        raise ClassificationExperimentError(
            f"A Average Precision média de '{model_name}' não é finita."
        )

    model_result = ClassificationModelResult(
        model_name=model_name,
        windows=tuple(window_results),
        mean_average_precision=mean_average_precision,
    )

    return (
        model_result,
        np.concatenate(validation_targets),
        np.concatenate(validation_probabilities),
        tuple(fitted_pipelines),
    )


# ---------------------------------------------------------------------------
# Importância por permutação e estabilidade das features
# ---------------------------------------------------------------------------


def _calculate_feature_importance_by_window(
    pipelines: tuple[Pipeline, ...],
    splits: tuple[TemporalSplit, ...],
    windows: tuple[ClassificationWindowResult, ...],
    feature_names: tuple[str, ...],
    *,
    permutation_repeats: int,
    random_seed: int,
) -> tuple[ClassificationWindowFeatureImportance, ...]:
    """Calcula importância por permutação nas janelas de validação.

    Cada pipeline já foi treinado exclusivamente com os dados anteriores
    à sua janela. A permutação ocorre apenas nos dados daquela janela.

    A métrica utilizada é Average Precision. A importância corresponde
    à diferença entre o score original e o score após a permutação.

    Valores negativos são mantidos, pois podem indicar que a permutação
    melhorou o score observado naquela amostra.
    """

    if not (len(pipelines) == len(splits) == len(windows) and len(pipelines) > 0):
        raise ClassificationExperimentError(
            "Pipelines, partições e resultados devem possuir a mesma "
            "quantidade não vazia de janelas."
        )

    results: list[ClassificationWindowFeatureImportance] = []

    for window_index, (pipeline, split, window) in enumerate(
        zip(pipelines, splits, windows, strict=True)
    ):
        X_test, y_test = _extract_features_and_target(
            split.test,
            feature_names,
        )

        if tuple(X_test.columns) != feature_names:
            raise ClassificationExperimentError(
                "A ordem das features da janela não corresponde "
                "ao contrato do experimento."
            )

        result = permutation_importance(
            estimator=pipeline,
            X=X_test,
            y=y_test,
            scoring=PERMUTATION_IMPORTANCE_SCORING,
            n_repeats=permutation_repeats,
            random_state=(random_seed + window_index) % (2**32),
            n_jobs=1,
        )

        raw_importances = np.asarray(
            result.importances,
            dtype=np.float64,
        )

        expected_shape = (len(feature_names), permutation_repeats)

        if raw_importances.shape != expected_shape:
            raise ClassificationExperimentError(
                "A matriz de importâncias por permutação possui formato "
                f"inesperado: {raw_importances.shape}; esperado: {expected_shape}."
            )

        if not np.isfinite(raw_importances).all():
            raise ClassificationExperimentError(
                "A permutação produziu importâncias não finitas."
            )

        # O Bunch retornado por sklearn.inspection.permutation_importance
        # não inclui baseline_score. A referência já foi calculada pelo
        # executor para esta mesma janela, usando o mesmo pipeline,
        # X_test, y_test e a métrica Average Precision.
        expected_baseline = window.metrics.get("average_precision")

        if expected_baseline is None:
            raise ClassificationExperimentError(
                "A Average Precision de referência não está disponível "
                "para a janela de importância."
            )

        baseline_score = float(expected_baseline)

        if not math.isfinite(baseline_score):
            raise ClassificationExperimentError(
                "A Average Precision de referência da permutação não é finita."
            )

        unranked: list[tuple[str, float, float, tuple[float, ...]]] = []

        for feature_index, feature_name in enumerate(feature_names):
            repeat_values = tuple(
                float(value) for value in raw_importances[feature_index]
            )

            mean_importance = float(np.mean(repeat_values))
            std_importance = float(np.std(repeat_values))

            unranked.append(
                (
                    feature_name,
                    mean_importance,
                    std_importance,
                    repeat_values,
                )
            )

        # Ordenação determinística: maior importância primeiro; em caso
        # de empate, o nome da feature define uma ordem estável.
        unranked.sort(
            key=lambda item: (
                -item[1],
                item[0],
            )
        )

        ranked_features = tuple(
            ClassificationFeatureImportance(
                feature_name=feature_name,
                mean_importance=mean_importance,
                std_importance=std_importance,
                repeat_importances=repeat_values,
                rank=rank,
            )
            for rank, (
                feature_name,
                mean_importance,
                std_importance,
                repeat_values,
            ) in enumerate(unranked, start=1)
        )

        results.append(
            ClassificationWindowFeatureImportance(
                test_start=window.test_start,
                test_end=window.test_end,
                sample_count=len(y_test),
                baseline_score=baseline_score,
                features=ranked_features,
            )
        )

    return tuple(results)


def _calculate_feature_importance_stability(
    feature_importance_by_window: tuple[
        ClassificationWindowFeatureImportance,
        ...,
    ],
    feature_names: tuple[str, ...],
) -> tuple[ClassificationFeatureImportanceStability, ...]:
    """Resume a estabilidade da importância e dos rankings entre janelas."""

    if not feature_importance_by_window:
        raise ClassificationExperimentError(
            "Não existem janelas para calcular estabilidade das features."
        )

    window_maps = [
        {item.feature_name: item for item in window.features}
        for window in feature_importance_by_window
    ]

    expected_features = set(feature_names)

    for window_map in window_maps:
        if set(window_map) != expected_features:
            raise ClassificationExperimentError(
                "As janelas possuem conjuntos de features incompatíveis."
            )

    stability_results: list[ClassificationFeatureImportanceStability] = []

    for feature_name in feature_names:
        importance_values = np.asarray(
            [mapping[feature_name].mean_importance for mapping in window_maps],
            dtype=np.float64,
        )

        ranks = np.asarray(
            [mapping[feature_name].rank for mapping in window_maps],
            dtype=np.float64,
        )

        if not np.isfinite(importance_values).all() or not np.isfinite(ranks).all():
            raise ClassificationExperimentError(
                f"Valores não finitos encontrados para '{feature_name}'."
            )

        stability_results.append(
            ClassificationFeatureImportanceStability(
                feature_name=feature_name,
                mean_importance=float(np.mean(importance_values)),
                std_importance=float(np.std(importance_values)),
                min_importance=float(np.min(importance_values)),
                max_importance=float(np.max(importance_values)),
                importance_range=float(np.ptp(importance_values)),
                mean_rank=float(np.mean(ranks)),
                rank_std=float(np.std(ranks)),
                rank_range=float(np.ptp(ranks)),
                positive_windows=int(np.count_nonzero(importance_values > 0.0)),
                window_count=len(feature_importance_by_window),
            )
        )

    # Mantém a mesma regra de ordenação: importância média decrescente
    # e nome como desempate determinístico.
    stability_results.sort(
        key=lambda item: (
            -item.mean_importance,
            item.feature_name,
        )
    )

    return tuple(stability_results)


# ---------------------------------------------------------------------------
# Seleção de modelo e threshold
# ---------------------------------------------------------------------------


def _select_best_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    candidates: tuple[float, ...],
    *,
    calibration_n_bins: int,
) -> float:
    """Seleciona o threshold que maximiza F1 na partição fornecida.

    A seleção utiliza somente as observações e probabilidades recebidas.
    No fluxo do experimento, esses vetores são previsões OOF das janelas
    de validação, nunca previsões do holdout.

    O cálculo de F1 é feito diretamente a partir da matriz de confusão.
    Isso evita recalcular Average Precision, ROC-AUC, Brier Score,
    Log Loss e métricas de calibração para cada threshold candidato.

    O argumento calibration_n_bins é mantido no contrato interno e
    validado, embora não seja necessário para calcular F1.
    """

    _validate_calibration_n_bins(calibration_n_bins)

    normalized_targets = np.asarray(y_true)
    normalized_probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if normalized_targets.ndim != 1 or normalized_probabilities.ndim != 1:
        raise ClassificationExperimentError(
            "Os vetores usados na seleção de threshold devem ser unidimensionais."
        )

    if len(normalized_targets) != len(normalized_probabilities):
        raise ClassificationExperimentError(
            "Os vetores usados na seleção de threshold possuem tamanhos diferentes."
        )

    if len(normalized_targets) == 0:
        raise ClassificationExperimentError(
            "A seleção de threshold exige observações de validação."
        )

    if not np.isin(normalized_targets, [0, 1]).all():
        raise ClassificationExperimentError(
            "O target da seleção de threshold deve conter somente 0 e 1."
        )

    if not np.isfinite(normalized_probabilities).all():
        raise ClassificationExperimentError(
            "As probabilidades da seleção de threshold devem ser finitas."
        )

    if (normalized_probabilities < 0.0).any() or (normalized_probabilities > 1.0).any():
        raise ClassificationExperimentError(
            "As probabilidades da seleção de threshold devem estar em [0, 1]."
        )

    normalized_candidates = _validate_threshold_candidates(candidates)

    candidate_results: list[tuple[float, float]] = []
    positive_mask = normalized_targets == 1

    for threshold in normalized_candidates:
        predictions = predict_labels_from_probabilities(
            normalized_probabilities,
            threshold=threshold,
            positive_label=1,
            negative_label=0,
        )

        predicted_positive = predictions == 1

        true_positive = int(np.count_nonzero(positive_mask & predicted_positive))
        false_positive = int(np.count_nonzero(~positive_mask & predicted_positive))
        false_negative = int(np.count_nonzero(positive_mask & ~predicted_positive))

        denominator = (2 * true_positive) + false_positive + false_negative

        f1_score = 0.0 if denominator == 0 else (2.0 * true_positive) / denominator

        candidate_results.append(
            (
                threshold,
                f1_score,
            )
        )

    # Empates favorecem o threshold mais próximo de 0.5.
    # Se ainda houver empate, o menor valor é escolhido.
    selected_threshold, _ = max(
        candidate_results,
        key=lambda item: (
            item[1],
            -abs(item[0] - 0.5),
            -item[0],
        ),
    )

    return float(selected_threshold)


def _build_threshold_window_diagnostics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    windows: tuple[ClassificationWindowResult, ...],
    *,
    selected_threshold: float,
    threshold_candidates: tuple[float, ...],
    calibration_n_bins: int,
) -> tuple[
    tuple[ClassificationThresholdWindowDiagnostic, ...],
    Mapping[str, float | int | None],
]:
    """Compara o threshold global com thresholds ótimos por janela.

    O threshold global já foi selecionado usando as previsões agregadas
    da validação. O melhor threshold de cada janela é calculado apenas
    para diagnóstico exploratório de estabilidade.

    As métricas por janela usam somente as previsões daquela janela.
    Não há retreinamento nem avaliação no holdout nesta função.
    """

    normalized_targets = np.asarray(y_true)
    normalized_probabilities = np.asarray(probabilities, dtype=np.float64)

    if normalized_targets.ndim != 1 or normalized_probabilities.ndim != 1:
        raise ClassificationExperimentError(
            "Os vetores do diagnóstico de threshold devem ser unidimensionais."
        )

    if len(normalized_targets) != len(normalized_probabilities):
        raise ClassificationExperimentError(
            "Os vetores do diagnóstico de threshold possuem tamanhos diferentes."
        )

    if len(normalized_targets) == 0:
        raise ClassificationExperimentError(
            "O diagnóstico de threshold exige previsões de validação."
        )

    normalized_candidates = _validate_threshold_candidates(threshold_candidates)

    if selected_threshold not in normalized_candidates:
        raise ClassificationExperimentError(
            "O threshold selecionado precisa pertencer à grade de candidatos."
        )

    diagnostics: list[ClassificationThresholdWindowDiagnostic] = []
    offset = 0

    for window in windows:
        end_offset = offset + window.test_count

        window_targets = normalized_targets[offset:end_offset]
        window_probabilities = normalized_probabilities[offset:end_offset]

        if len(window_targets) != window.test_count:
            raise ClassificationExperimentError(
                "A quantidade de previsões não corresponde à janela temporal."
            )

        if len(window_targets) == 0:
            raise ClassificationExperimentError(
                "Uma janela de validação não possui observações para diagnóstico."
            )

        selected_metrics = _calculate_threshold_operating_metrics(
            window_targets,
            window_probabilities,
            threshold=selected_threshold,
        )

        # Esse threshold é apenas descritivo. Não será usado no holdout,
        # não substituirá o threshold global e não altera a seleção do modelo.
        window_optimal_threshold = _select_best_threshold(
            window_targets,
            window_probabilities,
            normalized_candidates,
            calibration_n_bins=calibration_n_bins,
        )

        window_optimal_metrics = _calculate_threshold_operating_metrics(
            window_targets,
            window_probabilities,
            threshold=window_optimal_threshold,
        )

        diagnostics.append(
            ClassificationThresholdWindowDiagnostic(
                test_start=window.test_start,
                test_end=window.test_end,
                sample_count=len(window_targets),
                actual_positive_rate=float(np.mean(window_targets == 1)),
                selected_threshold=selected_threshold,
                selected_threshold_metrics=selected_metrics,
                window_optimal_threshold=window_optimal_threshold,
                window_optimal_metrics=window_optimal_metrics,
            )
        )

        offset = end_offset

    if offset != len(normalized_targets):
        raise ClassificationExperimentError(
            "Nem todas as previsões foram utilizadas no diagnóstico temporal."
        )

    optimal_thresholds = np.asarray(
        [item.window_optimal_threshold for item in diagnostics],
        dtype=np.float64,
    )

    absolute_deviations = np.abs(optimal_thresholds - selected_threshold)

    candidate_min = float(normalized_candidates[0])
    candidate_max = float(normalized_candidates[-1])

    selected_at_lower_boundary = math.isclose(
        selected_threshold,
        candidate_min,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    selected_at_upper_boundary = math.isclose(
        selected_threshold,
        candidate_max,
        rel_tol=0.0,
        abs_tol=1e-12,
    )

    window_optimal_at_lower_boundary_count = sum(
        math.isclose(
            float(threshold),
            candidate_min,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for threshold in optimal_thresholds
    )

    window_optimal_at_upper_boundary_count = sum(
        math.isclose(
            float(threshold),
            candidate_max,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for threshold in optimal_thresholds
    )

    stability_metrics = {
        "window_optimal_threshold_mean": float(np.mean(optimal_thresholds)),
        "window_optimal_threshold_std": float(np.std(optimal_thresholds)),
        "window_optimal_threshold_min": float(np.min(optimal_thresholds)),
        "window_optimal_threshold_max": float(np.max(optimal_thresholds)),
        "window_optimal_threshold_range": float(np.ptp(optimal_thresholds)),
        "window_optimal_threshold_mean_absolute_deviation": float(
            np.mean(absolute_deviations)
        ),
        "threshold_candidate_min": candidate_min,
        "threshold_candidate_max": candidate_max,
        "threshold_candidate_count": len(normalized_candidates),
        "selected_threshold_at_lower_boundary": int(selected_at_lower_boundary),
        "selected_threshold_at_upper_boundary": int(selected_at_upper_boundary),
        "window_optimal_threshold_at_lower_boundary_count": (
            window_optimal_at_lower_boundary_count
        ),
        "window_optimal_threshold_at_upper_boundary_count": (
            window_optimal_at_upper_boundary_count
        ),
    }

    return tuple(diagnostics), MappingProxyType(stability_metrics)


# ---------------------------------------------------------------------------
# Persistência e ciclo de vida
# ---------------------------------------------------------------------------


def _existing_artifact_check(
    artifact_store: ArtifactStore,
    experiment_id: str,
) -> None:
    """Evita sobrescrever artefatos de experimentos anteriores."""

    try:
        artifact_store.load_metadata(experiment_id)
    except ArtifactNotFoundError:
        return

    raise ArtifactAlreadyExistsError(
        f"Já existe um artefato registrado para '{experiment_id}'."
    )


def _history_metrics(
    validation_metrics: Mapping[str, float | int | None],
    holdout_metrics: Mapping[str, float | int | None],
    selected_threshold: float,
    threshold_window_diagnostics: tuple[
        ClassificationThresholdWindowDiagnostic,
        ...,
    ],
    threshold_stability_metrics: Mapping[str, float | int | None],
    feature_importance_by_window: tuple[
        ClassificationWindowFeatureImportance,
        ...,
    ],
    feature_importance_stability: tuple[
        ClassificationFeatureImportanceStability,
        ...,
    ],
    model_results: tuple[ClassificationModelResult, ...],
    selected_model: str,
) -> dict[str, float | int | None]:
    """Seleciona métricas numéricas para o registro principal do histórico.

    Além das métricas do modelo selecionado, registra a Average Precision
    média e por janela de todos os modelos comparados. Isso permite auditar
    a seleção sem depender apenas do nome do modelo escolhido.
    """

    names = (
        "average_precision",
        "roc_auc",
        "brier_score",
        "log_loss",
        "expected_calibration_error",
        "maximum_calibration_error",
        "f1",
        "precision",
        "recall",
    )

    result: dict[str, float | int | None] = {}

    for name in names:
        validation_value = validation_metrics.get(name)
        holdout_value = holdout_metrics.get(name)

        result[f"validation_{name}"] = (
            None if validation_value is None else float(validation_value)
        )

        result[f"holdout_{name}"] = (
            None if holdout_value is None else float(holdout_value)
        )

    result["selected_threshold"] = float(selected_threshold)

    for index, diagnostic in enumerate(threshold_window_diagnostics, start=1):
        prefix = f"validation_window_{index}"

        result[f"{prefix}_actual_positive_rate"] = diagnostic.actual_positive_rate
        result[f"{prefix}_selected_threshold"] = diagnostic.selected_threshold
        result[f"{prefix}_window_optimal_threshold"] = (
            diagnostic.window_optimal_threshold
        )

        for metric_name, value in diagnostic.selected_threshold_metrics.items():
            result[f"{prefix}_selected_threshold_{metric_name}"] = (
                None if value is None else float(value)
            )

        for metric_name, value in diagnostic.window_optimal_metrics.items():
            result[f"{prefix}_window_optimal_{metric_name}"] = (
                None if value is None else float(value)
            )

    for metric_name, value in threshold_stability_metrics.items():
        result[f"threshold_stability_{metric_name}"] = (
            None if value is None else float(value)
        )

    # Preserva as métricas de comparação de todos os modelos no histórico.
    # Average Precision não depende de threshold, portanto os valores
    # das janelas são diretamente comparáveis entre os classificadores.
    for model_result in model_results:
        prefix = f"model_comparison_{model_result.model_name}"

        result[f"{prefix}_mean_validation_average_precision"] = float(
            model_result.mean_average_precision
        )
        result[f"{prefix}_validation_window_count"] = len(model_result.windows)
        result[f"{prefix}_selected"] = int(model_result.model_name == selected_model)

        for window_index, window in enumerate(model_result.windows, start=1):
            average_precision = window.metrics.get("average_precision")

            result[f"{prefix}_validation_window_{window_index}_average_precision"] = (
                None if average_precision is None else float(average_precision)
            )

            result[f"{prefix}_validation_window_{window_index}_test_count"] = int(
                window.test_count
            )

    for window_index, window in enumerate(
        feature_importance_by_window,
        start=1,
    ):
        for item in window.features:
            prefix = (
                f"validation_window_{window_index}_"
                f"feature_importance_{item.feature_name}"
            )

            result[f"{prefix}_mean"] = item.mean_importance
            result[f"{prefix}_std"] = item.std_importance
            result[f"{prefix}_rank"] = item.rank

    for item in feature_importance_stability:
        prefix = f"feature_importance_{item.feature_name}"

        result[f"{prefix}_mean"] = item.mean_importance
        result[f"{prefix}_std_across_windows"] = item.std_importance
        result[f"{prefix}_mean_rank"] = item.mean_rank
        result[f"{prefix}_rank_std"] = item.rank_std
        result[f"{prefix}_positive_windows"] = item.positive_windows
        result[f"{prefix}_window_count"] = item.window_count

    return result


def _serialize_model_comparison(
    model_results: tuple[ClassificationModelResult, ...],
    *,
    selected_model: str,
) -> list[dict[str, Any]]:
    """Serializa a comparação temporal dos modelos para o artefato."""

    return [
        {
            "model_name": model_result.model_name,
            "mean_validation_average_precision": model_result.mean_average_precision,
            "selected": model_result.model_name == selected_model,
            "windows": [
                {
                    "test_start": window.test_start,
                    "test_end": window.test_end,
                    "test_count": window.test_count,
                    "test_positive_count": window.test_positive_count,
                    "test_prevalence": window.test_prevalence,
                    "average_precision": window.metrics.get("average_precision"),
                    "roc_auc": window.metrics.get("roc_auc"),
                }
                for window in model_result.windows
            ],
        }
        for model_result in model_results
    ]


def _serialize_threshold_diagnostics(
    diagnostics: tuple[ClassificationThresholdWindowDiagnostic, ...],
) -> list[dict[str, Any]]:
    """Converte os diagnósticos de threshold em estruturas JSON serializáveis."""

    return [
        {
            "test_start": diagnostic.test_start,
            "test_end": diagnostic.test_end,
            "sample_count": diagnostic.sample_count,
            "actual_positive_rate": diagnostic.actual_positive_rate,
            "selected_threshold": diagnostic.selected_threshold,
            "selected_threshold_metrics": dict(diagnostic.selected_threshold_metrics),
            "window_optimal_threshold": diagnostic.window_optimal_threshold,
            "window_optimal_metrics": dict(diagnostic.window_optimal_metrics),
            "window_optimal_threshold_is_exploratory": True,
        }
        for diagnostic in diagnostics
    ]


def _serialize_feature_importance(
    feature_importance_by_window: tuple[
        ClassificationWindowFeatureImportance,
        ...,
    ],
    feature_importance_stability: tuple[
        ClassificationFeatureImportanceStability,
        ...,
    ],
    *,
    permutation_repeats: int,
    random_seed: int,
) -> dict[str, Any]:
    """Serializa a importância e estabilidade para os metadados do artefato."""

    return {
        "method": PERMUTATION_IMPORTANCE_METHOD,
        "scoring": PERMUTATION_IMPORTANCE_SCORING,
        "repeats": permutation_repeats,
        "random_seed": random_seed,
        "windows": [
            {
                "test_start": window.test_start,
                "test_end": window.test_end,
                "sample_count": window.sample_count,
                "baseline_score": window.baseline_score,
                "features": [
                    {
                        "feature_name": item.feature_name,
                        "mean_importance": item.mean_importance,
                        "std_importance": item.std_importance,
                        "repeat_importances": list(item.repeat_importances),
                        "rank": item.rank,
                    }
                    for item in window.features
                ],
            }
            for window in feature_importance_by_window
        ],
        "stability": [
            {
                "feature_name": item.feature_name,
                "mean_importance": item.mean_importance,
                "std_importance": item.std_importance,
                "min_importance": item.min_importance,
                "max_importance": item.max_importance,
                "importance_range": item.importance_range,
                "mean_rank": item.mean_rank,
                "rank_std": item.rank_std,
                "rank_range": item.rank_range,
                "positive_windows": item.positive_windows,
                "window_count": item.window_count,
            }
            for item in feature_importance_stability
        ],
    }


def _finish_failed_experiment(
    history_store: ExperimentHistoryStore,
    experiment_id: str,
    error: Exception,
) -> None:
    """Registra a falha sem ocultar a exceção original."""

    result = MLExperimentResult(
        experiment_id=experiment_id,
        status=ExperimentStatus.FAILED,
        error_message=f"{type(error).__name__}: {error}",
    )

    history_store.finish_experiment(result)


# ---------------------------------------------------------------------------
# Executor público
# ---------------------------------------------------------------------------


def run_cancellation_classification_experiment(
    *,
    experiment_id: str,
    dataset: DeliveryDataset,
    history_store: ExperimentHistoryStore,
    artifact_store: ArtifactStore,
    model_names: Sequence[str] = DEFAULT_CLASSIFICATION_MODELS,
    random_seed: int = 42,
    n_jobs: int = -1,
    model_params: Mapping[str, Mapping[str, Any]] | None = None,
    validation_windows: Sequence[tuple[Any, Any]] = DEFAULT_VALIDATION_WINDOWS,
    holdout_start: Any = DEFAULT_HOLDOUT_START,
    holdout_end: Any = DEFAULT_HOLDOUT_END,
    threshold_candidates: Sequence[float] = DEFAULT_THRESHOLD_CANDIDATES,
    calibration_n_bins: int = DEFAULT_CALIBRATION_N_BINS,
    permutation_repeats: int = DEFAULT_PERMUTATION_IMPORTANCE_REPEATS,
    include_cancellation_features: bool = False,
) -> ClassificationExperimentReport:
    """Executa a comparação temporal de classificadores de cancelamento.

    O protocolo padrão utiliza:
    - Treinamento inicial até agosto de 2025.
    - Validação expansiva em setembro e outubro de 2025.
    - Holdout final em novembro e dezembro de 2025.

    O perfil de features padrão é baseline. Quando
    include_cancellation_features=True, o experimento utiliza também
    cinco features derivadas disponíveis em ORDER_CREATED.

    A feature restaurant_avg_rating continua excluída dos dois perfis
    enquanto sua disponibilidade histórica não for comprovada.

    A seleção do modelo é realizada pela média da Average Precision
    nas janelas de validação.

    O threshold global é selecionado pela maximização de F1 nas
    previsões agregadas das janelas de validação do modelo escolhido.

    A grade padrão cobre o intervalo [0, 1] com resolução de 0.001.
    O método registra se o threshold escolhido atingiu uma das
    fronteiras da grade.

    Depois da seleção global, o executor calcula métricas de operação
    desse threshold em cada janela. Também calcula thresholds ótimos
    individuais por janela, exclusivamente para diagnóstico exploratório
    de estabilidade. Esses thresholds individuais não são utilizados
    na avaliação do holdout.

    A calibração é diagnosticada com intervalos uniformes de probabilidade.
    Curvas, ECE e MCE são calculados para cada janela, para a validação
    agregada do modelo escolhido e para o holdout final.

    A importância por permutação é calculada para o modelo selecionado
    em cada janela de validação, utilizando Average Precision. Os
    pipelines já treinados são reutilizados. Nenhuma permutação é
    executada no holdout.

    A comparação de Average Precision de todos os modelos é registrada
    no histórico e nos metadados do artefato.

    O pipeline final é treinado com todos os dados anteriores ao holdout
    e avaliado no período final.

    Args:
        experiment_id: Identificador único do experimento.
        dataset: Dataset previamente carregado e validado.
        history_store: Repositório SQLite do histórico.
        artifact_store: Repositório de artefatos.
        model_names: Modelos participantes da comparação.
        random_seed: Seed dos estimadores.
        n_jobs: Número de trabalhos paralelos.
        model_params: Parâmetros adicionais por classificador.
        validation_windows: Janelas cronológicas de validação.
        holdout_start: Primeiro dia do holdout final.
        holdout_end: Último dia do holdout final.
        threshold_candidates: Thresholds permitidos para seleção.
        calibration_n_bins: Quantidade de faixas uniformes de calibração.
        permutation_repeats: Número de repetições para importância por permutação.
        include_cancellation_features: Ativa o perfil experimental de cinco
            features derivadas. False preserva o perfil baseline original.

    Returns:
        Relatório imutável com resultados de validação, threshold,
        estabilidade temporal, calibração, importância das features
        e holdout.

    Raises:
        TypeError: Se os objetos principais ou configurações booleanas
            possuírem tipos incompatíveis.
        ValueError: Se configurações ou intervalos forem inválidos.
        ClassificationExperimentError: Se uma partição não puder ser avaliada.
    """

    normalized_id = _validate_experiment_id(experiment_id)
    normalized_seed = _validate_random_seed(random_seed)
    normalized_jobs = _validate_n_jobs(n_jobs)

    normalized_calibration_bins = _validate_calibration_n_bins(calibration_n_bins)
    normalized_permutation_repeats = _validate_permutation_repeats(permutation_repeats)

    if not isinstance(include_cancellation_features, bool):
        raise TypeError("'include_cancellation_features' deve ser booleano.")

    normalized_models = _validate_model_names(model_names)
    normalized_thresholds = _validate_threshold_candidates(
        threshold_candidates,
    )

    normalized_windows, normalized_holdout_start, normalized_holdout_end = (
        _normalize_windows(
            validation_windows,
            holdout_start,
            holdout_end,
        )
    )

    normalized_model_params = _validate_model_parameters(
        model_params,
        normalized_models,
    )

    if not isinstance(dataset, DeliveryDataset):
        raise TypeError("'dataset' deve ser um DeliveryDataset.")

    if not isinstance(history_store, ExperimentHistoryStore):
        raise TypeError("'history_store' deve ser um ExperimentHistoryStore.")

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("'artifact_store' deve ser um ArtifactStore.")

    _existing_artifact_check(
        artifact_store,
        normalized_id,
    )

    # -----------------------------------------------------------------------
    # Preparação dos dados e divisões temporais
    # -----------------------------------------------------------------------

    supervised, feature_names, feature_definitions = _build_supervised_dataset(
        dataset,
        include_cancellation_features=include_cancellation_features,
    )

    feature_profile = (
        CANCELLATION_FEATURE_PROFILE
        if include_cancellation_features
        else BASELINE_FEATURE_PROFILE
    )

    validation_splits = expanding_window_splits(
        supervised,
        time_column=TIME_COLUMN,
        test_windows=normalized_windows,
    )

    if len(validation_splits) != len(normalized_windows):
        raise ClassificationExperimentError(
            "A quantidade de janelas temporais retornadas é incompatível."
        )

    # IMPORTANTE: utilizar uma data civil, não um Timestamp à meia-noite.
    # O contrato de splitting.py interpreta uma data sem horário como
    # o último instante daquele dia. Assim, todo o dia anterior ao holdout
    # é incluído no treinamento final.
    holdout_train_end = (
        pd.Timestamp(normalized_holdout_start) - pd.Timedelta(days=1)
    ).strftime("%Y-%m-%d")

    holdout_split = temporal_train_test_split(
        supervised,
        time_column=TIME_COLUMN,
        train_end=holdout_train_end,
        test_start=normalized_holdout_start,
        test_end=normalized_holdout_end,
    )

    holdout_X_train, holdout_y_train = _extract_features_and_target(
        holdout_split.train,
        feature_names,
    )

    holdout_X_test, holdout_y_test = _extract_features_and_target(
        holdout_split.test,
        feature_names,
    )

    _validate_binary_partition(
        holdout_y_train,
        partition_name="treinamento final",
    )

    _validate_binary_partition(
        holdout_y_test,
        partition_name="holdout final",
    )

    for index, split in enumerate(validation_splits):
        train_y = split.train[TARGET_COLUMN]
        test_y = split.test[TARGET_COLUMN]

        _validate_binary_partition(
            train_y,
            partition_name=f"treinamento da validação {index + 1}",
        )

        _validate_binary_partition(
            test_y,
            partition_name=f"teste da validação {index + 1}",
        )

        if split.test[TIME_COLUMN].max() >= holdout_split.test[TIME_COLUMN].min():
            raise ClassificationExperimentError(
                "Uma janela de validação alcançou o período do holdout."
            )

    # -----------------------------------------------------------------------
    # Configuração e histórico
    # -----------------------------------------------------------------------

    threshold_grid_steps = np.diff(np.asarray(normalized_thresholds, dtype=np.float64))

    threshold_grid_resolution = (
        float(np.min(threshold_grid_steps)) if threshold_grid_steps.size else None
    )

    history_hyperparameters = {
        "model_names": list(normalized_models),
        "model_params": normalized_model_params,
        "feature_profile": feature_profile,
        "include_cancellation_features": include_cancellation_features,
        "feature_count": len(feature_names),
        "feature_names": list(feature_names),
        "selection_metric": "average_precision",
        "threshold_metric": "f1",
        "threshold_selection_strategy": THRESHOLD_SELECTION_STRATEGY,
        "threshold_window_diagnostic_strategy": (THRESHOLD_WINDOW_DIAGNOSTIC_STRATEGY),
        "threshold_tie_break_strategy": THRESHOLD_TIE_BREAK_STRATEGY,
        "threshold_candidates": list(normalized_thresholds),
        "threshold_candidate_min": normalized_thresholds[0],
        "threshold_candidate_max": normalized_thresholds[-1],
        "threshold_candidate_count": len(normalized_thresholds),
        "threshold_grid_resolution": threshold_grid_resolution,
        "calibration_method": CALIBRATION_BINNING_STRATEGY,
        "calibration_n_bins": normalized_calibration_bins,
        "permutation_importance_method": PERMUTATION_IMPORTANCE_METHOD,
        "permutation_importance_scoring": PERMUTATION_IMPORTANCE_SCORING,
        "permutation_importance_repeats": normalized_permutation_repeats,
        "permutation_importance_random_seed": normalized_seed,
        "validation_windows": [
            {
                "start": start,
                "end": end,
            }
            for start, end in normalized_windows
        ],
        "holdout": {
            "start": normalized_holdout_start,
            "end": normalized_holdout_end,
        },
        "fingerprint_algorithm": dataset.metadata.fingerprint_algorithm,
        "final_holdout_policy": "single_evaluation_after_selection",
    }

    # O manifesto v1 anterior ao versionamento não armazena generator_version
    # nos metadados carregados. Nesse caso, preservamos o valor histórico.
    # Para v2, utilizamos a identificação explícita fornecida pelo manifesto.
    resolved_generator_version = dataset.metadata.generator_version or GENERATOR_VERSION

    config = MLExperimentConfig(
        experiment_id=normalized_id,
        name=f"Classificação de cancelamentos - {normalized_id}",
        task_type=MLTaskType.CLASSIFICATION,
        dataset_name=dataset.metadata.name,
        dataset_fingerprint=dataset.metadata.fingerprint,
        target=TARGET_COLUMN,
        prediction_moment=PredictionMoment.ORDER_CREATED,
        features=feature_definitions,
        algorithm="temporal_model_comparison",
        random_seed=normalized_seed,
        generator_version=resolved_generator_version,
        code_version=EXPERIMENT_CODE_VERSION,
        hyperparameters=history_hyperparameters,
        allow_retrospective_features=False,
        dataset_version=dataset.metadata.version,
    )

    history_store.create_experiment(config)
    history_store.start_experiment(normalized_id)

    try:
        # ---------------------------------------------------------------
        # Comparação temporal dos classificadores
        # ---------------------------------------------------------------

        model_results: list[ClassificationModelResult] = []
        validation_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        validation_pipelines: dict[str, tuple[Pipeline, ...]] = {}

        for model_name in normalized_models:
            (
                model_result,
                validation_y,
                validation_probabilities,
                fitted_pipelines,
            ) = _evaluate_model_on_validation(
                model_name,
                validation_splits,
                normalized_windows,
                feature_names,
                random_seed=normalized_seed,
                n_jobs=normalized_jobs,
                model_params=normalized_model_params.get(model_name),
                calibration_n_bins=normalized_calibration_bins,
            )

            model_results.append(model_result)

            validation_predictions[model_name] = (
                validation_y,
                validation_probabilities,
            )

            validation_pipelines[model_name] = fitted_pipelines

        normalized_model_results = tuple(model_results)

        selected_result = max(
            enumerate(normalized_model_results),
            key=lambda item: (
                item[1].mean_average_precision,
                -item[0],
            ),
        )[1]

        selected_model_name = selected_result.model_name

        selected_validation_y, selected_validation_probabilities = (
            validation_predictions[selected_model_name]
        )

        # ---------------------------------------------------------------
        # Importância por permutação do modelo selecionado
        # ---------------------------------------------------------------

        # Os pipelines pertencem às respectivas janelas e foram treinados
        # apenas com os registros anteriores a cada janela. São reutilizados
        # sem novo ajuste e sem acesso ao holdout.
        feature_importance_by_window = _calculate_feature_importance_by_window(
            validation_pipelines[selected_model_name],
            validation_splits,
            selected_result.windows,
            feature_names,
            permutation_repeats=normalized_permutation_repeats,
            random_seed=normalized_seed,
        )

        feature_importance_stability = _calculate_feature_importance_stability(
            feature_importance_by_window,
            feature_names,
        )

        # ---------------------------------------------------------------
        # Seleção global de threshold somente na validação
        # ---------------------------------------------------------------

        selected_threshold = _select_best_threshold(
            selected_validation_y,
            selected_validation_probabilities,
            normalized_thresholds,
            calibration_n_bins=normalized_calibration_bins,
        )

        validation_metrics = _calculate_metrics(
            selected_validation_y,
            selected_validation_probabilities,
            threshold=selected_threshold,
            calibration_n_bins=normalized_calibration_bins,
        )

        validation_calibration_curve = _build_calibration_curve(
            selected_validation_y,
            selected_validation_probabilities,
            calibration_n_bins=normalized_calibration_bins,
        )

        # ---------------------------------------------------------------
        # Diagnóstico da estabilidade do threshold
        # ---------------------------------------------------------------

        (
            threshold_window_diagnostics,
            threshold_stability_metrics,
        ) = _build_threshold_window_diagnostics(
            selected_validation_y,
            selected_validation_probabilities,
            selected_result.windows,
            selected_threshold=selected_threshold,
            threshold_candidates=normalized_thresholds,
            calibration_n_bins=normalized_calibration_bins,
        )

        # ---------------------------------------------------------------
        # Treinamento final antes da avaliação do holdout
        # ---------------------------------------------------------------

        final_pipeline = _build_pipeline(
            selected_model_name,
            holdout_X_train,
            random_seed=normalized_seed,
            n_jobs=normalized_jobs,
            model_params=normalized_model_params.get(selected_model_name),
        )

        final_pipeline.fit(
            holdout_X_train,
            holdout_y_train,
        )

        holdout_probabilities = _positive_class_probabilities(
            final_pipeline,
            holdout_X_test,
        )

        holdout_metrics = _calculate_metrics(
            holdout_y_test,
            holdout_probabilities,
            threshold=selected_threshold,
            calibration_n_bins=normalized_calibration_bins,
        )

        holdout_calibration_curve = _build_calibration_curve(
            holdout_y_test,
            holdout_probabilities,
            calibration_n_bins=normalized_calibration_bins,
        )

        # ---------------------------------------------------------------
        # Preparação dos objetos finais antes da publicação
        # ---------------------------------------------------------------

        # O caminho é determinístico a partir do ArtifactStore e do
        # identificador validado. Assim, o relatório pode ser construído
        # antes de publicar o artefato.
        artifact_path = str((artifact_store.root / normalized_id).resolve())

        holdout_positive_count = int(np.count_nonzero(holdout_y_test.to_numpy() == 1))

        holdout_train_positive_count = int(
            np.count_nonzero(holdout_y_train.to_numpy() == 1)
        )

        holdout_result = ClassificationHoldoutResult(
            train_start=_format_timestamp(holdout_split.train_start),
            train_end=_format_timestamp(holdout_split.train_end),
            test_start=normalized_holdout_start,
            test_end=normalized_holdout_end,
            train_count=len(holdout_y_train),
            test_count=len(holdout_y_test),
            train_positive_count=holdout_train_positive_count,
            test_positive_count=holdout_positive_count,
            train_prevalence=(holdout_train_positive_count / len(holdout_y_train)),
            test_prevalence=(holdout_positive_count / len(holdout_y_test)),
            metrics=holdout_metrics,
            calibration_curve=holdout_calibration_curve,
        )

        # O relatório completo é construído e validado antes da publicação
        # do artefato e antes de o histórico receber o estado COMPLETED.
        # Uma falha nesta etapa ainda permite finalizar o registro como FAILED.
        report = ClassificationExperimentReport(
            experiment_id=normalized_id,
            dataset_fingerprint=dataset.metadata.fingerprint,
            feature_names=feature_names,
            model_results=normalized_model_results,
            selected_model=selected_model_name,
            selected_threshold=selected_threshold,
            threshold_metric="f1",
            calibration_n_bins=normalized_calibration_bins,
            calibration_binning_strategy=CALIBRATION_BINNING_STRATEGY,
            validation_metrics=validation_metrics,
            validation_calibration_curve=validation_calibration_curve,
            threshold_window_diagnostics=threshold_window_diagnostics,
            threshold_stability_metrics=threshold_stability_metrics,
            feature_importance_method=PERMUTATION_IMPORTANCE_METHOD,
            feature_importance_scoring=PERMUTATION_IMPORTANCE_SCORING,
            feature_importance_repeats=normalized_permutation_repeats,
            feature_importance_random_seed=normalized_seed,
            feature_importance_by_window=feature_importance_by_window,
            feature_importance_stability=feature_importance_stability,
            holdout=holdout_result,
            artifact_path=artifact_path,
        )

        # ---------------------------------------------------------------
        # Preparação dos metadados do artefato
        # ---------------------------------------------------------------

        artifact_hyperparameters = {
            "model_params": normalized_model_params.get(
                selected_model_name,
                {},
            ),
            "random_seed": normalized_seed,
            "feature_profile": feature_profile,
            "include_cancellation_features": include_cancellation_features,
            "feature_count": len(feature_names),
            "feature_names": list(feature_names),
            "selected_threshold": selected_threshold,
            "threshold_metric": "f1",
            "threshold_selection_strategy": THRESHOLD_SELECTION_STRATEGY,
            "threshold_window_diagnostic_strategy": (
                THRESHOLD_WINDOW_DIAGNOSTIC_STRATEGY
            ),
            "threshold_tie_break_strategy": THRESHOLD_TIE_BREAK_STRATEGY,
            "threshold_candidates": list(normalized_thresholds),
            "threshold_candidate_min": normalized_thresholds[0],
            "threshold_candidate_max": normalized_thresholds[-1],
            "threshold_candidate_count": len(normalized_thresholds),
            "threshold_grid_resolution": threshold_grid_resolution,
            "threshold_stability_metrics": dict(threshold_stability_metrics),
            "threshold_window_diagnostics": _serialize_threshold_diagnostics(
                threshold_window_diagnostics
            ),
            "selection_metric": "average_precision",
            "model_comparison": _serialize_model_comparison(
                normalized_model_results,
                selected_model=selected_model_name,
            ),
            "validation_windows": [list(window) for window in normalized_windows],
            "calibration_method": CALIBRATION_BINNING_STRATEGY,
            "calibration_n_bins": normalized_calibration_bins,
            "permutation_importance": _serialize_feature_importance(
                feature_importance_by_window,
                feature_importance_stability,
                permutation_repeats=normalized_permutation_repeats,
                random_seed=normalized_seed,
            ),
        }

        history_metrics = _history_metrics(
            validation_metrics,
            holdout_metrics,
            selected_threshold,
            threshold_window_diagnostics,
            threshold_stability_metrics,
            feature_importance_by_window,
            feature_importance_stability,
            normalized_model_results,
            selected_model_name,
        )

        history_result = MLExperimentResult(
            experiment_id=normalized_id,
            status=ExperimentStatus.COMPLETED,
            metrics=history_metrics,
            artifact_path=artifact_path,
        )

        # ---------------------------------------------------------------
        # Publicação do pipeline completo e dos metadados
        # ---------------------------------------------------------------

        # Guardamos os metadados exatos retornados pela publicação.
        # Eles serão usados para verificar a identidade e a integridade
        # caso a finalização do histórico precise ser compensada.
        artifact_metadata = artifact_store.save_model(
            final_pipeline,
            experiment_id=normalized_id,
            model_name=selected_model_name,
            task_type=MLTaskType.CLASSIFICATION.value,
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            dataset_fingerprint=dataset.metadata.fingerprint,
            feature_names=feature_names,
            hyperparameters=artifact_hyperparameters,
            random_seed=normalized_seed,
        )

        # ---------------------------------------------------------------
        # Finalização do histórico com compensação do artefato
        # ---------------------------------------------------------------

        try:
            history_store.finish_experiment(history_result)

        except Exception as finalization_error:
            try:
                # A remoção exige os metadados exatos da publicação desta
                # execução. Artefatos ausentes, modificados ou divergentes
                # não serão removidos pelo ArtifactStore.
                artifact_store.rollback_model(artifact_metadata)

            except Exception as rollback_error:
                # Preserva a exceção que originou a falha da finalização.
                # A falha de compensação fica anexada para diagnóstico.
                finalization_error.add_note(
                    "A finalização do histórico falhou e o rollback do artefato "
                    "também não pôde ser concluído: "
                    f"{type(rollback_error).__name__}: {rollback_error}"
                )

            raise

        return report

    except Exception as exc:
        try:
            _finish_failed_experiment(
                history_store,
                normalized_id,
                exc,
            )
        except Exception:
            # Preserva a exceção original mesmo se o registro da falha falhar.
            pass

        raise
