"""Experimentos temporais de regressão do tempo de preparo de pedidos.

O experimento prevê prep_minutes no instante ORDER_CREATED.

Features operacionais:
- restaurant_category;
- is_peak.

Estratégia:
- Validação temporal expansiva.
- Baselines de média e mediana.
- Comparação entre Linear Regression e Ridge.
- Seleção pelo MAE médio das janelas de validação.
- RMSE médio como critério secundário.
- Importância temporal por permutação no modelo selecionado.
- Holdout temporal independente para avaliação final.
- Persistência do modelo selecionado e registro no histórico.

A importância por permutação é calculada exclusivamente nas janelas
de validação, sem utilizar o holdout.

Este módulo não altera os runners de duração de entrega ou classificação
de cancelamento.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from .artifacts import ArtifactMetadata, ArtifactStore
from .datasets import DeliveryDataset
from .features import (
    build_preparation_feature_frame,
    get_preparation_feature_definitions,
)
from .history import ExperimentHistoryStore, ExperimentNotFoundError
from .metrics import calculate_regression_metrics
from .preprocessing import create_preprocessor
from .regression import create_regression_model
from .schemas import (
    ExperimentStatus,
    MLExperimentConfig,
    MLExperimentResult,
    MLTaskType,
    PredictionMoment,
)
from .splitting import (
    TemporalSplit,
    expanding_window_splits,
    temporal_train_test_split,
)
from .targets import (
    PREPARATION_TIME_TARGET_NAME,
    build_preparation_time_target,
)

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------


DEFAULT_PREPARATION_MODEL_NAMES: tuple[str, ...] = (
    "linear_regression",
    "ridge",
)

PREPARATION_BASELINE_MODEL_NAMES: tuple[str, ...] = (
    "baseline_mean",
    "baseline_median",
)

SUPPORTED_PREPARATION_MODEL_NAMES = frozenset(DEFAULT_PREPARATION_MODEL_NAMES)

DEFAULT_PREPARATION_VALIDATION_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2025-09-01", "2025-09-30"),
    ("2025-10-01", "2025-10-31"),
)

DEFAULT_PREPARATION_HOLDOUT_TRAIN_END = "2025-10-31"
DEFAULT_PREPARATION_HOLDOUT_START = "2025-11-01"
DEFAULT_PREPARATION_HOLDOUT_END = "2025-12-31"

PREPARATION_TIME_COLUMN = "order_ts"

DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS = 10
PREPARATION_FEATURE_IMPORTANCE_METHOD = "temporal_permutation"
PREPARATION_FEATURE_IMPORTANCE_SCORING = "neg_mean_absolute_error"


TemporalValue = str | date | datetime | pd.Timestamp
TemporalWindow = tuple[TemporalValue, TemporalValue]


# ---------------------------------------------------------------------------
# Contratos de saída
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PreparationModelResult:
    """Resultado de um modelo nas janelas de validação."""

    model_name: str
    mean_validation_mae: float
    mean_validation_rmse: float
    validation_metrics: tuple[Mapping[str, float | int | None], ...]
    fit_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("'model_name' deve ser um texto não vazio.")

        if not np.isfinite(self.mean_validation_mae):
            raise ValueError("'mean_validation_mae' deve ser finito.")

        if not np.isfinite(self.mean_validation_rmse):
            raise ValueError("'mean_validation_rmse' deve ser finito.")

        if not np.isfinite(self.fit_seconds) or self.fit_seconds < 0:
            raise ValueError("'fit_seconds' deve ser finito e não negativo.")

        normalized_metrics = tuple(
            MappingProxyType(dict(metrics)) for metrics in self.validation_metrics
        )

        if not normalized_metrics:
            raise ValueError("'validation_metrics' deve conter pelo menos uma janela.")

        object.__setattr__(
            self,
            "validation_metrics",
            normalized_metrics,
        )


@dataclass(frozen=True, slots=True)
class PreparationFeatureImportanceWindowResult:
    """Importância de uma feature em uma janela de validação.

    Com neg_mean_absolute_error, valores positivos indicam que a permutação
    aumentou o MAE e prejudicou o desempenho do modelo.

    O desvio-padrão e a taxa de importância positiva são calculados
    entre as repetições realizadas dentro da janela.
    """

    feature_name: str
    window_index: int
    validation_start: str
    validation_end: str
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

            if not np.isfinite(value):
                raise ValueError(f"'{field_name}' deve ser finito.")

            if field_name == "standard_deviation" and value < 0:
                raise ValueError("'standard_deviation' não pode ser negativo.")

            if field_name == "positive_repeat_rate" and not 0 <= value <= 1:
                raise ValueError("'positive_repeat_rate' deve estar entre 0 e 1.")

            object.__setattr__(self, field_name, value)

        normalized_repeats = tuple(float(value) for value in self.repeat_importances)

        if len(normalized_repeats) != DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS:
            raise ValueError(
                "'repeat_importances' deve conter exatamente "
                f"{DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS} repetições."
            )

        if not all(np.isfinite(value) for value in normalized_repeats):
            raise ValueError("'repeat_importances' deve conter valores finitos.")

        object.__setattr__(self, "repeat_importances", normalized_repeats)


@dataclass(frozen=True, slots=True)
class PreparationFeatureImportanceResult:
    """Importância consolidada de uma feature entre janelas temporais.

    temporal_standard_deviation:
        Dispersão da importância média entre janelas.

    mean_within_window_standard_deviation:
        Dispersão média das repetições de permutação dentro de cada janela.

    positive_window_rate:
        Proporção de janelas nas quais a importância média é positiva.

    mean_rank:
        Posição média da feature no ranking temporal.

    rank_standard_deviation:
        Variação da posição da feature entre as janelas.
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
    windows: tuple[PreparationFeatureImportanceWindowResult, ...]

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

            if not np.isfinite(value):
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
class PreparationRegressionReport:
    """Relatório final de um experimento de regressão do tempo de preparo."""

    experiment_id: str
    selected_model_name: str
    feature_names: tuple[str, ...]
    model_results: tuple[PreparationModelResult, ...]
    validation_windows: tuple[tuple[str, str], ...]
    validation_row_counts: tuple[int, ...]
    holdout_metrics: Mapping[str, float | int | None]
    holdout_train_rows: int
    holdout_test_rows: int
    holdout_train_start: pd.Timestamp
    holdout_train_end: pd.Timestamp
    holdout_test_start: pd.Timestamp
    holdout_test_end: pd.Timestamp
    artifact_path: str
    elapsed_seconds: float
    feature_importance: tuple[PreparationFeatureImportanceResult, ...] = ()
    feature_importance_model: str | None = None
    feature_importance_method: str = PREPARATION_FEATURE_IMPORTANCE_METHOD
    feature_importance_scoring: str = PREPARATION_FEATURE_IMPORTANCE_SCORING
    feature_importance_repeats: int = DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("'experiment_id' deve ser um texto não vazio.")

        if not isinstance(self.selected_model_name, str):
            raise TypeError("'selected_model_name' deve ser uma string.")

        if not self.feature_names:
            raise ValueError("'feature_names' não pode estar vazio.")

        if not self.model_results:
            raise ValueError("'model_results' não pode estar vazio.")

        if len(self.validation_windows) != len(self.validation_row_counts):
            raise ValueError(
                "'validation_windows' e 'validation_row_counts' "
                "devem possuir o mesmo tamanho."
            )

        if not isinstance(self.holdout_metrics, Mapping):
            raise TypeError("'holdout_metrics' deve ser um mapeamento.")

        if self.holdout_train_rows <= 0 or self.holdout_test_rows <= 0:
            raise ValueError("As partições do holdout devem possuir registros.")

        if not np.isfinite(self.elapsed_seconds) or self.elapsed_seconds < 0:
            raise ValueError("'elapsed_seconds' deve ser finito e não negativo.")

        if (
            isinstance(self.feature_importance_repeats, bool)
            or not isinstance(self.feature_importance_repeats, int)
            or self.feature_importance_repeats <= 0
        ):
            raise ValueError("'feature_importance_repeats' deve ser positivo.")

        if self.feature_importance_model is not None:
            if not isinstance(self.feature_importance_model, str):
                raise TypeError(
                    "'feature_importance_model' deve ser uma string ou None."
                )

        object.__setattr__(
            self,
            "holdout_metrics",
            MappingProxyType(dict(self.holdout_metrics)),
        )
        object.__setattr__(self, "feature_importance", tuple(self.feature_importance))


# ---------------------------------------------------------------------------
# Validação de argumentos
# ---------------------------------------------------------------------------


def _validate_experiment_id(experiment_id: str) -> str:
    """Valida o identificador do experimento."""

    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("'experiment_id' deve ser um texto não vazio.")

    return experiment_id.strip()


def _validate_random_seed(random_seed: int) -> int:
    """Valida a semente utilizada pelos estimadores."""

    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError("'random_seed' deve ser um inteiro.")

    if not 0 <= random_seed < 2**32:
        raise ValueError("'random_seed' deve estar entre 0 e 4294967295.")

    return random_seed


def _validate_model_names(
    model_names: Sequence[str],
) -> tuple[str, ...]:
    """Valida os modelos candidatos do experimento."""

    if isinstance(model_names, (str, bytes, Mapping)):
        raise TypeError("'model_names' deve ser uma sequência de textos.")

    if not isinstance(model_names, Sequence):
        raise TypeError("'model_names' deve ser uma sequência de textos.")

    normalized: list[str] = []

    for model_name in model_names:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(
                "Todos os elementos de 'model_names' devem ser textos não vazios."
            )

        name = model_name.strip()

        if name not in SUPPORTED_PREPARATION_MODEL_NAMES:
            raise ValueError(
                f"Modelo não suportado neste experimento: {name!r}. "
                "Modelos permitidos: "
                f"{sorted(SUPPORTED_PREPARATION_MODEL_NAMES)}."
            )

        normalized.append(name)

    if not normalized:
        raise ValueError("'model_names' deve conter pelo menos um modelo.")

    if len(normalized) != len(set(normalized)):
        raise ValueError("'model_names' não pode possuir duplicatas.")

    return tuple(normalized)


def _validate_model_params(
    model_params: Mapping[str, Mapping[str, Any]] | None,
    *,
    model_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Valida e copia os parâmetros específicos dos modelos."""

    if model_params is None:
        return {}

    if not isinstance(model_params, Mapping):
        raise TypeError("'model_params' deve ser um mapeamento.")

    normalized: dict[str, dict[str, Any]] = {}

    for model_name, parameters in model_params.items():
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("As chaves de 'model_params' devem ser textos não vazios.")

        name = model_name.strip()

        if name not in model_names:
            raise ValueError(
                f"Os parâmetros foram informados para um modelo "
                f"que não está em 'model_names': {name!r}."
            )

        if not isinstance(parameters, Mapping):
            raise TypeError(
                f"Os parâmetros do modelo {name!r} devem ser um mapeamento."
            )

        normalized[name] = dict(parameters)

    return normalized


def _validate_validation_windows(
    validation_windows: Sequence[TemporalWindow],
) -> tuple[TemporalWindow, ...]:
    """Valida a estrutura externa das janelas temporais."""

    if isinstance(validation_windows, (str, bytes, Mapping)):
        raise TypeError("'validation_windows' deve ser uma sequência de intervalos.")

    if not isinstance(validation_windows, Sequence):
        raise TypeError("'validation_windows' deve ser uma sequência de intervalos.")

    if not validation_windows:
        raise ValueError("'validation_windows' deve conter pelo menos uma janela.")

    normalized: list[TemporalWindow] = []

    for index, window in enumerate(validation_windows):
        if (
            isinstance(window, (str, bytes))
            or not isinstance(window, Sequence)
            or len(window) != 2
        ):
            raise ValueError(
                f"A janela de índice {index} deve conter exatamente "
                "duas datas: início e fim."
            )

        normalized.append((window[0], window[1]))

    return tuple(normalized)


def _format_temporal_value(value: TemporalValue) -> str:
    """Converte um limite temporal para texto de configuração."""

    if isinstance(value, (date, datetime, pd.Timestamp)):
        return value.isoformat()

    return str(value).strip()


def _inclusive_timestamp(value: TemporalValue) -> pd.Timestamp:
    """Converte uma data final em limite inclusivo."""

    date_only = (isinstance(value, date) and not isinstance(value, datetime)) or (
        isinstance(value, str)
        and len(value.strip()) == 10
        and value.strip()[4] == "-"
        and value.strip()[7] == "-"
    )

    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):
        raise ValueError("O limite temporal não pode ser nulo.")

    if date_only:
        timestamp = timestamp + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)

    return timestamp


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
    artifact_store: ArtifactStore,
    *,
    parent_experiment_id: str | None,
    experiment_id: str,
    dataset_name: str,
    dataset_version: str | None,
    dataset_fingerprint: str,
    target: str,
    prediction_moment: PredictionMoment,
) -> str | None:
    """Valida histórico, compatibilidade e integridade do artefato pai.

    O artefato pai precisa existir e estar íntegro no momento em que o
    experimento filho é criado. Depois que a linhagem é persistida no
    histórico e nos metadados do filho, a relação continua registrada
    mesmo que o binário do pai seja removido posteriormente.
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

    if parent_config.dataset_fingerprint != dataset_fingerprint:
        raise ValueError(
            "O experimento pai utiliza uma versão de conteúdo do dataset "
            "diferente do experimento filho."
        )

    if (
        dataset_version is not None
        and parent_config.dataset_version is not None
        and parent_config.dataset_version != dataset_version
    ):
        raise ValueError(
            "O experimento pai utiliza uma versão declarada do dataset "
            "diferente do experimento filho."
        )

    if parent_config.target != target:
        raise ValueError("O experimento pai utiliza uma variável-alvo incompatível.")

    if parent_config.prediction_moment is not prediction_moment:
        raise ValueError(
            "O experimento pai utiliza um instante de previsão incompatível."
        )

    # A validação física acontece antes do treinamento. Isso evita investir
    # tempo em um experimento que não poderá persistir sua relação de linhagem.
    parent_metadata = artifact_store.verify(normalized_parent_id)

    expected_metadata = {
        "experiment_id": normalized_parent_id,
        "task_type": parent_config.task_type.value,
        "dataset_name": parent_config.dataset_name,
        "dataset_fingerprint": parent_config.dataset_fingerprint,
    }

    for field_name, expected_value in expected_metadata.items():
        actual_value = getattr(parent_metadata, field_name, None)

        if actual_value != expected_value:
            raise ValueError(
                "Os metadados do artefato pai não correspondem ao histórico: "
                f"campo {field_name!r}."
            )

    if (
        parent_config.dataset_version is not None
        and parent_metadata.dataset_version != parent_config.dataset_version
    ):
        raise ValueError(
            "A versão do dataset no artefato pai não corresponde ao histórico."
        )

    # A versão 1 dos metadados não contém os campos de linhagem introduzidos
    # na versão 2. Por isso, esses campos só são comparados quando disponíveis.
    if parent_metadata.schema_version >= 2:
        if parent_metadata.model_version != parent_config.model_version:
            raise ValueError(
                "A versão do modelo no artefato pai não corresponde ao histórico."
            )

        if parent_metadata.parent_experiment_id != parent_config.parent_experiment_id:
            raise ValueError(
                "A linhagem declarada no artefato pai não corresponde ao histórico."
            )

    return normalized_parent_id


# ---------------------------------------------------------------------------
# Construção do conjunto supervisionado
# ---------------------------------------------------------------------------


def _build_preparation_model_frame(
    dataset: DeliveryDataset,
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Constrói o conjunto supervisionado com features e target alinhados.

    A coluna order_ts é mantida exclusivamente para as divisões temporais.
    Ela não será enviada ao pré-processador nem ao estimador.
    """

    if not isinstance(dataset, DeliveryDataset):
        raise TypeError("'dataset' deve ser DeliveryDataset.")

    orders = dataset.orders
    restaurants = dataset.restaurants

    feature_definitions = get_preparation_feature_definitions()

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    target = build_preparation_time_target(orders)

    expected_feature_names = tuple(
        definition.name for definition in feature_definitions
    )

    feature_names = tuple(features.columns)

    if feature_names != expected_feature_names:
        raise ValueError(
            "As colunas construídas não correspondem ao catálogo "
            "de features de preparação."
        )

    if not features.index.is_unique or not target.index.is_unique:
        raise ValueError("Features e target não podem possuir order_id duplicado.")

    if not features.index.equals(target.index):
        raise ValueError("Os índices das features e do target não estão alinhados.")

    if "order_ts" not in orders.columns:
        raise ValueError("A tabela de pedidos não possui a coluna temporal 'order_ts'.")

    frame = features.copy(deep=True)

    # O target é associado por posição somente após a verificação de
    # igualdade dos índices. Isso evita alinhamentos implícitos inesperados.
    frame[PREPARATION_TIME_TARGET_NAME] = target.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    frame[PREPARATION_TIME_COLUMN] = orders["order_ts"].to_numpy(
        copy=True,
    )

    if frame[PREPARATION_TIME_TARGET_NAME].isna().any():
        raise ValueError("O target de preparação contém valores ausentes.")

    return frame, feature_names


# ---------------------------------------------------------------------------
# Construção dos estimadores
# ---------------------------------------------------------------------------


def _build_estimator(
    model_name: str,
    *,
    X_train: pd.DataFrame,
    random_seed: int,
    scale_numeric: bool,
    model_params: Mapping[str, Any],
) -> Pipeline:
    """Cria o pipeline de pré-processamento e regressão."""

    preprocessor = create_preprocessor(
        X_train,
        scale_numeric=scale_numeric,
    )

    if model_name == "baseline_mean":
        regressor: Any = DummyRegressor(strategy="mean")

    elif model_name == "baseline_median":
        regressor = DummyRegressor(strategy="median")

    else:
        regressor = create_regression_model(
            model_name,
            random_state=random_seed,
            model_params=model_params,
        )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def _fit_and_evaluate(
    model_name: str,
    *,
    split: TemporalSplit,
    feature_names: tuple[str, ...],
    random_seed: int,
    scale_numeric: bool,
    model_params: Mapping[str, Any],
) -> tuple[dict[str, float | int | None], float]:
    """Ajusta um modelo em uma janela e retorna suas métricas."""

    X_train = split.train.loc[:, list(feature_names)]
    y_train = split.train[PREPARATION_TIME_TARGET_NAME].to_numpy(
        dtype=np.float64,
    )

    X_test = split.test.loc[:, list(feature_names)]
    y_test = split.test[PREPARATION_TIME_TARGET_NAME].to_numpy(
        dtype=np.float64,
    )

    estimator = _build_estimator(
        model_name,
        X_train=X_train,
        random_seed=random_seed,
        scale_numeric=scale_numeric,
        model_params=model_params,
    )

    started_at = time.perf_counter()

    estimator.fit(X_train, y_train)

    elapsed = time.perf_counter() - started_at

    predictions = np.asarray(
        estimator.predict(X_test),
        dtype=np.float64,
    )

    if predictions.ndim != 1 or len(predictions) != len(y_test):
        raise ValueError(
            f"O modelo {model_name!r} retornou previsões com formato inválido."
        )

    metrics = calculate_regression_metrics(
        y_test,
        predictions,
    )

    return metrics, elapsed


# ---------------------------------------------------------------------------
# Importância temporal por permutação
# ---------------------------------------------------------------------------


def _calculate_temporal_permutation_importance(
    selected_model_name: str,
    validation_splits: Sequence[TemporalSplit],
    *,
    feature_names: tuple[str, ...],
    random_seed: int,
    scale_numeric: bool,
    model_params: Mapping[str, Any],
    verbose: bool,
) -> tuple[PreparationFeatureImportanceResult, ...]:
    """Calcula importância por permutação por janela de validação.

    O modelo selecionado é reajustado com o histórico anterior a cada janela.
    A importância é avaliada somente na respectiva janela de validação.

    A função recebe apenas os splits de validação. O holdout não é um
    argumento e, portanto, não participa do cálculo.

    A pontuação utilizada é neg_mean_absolute_error. O aumento do MAE
    após a permutação gera importância positiva; importância negativa
    indica que a perturbação melhorou o score naquela amostra.

    São realizadas dez repetições por feature. A semente fixa garante
    a reprodutibilidade das permutações em cada execução.
    """

    if not validation_splits:
        raise ValueError(
            "A importância temporal exige pelo menos uma janela de validação."
        )

    if not feature_names:
        raise ValueError("A importância temporal exige pelo menos uma feature.")

    if len(feature_names) != len(set(feature_names)):
        raise ValueError(
            "A importância temporal não aceita nomes de features duplicados."
        )

    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError("'random_seed' deve ser um inteiro.")

    if not 0 <= random_seed < 2**32:
        raise ValueError("'random_seed' deve estar entre 0 e 4294967295.")

    window_results_by_feature: dict[
        str, list[PreparationFeatureImportanceWindowResult]
    ] = {feature_name: [] for feature_name in feature_names}

    for window_index, split in enumerate(validation_splits, start=1):
        X_train = split.train.loc[:, list(feature_names)]
        y_train = split.train[PREPARATION_TIME_TARGET_NAME].to_numpy(dtype=np.float64)

        X_validation = split.test.loc[:, list(feature_names)]
        y_validation = split.test[PREPARATION_TIME_TARGET_NAME].to_numpy(
            dtype=np.float64
        )

        if X_train.empty or X_validation.empty or len(y_validation) == 0:
            raise ValueError(
                f"A janela {window_index} não possui amostras suficientes "
                "para calcular importância temporal."
            )

        if len(X_validation) != len(y_validation):
            raise ValueError(
                f"A janela {window_index} possui features e target desalinhados."
            )

        if not np.isfinite(y_train).all() or not np.isfinite(y_validation).all():
            raise ValueError(f"A janela {window_index} contém targets não finitos.")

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
            scale_numeric=scale_numeric,
            model_params=model_params,
        )

        fit_started_at = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_elapsed = time.perf_counter() - fit_started_at

        _emit_progress(
            f"Modelo reajustado para importância na janela {window_index} "
            f"em {fit_elapsed:.2f}s. Executando "
            f"{DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS} permutações por feature.",
            enabled=verbose,
        )

        try:
            result = permutation_importance(
                estimator,
                X_validation,
                y_validation,
                scoring=PREPARATION_FEATURE_IMPORTANCE_SCORING,
                n_repeats=DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS,
                random_state=random_seed,
                n_jobs=1,
            )
        except Exception as exc:
            raise RuntimeError(
                "Falha ao calcular importância por permutação "
                f"na janela de preparação {window_index}."
            ) from exc

        repeat_values = np.asarray(result.importances, dtype=np.float64)

        expected_shape = (
            len(feature_names),
            DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS,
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

        means = np.mean(repeat_values, axis=1)
        standard_deviations = np.std(repeat_values, axis=1, ddof=0)
        positive_rates = np.mean(repeat_values > 0, axis=1)

        ranking_indices = sorted(
            range(len(feature_names)),
            key=lambda index: (
                -float(means[index]),
                feature_names[index],
            ),
        )

        ranks = {
            feature_index: rank
            for rank, feature_index in enumerate(ranking_indices, start=1)
        }

        for feature_index, feature_name in enumerate(feature_names):
            repetitions = tuple(float(value) for value in repeat_values[feature_index])

            window_result = PreparationFeatureImportanceWindowResult(
                feature_name=feature_name,
                window_index=window_index,
                validation_start=_format_temporal_value(split.test_start),
                validation_end=_format_temporal_value(split.test_end),
                mean_importance=float(means[feature_index]),
                standard_deviation=float(standard_deviations[feature_index]),
                positive_repeat_rate=float(positive_rates[feature_index]),
                rank=ranks[feature_index],
                repeat_importances=repetitions,
            )

            window_results_by_feature[feature_name].append(window_result)

        _emit_progress(
            f"Importância temporal da janela {window_index} concluída; "
            f"features avaliadas={len(feature_names)}.",
            enabled=verbose,
        )

    consolidated: list[PreparationFeatureImportanceResult] = []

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
            PreparationFeatureImportanceResult(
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


def _feature_importance_payload(
    results: Sequence[PreparationFeatureImportanceResult],
) -> list[dict[str, Any]]:
    """Converte os resultados completos para estruturas serializáveis."""

    payload: list[dict[str, Any]] = []

    for result in results:
        payload.append(
            {
                "feature_name": result.feature_name,
                "mean_importance": result.mean_importance,
                "temporal_standard_deviation": (result.temporal_standard_deviation),
                "mean_within_window_standard_deviation": (
                    result.mean_within_window_standard_deviation
                ),
                "minimum_window_importance": result.minimum_window_importance,
                "maximum_window_importance": result.maximum_window_importance,
                "positive_window_rate": result.positive_window_rate,
                "mean_rank": result.mean_rank,
                "rank_standard_deviation": result.rank_standard_deviation,
                "windows": [
                    {
                        "window_index": window.window_index,
                        "validation_start": window.validation_start,
                        "validation_end": window.validation_end,
                        "mean_importance": window.mean_importance,
                        "standard_deviation": window.standard_deviation,
                        "positive_repeat_rate": window.positive_repeat_rate,
                        "rank": window.rank,
                        "repeat_importances": list(window.repeat_importances),
                    }
                    for window in result.windows
                ],
            }
        )

    return payload


# ---------------------------------------------------------------------------
# Seleção e histórico
# ---------------------------------------------------------------------------


def _select_best_model(
    results: Sequence[PreparationModelResult],
) -> PreparationModelResult:
    """Seleciona o modelo pelo MAE médio e desempata pelo RMSE médio."""

    if not results:
        raise ValueError("Não há resultados disponíveis para seleção.")

    return min(
        results,
        key=lambda result: (
            result.mean_validation_mae,
            result.mean_validation_rmse,
            result.model_name,
        ),
    )


def _history_metrics(
    *,
    selected_result: PreparationModelResult,
    holdout_metrics: Mapping[str, float | int | None],
    feature_importance: Sequence[PreparationFeatureImportanceResult] = (),
) -> dict[str, float | int | None]:
    """Converte os resultados em métricas planas para o histórico."""

    metrics: dict[str, float | int | None] = {
        "validation_mean_mae": selected_result.mean_validation_mae,
        "validation_mean_rmse": selected_result.mean_validation_rmse,
        "holdout_mae": holdout_metrics["mae"],
        "holdout_rmse": holdout_metrics["rmse"],
        "holdout_medae": holdout_metrics["medae"],
        "holdout_r2": holdout_metrics["r2"],
        "holdout_wape": holdout_metrics["wape"],
        "holdout_sample_count": holdout_metrics["sample_count"],
    }

    for index, result in enumerate(feature_importance, start=1):
        prefix = f"feature_importance_{index:02d}"

        metrics[f"{prefix}_mean"] = result.mean_importance
        metrics[f"{prefix}_temporal_std"] = result.temporal_standard_deviation
        metrics[f"{prefix}_within_window_std"] = (
            result.mean_within_window_standard_deviation
        )
        metrics[f"{prefix}_positive_window_rate"] = result.positive_window_rate
        metrics[f"{prefix}_mean_rank"] = result.mean_rank
        metrics[f"{prefix}_rank_std"] = result.rank_standard_deviation

        for window in result.windows:
            window_prefix = f"{prefix}_window_{window.window_index}"

            metrics[f"{window_prefix}_mean"] = window.mean_importance
            metrics[f"{window_prefix}_std"] = window.standard_deviation
            metrics[f"{window_prefix}_positive_repeat_rate"] = (
                window.positive_repeat_rate
            )
            metrics[f"{window_prefix}_rank"] = float(window.rank)

    return metrics


def _finalize_history_after_error(
    history_store: ExperimentHistoryStore,
    experiment_id: str,
    *,
    status: ExperimentStatus,
    original_error: BaseException,
) -> None:
    """Tenta concluir o histórico após falha ou interrupção."""

    record = history_store.get_experiment(experiment_id)

    terminal_statuses = {
        ExperimentStatus.COMPLETED,
        ExperimentStatus.FAILED,
        ExperimentStatus.CANCELLED,
    }

    if record.status in terminal_statuses:
        return

    if record.status is ExperimentStatus.PENDING:
        history_store.start_experiment(experiment_id)

    history_store.finish_experiment(
        MLExperimentResult(
            experiment_id=experiment_id,
            status=status,
            metrics={},
            artifact_path=None,
            error_message=(f"{type(original_error).__name__}: {original_error}"),
        )
    )


def _cleanup_after_error(
    *,
    history_store: ExperimentHistoryStore,
    artifact_store: ArtifactStore,
    experiment_id: str,
    artifact_metadata: ArtifactMetadata | None,
    status: ExperimentStatus,
    original_error: BaseException,
) -> None:
    """Tenta reverter a publicação e registrar a falha original."""

    if artifact_metadata is not None:
        try:
            artifact_store.rollback_model(artifact_metadata)
        except Exception as cleanup_error:
            original_error.add_note(
                "Também ocorreu uma falha durante o rollback do artefato: "
                f"{type(cleanup_error).__name__}: {cleanup_error}"
            )

    try:
        _finalize_history_after_error(
            history_store,
            experiment_id,
            status=status,
            original_error=original_error,
        )
    except Exception as history_error:
        original_error.add_note(
            "Também ocorreu uma falha ao atualizar o histórico: "
            f"{type(history_error).__name__}: {history_error}"
        )


def _emit_progress(message: str, *, enabled: bool) -> None:
    """Exibe uma mensagem de andamento quando solicitado."""

    if enabled:
        print(f"[preparation-regression] {message}")


# ---------------------------------------------------------------------------
# Executor público
# ---------------------------------------------------------------------------


def run_preparation_time_regression_experiment(
    *,
    experiment_id: str,
    dataset: DeliveryDataset,
    history_store: ExperimentHistoryStore | None = None,
    artifact_store: ArtifactStore | None = None,
    model_names: Sequence[str] = DEFAULT_PREPARATION_MODEL_NAMES,
    random_seed: int = 42,
    validation_windows: Sequence[TemporalWindow] = (
        DEFAULT_PREPARATION_VALIDATION_WINDOWS
    ),
    holdout_train_end: TemporalValue = (DEFAULT_PREPARATION_HOLDOUT_TRAIN_END),
    holdout_start: TemporalValue = DEFAULT_PREPARATION_HOLDOUT_START,
    holdout_end: TemporalValue = DEFAULT_PREPARATION_HOLDOUT_END,
    model_params: Mapping[str, Mapping[str, Any]] | None = None,
    scale_numeric: bool = True,
    model_version: str = "1.0.0",
    parent_experiment_id: str | None = None,
    verbose: bool = True,
) -> PreparationRegressionReport:
    """Executa o experimento temporal de regressão do tempo de preparo.

    O target prep_minutes inclui pedidos entregues e cancelados.

    O instante de previsão é ORDER_CREATED. São utilizadas exclusivamente
    as features restaurant_category e is_peak.

    Os modelos são comparados nas janelas de validação temporal expansiva.
    A seleção considera a média simples do MAE das janelas; o RMSE médio
    e o nome do modelo são critérios secundários.

    A importância temporal por permutação é calculada para o modelo
    selecionado, separadamente em cada janela de validação, utilizando
    neg_mean_absolute_error e dez repetições por feature. O holdout não
    participa do cálculo da importância.

    Depois da seleção e da análise de importância, o modelo escolhido
    é ajustado novamente utilizando todo o período permitido pelo
    holdout_train_end. O holdout é avaliado uma única vez.

    ``model_version`` identifica semanticamente a versão do modelo persistido.
    ``parent_experiment_id`` vincula o experimento a uma execução anterior
    concluída e compatível, com artefato íntegro no momento da criação do filho.

    Args:
        experiment_id: Identificador único do experimento.
        dataset: Dataset de delivery já carregado e validado.
        history_store: Repositório de histórico. Quando None, utiliza
            o armazenamento padrão do projeto.
        artifact_store: Repositório de artefatos. Quando None, utiliza
            o diretório padrão do projeto.
        model_names: Modelos candidatos. São aceitos linear_regression
            e ridge. Os baselines mean e median são adicionados
            automaticamente à comparação.
        random_seed: Semente utilizada pelos estimadores e permutações.
        validation_windows: Janelas temporais de validação expansiva.
        holdout_train_end: Última data permitida no treino final.
        holdout_start: Primeira data permitida no holdout.
        holdout_end: Última data permitida no holdout.
        model_params: Parâmetros opcionais por modelo candidato.
        scale_numeric: Indica se as features numéricas devem ser escaladas.
        model_version: Versão semântica do modelo persistido.
        parent_experiment_id: Identificador opcional de um experimento pai
            concluído, compatível com dataset, target e instante de previsão.
        verbose: Habilita mensagens de andamento.

    Returns:
        PreparationRegressionReport com seleção, importância temporal,
        métricas e referência do artefato.

    Raises:
        TypeError: Quando os argumentos possuem tipos incompatíveis.
        ValueError: Quando a configuração ou os dados são inválidos.
        Exception: Quando ocorre uma falha no treinamento, avaliação,
            cálculo de importância, persistência ou histórico.
    """

    normalized_id = _validate_experiment_id(experiment_id)

    if parent_experiment_id is not None:
        parent_experiment_id = _validate_experiment_id(parent_experiment_id)
        if parent_experiment_id == normalized_id:
            raise ValueError("Um experimento não pode ser seu próprio experimento pai.")

    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("'model_version' deve ser uma versão semântica não vazia.")
    normalized_model_version = model_version.strip()

    seed = _validate_random_seed(random_seed)
    candidates = _validate_model_names(model_names)
    windows = _validate_validation_windows(validation_windows)

    params_by_model = _validate_model_params(
        model_params,
        model_names=candidates,
    )

    if not isinstance(scale_numeric, bool):
        raise TypeError("'scale_numeric' deve ser booleano.")

    if not isinstance(verbose, bool):
        raise TypeError("'verbose' deve ser booleano.")

    if not isinstance(dataset, DeliveryDataset):
        raise TypeError("'dataset' deve ser DeliveryDataset.")

    history = ExperimentHistoryStore() if history_store is None else history_store

    artifacts = ArtifactStore() if artifact_store is None else artifact_store

    # As features e o target são preparados antes de registrar o experimento.
    # Assim, falhas de estrutura ou alinhamento não deixam registros pendentes.
    frame, feature_names = _build_preparation_model_frame(dataset)

    validation_splits = expanding_window_splits(
        frame,
        time_column=PREPARATION_TIME_COLUMN,
        test_windows=windows,
    )

    holdout_split = temporal_train_test_split(
        frame,
        time_column=PREPARATION_TIME_COLUMN,
        train_end=holdout_train_end,
        test_start=holdout_start,
        test_end=holdout_end,
    )

    # A validação precisa permanecer inteiramente anterior ao holdout.
    holdout_start_timestamp = pd.Timestamp(holdout_start)
    holdout_train_end_timestamp = _inclusive_timestamp(holdout_train_end)

    for index, split in enumerate(validation_splits):
        if split.test_end > holdout_train_end_timestamp:
            raise ValueError(
                f"A janela de validação {index} ultrapassa "
                "o limite temporal permitido para o treino do holdout."
            )

        if split.test_end >= holdout_start_timestamp:
            raise ValueError(
                f"A janela de validação {index} alcança o período do holdout."
            )

    if holdout_split.train_end >= holdout_split.test_start:
        raise ValueError("O treino e o holdout apresentam sobreposição temporal.")

    normalized_parent_id = _validate_parent_experiment(
        history,
        artifacts,
        parent_experiment_id=parent_experiment_id,
        experiment_id=normalized_id,
        dataset_name=dataset.metadata.name,
        dataset_version=dataset.metadata.version,
        dataset_fingerprint=dataset.metadata.fingerprint,
        target=PREPARATION_TIME_TARGET_NAME,
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    code_version = _resolve_code_version()

    published_path = artifacts.root / normalized_id
    if published_path.exists() or published_path.is_symlink():
        raise ValueError(
            f"O identificador '{normalized_id}' já possui um diretório de artefato."
        )

    feature_definitions = get_preparation_feature_definitions()

    feature_importance_configuration = {
        "method": PREPARATION_FEATURE_IMPORTANCE_METHOD,
        "scoring": PREPARATION_FEATURE_IMPORTANCE_SCORING,
        "n_repeats": DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS,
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
        name="Regressão temporal do tempo de preparo",
        task_type=MLTaskType.REGRESSION,
        dataset_name=dataset.metadata.name,
        dataset_fingerprint=dataset.metadata.fingerprint,
        target=PREPARATION_TIME_TARGET_NAME,
        prediction_moment=PredictionMoment.ORDER_CREATED,
        features=feature_definitions,
        algorithm="preparation_time_temporal_model_selection",
        random_seed=seed,
        generator_version=dataset.metadata.generator_version,
        code_version=code_version,
        model_version=normalized_model_version,
        parent_experiment_id=normalized_parent_id,
        hyperparameters={
            "candidate_models": list(candidates),
            "baseline_models": list(PREPARATION_BASELINE_MODEL_NAMES),
            "model_params": params_by_model,
            "validation_windows": [
                [
                    _format_temporal_value(start),
                    _format_temporal_value(end),
                ]
                for start, end in windows
            ],
            "selection_metric": "mean_validation_mae",
            "selection_tie_breakers": [
                "mean_validation_rmse",
                "model_name",
            ],
            "holdout_train_end": _format_temporal_value(holdout_train_end),
            "holdout_start": _format_temporal_value(holdout_start),
            "holdout_end": _format_temporal_value(holdout_end),
            "scale_numeric": scale_numeric,
            "prediction_moment": PredictionMoment.ORDER_CREATED.value,
            "excluded_features": [
                "prep_minutes",
                "status",
                "delivery_minutes",
                "customer_rating",
                "distance_km",
                "vehicle",
                "is_raining",
            ],
            "feature_importance": feature_importance_configuration,
        },
        allow_retrospective_features=False,
        dataset_version=dataset.metadata.version,
    )

    history.create_experiment(config)

    artifact_metadata: ArtifactMetadata | None = None
    experiment_started_at = time.perf_counter()

    try:
        history.start_experiment(normalized_id)

        model_order = (
            *PREPARATION_BASELINE_MODEL_NAMES,
            *candidates,
        )

        total_fits = len(model_order) * len(validation_splits)

        _emit_progress(
            f"Validação iniciada: {len(model_order)} modelos, "
            f"{len(validation_splits)} janelas e {total_fits} ajustes.",
            enabled=verbose,
        )

        _emit_progress(
            f"Holdout reservado: treino com {holdout_split.train_size:,} "
            f"pedidos até {holdout_split.train_end}; teste com "
            f"{holdout_split.test_size:,} pedidos entre "
            f"{holdout_split.test_start} e {holdout_split.test_end}.",
            enabled=verbose,
        )

        model_results: list[PreparationModelResult] = []

        for model_index, model_name in enumerate(model_order, start=1):
            model_started_at = time.perf_counter()

            window_metrics: list[Mapping[str, float | int | None]] = []

            for window_index, split in enumerate(validation_splits, start=1):
                metrics, _ = _fit_and_evaluate(
                    model_name,
                    split=split,
                    feature_names=feature_names,
                    random_seed=seed,
                    scale_numeric=scale_numeric,
                    model_params=params_by_model.get(model_name, {}),
                )

                window_metrics.append(metrics)

                _emit_progress(
                    f"{model_name}: janela {window_index}/"
                    f"{len(validation_splits)} concluída "
                    f"(MAE={metrics['mae']:.4f}; RMSE={metrics['rmse']:.4f}).",
                    enabled=verbose,
                )

            mean_mae = float(
                np.mean([float(metrics["mae"]) for metrics in window_metrics])
            )

            mean_rmse = float(
                np.mean([float(metrics["rmse"]) for metrics in window_metrics])
            )

            elapsed = time.perf_counter() - model_started_at

            model_results.append(
                PreparationModelResult(
                    model_name=model_name,
                    mean_validation_mae=mean_mae,
                    mean_validation_rmse=mean_rmse,
                    validation_metrics=tuple(window_metrics),
                    fit_seconds=elapsed,
                )
            )

            _emit_progress(
                f"Modelo {model_index}/{len(model_order)} concluído: "
                f"{model_name}; MAE médio={mean_mae:.4f}; "
                f"RMSE médio={mean_rmse:.4f}; tempo={elapsed:.2f}s.",
                enabled=verbose,
            )

        ranked_results = tuple(
            sorted(
                model_results,
                key=lambda result: (
                    result.mean_validation_mae,
                    result.mean_validation_rmse,
                    result.model_name,
                ),
            )
        )

        selected_result = _select_best_model(ranked_results)

        _emit_progress(
            f"Modelo selecionado: {selected_result.model_name}; "
            f"MAE médio de validação={selected_result.mean_validation_mae:.4f}; "
            f"RMSE médio={selected_result.mean_validation_rmse:.4f}.",
            enabled=verbose,
        )

        # A importância é calculada antes do ajuste final. O helper recebe
        # exclusivamente os splits de validação; não recebe holdout_split.
        _emit_progress(
            f"Calculando importância temporal por permutação para "
            f"{selected_result.model_name}.",
            enabled=verbose,
        )

        feature_importance_results = _calculate_temporal_permutation_importance(
            selected_result.model_name,
            validation_splits,
            feature_names=feature_names,
            random_seed=seed,
            scale_numeric=scale_numeric,
            model_params=params_by_model.get(
                selected_result.model_name,
                {},
            ),
            verbose=verbose,
        )

        _emit_progress(
            f"Importância temporal concluída: "
            f"{len(feature_importance_results)} features consolidadas.",
            enabled=verbose,
        )

        # O modelo selecionado é ajustado novamente somente com o treino
        # permitido pelo holdout. Nenhuma observação do teste participa do fit.
        X_holdout_train = holdout_split.train.loc[:, list(feature_names)]
        y_holdout_train = holdout_split.train[PREPARATION_TIME_TARGET_NAME].to_numpy(
            dtype=np.float64
        )

        X_holdout_test = holdout_split.test.loc[:, list(feature_names)]
        y_holdout_test = holdout_split.test[PREPARATION_TIME_TARGET_NAME].to_numpy(
            dtype=np.float64
        )

        selected_estimator = _build_estimator(
            selected_result.model_name,
            X_train=X_holdout_train,
            random_seed=seed,
            scale_numeric=scale_numeric,
            model_params=params_by_model.get(
                selected_result.model_name,
                {},
            ),
        )

        final_fit_started_at = time.perf_counter()

        selected_estimator.fit(
            X_holdout_train,
            y_holdout_train,
        )

        final_fit_seconds = time.perf_counter() - final_fit_started_at

        holdout_predictions = np.asarray(
            selected_estimator.predict(X_holdout_test),
            dtype=np.float64,
        )

        if holdout_predictions.ndim != 1 or len(holdout_predictions) != len(
            y_holdout_test
        ):
            raise ValueError(
                "O modelo selecionado retornou previsões com formato inválido."
            )

        if not np.isfinite(holdout_predictions).all():
            raise ValueError("O modelo selecionado retornou previsões não finitas.")

        holdout_metrics = calculate_regression_metrics(
            y_holdout_test,
            holdout_predictions,
        )

        residuals = holdout_predictions - y_holdout_test

        holdout_metrics = {
            **holdout_metrics,
            "mean_residual": float(np.mean(residuals)),
            "residual_std": (
                float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0
            ),
            "min_prediction": float(np.min(holdout_predictions)),
            "max_prediction": float(np.max(holdout_predictions)),
        }

        _emit_progress(
            f"Holdout concluído: MAE={holdout_metrics['mae']:.4f}; "
            f"RMSE={holdout_metrics['rmse']:.4f}; "
            f"R²={holdout_metrics['r2']}; "
            f"tempo do ajuste final={final_fit_seconds:.2f}s.",
            enabled=verbose,
        )

        artifact_metadata = artifacts.save_model(
            selected_estimator,
            experiment_id=normalized_id,
            model_name=selected_result.model_name,
            task_type=MLTaskType.REGRESSION.value,
            dataset_name=dataset.metadata.name,
            dataset_version=dataset.metadata.version,
            dataset_fingerprint=dataset.metadata.fingerprint,
            feature_names=feature_names,
            hyperparameters={
                "model_params": params_by_model.get(
                    selected_result.model_name,
                    {},
                ),
                "selection_metric": "mean_validation_mae",
                "mean_validation_mae": selected_result.mean_validation_mae,
                "mean_validation_rmse": selected_result.mean_validation_rmse,
                "validation_windows": [
                    [
                        _format_temporal_value(start),
                        _format_temporal_value(end),
                    ]
                    for start, end in windows
                ],
                "scale_numeric": scale_numeric,
                "final_fit_seconds": final_fit_seconds,
                "feature_importance": {
                    **feature_importance_configuration,
                    "model_name": selected_result.model_name,
                    "results": _feature_importance_payload(feature_importance_results),
                },
            },
            random_seed=seed,
            model_version=normalized_model_version,
            parent_experiment_id=normalized_parent_id,
        )

        artifact_path = str(artifacts.root / normalized_id)

        report = PreparationRegressionReport(
            experiment_id=normalized_id,
            selected_model_name=selected_result.model_name,
            feature_names=feature_names,
            model_results=ranked_results,
            validation_windows=tuple(
                (
                    _format_temporal_value(start),
                    _format_temporal_value(end),
                )
                for start, end in windows
            ),
            validation_row_counts=tuple(split.test_size for split in validation_splits),
            holdout_metrics=holdout_metrics,
            holdout_train_rows=holdout_split.train_size,
            holdout_test_rows=holdout_split.test_size,
            holdout_train_start=holdout_split.train_start,
            holdout_train_end=holdout_split.train_end,
            holdout_test_start=holdout_split.test_start,
            holdout_test_end=holdout_split.test_end,
            artifact_path=artifact_path,
            elapsed_seconds=(time.perf_counter() - experiment_started_at),
            feature_importance=feature_importance_results,
            feature_importance_model=selected_result.model_name,
            feature_importance_method=PREPARATION_FEATURE_IMPORTANCE_METHOD,
            feature_importance_scoring=PREPARATION_FEATURE_IMPORTANCE_SCORING,
            feature_importance_repeats=(DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS),
        )

        history.finish_experiment(
            MLExperimentResult(
                experiment_id=normalized_id,
                status=ExperimentStatus.COMPLETED,
                metrics=_history_metrics(
                    selected_result=selected_result,
                    holdout_metrics=holdout_metrics,
                    feature_importance=feature_importance_results,
                ),
                artifact_path=artifact_path,
                error_message=None,
            )
        )

        _emit_progress(
            f"Experimento concluído: modelo={selected_result.model_name}; "
            f"artefato={artifact_path}; "
            f"tempo total={report.elapsed_seconds:.2f}s.",
            enabled=verbose,
        )

        return report

    except KeyboardInterrupt as exc:
        _cleanup_after_error(
            history_store=history,
            artifact_store=artifacts,
            experiment_id=normalized_id,
            artifact_metadata=artifact_metadata,
            status=ExperimentStatus.CANCELLED,
            original_error=exc,
        )
        raise

    except Exception as exc:
        _cleanup_after_error(
            history_store=history,
            artifact_store=artifacts,
            experiment_id=normalized_id,
            artifact_metadata=artifact_metadata,
            status=ExperimentStatus.FAILED,
            original_error=exc,
        )
        raise


__all__ = [
    "DEFAULT_PREPARATION_FEATURE_IMPORTANCE_REPEATS",
    "DEFAULT_PREPARATION_HOLDOUT_END",
    "DEFAULT_PREPARATION_HOLDOUT_START",
    "DEFAULT_PREPARATION_HOLDOUT_TRAIN_END",
    "DEFAULT_PREPARATION_MODEL_NAMES",
    "DEFAULT_PREPARATION_VALIDATION_WINDOWS",
    "PREPARATION_BASELINE_MODEL_NAMES",
    "PREPARATION_FEATURE_IMPORTANCE_METHOD",
    "PREPARATION_FEATURE_IMPORTANCE_SCORING",
    "PREPARATION_TIME_COLUMN",
    "PreparationFeatureImportanceResult",
    "PreparationFeatureImportanceWindowResult",
    "PreparationModelResult",
    "PreparationRegressionReport",
    "run_preparation_time_regression_experiment",
]
