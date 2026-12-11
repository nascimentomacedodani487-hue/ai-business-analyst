"""Detecção e análise exploratória de anomalias nos resíduos de entrega.

Responsabilidades:
- Reutilizar previsões individuais de um experimento de regressão existente.
- Calcular resíduos como valor observado menos previsão.
- Detectar observações atípicas por Z-score, IQR e MAD.
- Comparar opcionalmente os métodos estatísticos com Isolation Forest.
- Investigar resíduos por cidade e restaurante.
- Preservar a rastreabilidade do experimento e do dataset.
- Produzir relatórios imutáveis.

Os identificadores de restaurante, nomes e categorias são utilizados
exclusivamente para enriquecimento e agrupamento após as previsões.
Eles não são utilizados como features ou para recalcular o modelo.

Os limites estatísticos são calculados sobre os resíduos do próprio
holdout. O resultado é um diagnóstico exploratório retrospectivo,
não um detector operacional calibrado previamente.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .datasets import DeliveryDataset, calculate_dataset_fingerprint
from .regression_runner import RegressionExperimentReport, RegressionPrediction

DEFAULT_ZSCORE_THRESHOLD = 3.0
DEFAULT_IQR_MULTIPLIER = 1.5
DEFAULT_MAD_THRESHOLD = 3.5

_MAD_NORMAL_CONSISTENCY = 0.6744897501960817
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_METHOD_NAMES = frozenset(
    {
        "zscore",
        "iqr",
        "mad",
    }
)
_ISOLATION_FOREST_METHOD = "isolation_forest"
_DETECTOR_NAMES = _METHOD_NAMES | {_ISOLATION_FOREST_METHOD}

_GROUP_DIMENSIONS = frozenset({"city", "restaurant"})


# ---------------------------------------------------------------------------
# Validação dos parâmetros e dos resíduos
# ---------------------------------------------------------------------------


def _validate_positive_threshold(value: object, name: str) -> float:
    """Valida um parâmetro estatístico estritamente positivo."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(f"'{name}' deve ser numérico.")

    normalized = float(value)

    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"'{name}' deve ser finito e maior que zero.")

    return normalized


def _validate_non_negative_integer(value: object, name: str) -> int:
    """Valida um inteiro não negativo, sem aceitar booleanos."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise TypeError(f"'{name}' deve ser um inteiro.")

    normalized = int(value)

    if normalized < 0:
        raise ValueError(f"'{name}' não pode ser negativo.")

    return normalized


def _validate_isolation_forest_configuration(
    *,
    contamination: object,
    n_estimators: object,
    max_samples: object,
    random_state: object,
    sample_count: int,
) -> tuple[float, int, str | int | float, int]:
    """Valida e normaliza os parâmetros públicos do Isolation Forest."""

    normalized_contamination = _validate_positive_threshold(
        contamination,
        "isolation_forest_contamination",
    )

    if normalized_contamination > 0.5:
        raise ValueError(
            "'isolation_forest_contamination' deve ser menor ou igual a 0.5."
        )

    normalized_n_estimators = _validate_non_negative_integer(
        n_estimators,
        "isolation_forest_n_estimators",
    )

    if normalized_n_estimators == 0:
        raise ValueError("'isolation_forest_n_estimators' deve ser positivo.")

    normalized_random_state = _validate_non_negative_integer(
        random_state,
        "isolation_forest_random_state",
    )

    if isinstance(max_samples, str):
        if max_samples != "auto":
            raise ValueError(
                "'isolation_forest_max_samples' deve ser 'auto', inteiro "
                "positivo ou fração entre zero e um."
            )
        normalized_max_samples: str | int | float = "auto"
    elif isinstance(max_samples, (bool, np.bool_)):
        raise TypeError("'isolation_forest_max_samples' não pode ser booleano.")
    elif isinstance(max_samples, (int, np.integer)):
        normalized_max_samples = int(max_samples)

        if normalized_max_samples < 1 or normalized_max_samples > sample_count:
            raise ValueError(
                "'isolation_forest_max_samples' inteiro deve estar entre 1 "
                "e a quantidade de amostras."
            )
    elif isinstance(max_samples, (float, np.floating)):
        normalized_max_samples = float(max_samples)

        if (
            not math.isfinite(normalized_max_samples)
            or not 0.0 < normalized_max_samples <= 1.0
        ):
            raise ValueError(
                "'isolation_forest_max_samples' fracionário deve estar "
                "no intervalo (0, 1]."
            )
    else:
        raise TypeError(
            "'isolation_forest_max_samples' deve ser 'auto', inteiro ou float."
        )

    if sample_count < 2:
        raise ValueError(
            "Isolation Forest requer pelo menos duas observações no holdout."
        )

    return (
        normalized_contamination,
        normalized_n_estimators,
        normalized_max_samples,
        normalized_random_state,
    )


def _validate_regression_report(
    regression_report: RegressionExperimentReport,
) -> tuple[RegressionPrediction, ...]:
    """Valida o relatório e recupera as previsões individuais do holdout."""

    if not isinstance(regression_report, RegressionExperimentReport):
        raise TypeError("'regression_report' deve ser RegressionExperimentReport.")

    if (
        not isinstance(regression_report.experiment_id, str)
        or not regression_report.experiment_id.strip()
    ):
        raise ValueError("O relatório não possui um experiment_id válido.")

    if (
        not isinstance(regression_report.dataset_version, str)
        or not regression_report.dataset_version.strip()
    ):
        raise ValueError("O relatório possui uma versão de dataset inválida.")

    if not _SHA256_PATTERN.fullmatch(regression_report.dataset_fingerprint):
        raise ValueError("O relatório possui um fingerprint de dataset inválido.")

    if (
        not isinstance(regression_report.selected_model, str)
        or not regression_report.selected_model.strip()
    ):
        raise ValueError("O relatório não possui um modelo selecionado válido.")

    predictions = tuple(regression_report.holdout_predictions)

    if not predictions:
        raise ValueError("O relatório não possui previsões individuais de holdout.")

    expected_count = regression_report.holdout.test_count

    if len(predictions) != expected_count:
        raise ValueError(
            "A quantidade de previsões individuais não corresponde "
            "à quantidade de observações do holdout."
        )

    observed_ids: set[int | str] = set()

    field_labels = {
        "order_timestamp": "timestamp",
        "city": "cidade",
        "vehicle": "veículo",
    }

    for prediction in predictions:
        if not isinstance(prediction, RegressionPrediction):
            raise TypeError("Todas as previsões devem ser RegressionPrediction.")

        order_id = prediction.order_id

        if isinstance(order_id, bool) or not isinstance(order_id, (int, str)):
            raise ValueError("Uma previsão possui order_id inválido.")

        if isinstance(order_id, str) and not order_id.strip():
            raise ValueError("Uma previsão possui order_id vazio.")

        if order_id in observed_ids:
            raise ValueError(f"O relatório possui order_id duplicado: {order_id!r}.")

        observed_ids.add(order_id)

        for name, label in field_labels.items():
            value = getattr(prediction, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"A previsão do pedido {order_id!r} possui {label} inválido."
                )

        if not isinstance(prediction.is_raining, (bool, np.bool_)):
            raise ValueError(
                f"A previsão do pedido {order_id!r} possui indicador de chuva inválido."
            )

        for name in ("observed_minutes", "predicted_minutes"):
            value = getattr(prediction, name)

            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"'{name}' da previsão {order_id!r} deve ser numérico.")

            if not math.isfinite(float(value)):
                raise ValueError(f"'{name}' da previsão {order_id!r} deve ser finito.")

    return predictions


def _validate_dataset_identity(
    dataset: DeliveryDataset,
    regression_report: RegressionExperimentReport,
) -> dict[str, object]:
    """Valida identidade, conteúdo, fingerprints e contagens do dataset."""

    if not isinstance(dataset, DeliveryDataset):
        raise TypeError("'dataset' deve ser DeliveryDataset.")

    if dataset.metadata.version != regression_report.dataset_version:
        raise ValueError(
            "A versão do dataset não corresponde à versão do experimento de regressão."
        )

    if dataset.metadata.fingerprint != regression_report.dataset_fingerprint:
        raise ValueError(
            "O fingerprint do dataset não corresponde ao fingerprint "
            "do experimento de regressão."
        )

    tables = {
        table_name: dataset.get_table(table_name) for table_name in dataset.table_names
    }

    fingerprint = calculate_dataset_fingerprint(
        tables,
        algorithm=dataset.metadata.fingerprint_algorithm,
        dataset_version=dataset.metadata.version,
    )

    if fingerprint.sha256 != dataset.metadata.fingerprint:
        raise ValueError(
            "O conteúdo do DeliveryDataset não corresponde ao fingerprint dos metadados."
        )

    if dict(fingerprint.table_sha256) != dict(dataset.metadata.table_fingerprints):
        raise ValueError(
            "Os fingerprints das tabelas não correspondem aos metadados do dataset."
        )

    actual_row_counts = {table_name: len(table) for table_name, table in tables.items()}

    if actual_row_counts != dict(dataset.metadata.row_counts):
        raise ValueError(
            "As contagens das tabelas não correspondem aos metadados do dataset."
        )

    return {
        "orders": tables["orders"],
        "restaurants": tables["restaurants"],
    }


def _build_restaurant_metadata_lookup(
    dataset: DeliveryDataset,
    regression_report: RegressionExperimentReport,
    predictions: tuple[RegressionPrediction, ...],
) -> dict[int | str, dict[str, object]]:
    """Relaciona previsões a restaurantes por order_id após o holdout."""

    tables = _validate_dataset_identity(dataset, regression_report)

    orders = tables["orders"]
    restaurants = tables["restaurants"]

    required_order_columns = {
        "order_id",
        "restaurant_id",
        "city",
        "status",
    }
    required_restaurant_columns = {
        "restaurant_id",
        "name",
        "category",
        "city",
    }

    if not required_order_columns.issubset(orders.columns):
        raise ValueError(
            "A tabela orders não possui todas as colunas necessárias "
            "para relacionar pedidos e restaurantes."
        )

    if not required_restaurant_columns.issubset(restaurants.columns):
        raise ValueError(
            "A tabela restaurants não possui todas as colunas necessárias "
            "para enriquecer os registros."
        )

    if orders["order_id"].duplicated().any():
        raise ValueError("A tabela orders possui order_id duplicado.")

    if restaurants["restaurant_id"].duplicated().any():
        raise ValueError("A tabela restaurants possui restaurant_id duplicado.")

    delivered_orders = orders.loc[
        orders["status"].eq("delivered"),
        ["order_id", "restaurant_id", "city"],
    ].copy(deep=True)

    order_lookup = delivered_orders.set_index("order_id")
    restaurant_lookup = restaurants.set_index("restaurant_id")

    metadata_by_order: dict[int | str, dict[str, object]] = {}

    for prediction in predictions:
        order_id = prediction.order_id

        if order_id not in order_lookup.index:
            raise ValueError(
                f"O pedido {order_id!r} não existe entre os pedidos entregues "
                "do dataset informado."
            )

        order = order_lookup.loc[order_id]
        restaurant_id_value = order["restaurant_id"]

        if isinstance(restaurant_id_value, (bool, np.bool_)) or not isinstance(
            restaurant_id_value,
            (int, np.integer),
        ):
            raise ValueError(f"O pedido {order_id!r} possui restaurant_id inválido.")

        restaurant_id = int(restaurant_id_value)

        if restaurant_id not in restaurant_lookup.index:
            raise ValueError(
                f"O restaurante {restaurant_id!r}, relacionado ao pedido "
                f"{order_id!r}, não existe na tabela restaurants."
            )

        order_city = str(order["city"])

        if order_city != prediction.city:
            raise ValueError(
                f"A cidade da previsão do pedido {order_id!r} "
                "não corresponde à cidade da tabela orders."
            )

        restaurant = restaurant_lookup.loc[restaurant_id]

        restaurant_name = str(restaurant["name"])
        restaurant_category = str(restaurant["category"])
        restaurant_city = str(restaurant["city"])

        if not all(
            value.strip()
            for value in (
                restaurant_name,
                restaurant_category,
                restaurant_city,
            )
        ):
            raise ValueError(
                f"O restaurante {restaurant_id!r} possui metadados incompletos."
            )

        metadata_by_order[order_id] = {
            "restaurant_id": restaurant_id,
            "restaurant_name": restaurant_name,
            "restaurant_category": restaurant_category,
            "restaurant_city": restaurant_city,
        }

    return metadata_by_order


# ---------------------------------------------------------------------------
# Contratos imutáveis
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ResidualAnomalyMethodResult:
    """Resumo de um método estatístico de detecção."""

    method: str
    center: float
    scale: float
    lower_threshold: float
    upper_threshold: float
    detection_threshold: float
    flagged_count: int
    flagged_rate: float
    degenerate_scale: bool
    note: str | None = None

    def __post_init__(self) -> None:
        if self.method not in _METHOD_NAMES:
            raise ValueError("'method' representa um método desconhecido.")

        numeric_fields = (
            "center",
            "scale",
            "lower_threshold",
            "upper_threshold",
            "detection_threshold",
            "flagged_rate",
        )

        for name in numeric_fields:
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"'{name}' deve ser numérico.")

            normalized = float(value)

            if not math.isfinite(normalized):
                raise ValueError(f"'{name}' deve ser finito.")

            object.__setattr__(self, name, normalized)

        if self.scale < 0:
            raise ValueError("'scale' não pode ser negativo.")

        if self.lower_threshold > self.upper_threshold:
            raise ValueError("O limite inferior não pode superar o limite superior.")

        if self.detection_threshold <= 0:
            raise ValueError("'detection_threshold' deve ser positivo.")

        if (
            isinstance(self.flagged_count, bool)
            or not isinstance(self.flagged_count, int)
            or self.flagged_count < 0
        ):
            raise ValueError("'flagged_count' deve ser um inteiro não negativo.")

        if not 0 <= self.flagged_rate <= 1:
            raise ValueError("'flagged_rate' deve estar entre 0 e 1.")

        if not isinstance(self.degenerate_scale, bool):
            raise TypeError("'degenerate_scale' deve ser booleano.")

        if self.note is not None and (
            not isinstance(self.note, str) or not self.note.strip()
        ):
            raise ValueError("'note' deve ser None ou um texto não vazio.")


@dataclass(frozen=True, slots=True)
class ResidualAnomalyModelResult:
    """Resumo configuracional e quantitativo de um detector baseado em ML."""

    method: str
    contamination: float
    n_estimators: int
    max_samples: str | int | float
    random_state: int
    decision_score_threshold: float
    decision_score_minimum: float
    decision_score_median: float
    decision_score_mean: float
    decision_score_maximum: float
    sample_count: int
    flagged_count: int
    flagged_rate: float
    note: str

    def __post_init__(self) -> None:
        if self.method != _ISOLATION_FOREST_METHOD:
            raise ValueError("O detector de modelo informado é desconhecido.")

        contamination = _validate_positive_threshold(
            self.contamination,
            "contamination",
        )
        if contamination > 0.5:
            raise ValueError("'contamination' deve ser menor ou igual a 0.5.")
        object.__setattr__(self, "contamination", contamination)

        for name in ("n_estimators", "random_state", "sample_count", "flagged_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"'{name}' deve ser um inteiro.")

        if self.n_estimators < 1:
            raise ValueError("'n_estimators' deve ser positivo.")
        if self.random_state < 0:
            raise ValueError("'random_state' não pode ser negativo.")
        if self.sample_count < 2:
            raise ValueError("'sample_count' deve ser pelo menos dois.")
        if not 0 <= self.flagged_count <= self.sample_count:
            raise ValueError("'flagged_count' está fora do intervalo permitido.")

        if isinstance(self.max_samples, bool):
            raise TypeError("'max_samples' não pode ser booleano.")
        if isinstance(self.max_samples, str):
            if self.max_samples != "auto":
                raise ValueError("'max_samples' textual deve ser 'auto'.")
        elif isinstance(self.max_samples, int):
            if not 1 <= self.max_samples <= self.sample_count:
                raise ValueError("'max_samples' inteiro está fora do intervalo.")
        elif isinstance(self.max_samples, float):
            if not math.isfinite(self.max_samples) or not 0 < self.max_samples <= 1:
                raise ValueError("'max_samples' fracionário deve estar em (0, 1].")
        else:
            raise TypeError("'max_samples' possui tipo inválido.")

        score_fields = (
            "decision_score_threshold",
            "decision_score_minimum",
            "decision_score_median",
            "decision_score_mean",
            "decision_score_maximum",
            "flagged_rate",
        )
        for name in score_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"'{name}' deve ser numérico.")
            normalized = float(value)
            if not math.isfinite(normalized):
                raise ValueError(f"'{name}' deve ser finito.")
            object.__setattr__(self, name, normalized)

        if self.decision_score_minimum > self.decision_score_maximum:
            raise ValueError("O score mínimo não pode superar o score máximo.")
        if not 0 <= self.flagged_rate <= 1:
            raise ValueError("'flagged_rate' deve estar entre zero e um.")
        expected_rate = self.flagged_count / self.sample_count
        if not math.isclose(
            self.flagged_rate,
            expected_rate,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("'flagged_rate' não corresponde às contagens.")
        if not isinstance(self.note, str) or not self.note.strip():
            raise ValueError("'note' deve ser um texto não vazio.")


@dataclass(frozen=True, slots=True)
class ResidualAnomalyRecord:
    """Resultado dos detectores estatísticos e do Isolation Forest para um pedido."""

    order_id: int | str
    order_timestamp: str
    city: str
    vehicle: str
    observed_minutes: float
    predicted_minutes: float
    residual_minutes: float
    z_score: float
    robust_z_score: float | None
    detected_by: tuple[str, ...]
    is_anomaly: bool
    restaurant_id: int | None = None
    restaurant_name: str | None = None
    restaurant_category: str | None = None
    restaurant_city: str | None = None
    isolation_forest_score: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.order_id, bool) or not isinstance(
            self.order_id,
            (int, str),
        ):
            raise ValueError("'order_id' deve ser um inteiro ou texto.")

        if isinstance(self.order_id, str) and not self.order_id.strip():
            raise ValueError("'order_id' não pode estar vazio.")

        for name in ("order_timestamp", "city", "vehicle"):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"'{name}' deve ser um texto não vazio.")

        numeric_fields = (
            "observed_minutes",
            "predicted_minutes",
            "residual_minutes",
            "z_score",
        )

        for name in numeric_fields:
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"'{name}' deve ser numérico.")

            normalized = float(value)

            if not math.isfinite(normalized):
                raise ValueError(f"'{name}' deve ser finito.")

            object.__setattr__(self, name, normalized)

        if self.robust_z_score is not None:
            if isinstance(self.robust_z_score, (bool, np.bool_)):
                raise TypeError("'robust_z_score' não pode ser booleano.")

            robust_score = float(self.robust_z_score)

            if not math.isfinite(robust_score):
                raise ValueError("'robust_z_score' deve ser finito ou None.")

            object.__setattr__(self, "robust_z_score", robust_score)

        if self.restaurant_id is not None:
            if (
                isinstance(self.restaurant_id, bool)
                or not isinstance(self.restaurant_id, int)
                or self.restaurant_id < 0
            ):
                raise ValueError("'restaurant_id' deve ser um inteiro não negativo.")

        restaurant_fields = (
            "restaurant_name",
            "restaurant_category",
            "restaurant_city",
        )

        present_fields = [getattr(self, name) is not None for name in restaurant_fields]

        if self.restaurant_id is None:
            if any(present_fields):
                raise ValueError(
                    "Metadados de restaurante não podem existir sem restaurant_id."
                )
        else:
            if not all(present_fields):
                raise ValueError(
                    "Todos os metadados do restaurante devem estar presentes."
                )

            for name in restaurant_fields:
                value = getattr(self, name)

                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"'{name}' deve ser um texto não vazio para registros enriquecidos."
                    )

        methods = tuple(self.detected_by)

        if len(methods) != len(set(methods)):
            raise ValueError("'detected_by' não pode conter métodos duplicados.")

        if not set(methods).issubset(_DETECTOR_NAMES):
            raise ValueError("'detected_by' contém um método desconhecido.")

        if self.isolation_forest_score is not None:
            if isinstance(
                self.isolation_forest_score,
                (bool, np.bool_),
            ) or not isinstance(
                self.isolation_forest_score,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError("'isolation_forest_score' deve ser numérico ou None.")
            isolation_score = float(self.isolation_forest_score)
            if not math.isfinite(isolation_score):
                raise ValueError("'isolation_forest_score' deve ser finito.")
            object.__setattr__(self, "isolation_forest_score", isolation_score)

        if self.isolation_forest_score is None and _ISOLATION_FOREST_METHOD in methods:
            raise ValueError(
                "Um registro sinalizado pelo Isolation Forest precisa conter seu score."
            )

        if not isinstance(self.is_anomaly, bool):
            raise TypeError("'is_anomaly' deve ser booleano.")

        if self.is_anomaly != bool(methods):
            raise ValueError(
                "'is_anomaly' deve corresponder à presença de métodos detectores."
            )

        object.__setattr__(self, "detected_by", methods)

    @property
    def isolation_forest_anomaly(self) -> bool | None:
        """Indica a classificação do Isolation Forest, ou None se não executado."""

        if self.isolation_forest_score is None:
            return None
        return _ISOLATION_FOREST_METHOD in self.detected_by


@dataclass(frozen=True, slots=True)
class ResidualAnomalyGroupSummary:
    """Diagnóstico agregado dos resíduos por cidade ou restaurante."""

    dimension: str
    group_id: str
    group_name: str
    city: str
    sample_count: int
    mean_residual_minutes: float
    median_residual_minutes: float
    residual_standard_deviation_minutes: float
    mean_absolute_error_minutes: float
    p90_absolute_error_minutes: float
    positive_residual_count: int
    negative_residual_count: int
    zero_residual_count: int
    positive_anomaly_count: int
    negative_anomaly_count: int
    zscore_flagged_count: int
    iqr_flagged_count: int
    mad_flagged_count: int
    anomaly_count: int
    anomaly_rate: float
    restaurant_id: int | None = None
    restaurant_name: str | None = None
    restaurant_category: str | None = None
    isolation_forest_flagged_count: int = 0

    def __post_init__(self) -> None:
        if self.dimension not in _GROUP_DIMENSIONS:
            raise ValueError("'dimension' deve ser city ou restaurant.")

        for name in ("group_id", "group_name", "city"):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"'{name}' deve ser um texto não vazio.")

        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count <= 0
        ):
            raise ValueError("'sample_count' deve ser um inteiro positivo.")

        numeric_fields = (
            "mean_residual_minutes",
            "median_residual_minutes",
            "residual_standard_deviation_minutes",
            "mean_absolute_error_minutes",
            "p90_absolute_error_minutes",
            "anomaly_rate",
        )

        for name in numeric_fields:
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"'{name}' deve ser numérico.")

            normalized = float(value)

            if not math.isfinite(normalized):
                raise ValueError(f"'{name}' deve ser finito.")

            object.__setattr__(self, name, normalized)

        if self.residual_standard_deviation_minutes < 0:
            raise ValueError(
                "'residual_standard_deviation_minutes' não pode ser negativo."
            )

        if self.mean_absolute_error_minutes < 0:
            raise ValueError("'mean_absolute_error_minutes' não pode ser negativo.")

        if self.p90_absolute_error_minutes < 0:
            raise ValueError("'p90_absolute_error_minutes' não pode ser negativo.")

        count_fields = (
            "positive_residual_count",
            "negative_residual_count",
            "zero_residual_count",
            "positive_anomaly_count",
            "negative_anomaly_count",
            "zscore_flagged_count",
            "iqr_flagged_count",
            "mad_flagged_count",
            "anomaly_count",
            "isolation_forest_flagged_count",
        )

        for name in count_fields:
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"'{name}' deve ser um inteiro não negativo.")

        if (
            self.positive_residual_count
            + self.negative_residual_count
            + self.zero_residual_count
            != self.sample_count
        ):
            raise ValueError(
                "As contagens de resíduos positivos, negativos e zero "
                "devem somar sample_count."
            )

        if (
            self.positive_anomaly_count + self.negative_anomaly_count
            > self.anomaly_count
        ):
            raise ValueError(
                "As anomalias positivas e negativas não podem superar "
                "a quantidade total de anomalias."
            )

        if self.anomaly_count > self.sample_count:
            raise ValueError("anomaly_count não pode superar sample_count.")

        for name in (
            "zscore_flagged_count",
            "iqr_flagged_count",
            "mad_flagged_count",
            "isolation_forest_flagged_count",
        ):
            if getattr(self, name) > self.anomaly_count:
                raise ValueError(f"'{name}' não pode superar anomaly_count.")

        expected_rate = self.anomaly_count / self.sample_count

        if not math.isclose(
            self.anomaly_rate,
            expected_rate,
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError("'anomaly_rate' não corresponde às contagens.")

        if self.dimension == "city":
            if any(
                getattr(self, name) is not None
                for name in (
                    "restaurant_id",
                    "restaurant_name",
                    "restaurant_category",
                )
            ):
                raise ValueError(
                    "Um resumo por cidade não deve conter identidade de restaurante."
                )

            if self.group_id != self.city or self.group_name != self.city:
                raise ValueError(
                    "O identificador e o nome do grupo city devem corresponder à cidade."
                )

        if self.dimension == "restaurant":
            if (
                isinstance(self.restaurant_id, bool)
                or not isinstance(self.restaurant_id, int)
                or self.restaurant_id < 0
            ):
                raise ValueError(
                    "Um resumo de restaurante precisa de restaurant_id válido."
                )

            if self.group_id != str(self.restaurant_id):
                raise ValueError(
                    "group_id deve corresponder ao restaurant_id em resumos de restaurante."
                )

            if (
                not isinstance(self.restaurant_name, str)
                or not self.restaurant_name.strip()
            ):
                raise ValueError("O resumo de restaurante precisa de restaurant_name.")

            if (
                not isinstance(self.restaurant_category, str)
                or not self.restaurant_category.strip()
            ):
                raise ValueError(
                    "O resumo de restaurante precisa de restaurant_category."
                )

            if self.group_name != self.restaurant_name:
                raise ValueError("group_name deve corresponder ao nome do restaurante.")


@dataclass(frozen=True, slots=True)
class ResidualAnomalyReport:
    """Relatório consolidado da detecção e análise de anomalias."""

    experiment_id: str
    dataset_version: str
    dataset_fingerprint: str
    selected_model: str
    holdout_test_start: str
    holdout_test_end: str
    reference_distribution: str
    residual_definition: str
    methodology_note: str
    sample_count: int
    method_results: tuple[ResidualAnomalyMethodResult, ...]
    records: tuple[ResidualAnomalyRecord, ...]
    city_summaries: tuple[ResidualAnomalyGroupSummary, ...] = ()
    restaurant_summaries: tuple[ResidualAnomalyGroupSummary, ...] = ()
    isolation_forest_result: ResidualAnomalyModelResult | None = None

    def __post_init__(self) -> None:
        for name in (
            "experiment_id",
            "dataset_version",
            "selected_model",
            "holdout_test_start",
            "holdout_test_end",
            "reference_distribution",
            "residual_definition",
            "methodology_note",
        ):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"'{name}' deve ser um texto não vazio.")

        if not _SHA256_PATTERN.fullmatch(self.dataset_fingerprint):
            raise ValueError("'dataset_fingerprint' deve ser um SHA-256 válido.")

        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count <= 0
        ):
            raise ValueError("'sample_count' deve ser um inteiro positivo.")

        methods = tuple(self.method_results)
        records = tuple(self.records)
        city_summaries = tuple(self.city_summaries)
        restaurant_summaries = tuple(self.restaurant_summaries)
        isolation_forest_result = self.isolation_forest_result

        if any(
            not isinstance(result, ResidualAnomalyMethodResult) for result in methods
        ):
            raise TypeError(
                "Todos os resultados de métodos devem ser ResidualAnomalyMethodResult."
            )

        if len(methods) != 3:
            raise ValueError("O relatório deve conter os três métodos estatísticos.")

        if {result.method for result in methods} != _METHOD_NAMES:
            raise ValueError(
                "O relatório precisa conter Z-score, IQR e MAD exatamente uma vez."
            )

        if len(records) != self.sample_count:
            raise ValueError(
                "A quantidade de registros não corresponde ao sample_count."
            )

        if any(not isinstance(record, ResidualAnomalyRecord) for record in records):
            raise TypeError("Todos os registros devem ser ResidualAnomalyRecord.")

        record_ids = [record.order_id for record in records]

        if len(record_ids) != len(set(record_ids)):
            raise ValueError("O relatório possui pedidos duplicados.")

        for method_result in methods:
            observed_count = sum(
                method_result.method in record.detected_by for record in records
            )

            if observed_count != method_result.flagged_count:
                raise ValueError(
                    f"A contagem de anomalias do método "
                    f"'{method_result.method}' não corresponde aos registros."
                )

            expected_rate = observed_count / self.sample_count

            if not math.isclose(
                method_result.flagged_rate,
                expected_rate,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"A taxa de anomalias de '{method_result.method}' "
                    "não corresponde aos registros."
                )

        if any(
            not isinstance(summary, ResidualAnomalyGroupSummary)
            for summary in city_summaries
        ):
            raise TypeError("city_summaries possui um tipo de resumo inválido.")

        if any(summary.dimension != "city" for summary in city_summaries):
            raise ValueError("city_summaries deve conter somente resumos por cidade.")

        if sum(summary.sample_count for summary in city_summaries) != self.sample_count:
            raise ValueError(
                "As contagens dos resumos por cidade não correspondem ao sample_count."
            )

        restaurant_metadata_present = [
            record.restaurant_id is not None for record in records
        ]

        if any(restaurant_metadata_present) and not all(restaurant_metadata_present):
            raise ValueError(
                "O relatório não pode misturar registros enriquecidos e não enriquecidos."
            )

        if restaurant_summaries and not all(restaurant_metadata_present):
            raise ValueError(
                "Resumos por restaurante exigem metadados em todos os registros."
            )

        if any(
            not isinstance(summary, ResidualAnomalyGroupSummary)
            for summary in restaurant_summaries
        ):
            raise TypeError("restaurant_summaries possui um tipo de resumo inválido.")

        if any(summary.dimension != "restaurant" for summary in restaurant_summaries):
            raise ValueError(
                "restaurant_summaries deve conter somente resumos por restaurante."
            )

        if restaurant_summaries and (
            sum(summary.sample_count for summary in restaurant_summaries)
            != self.sample_count
        ):
            raise ValueError(
                "As contagens dos resumos por restaurante "
                "não correspondem ao sample_count."
            )

        isolation_forest_flags = [
            _ISOLATION_FOREST_METHOD in record.detected_by for record in records
        ]
        isolation_forest_scores_present = [
            record.isolation_forest_score is not None for record in records
        ]

        if isolation_forest_result is None:
            if any(isolation_forest_flags) or any(isolation_forest_scores_present):
                raise ValueError(
                    "Registros não podem conter scores do Isolation Forest "
                    "sem um resultado do modelo no relatório."
                )
        else:
            if not isinstance(isolation_forest_result, ResidualAnomalyModelResult):
                raise TypeError(
                    "isolation_forest_result deve ser ResidualAnomalyModelResult."
                )
            if not all(isolation_forest_scores_present):
                raise ValueError(
                    "Todos os registros devem conter score quando Isolation Forest "
                    "é executado."
                )
            observed_flagged_count = sum(isolation_forest_flags)
            if observed_flagged_count != isolation_forest_result.flagged_count:
                raise ValueError(
                    "A contagem do Isolation Forest não corresponde aos registros."
                )
            if isolation_forest_result.sample_count != self.sample_count:
                raise ValueError(
                    "A quantidade de amostras do Isolation Forest não corresponde "
                    "ao sample_count."
                )

        object.__setattr__(self, "method_results", methods)
        object.__setattr__(self, "records", records)
        object.__setattr__(self, "city_summaries", city_summaries)
        object.__setattr__(self, "restaurant_summaries", restaurant_summaries)
        object.__setattr__(self, "isolation_forest_result", isolation_forest_result)

    @property
    def anomaly_count(self) -> int:
        """Quantidade de pedidos sinalizados por pelo menos um método."""

        return sum(record.is_anomaly for record in self.records)

    @property
    def anomaly_rate(self) -> float:
        """Proporção de pedidos sinalizados por pelo menos um método."""

        return self.anomaly_count / self.sample_count

    @property
    def anomalous_records(self) -> tuple[ResidualAnomalyRecord, ...]:
        """Retorna somente os pedidos identificados como anômalos."""

        return tuple(record for record in self.records if record.is_anomaly)

    @property
    def method_agreement_count(self) -> int:
        """Quantidade de pedidos sinalizados pelos três métodos estatísticos."""

        return sum(
            _METHOD_NAMES.issubset(record.detected_by) for record in self.records
        )

    @property
    def all_detectors_agreement_count(self) -> int:
        """Quantidade de pedidos sinalizados por todos os detectores executados."""

        expected_detectors = (
            _DETECTOR_NAMES
            if self.isolation_forest_result is not None
            else _METHOD_NAMES
        )
        return sum(
            expected_detectors.issubset(record.detected_by) for record in self.records
        )

    @property
    def isolation_forest_anomaly_count(self) -> int:
        """Quantidade de pedidos sinalizados pelo Isolation Forest, ou zero."""

        if self.isolation_forest_result is None:
            return 0
        return self.isolation_forest_result.flagged_count

    @property
    def restaurant_analysis_available(self) -> bool:
        """Indica se o relatório foi enriquecido com a tabela restaurants."""

        return bool(self.restaurant_summaries)


# ---------------------------------------------------------------------------
# Cálculo dos métodos estatísticos
# ---------------------------------------------------------------------------


def _build_method_result(
    *,
    method: str,
    center: float,
    scale: float,
    lower_threshold: float,
    upper_threshold: float,
    detection_threshold: float,
    flags: np.ndarray,
    sample_count: int,
    degenerate_scale: bool,
    note: str | None = None,
) -> ResidualAnomalyMethodResult:
    flagged_count = int(np.count_nonzero(flags))

    return ResidualAnomalyMethodResult(
        method=method,
        center=center,
        scale=scale,
        lower_threshold=lower_threshold,
        upper_threshold=upper_threshold,
        detection_threshold=detection_threshold,
        flagged_count=flagged_count,
        flagged_rate=flagged_count / sample_count,
        degenerate_scale=bool(degenerate_scale),
        note=note,
    )


def _calculate_zscore(
    residuals: np.ndarray,
    *,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, ResidualAnomalyMethodResult]:
    """Detecta valores afastados da média por múltiplos desvios-padrão."""

    center = float(np.mean(residuals))
    scale = float(np.std(residuals, ddof=0))

    numerical_tolerance = np.finfo(np.float64).eps * max(1.0, abs(center)) * 32

    degenerate = bool(scale <= numerical_tolerance)

    if degenerate:
        scores = np.zeros(len(residuals), dtype=np.float64)
        flags = np.zeros(len(residuals), dtype=bool)
        lower = center
        upper = center
        note = (
            "Desvio-padrão numericamente nulo. "
            "O Z-score não identifica observações neste conjunto."
        )
    else:
        scores = (residuals - center) / scale
        flags = np.abs(scores) > threshold
        lower = center - threshold * scale
        upper = center + threshold * scale
        note = None

    result = _build_method_result(
        method="zscore",
        center=center,
        scale=scale,
        lower_threshold=float(lower),
        upper_threshold=float(upper),
        detection_threshold=threshold,
        flags=flags,
        sample_count=len(residuals),
        degenerate_scale=degenerate,
        note=note,
    )

    return flags, scores, result


def _calculate_iqr(
    residuals: np.ndarray,
    *,
    multiplier: float,
) -> tuple[np.ndarray, ResidualAnomalyMethodResult]:
    """Detecta observações fora dos limites de Tukey."""

    q1, q3 = np.quantile(
        residuals,
        (0.25, 0.75),
    )

    q1 = float(q1)
    q3 = float(q3)

    interquartile_range = q3 - q1

    lower = q1 - multiplier * interquartile_range
    upper = q3 + multiplier * interquartile_range

    flags = (residuals < lower) | (residuals > upper)

    degenerate = bool(
        interquartile_range
        <= (np.finfo(np.float64).eps * max(1.0, abs(q1), abs(q3)) * 32)
    )

    note = None

    if degenerate:
        note = (
            "Intervalo interquartil numericamente nulo. "
            "Observações diferentes dos limites centrais podem ser sinalizadas."
        )

    result = _build_method_result(
        method="iqr",
        center=float(np.median(residuals)),
        scale=float(interquartile_range),
        lower_threshold=float(lower),
        upper_threshold=float(upper),
        detection_threshold=multiplier,
        flags=flags,
        sample_count=len(residuals),
        degenerate_scale=degenerate,
        note=note,
    )

    return flags, result


def _calculate_mad(
    residuals: np.ndarray,
    *,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray | None, ResidualAnomalyMethodResult]:
    """Detecta valores extremos utilizando desvio absoluto mediano.

    O MAD é convertido em um z-score robusto por meio da constante
    de consistência normal 0.6744897501960817.

    Quando o MAD é numericamente nulo, o score robusto é indisponível.
    Nesse caso, são sinalizadas diferenças em relação à mediana acima
    de uma tolerância numérica pequena e documentada.
    """

    center = float(np.median(residuals))
    absolute_deviations = np.abs(residuals - center)
    mad = float(np.median(absolute_deviations))

    numerical_tolerance = np.finfo(np.float64).eps * max(1.0, abs(center)) * 32

    degenerate = bool(mad <= numerical_tolerance)

    if degenerate:
        robust_scores = None
        flags = absolute_deviations > numerical_tolerance
        lower = center - numerical_tolerance
        upper = center + numerical_tolerance
        note = (
            "MAD numericamente nulo. O score robusto é indisponível; "
            "a detecção utiliza divergência em relação à mediana "
            "acima da tolerância numérica."
        )
    else:
        robust_scores = _MAD_NORMAL_CONSISTENCY * (residuals - center) / mad

        flags = np.abs(robust_scores) > threshold

        distance = threshold * mad / _MAD_NORMAL_CONSISTENCY
        lower = center - distance
        upper = center + distance
        note = None

    result = _build_method_result(
        method="mad",
        center=center,
        scale=mad,
        lower_threshold=float(lower),
        upper_threshold=float(upper),
        detection_threshold=threshold,
        flags=flags,
        sample_count=len(residuals),
        degenerate_scale=degenerate,
        note=note,
    )

    return flags, robust_scores, result


def _calculate_isolation_forest(
    residuals: np.ndarray,
    *,
    contamination: float,
    n_estimators: int,
    max_samples: str | int | float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, ResidualAnomalyModelResult]:
    """Aplica Isolation Forest univariado aos resíduos assinados.

    O score retornado é ``decision_function``: valores negativos representam
    observações classificadas como anomalias. A fronteira de decisão é zero.
    O modelo não depende de escala, mas é sensível à contaminação informada.
    """

    from sklearn.ensemble import IsolationForest

    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,
    )
    values = residuals.reshape(-1, 1)
    model.fit(values)

    predictions = model.predict(values)
    decision_scores = np.asarray(model.decision_function(values), dtype=np.float64)

    if not np.isfinite(decision_scores).all():
        raise RuntimeError("Isolation Forest produziu decision scores não finitos.")

    flags = predictions == -1
    flagged_count = int(np.count_nonzero(flags))
    result = ResidualAnomalyModelResult(
        method=_ISOLATION_FOREST_METHOD,
        contamination=contamination,
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=random_state,
        decision_score_threshold=0.0,
        decision_score_minimum=float(np.min(decision_scores)),
        decision_score_median=float(np.median(decision_scores)),
        decision_score_mean=float(np.mean(decision_scores)),
        decision_score_maximum=float(np.max(decision_scores)),
        sample_count=len(residuals),
        flagged_count=flagged_count,
        flagged_rate=flagged_count / len(residuals),
        note=(
            "Isolation Forest univariado aplicado ao resíduo assinado. "
            "Valores de decision_function abaixo de zero são anomalias. "
            "A contaminação define a proporção esperada de observações atípicas; "
            "o resultado deve ser comparado aos métodos estatísticos e não "
            "interpretado isoladamente como verdade operacional."
        ),
    )
    return flags, decision_scores, result


# ---------------------------------------------------------------------------
# Enriquecimento dos registros e análise por grupos
# ---------------------------------------------------------------------------


def _build_record_metadata(
    order_id: int | str,
    metadata_by_order: dict[int | str, dict[str, object]] | None,
) -> dict[str, object]:
    """Recupera metadados do restaurante para uma previsão."""

    if metadata_by_order is None:
        return {}

    try:
        metadata = metadata_by_order[order_id]
    except KeyError as exc:
        raise ValueError(
            f"Não há metadados de restaurante para o pedido {order_id!r}."
        ) from exc

    return dict(metadata)


def _build_group_summary(
    records: tuple[ResidualAnomalyRecord, ...],
    *,
    dimension: str,
    group_id: str,
    group_name: str,
    city: str,
    restaurant_id: int | None = None,
    restaurant_name: str | None = None,
    restaurant_category: str | None = None,
) -> ResidualAnomalyGroupSummary:
    """Calcula métricas descritivas e de anomalia para um grupo."""

    if not records:
        raise ValueError("Não é possível resumir um grupo vazio.")

    residuals = np.asarray(
        [record.residual_minutes for record in records],
        dtype=np.float64,
    )

    absolute_residuals = np.abs(residuals)

    positive_residual_count = int(np.count_nonzero(residuals > 0))
    negative_residual_count = int(np.count_nonzero(residuals < 0))
    zero_residual_count = int(np.count_nonzero(residuals == 0))

    positive_anomaly_count = sum(
        record.is_anomaly and record.residual_minutes > 0 for record in records
    )
    negative_anomaly_count = sum(
        record.is_anomaly and record.residual_minutes < 0 for record in records
    )

    zscore_flagged_count = sum("zscore" in record.detected_by for record in records)
    iqr_flagged_count = sum("iqr" in record.detected_by for record in records)
    mad_flagged_count = sum("mad" in record.detected_by for record in records)
    isolation_forest_flagged_count = sum(
        _ISOLATION_FOREST_METHOD in record.detected_by for record in records
    )
    anomaly_count = sum(record.is_anomaly for record in records)

    sample_count = len(records)

    return ResidualAnomalyGroupSummary(
        dimension=dimension,
        group_id=group_id,
        group_name=group_name,
        city=city,
        sample_count=sample_count,
        mean_residual_minutes=float(np.mean(residuals)),
        median_residual_minutes=float(np.median(residuals)),
        residual_standard_deviation_minutes=float(np.std(residuals, ddof=0)),
        mean_absolute_error_minutes=float(np.mean(absolute_residuals)),
        p90_absolute_error_minutes=float(np.quantile(absolute_residuals, 0.90)),
        positive_residual_count=positive_residual_count,
        negative_residual_count=negative_residual_count,
        zero_residual_count=zero_residual_count,
        positive_anomaly_count=int(positive_anomaly_count),
        negative_anomaly_count=int(negative_anomaly_count),
        zscore_flagged_count=int(zscore_flagged_count),
        iqr_flagged_count=int(iqr_flagged_count),
        mad_flagged_count=int(mad_flagged_count),
        anomaly_count=int(anomaly_count),
        anomaly_rate=float(anomaly_count / sample_count),
        restaurant_id=restaurant_id,
        restaurant_name=restaurant_name,
        restaurant_category=restaurant_category,
        isolation_forest_flagged_count=int(isolation_forest_flagged_count),
    )


def _build_city_summaries(
    records: tuple[ResidualAnomalyRecord, ...],
) -> tuple[ResidualAnomalyGroupSummary, ...]:
    """Agrupa os resíduos pela cidade do pedido."""

    grouped: dict[str, list[ResidualAnomalyRecord]] = defaultdict(list)

    for record in records:
        grouped[record.city].append(record)

    summaries = [
        _build_group_summary(
            tuple(group_records),
            dimension="city",
            group_id=city,
            group_name=city,
            city=city,
        )
        for city, group_records in grouped.items()
    ]

    return tuple(
        sorted(
            summaries,
            key=lambda summary: summary.group_id,
        )
    )


def _build_restaurant_summaries(
    records: tuple[ResidualAnomalyRecord, ...],
) -> tuple[ResidualAnomalyGroupSummary, ...]:
    """Agrupa os resíduos pelo restaurante relacionado ao pedido."""

    if not records:
        return ()

    if any(record.restaurant_id is None for record in records):
        raise ValueError(
            "Todos os registros precisam de restaurant_id para a análise por restaurante."
        )

    grouped: dict[int, list[ResidualAnomalyRecord]] = defaultdict(list)

    for record in records:
        assert record.restaurant_id is not None
        grouped[record.restaurant_id].append(record)

    summaries: list[ResidualAnomalyGroupSummary] = []

    for restaurant_id, group_records in grouped.items():
        first_record = group_records[0]

        if (
            first_record.restaurant_name is None
            or first_record.restaurant_category is None
            or first_record.restaurant_city is None
        ):
            raise ValueError(
                f"Metadados incompletos para o restaurante {restaurant_id}."
            )

        for record in group_records:
            if (
                record.restaurant_name != first_record.restaurant_name
                or record.restaurant_category != first_record.restaurant_category
                or record.restaurant_city != first_record.restaurant_city
            ):
                raise ValueError(
                    f"Metadados inconsistentes para o restaurante {restaurant_id}."
                )

        summaries.append(
            _build_group_summary(
                tuple(group_records),
                dimension="restaurant",
                group_id=str(restaurant_id),
                group_name=first_record.restaurant_name,
                city=first_record.restaurant_city,
                restaurant_id=restaurant_id,
                restaurant_name=first_record.restaurant_name,
                restaurant_category=first_record.restaurant_category,
            )
        )

    return tuple(
        sorted(
            summaries,
            key=lambda summary: (
                summary.restaurant_id if summary.restaurant_id is not None else -1
            ),
        )
    )


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------


def detect_delivery_duration_residual_anomalies(
    regression_report: RegressionExperimentReport,
    *,
    dataset: DeliveryDataset | None = None,
    zscore_threshold: float = DEFAULT_ZSCORE_THRESHOLD,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
    mad_threshold: float = DEFAULT_MAD_THRESHOLD,
    include_isolation_forest: bool = False,
    isolation_forest_contamination: float = 0.01,
    isolation_forest_n_estimators: int = 200,
    isolation_forest_max_samples: str | int | float = "auto",
    isolation_forest_random_state: int = 42,
) -> ResidualAnomalyReport:
    """Detecta e analisa anomalias nos resíduos do holdout de uma regressão.

    Os resíduos são calculados como:

        residual_minutes = observed_minutes - predicted_minutes

    Os três métodos são aplicados independentemente sobre a mesma
    distribuição de resíduos:

    - Z-score: média ± threshold * desvio-padrão.
    - IQR: limites de Tukey, Q1 - multiplier * IQR e Q3 + multiplier * IQR.
    - MAD: z-score robusto com a constante de consistência normal.
    - Isolation Forest (opcional): detector univariado aplicado aos resíduos
      assinados, com classificação determinada por decision_function < 0.

    A análise por cidade utiliza a cidade já preservada nas previsões.

    Quando ``dataset`` é informado:
    - sua versão e fingerprint são comparados aos metadados da regressão;
    - seu conteúdo e fingerprints individuais são recalculados;
    - os pedidos do holdout são relacionados a restaurantes por order_id;
    - os registros recebem restaurant_id, nome, categoria e cidade do restaurante;
    - são construídos resumos independentes por restaurante.

    Identificadores, nomes e categorias de restaurante não são usados
    como features nem participam da seleção ou do treinamento do modelo.

    Importante:
        Os limites estatísticos e o Isolation Forest são ajustados sobre a
        própria distribuição de resíduos do holdout. Este procedimento é
        apropriado para diagnóstico exploratório retrospectivo, mas não
        substitui a calibração operacional anterior ao período monitorado.
        Isolation Forest é opcional para preservar a compatibilidade com
        relatórios anteriores; habilite-o explicitamente para comparação.
    """

    if not isinstance(include_isolation_forest, bool):
        raise TypeError("'include_isolation_forest' deve ser booleano.")

    normalized_zscore_threshold = _validate_positive_threshold(
        zscore_threshold,
        "zscore_threshold",
    )

    normalized_iqr_multiplier = _validate_positive_threshold(
        iqr_multiplier,
        "iqr_multiplier",
    )

    normalized_mad_threshold = _validate_positive_threshold(
        mad_threshold,
        "mad_threshold",
    )

    predictions = _validate_regression_report(regression_report)

    metadata_by_order = (
        _build_restaurant_metadata_lookup(
            dataset,
            regression_report,
            predictions,
        )
        if dataset is not None
        else None
    )

    residuals = np.asarray(
        [
            prediction.observed_minutes - prediction.predicted_minutes
            for prediction in predictions
        ],
        dtype=np.float64,
    )

    if residuals.ndim != 1 or residuals.size == 0:
        raise ValueError(
            "A distribuição de resíduos deve ser unidimensional e não vazia."
        )

    if not np.isfinite(residuals).all():
        raise ValueError("Os resíduos possuem valores não finitos.")

    zscore_flags, z_scores, zscore_result = _calculate_zscore(
        residuals,
        threshold=normalized_zscore_threshold,
    )

    iqr_flags, iqr_result = _calculate_iqr(
        residuals,
        multiplier=normalized_iqr_multiplier,
    )

    mad_flags, robust_scores, mad_result = _calculate_mad(
        residuals,
        threshold=normalized_mad_threshold,
    )

    isolation_forest_flags: np.ndarray | None = None
    isolation_forest_scores: np.ndarray | None = None
    isolation_forest_result: ResidualAnomalyModelResult | None = None

    if include_isolation_forest:
        (
            normalized_contamination,
            normalized_n_estimators,
            normalized_max_samples,
            normalized_random_state,
        ) = _validate_isolation_forest_configuration(
            contamination=isolation_forest_contamination,
            n_estimators=isolation_forest_n_estimators,
            max_samples=isolation_forest_max_samples,
            random_state=isolation_forest_random_state,
            sample_count=len(residuals),
        )
        (
            isolation_forest_flags,
            isolation_forest_scores,
            isolation_forest_result,
        ) = _calculate_isolation_forest(
            residuals,
            contamination=normalized_contamination,
            n_estimators=normalized_n_estimators,
            max_samples=normalized_max_samples,
            random_state=normalized_random_state,
        )

    method_results = (
        zscore_result,
        iqr_result,
        mad_result,
    )

    records: list[ResidualAnomalyRecord] = []

    for index, prediction in enumerate(predictions):
        detected_by: list[str] = []

        if zscore_flags[index]:
            detected_by.append("zscore")

        if iqr_flags[index]:
            detected_by.append("iqr")

        if mad_flags[index]:
            detected_by.append("mad")

        if isolation_forest_flags is not None and isolation_forest_flags[index]:
            detected_by.append(_ISOLATION_FOREST_METHOD)

        robust_score = None if robust_scores is None else float(robust_scores[index])
        isolation_score = (
            None
            if isolation_forest_scores is None
            else float(isolation_forest_scores[index])
        )

        restaurant_metadata = _build_record_metadata(
            prediction.order_id,
            metadata_by_order,
        )

        records.append(
            ResidualAnomalyRecord(
                order_id=prediction.order_id,
                order_timestamp=prediction.order_timestamp,
                city=prediction.city,
                vehicle=prediction.vehicle,
                observed_minutes=float(prediction.observed_minutes),
                predicted_minutes=float(prediction.predicted_minutes),
                residual_minutes=float(residuals[index]),
                z_score=float(z_scores[index]),
                robust_z_score=robust_score,
                detected_by=tuple(detected_by),
                is_anomaly=bool(detected_by),
                isolation_forest_score=isolation_score,
                **restaurant_metadata,
            )
        )

    immutable_records = tuple(records)

    city_summaries = _build_city_summaries(immutable_records)

    restaurant_summaries = (
        _build_restaurant_summaries(immutable_records)
        if metadata_by_order is not None
        else ()
    )

    methodology_note = (
        "Diagnóstico exploratório retrospectivo: os limites de Z-score, "
        "IQR e MAD foram estimados sobre a própria distribuição de resíduos "
        "do holdout. Os resultados não devem ser interpretados como "
        "calibração operacional anterior ao período monitorado. "
        "As análises por cidade e restaurante são agregações posteriores "
        "às previsões e não participam do treinamento."
    )

    if metadata_by_order is None:
        methodology_note += (
            " A análise por restaurante não foi executada porque o dataset "
            "não foi fornecido à função."
        )

    if isolation_forest_result is not None:
        methodology_note += (
            " Isolation Forest também foi executado com contaminação="
            f"{isolation_forest_result.contamination:.4f}, "
            f"{isolation_forest_result.n_estimators} árvores e "
            f"random_state={isolation_forest_result.random_state}."
        )

    return ResidualAnomalyReport(
        experiment_id=regression_report.experiment_id,
        dataset_version=regression_report.dataset_version,
        dataset_fingerprint=regression_report.dataset_fingerprint,
        selected_model=regression_report.selected_model,
        holdout_test_start=regression_report.holdout.test_start,
        holdout_test_end=regression_report.holdout.test_end,
        reference_distribution="holdout_residuals",
        residual_definition="observed_minutes - predicted_minutes",
        methodology_note=methodology_note,
        sample_count=len(immutable_records),
        method_results=method_results,
        records=immutable_records,
        city_summaries=city_summaries,
        restaurant_summaries=restaurant_summaries,
        isolation_forest_result=isolation_forest_result,
    )


__all__ = [
    "DEFAULT_IQR_MULTIPLIER",
    "DEFAULT_MAD_THRESHOLD",
    "DEFAULT_ZSCORE_THRESHOLD",
    "ResidualAnomalyGroupSummary",
    "ResidualAnomalyMethodResult",
    "ResidualAnomalyModelResult",
    "ResidualAnomalyRecord",
    "ResidualAnomalyReport",
    "detect_delivery_duration_residual_anomalies",
]
