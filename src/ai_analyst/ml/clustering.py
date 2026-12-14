"""Clustering não supervisionado de restaurantes.

Responsabilidades:
- Validar a integridade e a rastreabilidade do dataset.
- Construir perfis operacionais agregados por restaurante.
- Manter categorias comerciais exclusivamente como referência externa.
- Preparar features numéricas sem identificadores ou categorias-alvo.
- Comparar K-Means e Agglomerative Clustering.
- Avaliar os agrupamentos com métricas internas e ARI.
- Medir a estabilidade por subamostragem sem reposição.
- Comparar os agrupamentos com baselines geográfico e baseado em regras operacionais.

Este módulo não realiza classificação supervisionada nem treinamento
de modelos de duração.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler

from .datasets import DeliveryDataset, calculate_dataset_fingerprint

CLUSTERING_FEATURE_NAMES: tuple[str, ...] = (
    "log1p_total_orders",
    "cancellation_rate",
    "avg_delivery_minutes",
    "median_delivery_minutes",
    "p90_delivery_minutes",
    "avg_prep_minutes",
    "p90_prep_minutes",
    "avg_distance_km",
    "log1p_avg_items_total",
    "discount_order_rate",
    "mean_discount_rate",
)

DEFAULT_CLUSTER_COUNTS: tuple[int, ...] = tuple(range(2, 11))

DEFAULT_RANDOM_SEED = 42
DEFAULT_KMEANS_N_INIT = 20
DEFAULT_STABILITY_REPEATS = 10
DEFAULT_STABILITY_SAMPLE_FRACTION = 0.80

_MAX_RANDOM_SEED = 2**32 - 1
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_REQUIRED_ORDER_COLUMNS = frozenset(
    {
        "order_id",
        "restaurant_id",
        "city",
        "status",
        "items_total",
        "discount",
        "distance_km",
        "prep_minutes",
        "delivery_minutes",
    }
)

_REQUIRED_RESTAURANT_COLUMNS = frozenset(
    {
        "restaurant_id",
        "category",
        "city",
    }
)


# ---------------------------------------------------------------------------
# Contratos imutáveis
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RestaurantClusteringData:
    """Painel operacional e features preparados para clustering."""

    _profiles: pd.DataFrame = field(repr=False)
    _features: pd.DataFrame = field(repr=False)
    _category_labels: pd.Series = field(repr=False)
    _city_labels: pd.Series = field(repr=False)
    dataset_version: str
    dataset_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self._profiles, pd.DataFrame):
            raise TypeError("'_profiles' deve ser um pandas.DataFrame.")

        if not isinstance(self._features, pd.DataFrame):
            raise TypeError("'_features' deve ser um pandas.DataFrame.")

        if not isinstance(self._category_labels, pd.Series):
            raise TypeError("'_category_labels' deve ser uma pandas.Series.")

        if not isinstance(self._city_labels, pd.Series):
            raise TypeError("'_city_labels' deve ser uma pandas.Series.")

        if self._profiles.empty:
            raise ValueError("'_profiles' não pode estar vazio.")

        if not self._profiles.index.is_unique:
            raise ValueError("'_profiles' deve possuir restaurant_id único.")

        if not self._features.index.equals(self._profiles.index):
            raise ValueError("A identidade das features não corresponde aos perfis.")

        if not self._category_labels.index.equals(self._profiles.index):
            raise ValueError("A identidade das categorias não corresponde aos perfis.")

        if not self._city_labels.index.equals(self._profiles.index):
            raise ValueError("A identidade das cidades não corresponde aos perfis.")

        if tuple(self._features.columns) != CLUSTERING_FEATURE_NAMES:
            raise ValueError(
                "A matriz de features não corresponde ao contrato "
                "de clustering de restaurantes."
            )

        if self._category_labels.isna().any():
            raise ValueError("As categorias de referência contêm valores ausentes.")

        if self._city_labels.isna().any():
            raise ValueError("As cidades de referência contêm valores ausentes.")

        version = str(self.dataset_version).strip()
        fingerprint = str(self.dataset_fingerprint).strip()

        if not version:
            raise ValueError("'dataset_version' não pode estar vazio.")

        if not _SHA256_PATTERN.fullmatch(fingerprint):
            raise ValueError("'dataset_fingerprint' deve ser um SHA-256 válido.")

        feature_values = self._features.to_numpy(dtype=np.float64)

        if not np.isfinite(feature_values).all():
            raise ValueError("A matriz de features contém valores não finitos.")

        object.__setattr__(
            self,
            "_profiles",
            self._profiles.copy(deep=True),
        )
        object.__setattr__(
            self,
            "_features",
            self._features.copy(deep=True),
        )
        object.__setattr__(
            self,
            "_category_labels",
            self._category_labels.copy(deep=True),
        )
        object.__setattr__(
            self,
            "_city_labels",
            self._city_labels.copy(deep=True),
        )
        object.__setattr__(self, "dataset_fingerprint", fingerprint)
        object.__setattr__(self, "dataset_version", version)

    @property
    def profiles(self) -> pd.DataFrame:
        """Retorna os perfis operacionais completos."""

        return self._profiles.copy(deep=True)

    @property
    def features(self) -> pd.DataFrame:
        """Retorna exclusivamente as features utilizadas no clustering."""

        return self._features.copy(deep=True)

    @property
    def category_labels(self) -> pd.Series:
        """Retorna categorias comerciais para avaliação externa."""

        return self._category_labels.copy(deep=True)

    @property
    def city_labels(self) -> pd.Series:
        """Retorna cidades para comparação com o baseline geográfico."""

        return self._city_labels.copy(deep=True)

    @property
    def restaurant_count(self) -> int:
        """Quantidade de restaurantes representados no painel."""

        return len(self._profiles)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Nomes das features utilizadas."""

        return CLUSTERING_FEATURE_NAMES


@dataclass(frozen=True, slots=True)
class ClusteringMetrics:
    """Métricas internas e externas de um agrupamento."""

    adjusted_rand_index: float
    silhouette_score: float
    davies_bouldin_score: float
    calinski_harabasz_score: float
    cluster_sizes: Mapping[int, int]

    def __post_init__(self) -> None:
        metric_names = (
            "adjusted_rand_index",
            "silhouette_score",
            "davies_bouldin_score",
            "calinski_harabasz_score",
        )

        for name in metric_names:
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"'{name}' deve ser numérico.")

            numeric = float(value)

            if not np.isfinite(numeric):
                raise ValueError(f"'{name}' deve ser finito.")

            object.__setattr__(self, name, numeric)

        if not -1.0 <= self.adjusted_rand_index <= 1.0:
            raise ValueError("'adjusted_rand_index' deve estar entre -1 e 1.")

        if not -1.0 <= self.silhouette_score <= 1.0:
            raise ValueError("'silhouette_score' deve estar entre -1 e 1.")

        if self.davies_bouldin_score < 0:
            raise ValueError("'davies_bouldin_score' não pode ser negativo.")

        if self.calinski_harabasz_score < 0:
            raise ValueError("'calinski_harabasz_score' não pode ser negativo.")

        if not isinstance(self.cluster_sizes, Mapping):
            raise TypeError("'cluster_sizes' deve ser um mapeamento.")

        normalized_sizes: dict[int, int] = {}

        for cluster, count in self.cluster_sizes.items():
            if isinstance(cluster, bool) or not isinstance(
                cluster,
                (int, np.integer),
            ):
                raise TypeError("Os identificadores dos clusters devem ser inteiros.")

            if isinstance(count, bool) or not isinstance(
                count,
                (int, np.integer),
            ):
                raise TypeError("Os tamanhos dos clusters devem ser inteiros.")

            if count <= 0:
                raise ValueError("Os tamanhos dos clusters devem ser positivos.")

            normalized_sizes[int(cluster)] = int(count)

        if len(normalized_sizes) < 2:
            raise ValueError("As métricas exigem pelo menos dois clusters.")

        object.__setattr__(
            self,
            "cluster_sizes",
            MappingProxyType(normalized_sizes),
        )


@dataclass(frozen=True, slots=True)
class ClusteringCandidateResult:
    """Resultado de um algoritmo em determinada quantidade de clusters."""

    algorithm: str
    n_clusters: int
    metrics: ClusteringMetrics
    stability_ari: float | None = None
    stability_ari_std: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.algorithm, str) or not self.algorithm.strip():
            raise ValueError("'algorithm' deve ser um texto não vazio.")

        if (
            isinstance(self.n_clusters, bool)
            or not isinstance(self.n_clusters, int)
            or self.n_clusters < 2
        ):
            raise ValueError("'n_clusters' deve ser um inteiro maior ou igual a 2.")

        if not isinstance(self.metrics, ClusteringMetrics):
            raise TypeError("'metrics' deve ser ClusteringMetrics.")

        if (self.stability_ari is None) != (self.stability_ari_std is None):
            raise ValueError(
                "Média e desvio-padrão da estabilidade devem ser informados juntos."
            )

        if self.stability_ari is not None:
            mean = float(self.stability_ari)
            deviation = float(self.stability_ari_std)

            if not np.isfinite(mean) or not -1.0 <= mean <= 1.0:
                raise ValueError("'stability_ari' deve estar entre -1 e 1.")

            if not np.isfinite(deviation) or deviation < 0:
                raise ValueError("'stability_ari_std' deve ser finito e não negativo.")

            object.__setattr__(self, "stability_ari", mean)
            object.__setattr__(self, "stability_ari_std", deviation)

        object.__setattr__(self, "algorithm", self.algorithm.strip())


@dataclass(frozen=True, slots=True)
class ClusteringBaselineResult:
    """Resultado de um baseline geográfico ou baseado em regras."""

    name: str
    n_clusters: int
    metrics: ClusteringMetrics
    methodology: str = "reference"
    rules: tuple[str, ...] = ()
    thresholds: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("'name' deve ser um texto não vazio.")

        if (
            isinstance(self.n_clusters, bool)
            or not isinstance(self.n_clusters, int)
            or self.n_clusters < 2
        ):
            raise ValueError("'n_clusters' deve ser maior ou igual a 2.")

        if not isinstance(self.metrics, ClusteringMetrics):
            raise TypeError("'metrics' deve ser ClusteringMetrics.")

        if not isinstance(self.methodology, str) or not self.methodology.strip():
            raise ValueError("'methodology' deve ser um texto não vazio.")

        normalized_rules = tuple(self.rules)

        if any(
            not isinstance(rule, str) or not rule.strip() for rule in normalized_rules
        ):
            raise ValueError("'rules' deve conter somente textos não vazios.")

        if not isinstance(self.thresholds, Mapping):
            raise TypeError("'thresholds' deve ser um mapeamento.")

        normalized_thresholds: dict[str, float] = {}

        for name, value in self.thresholds.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Os nomes dos limites devem ser textos não vazios.")

            if isinstance(value, bool) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"O limite '{name}' deve ser numérico.")

            numeric_value = float(value)

            if not np.isfinite(numeric_value):
                raise ValueError(f"O limite '{name}' deve ser finito.")

            normalized_thresholds[name] = numeric_value

        if self.methodology == "ordered_operational_rules" and (
            not normalized_rules or not normalized_thresholds
        ):
            raise ValueError(
                "O baseline baseado em regras precisa documentar regras e limites."
            )

        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "methodology", self.methodology.strip())
        object.__setattr__(self, "rules", normalized_rules)
        object.__setattr__(
            self,
            "thresholds",
            MappingProxyType(normalized_thresholds),
        )


@dataclass(frozen=True, slots=True)
class RestaurantClusterAssignment:
    """Atribuição de um restaurante a um cluster."""

    restaurant_id: int | str
    city: str
    category: str
    cluster: int

    def __post_init__(self) -> None:
        if isinstance(self.restaurant_id, bool) or self.restaurant_id is None:
            raise ValueError("'restaurant_id' deve ser um identificador válido.")

        if not isinstance(self.city, str) or not self.city.strip():
            raise ValueError("'city' deve ser um texto não vazio.")

        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("'category' deve ser um texto não vazio.")

        if isinstance(self.cluster, bool) or not isinstance(self.cluster, int):
            raise TypeError("'cluster' deve ser um inteiro.")

        object.__setattr__(self, "city", self.city.strip())
        object.__setattr__(self, "category", self.category.strip())


@dataclass(frozen=True, slots=True)
class RestaurantClusteringReport:
    """Relatório consolidado e imutável do experimento de clustering."""

    dataset_version: str
    dataset_fingerprint: str
    restaurant_count: int
    feature_names: tuple[str, ...]
    scaler: str
    random_seed: int
    stability_method: str
    stability_sample_fraction: float
    stability_repeats: int
    selection_metric: str
    selection_rule: str
    selected_algorithm: str
    selected_n_clusters: int
    candidate_results: tuple[ClusteringCandidateResult, ...]
    city_baseline: ClusteringBaselineResult
    assignments: tuple[RestaurantClusterAssignment, ...]
    rules_baseline: ClusteringBaselineResult | None = None

    def __post_init__(self) -> None:
        if not self.dataset_version or not self.dataset_fingerprint:
            raise ValueError("Os metadados do dataset são obrigatórios.")

        if not _SHA256_PATTERN.fullmatch(self.dataset_fingerprint):
            raise ValueError("'dataset_fingerprint' deve ser um SHA-256 válido.")

        if (
            isinstance(self.restaurant_count, bool)
            or not isinstance(self.restaurant_count, int)
            or self.restaurant_count <= 0
        ):
            raise ValueError("'restaurant_count' deve ser um inteiro positivo.")

        if (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, int)
            or not 0 <= self.random_seed <= _MAX_RANDOM_SEED
        ):
            raise ValueError("'random_seed' é inválido.")

        if (
            isinstance(self.stability_repeats, bool)
            or not isinstance(self.stability_repeats, int)
            or self.stability_repeats < 2
        ):
            raise ValueError("'stability_repeats' deve ser maior ou igual a 2.")

        if isinstance(self.stability_sample_fraction, bool) or not isinstance(
            self.stability_sample_fraction,
            (int, float),
        ):
            raise TypeError("'stability_sample_fraction' deve ser numérico.")

        fraction = float(self.stability_sample_fraction)

        if not np.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError(
                "'stability_sample_fraction' deve estar entre 0 e 1, "
                "sem incluir os extremos."
            )

        if not isinstance(self.stability_method, str) or not self.stability_method:
            raise ValueError("'stability_method' deve ser um texto não vazio.")

        if not isinstance(self.scaler, str) or not self.scaler.strip():
            raise ValueError("'scaler' deve ser um texto não vazio.")

        if not isinstance(self.selection_metric, str) or not self.selection_metric:
            raise ValueError("'selection_metric' deve ser um texto não vazio.")

        if not isinstance(self.selection_rule, str) or not self.selection_rule:
            raise ValueError("'selection_rule' deve ser um texto não vazio.")

        if not isinstance(self.selected_algorithm, str) or not self.selected_algorithm:
            raise ValueError("'selected_algorithm' deve ser um texto não vazio.")

        if (
            isinstance(self.selected_n_clusters, bool)
            or not isinstance(self.selected_n_clusters, int)
            or self.selected_n_clusters < 2
        ):
            raise ValueError("'selected_n_clusters' deve ser maior ou igual a 2.")

        normalized_features = tuple(self.feature_names)

        if normalized_features != CLUSTERING_FEATURE_NAMES:
            raise ValueError("O relatório possui um conjunto de features inválido.")

        normalized_candidates = tuple(self.candidate_results)
        normalized_assignments = tuple(self.assignments)

        if not normalized_candidates:
            raise ValueError("O relatório precisa conter resultados de comparação.")

        if any(
            not isinstance(result, ClusteringCandidateResult)
            for result in normalized_candidates
        ):
            raise TypeError("Todos os candidatos devem ser ClusteringCandidateResult.")

        if not isinstance(self.city_baseline, ClusteringBaselineResult):
            raise TypeError("'city_baseline' deve ser ClusteringBaselineResult.")

        if self.rules_baseline is not None:
            if not isinstance(self.rules_baseline, ClusteringBaselineResult):
                raise TypeError("'rules_baseline' deve ser ClusteringBaselineResult.")

            if self.rules_baseline.name != "rules_based":
                raise ValueError("'rules_baseline' deve usar o nome 'rules_based'.")

            if self.rules_baseline.methodology != "ordered_operational_rules":
                raise ValueError(
                    "'rules_baseline' deve documentar a metodologia de regras operacionais."
                )

            if (
                sum(self.rules_baseline.metrics.cluster_sizes.values())
                != self.restaurant_count
            ):
                raise ValueError(
                    "Os tamanhos dos clusters do baseline por regras "
                    "não correspondem ao número de restaurantes."
                )

        if len(normalized_assignments) != self.restaurant_count:
            raise ValueError(
                "A quantidade de atribuições não corresponde ao número de restaurantes."
            )

        if any(
            not isinstance(item, RestaurantClusterAssignment)
            for item in normalized_assignments
        ):
            raise TypeError(
                "Todas as atribuições devem ser RestaurantClusterAssignment."
            )

        assignment_ids = [item.restaurant_id for item in normalized_assignments]

        if len(assignment_ids) != len(set(assignment_ids)):
            raise ValueError("O relatório possui restaurantes duplicados.")

        candidate_keys = [
            (result.algorithm, result.n_clusters) for result in normalized_candidates
        ]

        if len(candidate_keys) != len(set(candidate_keys)):
            raise ValueError("O relatório possui candidatos duplicados.")

        selected = [
            result
            for result in normalized_candidates
            if result.algorithm == self.selected_algorithm
            and result.n_clusters == self.selected_n_clusters
        ]

        if len(selected) != 1:
            raise ValueError(
                "O modelo selecionado deve existir exatamente uma vez nos resultados."
            )

        for result in normalized_candidates:
            if result.stability_ari is None:
                raise ValueError(
                    "Todos os candidatos devem possuir avaliação de estabilidade."
                )

        object.__setattr__(self, "feature_names", normalized_features)
        object.__setattr__(self, "candidate_results", normalized_candidates)
        object.__setattr__(self, "assignments", normalized_assignments)
        object.__setattr__(self, "stability_sample_fraction", fraction)


# ---------------------------------------------------------------------------
# Validações do dataset e de entrada
# ---------------------------------------------------------------------------


def _validate_dataset_integrity(
    dataset: DeliveryDataset,
) -> dict[str, pd.DataFrame]:
    """Recalcula fingerprints para confirmar a identidade do dataset."""

    if not isinstance(dataset, DeliveryDataset):
        raise TypeError("'dataset' deve ser DeliveryDataset.")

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
            "O conteúdo do DeliveryDataset não corresponde ao fingerprint "
            "dos metadados."
        )

    if dict(fingerprint.table_sha256) != dict(dataset.metadata.table_fingerprints):
        raise ValueError(
            "Os fingerprints das tabelas não correspondem aos metadados do dataset."
        )

    observed_counts = {name: len(dataframe) for name, dataframe in tables.items()}

    if observed_counts != dict(dataset.metadata.row_counts):
        raise ValueError(
            "As contagens das tabelas não correspondem aos metadados do dataset."
        )

    return tables


def _require_dataframe(
    value: Any,
    name: str,
    required_columns: frozenset[str],
) -> None:
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"'{name}' deve ser um pandas.DataFrame.")

    if not value.columns.is_unique:
        raise ValueError(f"'{name}' não pode possuir colunas duplicadas.")

    missing = required_columns.difference(value.columns)

    if missing:
        raise ValueError(
            f"'{name}' não contém as colunas obrigatórias: "
            f"{', '.join(sorted(missing))}."
        )

    if value.empty:
        raise ValueError(f"'{name}' não pode estar vazio.")


def _numeric_column(
    dataframe: pd.DataFrame,
    name: str,
    *,
    minimum: float | None = None,
    strict_minimum: bool = False,
) -> pd.Series:
    """Valida uma coluna numérica e retorna uma série float64."""

    values = dataframe[name]

    if values.isna().any():
        raise ValueError(f"'{name}' contém valores ausentes.")

    if pd.api.types.is_bool_dtype(values.dtype) or any(
        isinstance(value, (bool, np.bool_)) for value in values
    ):
        raise ValueError(f"'{name}' não pode conter valores booleanos.")

    try:
        numeric = pd.to_numeric(values, errors="raise")
        array = numeric.to_numpy(dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"'{name}' deve conter valores numéricos.") from exc

    if not np.isfinite(array).all():
        raise ValueError(f"'{name}' deve conter valores finitos.")

    if minimum is not None:
        invalid = array <= minimum if strict_minimum else array < minimum

        if invalid.any():
            operator = "maiores que" if strict_minimum else "maiores ou iguais a"
            raise ValueError(f"'{name}' deve conter valores {operator} {minimum}.")

    return pd.Series(
        array,
        index=values.index,
        name=name,
        dtype="float64",
    )


def _validate_string_column(
    dataframe: pd.DataFrame,
    name: str,
    context: str,
) -> pd.Series:
    values = dataframe[name]

    if values.isna().any():
        raise ValueError(f"'{context}.{name}' contém valores ausentes.")

    normalized = values.astype("string").str.strip()

    if normalized.eq("").any():
        raise ValueError(f"'{context}.{name}' contém textos vazios.")

    return normalized.astype(str)


# ---------------------------------------------------------------------------
# Construção dos perfis operacionais
# ---------------------------------------------------------------------------


def build_restaurant_clustering_data(
    dataset: DeliveryDataset,
) -> RestaurantClusteringData:
    """Constrói perfis operacionais e features por restaurante.

    A categoria comercial permanece exclusivamente como referência
    externa para o ARI. O nome, o identificador e a cidade também
    ficam fora da matriz de features.

    Todos os pedidos participam das métricas de volume, cancelamento,
    preparo, distância e indicadores comerciais.

    Somente pedidos entregues participam das métricas de duração.
    """

    tables = _validate_dataset_integrity(dataset)

    orders = tables["orders"]
    restaurants = tables["restaurants"]

    _require_dataframe(
        orders,
        "orders",
        _REQUIRED_ORDER_COLUMNS,
    )
    _require_dataframe(
        restaurants,
        "restaurants",
        _REQUIRED_RESTAURANT_COLUMNS,
    )

    if orders["order_id"].isna().any():
        raise ValueError("'orders.order_id' contém valores nulos.")

    if orders["order_id"].duplicated().any():
        raise ValueError("'orders.order_id' contém valores duplicados.")

    if orders["restaurant_id"].isna().any():
        raise ValueError("'orders.restaurant_id' contém valores nulos.")

    if restaurants["restaurant_id"].isna().any():
        raise ValueError("'restaurants.restaurant_id' contém valores nulos.")

    if restaurants["restaurant_id"].duplicated().any():
        raise ValueError("'restaurants.restaurant_id' contém valores duplicados.")

    restaurant_cities = _validate_string_column(
        restaurants,
        "city",
        "restaurants",
    )
    restaurant_categories = _validate_string_column(
        restaurants,
        "category",
        "restaurants",
    )
    order_cities = _validate_string_column(
        orders,
        "city",
        "orders",
    )

    statuses = _validate_string_column(
        orders,
        "status",
        "orders",
    ).str.lower()

    allowed_statuses = {"delivered", "canceled"}
    observed_statuses = set(statuses.unique())

    if not observed_statuses.issubset(allowed_statuses):
        invalid = sorted(observed_statuses.difference(allowed_statuses))
        raise ValueError(f"'orders.status' contém estados desconhecidos: {invalid}.")

    restaurant_dimension = restaurants.copy(deep=True)
    restaurant_dimension["city"] = restaurant_cities
    restaurant_dimension["category"] = restaurant_categories

    orders_work = orders.copy(deep=True)
    orders_work["city"] = order_cities
    orders_work["_normalized_status"] = statuses.to_numpy()

    city_lookup = restaurant_dimension.set_index("restaurant_id")["city"]
    expected_cities = orders_work["restaurant_id"].map(city_lookup)

    if expected_cities.isna().any():
        raise ValueError("Existem pedidos associados a restaurantes inexistentes.")

    mismatched_cities = expected_cities.to_numpy() != orders_work["city"].to_numpy()

    if mismatched_cities.any():
        raise ValueError("A cidade de alguns pedidos diverge da cidade do restaurante.")

    orders_work["_prep_minutes"] = _numeric_column(
        orders_work,
        "prep_minutes",
        minimum=0,
        strict_minimum=True,
    )

    orders_work["_distance_km"] = _numeric_column(
        orders_work,
        "distance_km",
        minimum=0,
        strict_minimum=True,
    )

    orders_work["_items_total"] = _numeric_column(
        orders_work,
        "items_total",
        minimum=0,
        strict_minimum=True,
    )

    orders_work["_discount"] = _numeric_column(
        orders_work,
        "discount",
        minimum=0,
    )

    orders_work["_is_canceled"] = (
        orders_work["_normalized_status"] == "canceled"
    ).astype("int8")

    orders_work["_has_discount"] = (orders_work["_discount"] > 0).astype("int8")

    orders_work["_discount_rate"] = (
        orders_work["_discount"] / orders_work["_items_total"]
    )

    if not np.isfinite(orders_work["_discount_rate"].to_numpy(dtype=np.float64)).all():
        raise ValueError("A taxa de desconto contém valores não finitos.")

    delivered_orders = orders_work.loc[
        orders_work["_normalized_status"] == "delivered"
    ].copy()

    if delivered_orders.empty:
        raise ValueError("Não existem pedidos entregues para o clustering.")

    delivered_orders["_delivery_minutes"] = _numeric_column(
        delivered_orders,
        "delivery_minutes",
        minimum=0,
        strict_minimum=True,
    )

    restaurant_index = pd.Index(
        restaurant_dimension["restaurant_id"].to_numpy(copy=True),
        name="restaurant_id",
    )

    all_order_summary = (
        orders_work.groupby("restaurant_id", sort=True)
        .agg(
            total_orders=("order_id", "size"),
            canceled_orders=("_is_canceled", "sum"),
            avg_prep_minutes=("_prep_minutes", "mean"),
            p90_prep_minutes=(
                "_prep_minutes",
                lambda values: float(values.quantile(0.90)),
            ),
            avg_distance_km=("_distance_km", "mean"),
            avg_items_total=("_items_total", "mean"),
            discount_order_rate=("_has_discount", "mean"),
            mean_discount_rate=("_discount_rate", "mean"),
        )
        .reindex(restaurant_index)
    )

    delivery_summary = (
        delivered_orders.groupby("restaurant_id", sort=True)
        .agg(
            avg_delivery_minutes=("_delivery_minutes", "mean"),
            median_delivery_minutes=("_delivery_minutes", "median"),
            p90_delivery_minutes=(
                "_delivery_minutes",
                lambda values: float(values.quantile(0.90)),
            ),
        )
        .reindex(restaurant_index)
    )

    if all_order_summary.isna().any().any():
        missing_ids = all_order_summary.index[
            all_order_summary.isna().any(axis=1)
        ].tolist()

        raise ValueError(
            "Existem restaurantes sem pedidos suficientes para formar "
            f"perfis operacionais: {missing_ids[:10]}."
        )

    if delivery_summary.isna().any().any():
        missing_ids = delivery_summary.index[
            delivery_summary.isna().any(axis=1)
        ].tolist()

        raise ValueError(
            f"Existem restaurantes sem entregas concluídas: {missing_ids[:10]}."
        )

    profiles = (
        restaurant_dimension.set_index("restaurant_id")
        .reindex(restaurant_index)
        .join(all_order_summary)
        .join(delivery_summary)
    )

    profiles["cancellation_rate"] = (
        profiles["canceled_orders"] / profiles["total_orders"]
    )

    if (profiles["total_orders"] <= 0).any():
        raise ValueError("Todos os restaurantes precisam ter pedidos registrados.")

    if (profiles["cancellation_rate"] < 0).any() or (
        profiles["cancellation_rate"] > 1
    ).any():
        raise ValueError("A taxa de cancelamento está fora do intervalo [0, 1].")

    features = pd.DataFrame(
        {
            "log1p_total_orders": np.log1p(profiles["total_orders"]),
            "cancellation_rate": profiles["cancellation_rate"],
            "avg_delivery_minutes": profiles["avg_delivery_minutes"],
            "median_delivery_minutes": profiles["median_delivery_minutes"],
            "p90_delivery_minutes": profiles["p90_delivery_minutes"],
            "avg_prep_minutes": profiles["avg_prep_minutes"],
            "p90_prep_minutes": profiles["p90_prep_minutes"],
            "avg_distance_km": profiles["avg_distance_km"],
            "log1p_avg_items_total": np.log1p(profiles["avg_items_total"]),
            "discount_order_rate": profiles["discount_order_rate"],
            "mean_discount_rate": profiles["mean_discount_rate"],
        },
        index=profiles.index,
    )

    features = features.loc[:, list(CLUSTERING_FEATURE_NAMES)].astype("float64")

    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():
        raise ValueError("A matriz final de features contém valores não finitos.")

    return RestaurantClusteringData(
        _profiles=profiles,
        _features=features,
        _category_labels=profiles["category"].astype(str),
        _city_labels=profiles["city"].astype(str),
        dataset_version=dataset.metadata.version,
        dataset_fingerprint=dataset.metadata.fingerprint,
    )


# ---------------------------------------------------------------------------
# Validação dos parâmetros do experimento
# ---------------------------------------------------------------------------


def _validate_random_seed(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("'random_seed' deve ser um inteiro.")

    if not 0 <= value <= _MAX_RANDOM_SEED:
        raise ValueError(f"'random_seed' deve estar entre 0 e {_MAX_RANDOM_SEED}.")

    return value


def _validate_positive_integer(
    value: Any,
    name: str,
    minimum: int = 1,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"'{name}' deve ser um inteiro.")

    if value < minimum:
        raise ValueError(f"'{name}' deve ser maior ou igual a {minimum}.")

    return value


def _validate_stability_sample_fraction(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("'stability_sample_fraction' deve ser numérico.")

    normalized = float(value)

    if not np.isfinite(normalized) or not 0 < normalized < 1:
        raise ValueError(
            "'stability_sample_fraction' deve estar entre 0 e 1, "
            "sem incluir os extremos."
        )

    return normalized


def _normalize_cluster_counts(
    values: Sequence[int],
    *,
    sample_count: int | None = None,
) -> tuple[int, ...]:
    """Valida e normaliza as quantidades de clusters.

    A validação independente do tamanho do dataset pode ser executada
    antes da construção dos perfis. O limite superior é verificado
    posteriormente, quando a quantidade de restaurantes é conhecida.
    """

    if isinstance(values, (str, bytes, Mapping)):
        raise TypeError("'cluster_counts' deve ser uma sequência de inteiros.")

    if not isinstance(values, Sequence):
        raise TypeError("'cluster_counts' deve ser uma sequência de inteiros.")

    normalized_values = tuple(values)

    if not normalized_values:
        raise ValueError("'cluster_counts' não pode estar vazio.")

    if any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in normalized_values
    ):
        raise TypeError("Todos os valores de 'cluster_counts' devem ser inteiros.")

    normalized = tuple(int(value) for value in normalized_values)

    if len(normalized) != len(set(normalized)):
        raise ValueError("'cluster_counts' não pode conter duplicatas.")

    invalid_minimum = [value for value in normalized if value < 2]

    if invalid_minimum:
        raise ValueError(
            "Cada quantidade de clusters deve ser maior ou igual a 2. "
            f"Valores inválidos: {invalid_minimum}."
        )

    if sample_count is not None:
        invalid_maximum = [value for value in normalized if value >= sample_count]

        if invalid_maximum:
            raise ValueError(
                "Cada quantidade de clusters deve estar entre 2 e "
                f"{sample_count - 1}. Valores inválidos: {invalid_maximum}."
            )

    return tuple(sorted(normalized))


# ---------------------------------------------------------------------------
# Modelos e avaliação
# ---------------------------------------------------------------------------


def _cluster_sizes(labels: np.ndarray) -> Mapping[int, int]:
    unique, counts = np.unique(labels, return_counts=True)

    return {
        int(cluster): int(count) for cluster, count in zip(unique, counts, strict=True)
    }


def _evaluate_clustering(
    features: np.ndarray,
    labels: np.ndarray,
    reference_labels: np.ndarray,
) -> ClusteringMetrics:
    labels = np.asarray(labels)
    reference_labels = np.asarray(reference_labels)

    if labels.ndim != 1 or len(labels) != len(features):
        raise ValueError("Os rótulos dos clusters possuem formato inválido.")

    if reference_labels.ndim != 1 or len(reference_labels) != len(features):
        raise ValueError("Os rótulos de referência possuem formato inválido.")

    unique_clusters = np.unique(labels)

    if len(unique_clusters) < 2 or len(unique_clusters) >= len(labels):
        raise ValueError("O agrupamento produziu uma quantidade inválida de clusters.")

    sizes = _cluster_sizes(labels)

    return ClusteringMetrics(
        adjusted_rand_index=float(adjusted_rand_score(reference_labels, labels)),
        silhouette_score=float(silhouette_score(features, labels)),
        davies_bouldin_score=float(davies_bouldin_score(features, labels)),
        calinski_harabasz_score=float(calinski_harabasz_score(features, labels)),
        cluster_sizes=sizes,
    )


def _build_rules_based_segmentation(
    profiles: pd.DataFrame,
) -> tuple[np.ndarray, tuple[str, ...], Mapping[str, float], tuple[str, ...]]:
    """Cria segmentos operacionais usando regras simples e auditáveis.

    Os pontos de corte são calculados pelos quartis dos perfis do próprio
    painel. A regra de atenção operacional tem prioridade sobre o volume:
    cancelamento ou duração média de entrega no quartil superior sinaliza
    atenção; os demais restaurantes são segmentados por volume baixo,
    alto ou regular. A categoria comercial não participa das regras.
    """

    required_columns = {
        "total_orders",
        "cancellation_rate",
        "avg_delivery_minutes",
    }
    missing_columns = required_columns.difference(profiles.columns)

    if missing_columns:
        raise ValueError(
            "Os perfis não possuem colunas para a segmentação por regras: "
            f"{', '.join(sorted(missing_columns))}."
        )

    if profiles.empty:
        raise ValueError(
            "Os perfis não podem estar vazios para a segmentação por regras."
        )

    total_orders = _numeric_column(
        profiles,
        "total_orders",
        minimum=1,
    ).to_numpy()

    cancellation_rate = _numeric_column(
        profiles,
        "cancellation_rate",
        minimum=0,
    ).to_numpy()

    avg_delivery_minutes = _numeric_column(
        profiles,
        "avg_delivery_minutes",
        minimum=0,
        strict_minimum=True,
    ).to_numpy()

    if (cancellation_rate > 1.0).any():
        raise ValueError("'cancellation_rate' deve estar no intervalo [0, 1].")

    thresholds = {
        "total_orders_q25": float(np.quantile(total_orders, 0.25)),
        "total_orders_q75": float(np.quantile(total_orders, 0.75)),
        "cancellation_rate_q75": float(np.quantile(cancellation_rate, 0.75)),
        "avg_delivery_minutes_q75": float(np.quantile(avg_delivery_minutes, 0.75)),
    }

    labels = np.full(len(profiles), "regular_volume", dtype=object)

    low_volume = total_orders <= thresholds["total_orders_q25"]
    high_volume = total_orders >= thresholds["total_orders_q75"]

    attention = (cancellation_rate >= thresholds["cancellation_rate_q75"]) | (
        avg_delivery_minutes >= thresholds["avg_delivery_minutes_q75"]
    )

    labels[low_volume] = "low_volume"
    labels[high_volume] = "high_volume"
    labels[attention] = "operational_attention"

    encoded_labels, unique_labels = pd.factorize(labels, sort=True)
    n_clusters = len(unique_labels)

    if n_clusters < 2 or n_clusters >= len(labels):
        raise ValueError(
            "A segmentação por regras produziu uma quantidade inválida de grupos "
            f"({n_clusters}) para {len(labels)} restaurantes."
        )

    rules = (
        "operational_attention: cancellation_rate >= cancellation_rate_q75 "
        "OR avg_delivery_minutes >= avg_delivery_minutes_q75; esta regra tem prioridade",
        "low_volume: total_orders <= total_orders_q25, "
        "desde que não esteja em operational_attention",
        "high_volume: total_orders >= total_orders_q75, "
        "desde que não esteja em operational_attention",
        "regular_volume: demais restaurantes",
    )

    return (
        np.asarray(encoded_labels, dtype=np.int64),
        tuple(str(label) for label in unique_labels),
        MappingProxyType(thresholds),
        rules,
    )


def _fit_cluster_labels(
    features: np.ndarray,
    *,
    algorithm: str,
    n_clusters: int,
    random_seed: int,
    n_init: int,
) -> np.ndarray:
    """Ajusta um algoritmo e retorna os rótulos produzidos."""

    if algorithm == "kmeans":
        model = KMeans(
            n_clusters=n_clusters,
            random_state=random_seed,
            n_init=n_init,
        )

    elif algorithm == "agglomerative_ward":
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage="ward",
        )

    else:
        raise ValueError(f"Algoritmo de clustering desconhecido: {algorithm!r}.")

    labels = np.asarray(model.fit_predict(features))

    if labels.ndim != 1 or len(labels) != len(features):
        raise ValueError("O algoritmo de clustering produziu rótulos incompatíveis.")

    if len(np.unique(labels)) < 2:
        raise ValueError("O algoritmo produziu menos de dois clusters distintos.")

    return labels


# ---------------------------------------------------------------------------
# Estabilidade por subamostragem
# ---------------------------------------------------------------------------


def _calculate_subsample_stability(
    raw_features: np.ndarray,
    reference_labels: np.ndarray,
    *,
    algorithm: str,
    n_clusters: int,
    random_seed: int,
    n_init: int,
    repeats: int,
    sample_fraction: float,
) -> tuple[float, float]:
    """Mede estabilidade contra o agrupamento do conjunto completo.

    Em cada repetição:
    - seleciona restaurantes sem reposição;
    - reajusta o RobustScaler somente na subamostra;
    - ajusta o algoritmo na subamostra;
    - compara os rótulos com os rótulos do conjunto completo
      nos mesmos restaurantes, utilizando Adjusted Rand Index.

    O retorno contém média e desvio-padrão amostral dos ARIs.
    """

    sample_count = int(np.floor(len(raw_features) * sample_fraction))

    if sample_count <= n_clusters:
        raise ValueError(
            "A subamostra de estabilidade deve conter mais observações "
            "do que a quantidade de clusters."
        )

    generator = np.random.default_rng(random_seed)
    scores: list[float] = []

    for repetition in range(repeats):
        indices = generator.choice(
            len(raw_features),
            size=sample_count,
            replace=False,
        )

        sampled_raw = raw_features[indices]

        sampled_scaler = RobustScaler(
            quantile_range=(25.0, 75.0),
        )

        sampled_features = sampled_scaler.fit_transform(sampled_raw)

        repetition_seed = (random_seed + repetition + 1) % (_MAX_RANDOM_SEED + 1)

        sampled_labels = _fit_cluster_labels(
            sampled_features,
            algorithm=algorithm,
            n_clusters=n_clusters,
            random_seed=repetition_seed,
            n_init=n_init,
        )

        reference_subset = reference_labels[indices]

        score = float(adjusted_rand_score(reference_subset, sampled_labels))

        if not np.isfinite(score):
            raise ValueError("A avaliação de estabilidade produziu um ARI não finito.")

        scores.append(score)

    return (
        float(np.mean(scores)),
        float(np.std(scores, ddof=1)),
    )


# ---------------------------------------------------------------------------
# Experimento de clustering
# ---------------------------------------------------------------------------


def run_restaurant_clustering_experiment(
    dataset: DeliveryDataset,
    *,
    cluster_counts: Sequence[int] = DEFAULT_CLUSTER_COUNTS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    kmeans_n_init: int = DEFAULT_KMEANS_N_INIT,
    stability_repeats: int = DEFAULT_STABILITY_REPEATS,
    stability_sample_fraction: float = DEFAULT_STABILITY_SAMPLE_FRACTION,
) -> RestaurantClusteringReport:
    """Executa a comparação de clustering de restaurantes.

    Algoritmos:
    - K-Means.
    - Agglomerative Clustering com linkage Ward.

    Baselines:
    - Segmentação geográfica por cidade.
    - Segmentação operacional baseada em regras priorizadas: risco de
      cancelamento ou duração elevada, seguido por faixas de volume.

    A categoria comercial é utilizada exclusivamente como referência
    externa para ARI. Ela não participa do ajuste dos algoritmos.

    A estabilidade é medida por subamostragem sem reposição, com
    reajuste do escalonador em cada repetição.

    A seleção utiliza Silhouette Score. O ARI é exclusivamente
    uma métrica externa descritiva.
    """

    if not isinstance(dataset, DeliveryDataset):
        raise TypeError("'dataset' deve ser DeliveryDataset.")

    seed = _validate_random_seed(random_seed)

    n_init = _validate_positive_integer(
        kmeans_n_init,
        "kmeans_n_init",
    )

    repeats = _validate_positive_integer(
        stability_repeats,
        "stability_repeats",
        minimum=2,
    )

    sample_fraction = _validate_stability_sample_fraction(stability_sample_fraction)

    normalized_counts = _normalize_cluster_counts(cluster_counts)

    clustering_data = build_restaurant_clustering_data(dataset)

    sample_count = clustering_data.restaurant_count

    normalized_counts = _normalize_cluster_counts(
        normalized_counts,
        sample_count=sample_count,
    )

    stability_sample_count = int(np.floor(sample_count * sample_fraction))

    invalid_stability_counts = [
        count for count in normalized_counts if count >= stability_sample_count
    ]

    if invalid_stability_counts:
        raise ValueError(
            "Cada quantidade de clusters precisa ser menor que o tamanho "
            f"da subamostra de estabilidade ({stability_sample_count}). "
            f"Valores inválidos: {invalid_stability_counts}."
        )

    raw_features = clustering_data.features.to_numpy(
        dtype=np.float64,
        copy=True,
    )

    categories = clustering_data.category_labels.to_numpy()
    cities = clustering_data.city_labels.to_numpy()

    scaler = RobustScaler(
        quantile_range=(25.0, 75.0),
    )

    scaled_features = scaler.fit_transform(raw_features)

    if not np.isfinite(scaled_features).all():
        raise ValueError("A transformação das features produziu valores não finitos.")

    if np.all(np.isclose(np.ptp(scaled_features, axis=0), 0.0)):
        raise ValueError(
            "As features não apresentam variação suficiente para clustering."
        )

    candidate_results: list[ClusteringCandidateResult] = []
    label_cache: dict[tuple[str, int], np.ndarray] = {}

    algorithms = (
        "kmeans",
        "agglomerative_ward",
    )

    for n_clusters in normalized_counts:
        for algorithm in algorithms:
            labels = _fit_cluster_labels(
                scaled_features,
                algorithm=algorithm,
                n_clusters=n_clusters,
                random_seed=seed,
                n_init=n_init,
            )

            metrics = _evaluate_clustering(
                scaled_features,
                labels,
                categories,
            )

            stability_mean, stability_std = _calculate_subsample_stability(
                raw_features,
                labels,
                algorithm=algorithm,
                n_clusters=n_clusters,
                random_seed=seed,
                n_init=n_init,
                repeats=repeats,
                sample_fraction=sample_fraction,
            )

            candidate_results.append(
                ClusteringCandidateResult(
                    algorithm=algorithm,
                    n_clusters=n_clusters,
                    metrics=metrics,
                    stability_ari=stability_mean,
                    stability_ari_std=stability_std,
                )
            )

            label_cache[(algorithm, n_clusters)] = labels.copy()

    # Baseline geográfico: cada cidade forma um agrupamento.
    city_codes, unique_cities = pd.factorize(
        cities,
        sort=True,
    )

    if len(unique_cities) < 2 or len(unique_cities) >= sample_count:
        raise ValueError(
            "A quantidade de cidades não permite construir o baseline geográfico."
        )

    city_metrics = _evaluate_clustering(
        scaled_features,
        city_codes,
        categories,
    )

    city_baseline = ClusteringBaselineResult(
        name="city",
        n_clusters=len(unique_cities),
        metrics=city_metrics,
        methodology="geographic",
    )

    # Baseline operacional baseado em regras explícitas.
    profiles = clustering_data.profiles

    rules_labels, rules_segment_names, rules_thresholds, rules = (
        _build_rules_based_segmentation(profiles)
    )

    rules_metrics = _evaluate_clustering(
        scaled_features,
        rules_labels,
        categories,
    )

    rules_baseline = ClusteringBaselineResult(
        name="rules_based",
        n_clusters=len(rules_segment_names),
        metrics=rules_metrics,
        methodology="ordered_operational_rules",
        rules=rules,
        thresholds=rules_thresholds,
    )

    # A seleção permanece baseada exclusivamente nas métricas internas
    # dos algoritmos de clustering, sem utilizar ARI ou os baselines.
    selected_result = min(
        candidate_results,
        key=lambda result: (
            -result.metrics.silhouette_score,
            result.metrics.davies_bouldin_score,
            -result.metrics.calinski_harabasz_score,
            result.n_clusters,
            result.algorithm,
        ),
    )

    selected_key = (
        selected_result.algorithm,
        selected_result.n_clusters,
    )

    selected_labels = label_cache[selected_key]

    assignments: list[RestaurantClusterAssignment] = []

    for position, restaurant_id in enumerate(profiles.index):
        if isinstance(restaurant_id, np.integer):
            normalized_id: int | str = int(restaurant_id)

        elif isinstance(restaurant_id, (str, int)) and not isinstance(
            restaurant_id,
            bool,
        ):
            normalized_id = restaurant_id

        else:
            normalized_id = str(restaurant_id)

        assignments.append(
            RestaurantClusterAssignment(
                restaurant_id=normalized_id,
                city=str(profiles.iloc[position]["city"]),
                category=str(profiles.iloc[position]["category"]),
                cluster=int(selected_labels[position]),
            )
        )

    return RestaurantClusteringReport(
        dataset_version=clustering_data.dataset_version,
        dataset_fingerprint=clustering_data.dataset_fingerprint,
        restaurant_count=sample_count,
        feature_names=clustering_data.feature_names,
        scaler="RobustScaler",
        random_seed=seed,
        stability_method=(
            "subsample_without_replacement_vs_full_fit_adjusted_rand_index"
        ),
        stability_sample_fraction=sample_fraction,
        stability_repeats=repeats,
        selection_metric="silhouette_score",
        selection_rule=(
            "Maior Silhouette Score; desempate pelo menor Davies-Bouldin, "
            "maior Calinski-Harabasz, menor quantidade de clusters "
            "e nome do algoritmo."
        ),
        selected_algorithm=selected_result.algorithm,
        selected_n_clusters=selected_result.n_clusters,
        candidate_results=tuple(candidate_results),
        city_baseline=city_baseline,
        assignments=tuple(assignments),
        rules_baseline=rules_baseline,
    )


__all__ = [
    "CLUSTERING_FEATURE_NAMES",
    "DEFAULT_CLUSTER_COUNTS",
    "DEFAULT_KMEANS_N_INIT",
    "DEFAULT_RANDOM_SEED",
    "DEFAULT_STABILITY_REPEATS",
    "DEFAULT_STABILITY_SAMPLE_FRACTION",
    "ClusteringBaselineResult",
    "ClusteringCandidateResult",
    "ClusteringMetrics",
    "RestaurantClusterAssignment",
    "RestaurantClusteringData",
    "RestaurantClusteringReport",
    "build_restaurant_clustering_data",
    "run_restaurant_clustering_experiment",
]
