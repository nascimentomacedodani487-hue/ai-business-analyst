"""Testes do clustering não supervisionado de restaurantes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import RobustScaler

from ai_analyst.ml.clustering import (
    CLUSTERING_FEATURE_NAMES,
    ClusteringBaselineResult,
    ClusteringMetrics,
    _build_rules_based_segmentation,
    build_restaurant_clustering_data,
    run_restaurant_clustering_experiment,
)
from ai_analyst.ml.datasets import (
    DeliveryDataset,
    load_delivery_dataset,
)


@pytest.fixture(scope="module")
def v2_dataset() -> DeliveryDataset:
    """Carrega uma única vez o Synthetic Delivery Dataset v2."""

    return load_delivery_dataset(version="v2")


def _copy_valid_dataset(dataset: DeliveryDataset) -> DeliveryDataset:
    """Cria uma cópia isolada de um dataset válido."""

    tables = {
        table_name: dataset.get_table(table_name) for table_name in dataset.table_names
    }

    metadata = replace(dataset.metadata)

    return DeliveryDataset(
        _tables=tables,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Integridade e rastreabilidade
# ---------------------------------------------------------------------------


def test_build_clustering_data_preserves_dataset_identity(
    v2_dataset: DeliveryDataset,
) -> None:
    result = build_restaurant_clustering_data(v2_dataset)

    assert result.dataset_version == "v2"
    assert result.dataset_fingerprint == v2_dataset.metadata.fingerprint
    assert result.restaurant_count == 200


def test_build_clustering_data_rejects_modified_table_content(
    v2_dataset: DeliveryDataset,
) -> None:
    altered_dataset = _copy_valid_dataset(v2_dataset)

    # Simula alteração posterior à construção do objeto.
    altered_dataset._tables["orders"].loc[0, "items_total"] += 1.0

    with pytest.raises(ValueError, match="fingerprint dos metadados"):
        build_restaurant_clustering_data(altered_dataset)


def test_build_clustering_data_rejects_inconsistent_table_fingerprints(
    v2_dataset: DeliveryDataset,
) -> None:
    invalid_dataset = _copy_valid_dataset(v2_dataset)

    fingerprints = dict(invalid_dataset.metadata.table_fingerprints)
    fingerprints["orders"] = "0" * 64

    # Simula corrupção dos metadados após a construção válida.
    # O bypass é intencional para testar a defesa do módulo de clustering.
    object.__setattr__(
        invalid_dataset.metadata,
        "table_fingerprints",
        fingerprints,
    )

    with pytest.raises(ValueError, match="fingerprints das tabelas"):
        build_restaurant_clustering_data(invalid_dataset)


def test_build_clustering_data_rejects_inconsistent_row_counts(
    v2_dataset: DeliveryDataset,
) -> None:
    invalid_dataset = _copy_valid_dataset(v2_dataset)

    row_counts = dict(invalid_dataset.metadata.row_counts)
    row_counts["orders"] += 1

    # Simula corrupção dos metadados após a construção válida.
    object.__setattr__(
        invalid_dataset.metadata,
        "row_counts",
        row_counts,
    )

    with pytest.raises(ValueError, match="contagens das tabelas"):
        build_restaurant_clustering_data(invalid_dataset)


def test_build_clustering_data_rejects_non_dataset_input() -> None:
    with pytest.raises(TypeError, match="DeliveryDataset"):
        build_restaurant_clustering_data(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Construção dos perfis
# ---------------------------------------------------------------------------


def test_build_clustering_data_creates_expected_feature_matrix(
    v2_dataset: DeliveryDataset,
) -> None:
    result = build_restaurant_clustering_data(v2_dataset)

    features = result.features

    assert features.shape == (200, 11)
    assert tuple(features.columns) == CLUSTERING_FEATURE_NAMES
    assert features.index.is_unique
    assert np.isfinite(features.to_numpy(dtype=np.float64)).all()


def test_build_clustering_data_excludes_identifiers_and_reference_labels(
    v2_dataset: DeliveryDataset,
) -> None:
    result = build_restaurant_clustering_data(v2_dataset)

    excluded_columns = {
        "restaurant_id",
        "category",
        "city",
        "name",
    }

    assert excluded_columns.isdisjoint(result.features.columns)

    assert result.profiles.index.name == "restaurant_id"
    assert "category" in result.profiles.columns
    assert "city" in result.profiles.columns

    assert result.category_labels.equals(result.profiles["category"].astype(str))
    assert result.city_labels.equals(result.profiles["city"].astype(str))


def test_build_clustering_data_preserves_all_restaurants(
    v2_dataset: DeliveryDataset,
) -> None:
    result = build_restaurant_clustering_data(v2_dataset)

    restaurant_ids = set(v2_dataset.restaurants["restaurant_id"])
    profile_ids = set(result.profiles.index)

    assert profile_ids == restaurant_ids
    assert len(profile_ids) == 200


def test_build_clustering_data_aggregates_all_orders(
    v2_dataset: DeliveryDataset,
) -> None:
    result = build_restaurant_clustering_data(v2_dataset)

    profiles = result.profiles

    assert profiles["total_orders"].sum() == len(v2_dataset.orders)
    assert profiles["canceled_orders"].sum() == (
        v2_dataset.orders["status"].eq("canceled").sum()
    )

    assert (profiles["cancellation_rate"] >= 0).all()
    assert (profiles["cancellation_rate"] <= 1).all()


def test_build_clustering_data_keeps_positive_delivery_durations(
    v2_dataset: DeliveryDataset,
) -> None:
    result = build_restaurant_clustering_data(v2_dataset)

    duration_columns = (
        "avg_delivery_minutes",
        "median_delivery_minutes",
        "p90_delivery_minutes",
    )

    for column in duration_columns:
        assert result.profiles[column].notna().all()
        assert (result.profiles[column] > 0).all()


def test_build_clustering_data_returns_independent_copies(
    v2_dataset: DeliveryDataset,
) -> None:
    result = build_restaurant_clustering_data(v2_dataset)

    original_feature = result.features.iloc[0, 0]
    original_category = result.category_labels.iloc[0]
    original_profile_city = result.profiles.iloc[0]["city"]

    features = result.features
    categories = result.category_labels
    profiles = result.profiles

    features.iloc[0, 0] = -999.0
    categories.iloc[0] = "modified"
    profiles.iloc[0, profiles.columns.get_loc("city")] = "modified"

    assert result.features.iloc[0, 0] == original_feature
    assert result.category_labels.iloc[0] == original_category
    assert result.profiles.iloc[0]["city"] == original_profile_city


# ---------------------------------------------------------------------------
# Contrato das métricas
# ---------------------------------------------------------------------------


def test_clustering_metrics_freezes_cluster_sizes() -> None:
    metrics = ClusteringMetrics(
        adjusted_rand_index=0.25,
        silhouette_score=0.30,
        davies_bouldin_score=1.20,
        calinski_harabasz_score=25.0,
        cluster_sizes={
            0: 10,
            1: 15,
        },
    )

    assert metrics.cluster_sizes == {
        0: 10,
        1: 15,
    }

    with pytest.raises(TypeError):
        metrics.cluster_sizes[2] = 5  # type: ignore[index]


def test_clustering_metrics_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError, match="finito"):
        ClusteringMetrics(
            adjusted_rand_index=0.25,
            silhouette_score=float("nan"),
            davies_bouldin_score=1.20,
            calinski_harabasz_score=25.0,
            cluster_sizes={
                0: 10,
                1: 15,
            },
        )


def test_clustering_metrics_rejects_out_of_range_ari() -> None:
    with pytest.raises(ValueError, match="adjusted_rand_index"):
        ClusteringMetrics(
            adjusted_rand_index=1.5,
            silhouette_score=0.30,
            davies_bouldin_score=1.20,
            calinski_harabasz_score=25.0,
            cluster_sizes={
                0: 10,
                1: 15,
            },
        )


def test_clustering_metrics_requires_at_least_two_clusters() -> None:
    with pytest.raises(ValueError, match="pelo menos dois"):
        ClusteringMetrics(
            adjusted_rand_index=0.25,
            silhouette_score=0.30,
            davies_bouldin_score=1.20,
            calinski_harabasz_score=25.0,
            cluster_sizes={
                0: 25,
            },
        )


# ---------------------------------------------------------------------------
# Experimento de clustering
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def clustering_report(
    v2_dataset: DeliveryDataset,
):
    return run_restaurant_clustering_experiment(
        v2_dataset,
        cluster_counts=(2, 3),
        random_seed=42,
        kmeans_n_init=5,
        stability_repeats=3,
    )


def test_clustering_experiment_compares_both_algorithms(
    clustering_report,
) -> None:
    combinations_found = {
        (result.algorithm, result.n_clusters)
        for result in clustering_report.candidate_results
    }

    assert combinations_found == {
        ("kmeans", 2),
        ("kmeans", 3),
        ("agglomerative_ward", 2),
        ("agglomerative_ward", 3),
    }


def test_clustering_experiment_preserves_dataset_fingerprint(
    v2_dataset: DeliveryDataset,
    clustering_report,
) -> None:
    assert clustering_report.dataset_version == "v2"
    assert clustering_report.dataset_fingerprint == v2_dataset.metadata.fingerprint


def test_clustering_experiment_preserves_all_assignments(
    v2_dataset: DeliveryDataset,
    clustering_report,
) -> None:
    assignments = clustering_report.assignments

    expected_ids = set(v2_dataset.restaurants["restaurant_id"])
    observed_ids = {assignment.restaurant_id for assignment in assignments}

    assert len(assignments) == 200
    assert observed_ids == expected_ids


def test_clustering_experiment_selects_highest_silhouette(
    clustering_report,
) -> None:
    selected = next(
        result
        for result in clustering_report.candidate_results
        if result.algorithm == clustering_report.selected_algorithm
        and result.n_clusters == clustering_report.selected_n_clusters
    )

    best_silhouette = max(
        result.metrics.silhouette_score
        for result in clustering_report.candidate_results
    )

    assert selected.metrics.silhouette_score == pytest.approx(best_silhouette)


def test_clustering_experiment_validates_metric_ranges(
    clustering_report,
) -> None:
    for result in clustering_report.candidate_results:
        metrics = result.metrics

        assert -1.0 <= metrics.adjusted_rand_index <= 1.0
        assert -1.0 <= metrics.silhouette_score <= 1.0
        assert metrics.davies_bouldin_score >= 0
        assert metrics.calinski_harabasz_score > 0
        assert sum(metrics.cluster_sizes.values()) == 200


def test_clustering_experiment_calculates_stability_for_all_algorithms(
    clustering_report,
) -> None:
    assert len(clustering_report.candidate_results) == 4

    for result in clustering_report.candidate_results:
        assert result.stability_ari is not None
        assert result.stability_ari_std is not None
        assert -1.0 <= result.stability_ari <= 1.0
        assert result.stability_ari_std >= 0


def test_clustering_experiment_records_stability_protocol(
    clustering_report,
) -> None:
    assert clustering_report.stability_method == (
        "subsample_without_replacement_vs_full_fit_adjusted_rand_index"
    )
    assert clustering_report.stability_sample_fraction == pytest.approx(0.80)
    assert clustering_report.stability_repeats == 3


def test_clustering_experiment_city_baseline_matches_reference_labels(
    v2_dataset: DeliveryDataset,
    clustering_report,
) -> None:
    clustering_data = build_restaurant_clustering_data(v2_dataset)

    expected_ari = adjusted_rand_score(
        clustering_data.category_labels,
        clustering_data.city_labels,
    )

    assert clustering_report.city_baseline.name == "city"
    assert clustering_report.city_baseline.n_clusters == (
        clustering_data.city_labels.nunique()
    )
    assert clustering_report.city_baseline.metrics.adjusted_rand_index == (
        pytest.approx(expected_ari)
    )


def test_clustering_experiment_is_reproducible(
    v2_dataset: DeliveryDataset,
) -> None:
    parameters = {
        "cluster_counts": (3,),
        "random_seed": 123,
        "kmeans_n_init": 5,
        "stability_repeats": 2,
    }

    first = run_restaurant_clustering_experiment(
        v2_dataset,
        **parameters,
    )

    second = run_restaurant_clustering_experiment(
        v2_dataset,
        **parameters,
    )

    first_assignments = [assignment.cluster for assignment in first.assignments]

    second_assignments = [assignment.cluster for assignment in second.assignments]

    assert first.selected_algorithm == second.selected_algorithm
    assert first.selected_n_clusters == second.selected_n_clusters
    assert first_assignments == second_assignments
    assert first.rules_baseline == second.rules_baseline

    for first_result, second_result in zip(
        first.candidate_results,
        second.candidate_results,
        strict=True,
    ):
        assert first_result.stability_ari == pytest.approx(second_result.stability_ari)
        assert first_result.stability_ari_std == pytest.approx(
            second_result.stability_ari_std
        )


# ---------------------------------------------------------------------------
# Baseline operacional baseado em regras
# ---------------------------------------------------------------------------


def test_clustering_experiment_includes_documented_rules_baseline(
    clustering_report,
) -> None:
    baseline = clustering_report.rules_baseline

    assert isinstance(baseline, ClusteringBaselineResult)
    assert baseline.name == "rules_based"
    assert baseline.methodology == "ordered_operational_rules"
    assert len(baseline.rules) == 4

    assert any("operational_attention" in rule for rule in baseline.rules)
    assert any("low_volume" in rule for rule in baseline.rules)
    assert any("high_volume" in rule for rule in baseline.rules)
    assert any("regular_volume" in rule for rule in baseline.rules)

    assert baseline.n_clusters == len(baseline.metrics.cluster_sizes)
    assert baseline.n_clusters >= 2
    assert sum(baseline.metrics.cluster_sizes.values()) == (
        clustering_report.restaurant_count
    )


def test_rules_baseline_uses_quartiles_from_operational_profiles(
    v2_dataset: DeliveryDataset,
    clustering_report,
) -> None:
    profiles = build_restaurant_clustering_data(v2_dataset).profiles
    baseline = clustering_report.rules_baseline

    expected_thresholds = {
        "total_orders_q25": float(np.quantile(profiles["total_orders"], 0.25)),
        "total_orders_q75": float(np.quantile(profiles["total_orders"], 0.75)),
        "cancellation_rate_q75": float(
            np.quantile(profiles["cancellation_rate"], 0.75)
        ),
        "avg_delivery_minutes_q75": float(
            np.quantile(profiles["avg_delivery_minutes"], 0.75)
        ),
    }

    assert set(baseline.thresholds) == set(expected_thresholds)

    for name, expected_value in expected_thresholds.items():
        assert baseline.thresholds[name] == pytest.approx(expected_value)


def test_rules_based_segmentation_applies_priority_and_excludes_category() -> None:
    profiles = pd.DataFrame(
        {
            "total_orders": [1, 2, 3, 4, 5, 6, 7, 8],
            "cancellation_rate": [0.0, 0.0, 0.0, 0.5, 0.0, 0.6, 0.0, 0.0],
            "avg_delivery_minutes": [10.0, 10.0, 10.0, 30.0, 10.0, 40.0, 10.0, 50.0],
            "category": [
                "A",
                "B",
                "C",
                "D",
                "E",
                "F",
                "G",
                "H",
            ],
        },
        index=pd.Index(range(1, 9), name="restaurant_id"),
    )

    labels, segment_names, thresholds, rules = _build_rules_based_segmentation(profiles)

    label_by_restaurant = {
        restaurant_id: segment_names[label]
        for restaurant_id, label in zip(profiles.index, labels, strict=True)
    }

    assert label_by_restaurant == {
        1: "low_volume",
        2: "low_volume",
        3: "regular_volume",
        4: "operational_attention",
        5: "regular_volume",
        6: "operational_attention",
        7: "high_volume",
        8: "operational_attention",
    }

    # O restaurante 8 satisfaz volume alto e duração elevada.
    # A regra de atenção operacional deve prevalecer.
    assert label_by_restaurant[8] == "operational_attention"

    # O restaurante 7 tem volume alto, mas não apresenta os sinais de
    # atenção definidos pelas regras.
    assert label_by_restaurant[7] == "high_volume"

    assert len(segment_names) == 4
    assert len(rules) == 4
    assert thresholds["total_orders_q25"] == pytest.approx(2.75)
    assert thresholds["total_orders_q75"] == pytest.approx(6.25)

    modified_categories = profiles.copy(deep=True)
    modified_categories["category"] = "OTHER_CATEGORY"

    changed_labels, changed_names, changed_thresholds, _ = (
        _build_rules_based_segmentation(modified_categories)
    )

    # Categoria comercial não participa da segmentação operacional.
    assert np.array_equal(labels, changed_labels)
    assert segment_names == changed_names
    assert dict(thresholds) == dict(changed_thresholds)


def test_rules_baseline_metrics_match_independent_recalculation(
    v2_dataset: DeliveryDataset,
    clustering_report,
) -> None:
    clustering_data = build_restaurant_clustering_data(v2_dataset)
    profiles = clustering_data.profiles
    baseline = clustering_report.rules_baseline

    labels, segment_names, _, _ = _build_rules_based_segmentation(profiles)

    scaled_features = RobustScaler(
        quantile_range=(25.0, 75.0),
    ).fit_transform(clustering_data.features.to_numpy(dtype=np.float64))

    categories = clustering_data.category_labels.to_numpy()

    expected_ari = adjusted_rand_score(categories, labels)
    expected_silhouette = silhouette_score(scaled_features, labels)
    expected_davies_bouldin = davies_bouldin_score(scaled_features, labels)
    expected_calinski_harabasz = calinski_harabasz_score(scaled_features, labels)

    unique_labels, counts = np.unique(labels, return_counts=True)
    expected_cluster_sizes = {
        int(cluster): int(count)
        for cluster, count in zip(unique_labels, counts, strict=True)
    }

    assert baseline.n_clusters == len(segment_names)
    assert baseline.metrics.adjusted_rand_index == pytest.approx(expected_ari)
    assert baseline.metrics.silhouette_score == pytest.approx(expected_silhouette)
    assert baseline.metrics.davies_bouldin_score == pytest.approx(
        expected_davies_bouldin
    )
    assert baseline.metrics.calinski_harabasz_score == pytest.approx(
        expected_calinski_harabasz
    )
    assert dict(baseline.metrics.cluster_sizes) == expected_cluster_sizes


def test_rules_baseline_does_not_participate_in_algorithm_selection(
    clustering_report,
) -> None:
    expected_selected = min(
        clustering_report.candidate_results,
        key=lambda result: (
            -result.metrics.silhouette_score,
            result.metrics.davies_bouldin_score,
            -result.metrics.calinski_harabasz_score,
            result.n_clusters,
            result.algorithm,
        ),
    )

    assert clustering_report.selected_algorithm == expected_selected.algorithm
    assert clustering_report.selected_n_clusters == expected_selected.n_clusters

    assert clustering_report.rules_baseline is not None
    assert clustering_report.rules_baseline.name not in {
        result.algorithm for result in clustering_report.candidate_results
    }

    assert clustering_report.rules_baseline.metrics.silhouette_score not in (
        result.metrics.silhouette_score
        for result in clustering_report.candidate_results
    ) or clustering_report.rules_baseline.metrics.silhouette_score == (
        expected_selected.metrics.silhouette_score
    )


def test_rules_baseline_thresholds_are_immutable(
    clustering_report,
) -> None:
    baseline = clustering_report.rules_baseline

    with pytest.raises(TypeError):
        baseline.thresholds["total_orders_q25"] = -1.0  # type: ignore[index]


def test_rules_baseline_does_not_mutate_operational_profiles() -> None:
    profiles = pd.DataFrame(
        {
            "total_orders": [1, 2, 3, 4, 5, 6, 7, 8],
            "cancellation_rate": [0.0, 0.0, 0.0, 0.5, 0.0, 0.6, 0.0, 0.0],
            "avg_delivery_minutes": [10.0, 10.0, 10.0, 30.0, 10.0, 40.0, 10.0, 50.0],
        },
        index=pd.Index(range(1, 9), name="restaurant_id"),
    )
    original = profiles.copy(deep=True)

    _build_rules_based_segmentation(profiles)

    pd.testing.assert_frame_equal(profiles, original)


@pytest.mark.parametrize(
    "column",
    (
        "total_orders",
        "cancellation_rate",
        "avg_delivery_minutes",
    ),
)
def test_rules_baseline_rejects_missing_operational_values(
    column: str,
) -> None:
    profiles = pd.DataFrame(
        {
            "total_orders": [1, 2, 3, 4, 5, 6, 7, 8],
            "cancellation_rate": [0.0, 0.0, 0.0, 0.5, 0.0, 0.6, 0.0, 0.0],
            "avg_delivery_minutes": [10.0, 10.0, 10.0, 30.0, 10.0, 40.0, 10.0, 50.0],
        }
    )
    profiles.loc[0, column] = np.nan

    with pytest.raises(ValueError, match="valores ausentes"):
        _build_rules_based_segmentation(profiles)


def test_rules_baseline_rejects_cancellation_rate_outside_valid_range() -> None:
    profiles = pd.DataFrame(
        {
            "total_orders": [1, 2, 3, 4, 5, 6, 7, 8],
            "cancellation_rate": [0.0, 0.0, 0.0, 0.5, 0.0, 1.1, 0.0, 0.0],
            "avg_delivery_minutes": [10.0, 10.0, 10.0, 30.0, 10.0, 40.0, 10.0, 50.0],
        }
    )

    with pytest.raises(ValueError, match="cancellation_rate"):
        _build_rules_based_segmentation(profiles)


def test_rules_baseline_rejects_profiles_that_produce_only_one_segment() -> None:
    profiles = pd.DataFrame(
        {
            "total_orders": [10] * 8,
            "cancellation_rate": [0.1] * 8,
            "avg_delivery_minutes": [20.0] * 8,
        }
    )

    with pytest.raises(ValueError, match="quantidade inválida"):
        _build_rules_based_segmentation(profiles)


def test_rules_baseline_contract_requires_documented_rules() -> None:
    metrics = ClusteringMetrics(
        adjusted_rand_index=0.0,
        silhouette_score=0.2,
        davies_bouldin_score=1.0,
        calinski_harabasz_score=10.0,
        cluster_sizes={
            0: 4,
            1: 4,
        },
    )

    with pytest.raises(ValueError, match="regras e limites"):
        ClusteringBaselineResult(
            name="rules_based",
            n_clusters=2,
            metrics=metrics,
            methodology="ordered_operational_rules",
        )


# ---------------------------------------------------------------------------
# Validação dos parâmetros do experimento
# ---------------------------------------------------------------------------


def test_clustering_experiment_rejects_duplicate_cluster_counts(
    v2_dataset: DeliveryDataset,
) -> None:
    with pytest.raises(ValueError, match="duplicatas"):
        run_restaurant_clustering_experiment(
            v2_dataset,
            cluster_counts=(2, 2),
            stability_repeats=2,
        )


def test_clustering_experiment_rejects_cluster_count_equal_to_sample_size(
    v2_dataset: DeliveryDataset,
) -> None:
    with pytest.raises(ValueError, match="quantidade de clusters"):
        run_restaurant_clustering_experiment(
            v2_dataset,
            cluster_counts=(200,),
            stability_repeats=2,
        )


def test_clustering_experiment_rejects_boolean_random_seed(
    v2_dataset: DeliveryDataset,
) -> None:
    with pytest.raises(TypeError, match="random_seed"):
        run_restaurant_clustering_experiment(
            v2_dataset,
            random_seed=True,  # type: ignore[arg-type]
            cluster_counts=(2,),
            stability_repeats=2,
        )


def test_clustering_experiment_rejects_non_positive_n_init(
    v2_dataset: DeliveryDataset,
) -> None:
    with pytest.raises(ValueError, match="kmeans_n_init"):
        run_restaurant_clustering_experiment(
            v2_dataset,
            cluster_counts=(2,),
            kmeans_n_init=0,
            stability_repeats=2,
        )


def test_clustering_experiment_rejects_insufficient_stability_repeats(
    v2_dataset: DeliveryDataset,
) -> None:
    with pytest.raises(ValueError, match="stability_repeats"):
        run_restaurant_clustering_experiment(
            v2_dataset,
            cluster_counts=(2,),
            stability_repeats=1,
        )


def test_clustering_experiment_rejects_invalid_stability_fraction(
    v2_dataset: DeliveryDataset,
) -> None:
    with pytest.raises(ValueError, match="stability_sample_fraction"):
        run_restaurant_clustering_experiment(
            v2_dataset,
            cluster_counts=(2,),
            stability_sample_fraction=1.0,
            stability_repeats=2,
        )


def test_clustering_experiment_rejects_boolean_stability_fraction(
    v2_dataset: DeliveryDataset,
) -> None:
    with pytest.raises(TypeError, match="stability_sample_fraction"):
        run_restaurant_clustering_experiment(
            v2_dataset,
            cluster_counts=(2,),
            stability_sample_fraction=True,
            stability_repeats=2,
        )


def test_clustering_experiment_rejects_clusters_too_large_for_subsample(
    v2_dataset: DeliveryDataset,
) -> None:
    with pytest.raises(ValueError, match="subamostra de estabilidade"):
        run_restaurant_clustering_experiment(
            v2_dataset,
            cluster_counts=(160,),
            stability_sample_fraction=0.80,
            stability_repeats=2,
        )
