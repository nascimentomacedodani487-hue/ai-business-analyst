"""Testes de importância e estabilidade das features na classificação."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.artifacts import ArtifactStore
from ai_analyst.ml.classification_runner import (
    run_cancellation_classification_experiment,
)
from ai_analyst.ml.datasets import (
    DATASET_NAME,
    DATASET_PERIOD,
    DATASET_VERSION,
    FINGERPRINT_ALGORITHM,
    DatasetMetadata,
    DeliveryDataset,
    calculate_dataset_fingerprint,
)
from ai_analyst.ml.history import ExperimentHistoryStore

MODEL_NAMES = ("logistic_regression",)

VALIDATION_WINDOWS = (
    ("2025-09-01", "2025-09-30"),
    ("2025-10-01", "2025-10-31"),
)

EXPECTED_IMPORTANCE_METHOD = "permutation"
EXPECTED_IMPORTANCE_SCORING = "average_precision"
EXPECTED_IMPORTANCE_REPEATS = 10
EXPECTED_RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Dados e execução auxiliares
# ---------------------------------------------------------------------------


def make_delivery_dataset(
    n_orders: int = 10_000,
) -> DeliveryDataset:
    """Cria um dataset sintético reproduzível para os testes."""

    tables = generate_tables(
        seed=42,
        n_orders=n_orders,
    )

    fingerprint = calculate_dataset_fingerprint(
        tables,
        algorithm=FINGERPRINT_ALGORITHM,
    )

    metadata = DatasetMetadata(
        name=DATASET_NAME,
        version=DATASET_VERSION,
        period=DATASET_PERIOD,
        source_path="synthetic://classification-feature-importance-tests",
        fingerprint=fingerprint.sha256,
        fingerprint_algorithm=FINGERPRINT_ALGORITHM,
        table_fingerprints=fingerprint.table_sha256,
        row_counts={
            table_name: len(dataframe) for table_name, dataframe in tables.items()
        },
    )

    return DeliveryDataset(
        _tables=tables,
        metadata=metadata,
    )


@pytest.fixture(scope="module")
def delivery_dataset() -> DeliveryDataset:
    """Dataset compartilhado pelas execuções deste módulo."""

    return make_delivery_dataset()


def run_feature_importance_experiment(
    *,
    root: Path,
    dataset: DeliveryDataset,
    experiment_id: str,
):
    """Executa um experimento isolado para avaliar importância de features."""

    root.mkdir(parents=True, exist_ok=True)

    history_store = ExperimentHistoryStore(
        root / "history.sqlite3",
    )

    artifact_store = ArtifactStore(
        root / "artifacts",
    )

    report = run_cancellation_classification_experiment(
        experiment_id=experiment_id,
        dataset=dataset,
        history_store=history_store,
        artifact_store=artifact_store,
        model_names=MODEL_NAMES,
        random_seed=EXPECTED_RANDOM_SEED,
        n_jobs=1,
    )

    return {
        "report": report,
        "history": history_store,
        "artifacts": artifact_store,
        "root": root,
    }


@pytest.fixture(scope="module")
def completed_experiment(
    delivery_dataset: DeliveryDataset,
    tmp_path_factory,
):
    """Executa e compartilha um experimento completo."""

    root = tmp_path_factory.mktemp("classification-feature-importance")

    return run_feature_importance_experiment(
        root=root,
        dataset=delivery_dataset,
        experiment_id="classification-feature-importance-001",
    )


@pytest.fixture(scope="module")
def repeated_experiment(
    delivery_dataset: DeliveryDataset,
    tmp_path_factory,
):
    """Repete o experimento com a mesma seed para verificar reprodutibilidade."""

    root = tmp_path_factory.mktemp("classification-feature-importance-repeat")

    return run_feature_importance_experiment(
        root=root,
        dataset=delivery_dataset,
        experiment_id="classification-feature-importance-002",
    )


def feature_map(window_importance):
    """Indexa as importâncias de uma janela pelo nome da feature."""

    return {item.feature_name: item for item in window_importance.features}


# ---------------------------------------------------------------------------
# Contrato e configuração
# ---------------------------------------------------------------------------


def test_report_exposes_permutation_importance_configuration(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert report.feature_importance_method == EXPECTED_IMPORTANCE_METHOD
    assert report.feature_importance_scoring == EXPECTED_IMPORTANCE_SCORING
    assert report.feature_importance_repeats == EXPECTED_IMPORTANCE_REPEATS
    assert report.feature_importance_random_seed == EXPECTED_RANDOM_SEED


def test_report_contains_importance_for_each_validation_window(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert isinstance(report.feature_importance_by_window, tuple)
    assert len(report.feature_importance_by_window) == len(VALIDATION_WINDOWS)

    observed_windows = tuple(
        (
            window.test_start,
            window.test_end,
        )
        for window in report.feature_importance_by_window
    )

    assert observed_windows == VALIDATION_WINDOWS


def test_feature_importance_uses_only_validation_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    validation_periods = {
        (window.test_start, window.test_end)
        for window in report.feature_importance_by_window
    }

    assert validation_periods == set(VALIDATION_WINDOWS)

    holdout_period = (
        report.holdout.test_start,
        report.holdout.test_end,
    )

    assert holdout_period not in validation_periods


# ---------------------------------------------------------------------------
# Importância por janela
# ---------------------------------------------------------------------------


def test_each_validation_window_contains_all_selected_features(
    completed_experiment,
):
    report = completed_experiment["report"]

    expected_features = set(report.feature_names)

    for window_importance in report.feature_importance_by_window:
        observed_features = {item.feature_name for item in window_importance.features}

        assert observed_features == expected_features
        assert len(window_importance.features) == len(expected_features)


def test_feature_importance_sample_counts_match_validation_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    selected_model = next(
        result
        for result in report.model_results
        if result.model_name == report.selected_model
    )

    for importance_window, validation_window in zip(
        report.feature_importance_by_window,
        selected_model.windows,
        strict=True,
    ):
        assert importance_window.sample_count == validation_window.test_count


def test_each_feature_importance_contains_all_repetitions(
    completed_experiment,
):
    report = completed_experiment["report"]

    for window_importance in report.feature_importance_by_window:
        for item in window_importance.features:
            assert isinstance(item.repeat_importances, tuple)
            assert len(item.repeat_importances) == EXPECTED_IMPORTANCE_REPEATS


def test_feature_importance_mean_matches_repeated_permutations(
    completed_experiment,
):
    report = completed_experiment["report"]

    for window_importance in report.feature_importance_by_window:
        for item in window_importance.features:
            expected_mean = float(np.mean(item.repeat_importances))

            assert item.mean_importance == pytest.approx(expected_mean)


def test_feature_importance_standard_deviation_matches_repetitions(
    completed_experiment,
):
    report = completed_experiment["report"]

    for window_importance in report.feature_importance_by_window:
        for item in window_importance.features:
            expected_std = float(np.std(item.repeat_importances))

            assert item.std_importance == pytest.approx(expected_std)


def test_feature_importance_values_are_finite(
    completed_experiment,
):
    report = completed_experiment["report"]

    for window_importance in report.feature_importance_by_window:
        for item in window_importance.features:
            assert np.isfinite(item.mean_importance)
            assert np.isfinite(item.std_importance)

            assert np.isfinite(
                np.asarray(item.repeat_importances, dtype=np.float64)
            ).all()

            assert item.std_importance >= 0.0


def test_feature_importance_ranking_is_complete_and_ordered(
    completed_experiment,
):
    report = completed_experiment["report"]

    for window_importance in report.feature_importance_by_window:
        features = window_importance.features

        observed_ranks = sorted(item.rank for item in features)

        assert observed_ranks == list(range(1, len(features) + 1))

        expected_order = sorted(
            features,
            key=lambda item: (
                -item.mean_importance,
                item.feature_name,
            ),
        )

        assert tuple(item.feature_name for item in features) == tuple(
            item.feature_name for item in expected_order
        )


def test_feature_importance_allows_negative_contributions(
    completed_experiment,
):
    report = completed_experiment["report"]

    for window_importance in report.feature_importance_by_window:
        for item in window_importance.features:
            # Importâncias negativas são válidas: podem indicar que a
            # permutação melhorou o score observado naquela janela.
            assert isinstance(item.mean_importance, float)


# ---------------------------------------------------------------------------
# Estabilidade entre janelas
# ---------------------------------------------------------------------------


def test_report_contains_stability_for_every_feature(
    completed_experiment,
):
    report = completed_experiment["report"]

    assert isinstance(report.feature_importance_stability, tuple)

    observed_features = {
        item.feature_name for item in report.feature_importance_stability
    }

    assert observed_features == set(report.feature_names)
    assert len(report.feature_importance_stability) == len(report.feature_names)


def test_feature_stability_uses_all_validation_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    for item in report.feature_importance_stability:
        assert item.window_count == len(VALIDATION_WINDOWS)


def test_feature_stability_mean_matches_window_importances(
    completed_experiment,
):
    report = completed_experiment["report"]

    window_maps = [
        feature_map(window) for window in report.feature_importance_by_window
    ]

    for stability in report.feature_importance_stability:
        values = np.asarray(
            [
                mapping[stability.feature_name].mean_importance
                for mapping in window_maps
            ],
            dtype=np.float64,
        )

        assert stability.mean_importance == pytest.approx(np.mean(values))
        assert stability.std_importance == pytest.approx(np.std(values))
        assert stability.min_importance == pytest.approx(np.min(values))
        assert stability.max_importance == pytest.approx(np.max(values))
        assert stability.importance_range == pytest.approx(np.ptp(values))


def test_feature_stability_rank_statistics_match_window_rankings(
    completed_experiment,
):
    report = completed_experiment["report"]

    window_maps = [
        feature_map(window) for window in report.feature_importance_by_window
    ]

    for stability in report.feature_importance_stability:
        ranks = np.asarray(
            [mapping[stability.feature_name].rank for mapping in window_maps],
            dtype=np.float64,
        )

        assert stability.mean_rank == pytest.approx(np.mean(ranks))
        assert stability.rank_std == pytest.approx(np.std(ranks))
        assert stability.rank_range == pytest.approx(np.ptp(ranks))


def test_feature_stability_counts_positive_importance_windows(
    completed_experiment,
):
    report = completed_experiment["report"]

    window_maps = [
        feature_map(window) for window in report.feature_importance_by_window
    ]

    for stability in report.feature_importance_stability:
        expected_count = sum(
            mapping[stability.feature_name].mean_importance > 0.0
            for mapping in window_maps
        )

        assert stability.positive_windows == expected_count
        assert 0 <= stability.positive_windows <= stability.window_count


def test_feature_stability_statistics_are_finite(
    completed_experiment,
):
    report = completed_experiment["report"]

    for item in report.feature_importance_stability:
        numeric_values = (
            item.mean_importance,
            item.std_importance,
            item.min_importance,
            item.max_importance,
            item.importance_range,
            item.mean_rank,
            item.rank_std,
            item.rank_range,
        )

        assert np.isfinite(numeric_values).all()

        assert item.std_importance >= 0.0
        assert item.importance_range >= 0.0
        assert item.rank_std >= 0.0
        assert item.rank_range >= 0.0


# ---------------------------------------------------------------------------
# Reprodutibilidade
# ---------------------------------------------------------------------------


def test_permutation_importance_is_reproducible_with_same_seed(
    completed_experiment,
    repeated_experiment,
):
    first_report = completed_experiment["report"]
    second_report = repeated_experiment["report"]

    assert first_report.feature_names == second_report.feature_names
    assert first_report.selected_model == second_report.selected_model
    assert first_report.feature_importance_random_seed == (
        second_report.feature_importance_random_seed
    )

    for first_window, second_window in zip(
        first_report.feature_importance_by_window,
        second_report.feature_importance_by_window,
        strict=True,
    ):
        assert (first_window.test_start, first_window.test_end) == (
            second_window.test_start,
            second_window.test_end,
        )

        first_features = feature_map(first_window)
        second_features = feature_map(second_window)

        assert first_features.keys() == second_features.keys()

        for feature_name in first_features:
            first = first_features[feature_name]
            second = second_features[feature_name]

            assert first.repeat_importances == pytest.approx(
                second.repeat_importances,
                abs=1e-12,
            )


# ---------------------------------------------------------------------------
# Persistência no histórico
# ---------------------------------------------------------------------------


def test_runner_persists_permutation_importance_configuration_in_history(
    completed_experiment,
):
    report = completed_experiment["report"]
    history = completed_experiment["history"]

    record = history.get_experiment(report.experiment_id)
    hyperparameters = record.config.hyperparameters

    assert (
        hyperparameters["permutation_importance_method"] == EXPECTED_IMPORTANCE_METHOD
    )

    assert (
        hyperparameters["permutation_importance_scoring"] == EXPECTED_IMPORTANCE_SCORING
    )

    assert (
        hyperparameters["permutation_importance_repeats"] == EXPECTED_IMPORTANCE_REPEATS
    )

    assert hyperparameters["permutation_importance_random_seed"] == EXPECTED_RANDOM_SEED


def test_runner_persists_aggregated_feature_importance_in_history(
    completed_experiment,
):
    report = completed_experiment["report"]
    history = completed_experiment["history"]

    record = history.get_experiment(report.experiment_id)

    for item in report.feature_importance_stability:
        prefix = f"feature_importance_{item.feature_name}"

        assert record.metrics[f"{prefix}_mean"] == pytest.approx(item.mean_importance)

        assert record.metrics[f"{prefix}_std_across_windows"] == pytest.approx(
            item.std_importance
        )

        assert record.metrics[f"{prefix}_mean_rank"] == pytest.approx(item.mean_rank)

        assert record.metrics[f"{prefix}_rank_std"] == pytest.approx(item.rank_std)

        assert record.metrics[f"{prefix}_positive_windows"] == (item.positive_windows)

        assert record.metrics[f"{prefix}_window_count"] == item.window_count


def test_runner_persists_per_window_feature_importance_in_history(
    completed_experiment,
):
    report = completed_experiment["report"]
    history = completed_experiment["history"]

    record = history.get_experiment(report.experiment_id)

    for window_index, window in enumerate(
        report.feature_importance_by_window,
        start=1,
    ):
        for item in window.features:
            prefix = (
                f"validation_window_{window_index}_"
                f"feature_importance_{item.feature_name}"
            )

            assert record.metrics[f"{prefix}_mean"] == pytest.approx(
                item.mean_importance
            )

            assert record.metrics[f"{prefix}_std"] == pytest.approx(item.std_importance)

            assert record.metrics[f"{prefix}_rank"] == item.rank


# ---------------------------------------------------------------------------
# Persistência nos metadados do artefato
# ---------------------------------------------------------------------------


def test_runner_persists_permutation_importance_configuration_in_artifact(
    completed_experiment,
):
    report = completed_experiment["report"]
    artifacts = completed_experiment["artifacts"]

    metadata = artifacts.verify(report.experiment_id)
    stored = metadata.hyperparameters["permutation_importance"]

    assert stored["method"] == EXPECTED_IMPORTANCE_METHOD
    assert stored["scoring"] == EXPECTED_IMPORTANCE_SCORING
    assert stored["repeats"] == EXPECTED_IMPORTANCE_REPEATS
    assert stored["random_seed"] == EXPECTED_RANDOM_SEED


def test_runner_persists_all_window_importances_in_artifact(
    completed_experiment,
):
    report = completed_experiment["report"]
    artifacts = completed_experiment["artifacts"]

    metadata = artifacts.verify(report.experiment_id)
    stored = metadata.hyperparameters["permutation_importance"]["windows"]

    assert len(stored) == len(report.feature_importance_by_window)

    for stored_window, report_window in zip(
        stored,
        report.feature_importance_by_window,
        strict=True,
    ):
        assert stored_window["test_start"] == report_window.test_start
        assert stored_window["test_end"] == report_window.test_end
        assert stored_window["sample_count"] == report_window.sample_count

        stored_features = {
            item["feature_name"]: item for item in stored_window["features"]
        }

        report_features = feature_map(report_window)

        assert stored_features.keys() == report_features.keys()

        for feature_name, report_item in report_features.items():
            stored_item = stored_features[feature_name]

            assert stored_item["mean_importance"] == pytest.approx(
                report_item.mean_importance
            )

            assert stored_item["std_importance"] == pytest.approx(
                report_item.std_importance
            )

            assert stored_item["rank"] == report_item.rank

            assert stored_item["repeat_importances"] == pytest.approx(
                report_item.repeat_importances
            )


def test_runner_persists_feature_stability_in_artifact(
    completed_experiment,
):
    report = completed_experiment["report"]
    artifacts = completed_experiment["artifacts"]

    metadata = artifacts.verify(report.experiment_id)
    stored = metadata.hyperparameters["permutation_importance"]["stability"]

    assert len(stored) == len(report.feature_importance_stability)

    stored_features = {item["feature_name"]: item for item in stored}

    for item in report.feature_importance_stability:
        persisted = stored_features[item.feature_name]

        assert persisted["mean_importance"] == pytest.approx(item.mean_importance)

        assert persisted["std_importance"] == pytest.approx(item.std_importance)

        assert persisted["mean_rank"] == pytest.approx(item.mean_rank)
        assert persisted["rank_std"] == pytest.approx(item.rank_std)
        assert persisted["positive_windows"] == item.positive_windows
        assert persisted["window_count"] == item.window_count


# ---------------------------------------------------------------------------
# Validação da configuração
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("invalid_repeats", "exception_type"),
    [
        (True, TypeError),
        (False, TypeError),
        (1.5, TypeError),
        ("10", TypeError),
        (0, ValueError),
        (-1, ValueError),
    ],
)
def test_runner_rejects_invalid_permutation_repeat_count(
    delivery_dataset,
    tmp_path,
    invalid_repeats,
    exception_type,
):
    history = ExperimentHistoryStore(
        tmp_path / "history.sqlite3",
    )

    artifacts = ArtifactStore(
        tmp_path / "artifacts",
    )

    with pytest.raises(exception_type, match="permutation_repeats"):
        run_cancellation_classification_experiment(
            experiment_id="invalid-permutation-repeats-001",
            dataset=delivery_dataset,
            history_store=history,
            artifact_store=artifacts,
            model_names=MODEL_NAMES,
            permutation_repeats=invalid_repeats,
            n_jobs=1,
        )

    assert history.count_experiments() == 0
