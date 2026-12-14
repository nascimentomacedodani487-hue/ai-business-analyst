"""Testes de compatibilidade histórica e linhagem de experimentos de ML."""

import json
import sqlite3

import pytest

from ai_analyst.ml.history import (
    ExperimentHistoryStore,
    HistoryIntegrityError,
)
from ai_analyst.ml.schemas import (
    FeatureDefinition,
    MLExperimentConfig,
    MLTaskType,
    PredictionMoment,
)

FINGERPRINT = "a" * 64


def make_config(
    experiment_id: str = "experiment-child-001",
    *,
    dataset_version: str | None = "v2",
    model_version: str | None = "1.2.3",
    parent_experiment_id: str | None = "experiment-parent-001",
) -> MLExperimentConfig:
    """Cria uma configuração atual com metadados explícitos de linhagem."""

    return MLExperimentConfig(
        experiment_id=experiment_id,
        name=f"Experimento {experiment_id}",
        task_type=MLTaskType.CLASSIFICATION,
        dataset_name="Synthetic Delivery Dataset",
        dataset_fingerprint=FINGERPRINT,
        target="is_canceled",
        prediction_moment=PredictionMoment.ORDER_CREATED,
        features=(
            FeatureDefinition(
                name="items_total",
                source="orders.items_total",
                available_at=PredictionMoment.ORDER_CREATED,
            ),
        ),
        algorithm="logistic_regression",
        random_seed=42,
        generator_version="synthetic-delivery-v1",
        code_version="git:0123456789abcdef",
        hyperparameters={"C": 1.0, "max_iter": 500},
        allow_retrospective_features=False,
        dataset_version=dataset_version,
        model_version=model_version,
        parent_experiment_id=parent_experiment_id,
    )


@pytest.fixture
def history_store(tmp_path) -> ExperimentHistoryStore:
    """Repositório SQLite isolado."""

    return ExperimentHistoryStore(tmp_path / "history.sqlite3")


def rewrite_config_json(
    store: ExperimentHistoryStore,
    experiment_id: str,
    *,
    remove_fields: tuple[str, ...] = (),
    add_fields: dict | None = None,
) -> dict:
    """Modifica o JSON persistido para simular contratos históricos."""

    connection = sqlite3.connect(store.path)

    try:
        row = connection.execute(
            """
            SELECT config_json
            FROM experiments
            WHERE experiment_id = ?
            """,
            (experiment_id,),
        ).fetchone()

        if row is None:
            raise AssertionError(
                f"Experimento não encontrado no teste: {experiment_id}"
            )

        payload = json.loads(row[0])

        for field_name in remove_fields:
            payload.pop(field_name, None)

        if add_fields:
            payload.update(add_fields)

        connection.execute(
            """
            UPDATE experiments
            SET config_json = ?
            WHERE experiment_id = ?
            """,
            (
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                experiment_id,
            ),
        )

        connection.commit()

        return payload

    finally:
        connection.close()


# ---------------------------------------------------------------------------
# Formato atual
# ---------------------------------------------------------------------------


def test_current_format_persists_model_version_and_parent_lineage(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    restored = history_store.get_experiment(config.experiment_id)

    assert restored.config.model_version == "1.2.3"
    assert restored.config.parent_experiment_id == "experiment-parent-001"
    assert restored.config.dataset_version == "v2"


def test_current_format_preserves_lineage_across_store_instances(
    tmp_path,
):
    path = tmp_path / "history.sqlite3"

    first_store = ExperimentHistoryStore(path)
    config = make_config()

    first_store.create_experiment(config)

    second_store = ExperimentHistoryStore(path)
    restored = second_store.get_experiment(config.experiment_id)

    assert restored.config.model_version == config.model_version
    assert restored.config.parent_experiment_id == config.parent_experiment_id
    assert restored.config.dataset_version == config.dataset_version


def test_current_format_supports_experiment_without_parent(
    history_store,
):
    config = make_config(
        model_version="2.0.0",
        parent_experiment_id=None,
    )

    history_store.create_experiment(config)

    restored = history_store.get_experiment(config.experiment_id)

    assert restored.config.model_version == "2.0.0"
    assert restored.config.parent_experiment_id is None


def test_current_format_supports_none_model_version_and_parent(
    history_store,
):
    config = make_config(
        model_version=None,
        parent_experiment_id=None,
    )

    history_store.create_experiment(config)

    restored = history_store.get_experiment(config.experiment_id)

    assert restored.config.model_version is None
    assert restored.config.parent_experiment_id is None


def test_list_experiments_preserves_model_lineage(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    records = history_store.list_experiments()

    assert len(records) == 1
    assert records[0].config.model_version == "1.2.3"
    assert records[0].config.parent_experiment_id == "experiment-parent-001"


# ---------------------------------------------------------------------------
# Formato legado: sem dataset_version ou campos de linhagem
# ---------------------------------------------------------------------------


def test_legacy_format_restores_missing_versions_as_none(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    rewrite_config_json(
        history_store,
        config.experiment_id,
        remove_fields=(
            "dataset_version",
            "model_version",
            "parent_experiment_id",
        ),
    )

    restored = history_store.get_experiment(config.experiment_id)

    assert restored.config.dataset_version is None
    assert restored.config.model_version is None
    assert restored.config.parent_experiment_id is None

    assert restored.config.experiment_id == config.experiment_id
    assert restored.config.dataset_fingerprint == FINGERPRINT
    assert restored.config.target == config.target


def test_legacy_format_preserves_other_reproducibility_metadata(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    rewrite_config_json(
        history_store,
        config.experiment_id,
        remove_fields=(
            "dataset_version",
            "model_version",
            "parent_experiment_id",
        ),
    )

    restored = history_store.get_experiment(config.experiment_id)

    assert restored.config.random_seed == 42
    assert restored.config.generator_version == "synthetic-delivery-v1"
    assert restored.config.code_version == "git:0123456789abcdef"
    assert restored.config.features == config.features
    assert dict(restored.config.hyperparameters) == {
        "C": 1.0,
        "max_iter": 500,
    }


# ---------------------------------------------------------------------------
# Formato intermediário: dataset_version sem linhagem
# ---------------------------------------------------------------------------


def test_intermediate_format_preserves_dataset_version_without_lineage(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    rewrite_config_json(
        history_store,
        config.experiment_id,
        remove_fields=(
            "model_version",
            "parent_experiment_id",
        ),
    )

    restored = history_store.get_experiment(config.experiment_id)

    assert restored.config.dataset_version == "v2"
    assert restored.config.model_version is None
    assert restored.config.parent_experiment_id is None


def test_intermediate_format_preserves_dataset_version_after_reopening(
    tmp_path,
):
    path = tmp_path / "history.sqlite3"

    first_store = ExperimentHistoryStore(path)
    config = make_config()

    first_store.create_experiment(config)

    rewrite_config_json(
        first_store,
        config.experiment_id,
        remove_fields=(
            "model_version",
            "parent_experiment_id",
        ),
    )

    second_store = ExperimentHistoryStore(path)
    restored = second_store.get_experiment(config.experiment_id)

    assert restored.config.dataset_version == "v2"
    assert restored.config.model_version is None
    assert restored.config.parent_experiment_id is None


# ---------------------------------------------------------------------------
# Integridade dos contratos históricos
# ---------------------------------------------------------------------------


def test_history_rejects_partial_current_lineage_contract(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    rewrite_config_json(
        history_store,
        config.experiment_id,
        remove_fields=("parent_experiment_id",),
    )

    with pytest.raises(HistoryIntegrityError, match="estrutura"):
        history_store.get_experiment(config.experiment_id)


def test_history_rejects_model_version_without_expected_current_fields(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    rewrite_config_json(
        history_store,
        config.experiment_id,
        remove_fields=(
            "dataset_version",
            "parent_experiment_id",
        ),
    )

    with pytest.raises(HistoryIntegrityError, match="estrutura"):
        history_store.get_experiment(config.experiment_id)


def test_history_rejects_unexpected_configuration_field(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    rewrite_config_json(
        history_store,
        config.experiment_id,
        add_fields={"unexpected_lineage_field": "invalid"},
    )

    with pytest.raises(HistoryIntegrityError, match="estrutura"):
        history_store.get_experiment(config.experiment_id)


def test_history_rejects_configuration_with_unknown_field_set(
    history_store,
):
    config = make_config()

    history_store.create_experiment(config)

    rewrite_config_json(
        history_store,
        config.experiment_id,
        remove_fields=(
            "dataset_version",
            "model_version",
        ),
    )

    with pytest.raises(HistoryIntegrityError, match="estrutura"):
        history_store.get_experiment(config.experiment_id)
