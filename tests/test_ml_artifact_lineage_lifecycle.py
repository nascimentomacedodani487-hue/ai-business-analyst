"""Testes de ciclo de vida e preservação da linhagem dos artefatos de ML."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ai_analyst.ml.artifacts import (
    ARTIFACT_FILENAME,
    METADATA_FILENAME,
    ArtifactStore,
)


def make_fitted_model() -> Pipeline:
    """Cria um pipeline de classificação treinado e reproduzível."""

    X, y = make_classification(
        n_samples=100,
        n_features=5,
        n_informative=3,
        n_redundant=1,
        n_classes=2,
        random_state=42,
    )

    model = Pipeline(
        [
            ("classifier", LogisticRegression(max_iter=500)),
        ]
    )

    model.fit(X, y)

    return model


def make_save_arguments(
    experiment_id: str,
    *,
    model_version: str = "1.0.0",
    parent_experiment_id: str | None = None,
) -> dict:
    """Cria argumentos válidos de persistência com linhagem configurável."""

    return {
        "experiment_id": experiment_id,
        "model_name": "logistic_regression",
        "task_type": "classification",
        "dataset_name": "Synthetic Delivery Dataset",
        "dataset_version": "v1",
        "dataset_fingerprint": "a" * 64,
        "feature_names": (
            "items_total",
            "distance_km",
            "order_hour",
            "city",
        ),
        "hyperparameters": {
            "C": 1.0,
            "max_iter": 500,
        },
        "random_seed": 42,
        "model_version": model_version,
        "parent_experiment_id": parent_experiment_id,
    }


@pytest.fixture
def artifact_store(tmp_path) -> ArtifactStore:
    """Repositório isolado para testes de ciclo de vida."""

    return ArtifactStore(tmp_path / "artifacts")


@pytest.fixture
def fitted_model() -> Pipeline:
    """Modelo treinado compartilhado pelos testes."""

    return make_fitted_model()


# ---------------------------------------------------------------------------
# Rollback isolado
# ---------------------------------------------------------------------------


def test_rollback_removes_only_the_requested_artifact(
    artifact_store,
    fitted_model,
):
    """A remoção do filho não deve remover o artefato pai."""

    parent_metadata = artifact_store.save_model(
        fitted_model,
        **make_save_arguments(
            "lineage-parent-001",
        ),
    )

    child_metadata = artifact_store.save_model(
        fitted_model,
        **make_save_arguments(
            "lineage-child-001",
            model_version="1.1.0",
            parent_experiment_id=parent_metadata.experiment_id,
        ),
    )

    parent_directory = artifact_store.root / parent_metadata.experiment_id
    child_directory = artifact_store.root / child_metadata.experiment_id

    artifact_store.rollback_model(child_metadata)

    assert parent_directory.is_dir()
    assert not child_directory.exists()

    restored_parent = artifact_store.verify(parent_metadata.experiment_id)

    assert restored_parent.experiment_id == parent_metadata.experiment_id
    assert restored_parent.parent_experiment_id is None


def test_rollback_removes_model_and_metadata_together(
    artifact_store,
    fitted_model,
):
    """O rollback deve remover o diretório publicado do experimento."""

    metadata = artifact_store.save_model(
        fitted_model,
        **make_save_arguments(
            "lineage-rollback-001",
        ),
    )

    experiment_directory = artifact_store.root / metadata.experiment_id

    assert (experiment_directory / ARTIFACT_FILENAME).is_file()
    assert (experiment_directory / METADATA_FILENAME).is_file()

    artifact_store.rollback_model(metadata)

    assert not experiment_directory.exists()


# ---------------------------------------------------------------------------
# Preservação da linhagem após a remoção do pai
# ---------------------------------------------------------------------------


def test_child_lineage_survives_parent_artifact_removal(
    artifact_store,
    fitted_model,
):
    """A referência pai-filho deve permanecer nos metadados do filho."""

    parent_metadata = artifact_store.save_model(
        fitted_model,
        **make_save_arguments(
            "lineage-parent-002",
            model_version="1.0.0",
        ),
    )

    child_metadata = artifact_store.save_model(
        fitted_model,
        **make_save_arguments(
            "lineage-child-002",
            model_version="2.0.0",
            parent_experiment_id=parent_metadata.experiment_id,
        ),
    )

    artifact_store.rollback_model(parent_metadata)

    parent_directory = artifact_store.root / parent_metadata.experiment_id
    child_directory = artifact_store.root / child_metadata.experiment_id

    assert not parent_directory.exists()
    assert child_directory.is_dir()

    # O binário e os metadados do filho devem continuar íntegros.
    restored_child = artifact_store.verify(child_metadata.experiment_id)

    assert restored_child.experiment_id == "lineage-child-002"
    assert restored_child.model_version == "2.0.0"
    assert restored_child.parent_experiment_id == "lineage-parent-002"


def test_child_model_remains_loadable_after_parent_artifact_removal(
    artifact_store,
    fitted_model,
):
    """A remoção do pai não deve impedir o carregamento confiável do filho."""

    X, _ = make_classification(
        n_samples=100,
        n_features=5,
        n_informative=3,
        n_redundant=1,
        n_classes=2,
        random_state=42,
    )

    parent_metadata = artifact_store.save_model(
        fitted_model,
        **make_save_arguments(
            "lineage-parent-003",
        ),
    )

    child_metadata = artifact_store.save_model(
        fitted_model,
        **make_save_arguments(
            "lineage-child-003",
            model_version="1.1.0",
            parent_experiment_id=parent_metadata.experiment_id,
        ),
    )

    expected_predictions = fitted_model.predict(X)

    artifact_store.rollback_model(parent_metadata)

    restored_model = artifact_store.load_model(
        child_metadata.experiment_id,
        trusted=True,
    )

    actual_predictions = restored_model.predict(X)

    assert np.array_equal(actual_predictions, expected_predictions)

    restored_metadata = artifact_store.verify(child_metadata.experiment_id)

    assert restored_metadata.parent_experiment_id == parent_metadata.experiment_id
