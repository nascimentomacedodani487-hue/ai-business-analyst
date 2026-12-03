"""Testes de rollback seguro de artefatos de Machine Learning."""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ai_analyst.ml.artifacts import (
    ARTIFACT_FILENAME,
    ArtifactIntegrityError,
    ArtifactMetadata,
    ArtifactNotFoundError,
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


def make_save_arguments() -> dict:
    """Retorna metadados válidos para persistência."""

    return {
        "experiment_id": "rollback-classification-001",
        "model_name": "logistic_regression",
        "task_type": "classification",
        "dataset_name": "Synthetic Delivery Dataset",
        "dataset_version": "v1",
        "dataset_fingerprint": "a" * 64,
        "feature_names": (
            "items_total",
            "order_hour",
            "city",
        ),
        "hyperparameters": {
            "C": 1.0,
            "max_iter": 500,
        },
        "random_seed": 42,
    }


@pytest.fixture
def published_artifact(tmp_path):
    """Publica um artefato válido para os testes de rollback."""

    store = ArtifactStore(tmp_path / "artifacts")

    metadata = store.save_model(
        make_fitted_model(),
        **make_save_arguments(),
    )

    return store, metadata


def test_rollback_model_removes_only_the_expected_published_artifact(
    published_artifact,
):
    store, metadata = published_artifact

    artifact_directory = store.root / metadata.experiment_id

    assert artifact_directory.is_dir()

    store.rollback_model(metadata)

    assert not artifact_directory.exists()

    with pytest.raises(ArtifactNotFoundError):
        store.load_metadata(metadata.experiment_id)


def test_rollback_model_rejects_metadata_from_another_artifact(
    published_artifact,
):
    store, metadata = published_artifact

    artifact_directory = store.root / metadata.experiment_id

    different_metadata = replace(
        metadata,
        artifact_sha256="b" * 64,
    )

    with pytest.raises(ArtifactIntegrityError, match="não corresponde"):
        store.rollback_model(different_metadata)

    assert artifact_directory.is_dir()

    verified = store.verify(metadata.experiment_id)

    assert verified.artifact_sha256 == metadata.artifact_sha256


def test_rollback_model_rejects_tampered_artifact_without_removing_it(
    published_artifact,
):
    store, metadata = published_artifact

    artifact_directory = store.root / metadata.experiment_id
    artifact_path = artifact_directory / ARTIFACT_FILENAME

    artifact_path.write_bytes(b"tampered artifact")

    with pytest.raises(ArtifactIntegrityError):
        store.rollback_model(metadata)

    assert artifact_directory.is_dir()
    assert artifact_path.is_file()


def test_rollback_model_rejects_non_metadata_argument(
    published_artifact,
):
    store, metadata = published_artifact

    with pytest.raises(TypeError, match="ArtifactMetadata"):
        store.rollback_model(metadata.experiment_id)

    assert (store.root / metadata.experiment_id).is_dir()


def test_rollback_model_rejects_missing_artifact(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")

    metadata = ArtifactMetadata(
        schema_version=1,
        experiment_id="missing-rollback-001",
        model_name="logistic_regression",
        task_type="classification",
        dataset_name="Synthetic Delivery Dataset",
        dataset_version="v1",
        dataset_fingerprint="a" * 64,
        artifact_filename=ARTIFACT_FILENAME,
        artifact_sha256="b" * 64,
        artifact_size_bytes=1024,
        created_at="2026-12-01T00:00:00+00:00",
        feature_names=("items_total",),
        hyperparameters={"C": np.float64(1.0)},
        random_seed=42,
        environment={
            "python": "3.14.5",
            "numpy": np.__version__,
            "scikit_learn": "1.9.1",
            "joblib": "1.5.0",
        },
    )

    with pytest.raises(ArtifactNotFoundError):
        store.rollback_model(metadata)
