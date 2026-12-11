"""Testes de persistência e integridade dos artefatos de Machine Learning."""

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ai_analyst.ml.artifacts import (
    ARTIFACT_FILENAME,
    ARTIFACT_METADATA_VERSION,
    DEFAULT_ARTIFACTS_DIR,
    METADATA_FILENAME,
    ArtifactAlreadyExistsError,
    ArtifactIntegrityError,
    ArtifactMetadata,
    ArtifactNotFoundError,
    ArtifactSecurityError,
    ArtifactStore,
)

FINGERPRINT = "a" * 64


def make_fitted_model():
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

    return model, X, y


def make_save_arguments():
    """Retorna metadados válidos para persistência."""

    return {
        "experiment_id": "classification-test-001",
        "model_name": "logistic_regression",
        "task_type": "classification",
        "dataset_name": "Synthetic Delivery Dataset",
        "dataset_version": "v1",
        "dataset_fingerprint": FINGERPRINT,
        "feature_names": (
            "items_total",
            "distance_km",
            "order_hour",
            "city",
        ),
        "hyperparameters": {
            "C": 1.0,
            "max_iter": 500,
            "random_state": 42,
        },
        "random_seed": 42,
    }


def make_metadata_payload(**overrides):
    """Monta um contrato de metadados válido na versão atual."""

    payload = {
        "schema_version": ARTIFACT_METADATA_VERSION,
        "experiment_id": "classification-test-001",
        "model_name": "logistic_regression",
        "task_type": "classification",
        "dataset_name": "Synthetic Delivery Dataset",
        "dataset_version": "v1",
        "dataset_fingerprint": FINGERPRINT,
        "artifact_filename": ARTIFACT_FILENAME,
        "artifact_sha256": "b" * 64,
        "artifact_size_bytes": 1024,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": (
            "items_total",
            "distance_km",
            "order_hour",
        ),
        "hyperparameters": {
            "C": 1.0,
            "max_iter": 500,
        },
        "random_seed": 42,
        "environment": {
            "python": "3.14.5",
            "numpy": "2.0.0",
            "scikit_learn": "1.9.1",
            "joblib": "1.5.0",
        },
        "model_version": None,
        "parent_experiment_id": None,
    }

    payload.update(overrides)

    return payload


def make_legacy_metadata_payload(**overrides):
    """Monta um contrato de metadados legado versão 1."""

    payload = make_metadata_payload(schema_version=1, **overrides)

    payload.pop("model_version", None)
    payload.pop("parent_experiment_id", None)

    return payload


@pytest.fixture
def fitted_model_and_data():
    """Modelo treinado compartilhado pelos testes."""

    return make_fitted_model()


@pytest.fixture
def artifact_store(tmp_path):
    """Repositório de artefatos isolado em diretório temporário."""

    return ArtifactStore(tmp_path / "artifacts")


@pytest.fixture
def saved_artifact(artifact_store, fitted_model_and_data):
    """Persiste um experimento válido para os testes de recuperação."""

    model, _, _ = fitted_model_and_data

    metadata = artifact_store.save_model(
        model,
        **make_save_arguments(),
    )

    return artifact_store, metadata


# ---------------------------------------------------------------------------
# Contrato de metadados
# ---------------------------------------------------------------------------


def test_metadata_creates_valid_contract():
    payload = make_metadata_payload()

    metadata = ArtifactMetadata(**payload)

    assert metadata.experiment_id == "classification-test-001"
    assert metadata.model_name == "logistic_regression"
    assert metadata.task_type == "classification"
    assert metadata.schema_version == ARTIFACT_METADATA_VERSION
    assert metadata.model_version is None
    assert metadata.parent_experiment_id is None
    assert len(metadata.dataset_fingerprint) == 64
    assert len(metadata.artifact_sha256) == 64


def test_metadata_normalizes_hashes_to_lowercase():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            dataset_fingerprint="A" * 64,
            artifact_sha256="B" * 64,
        )
    )

    assert metadata.dataset_fingerprint == "a" * 64
    assert metadata.artifact_sha256 == "b" * 64


def test_metadata_accepts_all_supported_task_types():
    for task_type in (
        "regression",
        "forecasting",
        "classification",
    ):
        metadata = ArtifactMetadata(**make_metadata_payload(task_type=task_type))

        assert metadata.task_type == task_type


def test_metadata_normalizes_feature_names():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            feature_names=[
                "items_total",
                "distance_km",
            ]
        )
    )

    assert metadata.feature_names == (
        "items_total",
        "distance_km",
    )


def test_metadata_supports_nested_json_parameters():
    parameters = {
        "max_depth": 8,
        "features": ["city", "items_total"],
        "configuration": {
            "learning_rate": 0.05,
            "enabled": True,
        },
    }

    metadata = ArtifactMetadata(**make_metadata_payload(hyperparameters=parameters))

    assert metadata.hyperparameters["max_depth"] == 8
    assert metadata.hyperparameters["features"] == ("city", "items_total")
    assert metadata.hyperparameters["configuration"]["enabled"] is True

    serialized = metadata.to_dict()

    assert serialized["hyperparameters"]["features"] == ["city", "items_total"]


def test_metadata_converts_numpy_values_to_json_compatible_values():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            hyperparameters={
                "iterations": np.int64(100),
                "learning_rate": np.float64(0.05),
                "enabled": np.bool_(True),
            }
        )
    )

    serialized = metadata.to_dict()

    assert serialized["hyperparameters"] == {
        "iterations": 100,
        "learning_rate": pytest.approx(0.05),
        "enabled": True,
    }


def test_metadata_supports_nested_numpy_arrays():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            hyperparameters={
                "weights": np.array([0.1, 0.2, 0.3]),
            }
        )
    )

    serialized = metadata.to_dict()

    assert serialized["hyperparameters"]["weights"] == pytest.approx([0.1, 0.2, 0.3])


def test_metadata_to_dict_returns_json_compatible_structure():
    metadata = ArtifactMetadata(**make_metadata_payload())

    serialized = metadata.to_dict()

    encoded = json.dumps(
        serialized,
        ensure_ascii=False,
        allow_nan=False,
    )

    assert isinstance(encoded, str)


def test_metadata_round_trips_through_dictionary():
    metadata = ArtifactMetadata(**make_metadata_payload())

    restored = ArtifactMetadata.from_dict(metadata.to_dict())

    assert restored.to_dict() == metadata.to_dict()


def test_metadata_rejects_mutation_of_top_level_mapping():
    metadata = ArtifactMetadata(**make_metadata_payload())

    with pytest.raises(TypeError):
        metadata.hyperparameters["C"] = 10.0


def test_metadata_rejects_nested_hyperparameter_mutation():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            hyperparameters={
                "configuration": {
                    "learning_rate": 0.05,
                },
                "features": ["city", "items_total"],
            }
        )
    )

    with pytest.raises(TypeError):
        metadata.hyperparameters["configuration"]["learning_rate"] = 0.1

    with pytest.raises(TypeError):
        metadata.hyperparameters["features"][0] = "distance_km"

    with pytest.raises(AttributeError):
        metadata.hyperparameters["features"].append("distance_km")


def test_metadata_rejects_duplicate_features():
    with pytest.raises(ValueError, match="duplicatas"):
        ArtifactMetadata(
            **make_metadata_payload(
                feature_names=[
                    "items_total",
                    "items_total",
                ]
            )
        )


def test_metadata_rejects_mapping_as_feature_names():
    with pytest.raises(TypeError, match="feature_names"):
        ArtifactMetadata(
            **make_metadata_payload(
                feature_names={
                    "city": "city",
                }
            )
        )


@pytest.mark.parametrize(
    "invalid_identifier",
    [
        "",
        " ",
        "../outside",
        " .. ",
        ".",
        "folder/experiment",
        "folder\\experiment",
        "a" * 129,
    ],
)
def test_metadata_rejects_invalid_experiment_identifier(
    invalid_identifier,
):
    with pytest.raises(ValueError, match="experiment_id"):
        ArtifactMetadata(**make_metadata_payload(experiment_id=invalid_identifier))


@pytest.mark.parametrize(
    "invalid_hash",
    [
        "",
        "123",
        "g" * 64,
        "a" * 63,
        "a" * 65,
        None,
    ],
)
def test_metadata_rejects_invalid_sha256(invalid_hash):
    with pytest.raises(ValueError, match="SHA-256"):
        ArtifactMetadata(**make_metadata_payload(artifact_sha256=invalid_hash))


@pytest.mark.parametrize(
    "invalid_fingerprint",
    [
        "",
        "xyz",
        "a" * 63,
        "z" * 64,
    ],
)
def test_metadata_rejects_invalid_dataset_fingerprint(
    invalid_fingerprint,
):
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        ArtifactMetadata(
            **make_metadata_payload(dataset_fingerprint=invalid_fingerprint)
        )


def test_metadata_rejects_incompatible_schema_version():
    with pytest.raises(ValueError, match="schema_version"):
        ArtifactMetadata(**make_metadata_payload(schema_version=999))


def test_metadata_rejects_invalid_task_type():
    with pytest.raises(ValueError, match="task_type"):
        ArtifactMetadata(**make_metadata_payload(task_type="clustering"))


def test_metadata_rejects_incorrect_artifact_filename():
    with pytest.raises(ValueError, match="artifact_filename"):
        ArtifactMetadata(**make_metadata_payload(artifact_filename="../model.joblib"))


@pytest.mark.parametrize(
    "invalid_size",
    [
        0,
        -1,
        True,
        1.5,
    ],
)
def test_metadata_rejects_invalid_artifact_size(invalid_size):
    with pytest.raises(ValueError, match="artifact_size_bytes"):
        ArtifactMetadata(**make_metadata_payload(artifact_size_bytes=invalid_size))


def test_metadata_rejects_timestamp_without_timezone():
    with pytest.raises(ValueError, match="fuso horário"):
        ArtifactMetadata(**make_metadata_payload(created_at="2026-11-22T12:00:00"))


@pytest.mark.parametrize(
    "invalid_random_seed",
    [
        -1,
        2**32,
        True,
        1.5,
    ],
)
def test_metadata_rejects_invalid_random_seed(invalid_random_seed):
    with pytest.raises(ValueError, match="random_seed"):
        ArtifactMetadata(**make_metadata_payload(random_seed=invalid_random_seed))


def test_metadata_rejects_non_finite_hyperparameters():
    with pytest.raises(ValueError, match="não finito"):
        ArtifactMetadata(
            **make_metadata_payload(hyperparameters={"learning_rate": np.nan})
        )


def test_metadata_rejects_non_json_compatible_hyperparameters():
    with pytest.raises(TypeError, match="incompatível com JSON"):
        ArtifactMetadata(
            **make_metadata_payload(hyperparameters={"estimator": object()})
        )


# ---------------------------------------------------------------------------
# Compatibilidade entre versões de metadados
# ---------------------------------------------------------------------------


def test_metadata_accepts_legacy_schema_version_1():
    metadata = ArtifactMetadata(**make_legacy_metadata_payload())

    assert metadata.schema_version == 1
    assert metadata.model_version is None
    assert metadata.parent_experiment_id is None


def test_metadata_legacy_version_1_round_trips_without_lineage_fields():
    metadata = ArtifactMetadata(**make_legacy_metadata_payload())

    serialized = metadata.to_dict()

    assert serialized["schema_version"] == 1
    assert "model_version" not in serialized
    assert "parent_experiment_id" not in serialized

    restored = ArtifactMetadata.from_dict(serialized)

    assert restored.to_dict() == serialized
    assert restored.model_version is None
    assert restored.parent_experiment_id is None


def test_metadata_version_2_includes_lineage_fields():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            model_version="1.2.3",
            parent_experiment_id="classification-parent-001",
        )
    )

    serialized = metadata.to_dict()

    assert serialized["schema_version"] == 2
    assert serialized["model_version"] == "1.2.3"
    assert serialized["parent_experiment_id"] == "classification-parent-001"


def test_metadata_version_2_round_trips_lineage_fields():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            model_version="2.0.0",
            parent_experiment_id="classification-parent-001",
        )
    )

    restored = ArtifactMetadata.from_dict(metadata.to_dict())

    assert restored.model_version == "2.0.0"
    assert restored.parent_experiment_id == "classification-parent-001"
    assert restored.to_dict() == metadata.to_dict()


def test_metadata_version_2_preserves_none_lineage_fields():
    metadata = ArtifactMetadata(**make_metadata_payload())

    serialized = metadata.to_dict()

    assert serialized["schema_version"] == 2
    assert serialized["model_version"] is None
    assert serialized["parent_experiment_id"] is None


def test_metadata_rejects_lineage_fields_in_legacy_version_1():
    with pytest.raises(ValueError, match="versão 1"):
        ArtifactMetadata(
            **make_metadata_payload(
                schema_version=1,
                model_version="1.0.0",
            )
        )


def test_metadata_rejects_parent_lineage_in_legacy_version_1():
    with pytest.raises(ValueError, match="versão 1"):
        ArtifactMetadata(
            **make_metadata_payload(
                schema_version=1,
                parent_experiment_id="classification-parent-001",
            )
        )


def test_metadata_rejects_unexpected_lineage_fields_in_legacy_json():
    payload = make_legacy_metadata_payload()
    payload["model_version"] = "1.0.0"

    with pytest.raises(ArtifactIntegrityError, match="incompatível"):
        ArtifactMetadata.from_dict(payload)


def test_metadata_rejects_missing_lineage_fields_in_version_2():
    payload = make_metadata_payload()
    payload.pop("model_version")

    with pytest.raises(ArtifactIntegrityError, match="incompatível"):
        ArtifactMetadata.from_dict(payload)


# ---------------------------------------------------------------------------
# Versão semântica do modelo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_version",
    [
        "0.0.0",
        "1.0.0",
        "1.2.3",
        "10.20.30",
        "1.2.3-alpha",
        "1.2.3-beta.1",
        "1.2.3-rc.2",
        "1.2.3+build.123",
        "1.2.3-alpha+build.123",
    ],
)
def test_metadata_accepts_valid_semantic_model_versions(valid_version):
    metadata = ArtifactMetadata(**make_metadata_payload(model_version=valid_version))

    assert metadata.model_version == valid_version


def test_metadata_normalizes_model_version():
    metadata = ArtifactMetadata(**make_metadata_payload(model_version=" 1.2.3 "))

    assert metadata.model_version == "1.2.3"


@pytest.mark.parametrize(
    "empty_version",
    [
        "",
        " ",
    ],
)
def test_metadata_normalizes_empty_model_version_to_none(empty_version):
    metadata = ArtifactMetadata(**make_metadata_payload(model_version=empty_version))

    assert metadata.model_version is None


def test_metadata_accepts_missing_model_version():
    metadata = ArtifactMetadata(**make_metadata_payload(model_version=None))

    assert metadata.model_version is None


@pytest.mark.parametrize(
    "invalid_version",
    [
        "v1",
        "1",
        "1.2",
        "1.2.3.4",
        "01.2.3",
        "1.02.3",
        "1.2.03",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-alpha..1",
        "1.2.3+build value",
        1,
        True,
    ],
)
def test_metadata_rejects_invalid_semantic_model_versions(invalid_version):
    expected_exception = (
        TypeError if not isinstance(invalid_version, (str, type(None))) else ValueError
    )

    with pytest.raises(expected_exception, match="model_version"):
        ArtifactMetadata(**make_metadata_payload(model_version=invalid_version))


def test_metadata_rejects_invalid_model_version_during_reconstruction():
    payload = make_metadata_payload(model_version="invalid")

    with pytest.raises(ArtifactIntegrityError, match="inválidos"):
        ArtifactMetadata.from_dict(payload)


# ---------------------------------------------------------------------------
# Linhagem dos modelos
# ---------------------------------------------------------------------------


def test_metadata_accepts_valid_parent_experiment_id():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            parent_experiment_id="classification-parent-001",
        )
    )

    assert metadata.parent_experiment_id == "classification-parent-001"


def test_metadata_normalizes_parent_experiment_id():
    metadata = ArtifactMetadata(
        **make_metadata_payload(
            parent_experiment_id=" classification-parent-001 ",
        )
    )

    assert metadata.parent_experiment_id == "classification-parent-001"


def test_metadata_accepts_none_parent_experiment_id():
    metadata = ArtifactMetadata(**make_metadata_payload(parent_experiment_id=None))

    assert metadata.parent_experiment_id is None


def test_metadata_normalizes_empty_parent_experiment_id_to_none():
    metadata = ArtifactMetadata(**make_metadata_payload(parent_experiment_id=" "))

    assert metadata.parent_experiment_id is None


def test_metadata_rejects_parent_equal_to_own_experiment_id():
    with pytest.raises(ValueError, match="não pode ser igual"):
        ArtifactMetadata(
            **make_metadata_payload(
                parent_experiment_id="classification-test-001",
            )
        )


@pytest.mark.parametrize(
    "invalid_parent_id",
    [
        "../outside",
        "folder/experiment",
        "folder\\experiment",
        "a" * 129,
        ".",
        "..",
    ],
)
def test_metadata_rejects_invalid_parent_experiment_identifier(
    invalid_parent_id,
):
    with pytest.raises(ValueError, match="experiment_id"):
        ArtifactMetadata(
            **make_metadata_payload(
                parent_experiment_id=invalid_parent_id,
            )
        )


def test_metadata_rejects_non_string_parent_experiment_id():
    with pytest.raises(TypeError, match="parent_experiment_id"):
        ArtifactMetadata(
            **make_metadata_payload(parent_experiment_id=123),
        )


def test_metadata_rejects_parent_equal_to_experiment_id_after_normalization():
    with pytest.raises(ValueError, match="não pode ser igual"):
        ArtifactMetadata(
            **make_metadata_payload(
                experiment_id="classification-test-001",
                parent_experiment_id=" classification-test-001 ",
            )
        )


# ---------------------------------------------------------------------------
# Reconstrução de contratos inválidos
# ---------------------------------------------------------------------------


def test_metadata_rejects_missing_fields_during_reconstruction():
    payload = make_metadata_payload()
    payload.pop("model_name")

    with pytest.raises(ArtifactIntegrityError, match="incompatível"):
        ArtifactMetadata.from_dict(payload)


def test_metadata_rejects_unexpected_fields_during_reconstruction():
    payload = make_metadata_payload()
    payload["unexpected"] = "invalid"

    with pytest.raises(ArtifactIntegrityError, match="incompatível"):
        ArtifactMetadata.from_dict(payload)


def test_metadata_rejects_unsupported_version_during_reconstruction():
    payload = make_metadata_payload()
    payload["schema_version"] = 999

    with pytest.raises(ArtifactIntegrityError, match="não suportada"):
        ArtifactMetadata.from_dict(payload)


# ---------------------------------------------------------------------------
# Construção do repositório
# ---------------------------------------------------------------------------


def test_store_creates_absolute_root_path(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")

    assert store.root == (tmp_path / "artifacts").resolve()


def test_store_uses_expected_default_directory():
    store = ArtifactStore()

    assert store.root == DEFAULT_ARTIFACTS_DIR.resolve()


def test_store_rejects_invalid_root_type():
    with pytest.raises(TypeError, match="root"):
        ArtifactStore(123)


def test_store_rejects_empty_root():
    with pytest.raises(ValueError, match="root"):
        ArtifactStore(" ")


# ---------------------------------------------------------------------------
# Salvamento de modelos
# ---------------------------------------------------------------------------


def test_store_saves_model_and_metadata(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    metadata = artifact_store.save_model(
        model,
        **make_save_arguments(),
    )

    experiment_directory = artifact_store.root / metadata.experiment_id

    assert experiment_directory.is_dir()
    assert (experiment_directory / ARTIFACT_FILENAME).is_file()
    assert (experiment_directory / METADATA_FILENAME).is_file()


def test_store_returns_metadata_with_expected_information(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    metadata = artifact_store.save_model(
        model,
        **make_save_arguments(),
    )

    assert metadata.experiment_id == "classification-test-001"
    assert metadata.model_name == "logistic_regression"
    assert metadata.task_type == "classification"
    assert metadata.dataset_fingerprint == FINGERPRINT
    assert metadata.schema_version == 2
    assert metadata.model_version is None
    assert metadata.parent_experiment_id is None
    assert metadata.feature_names == (
        "items_total",
        "distance_km",
        "order_hour",
        "city",
    )
    assert metadata.random_seed == 42
    assert metadata.artifact_size_bytes > 0


def test_store_saves_artifact_with_matching_sha256(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    metadata = artifact_store.save_model(
        model,
        **make_save_arguments(),
    )

    artifact_path = artifact_store.root / metadata.experiment_id / ARTIFACT_FILENAME

    digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

    assert digest == metadata.artifact_sha256


def test_store_saves_metadata_as_valid_json(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    metadata = artifact_store.save_model(
        model,
        **make_save_arguments(),
    )

    metadata_path = artifact_store.root / metadata.experiment_id / METADATA_FILENAME

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 2
    assert payload["experiment_id"] == metadata.experiment_id
    assert payload["artifact_sha256"] == metadata.artifact_sha256
    assert "model_version" in payload
    assert "parent_experiment_id" in payload


def test_store_saves_model_version(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    metadata = artifact_store.save_model(
        model,
        **(
            make_save_arguments()
            | {
                "model_version": "1.2.3",
            }
        ),
    )

    assert metadata.model_version == "1.2.3"

    restored = artifact_store.load_metadata(metadata.experiment_id)

    assert restored.model_version == "1.2.3"


def test_store_saves_model_lineage(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    parent_metadata = artifact_store.save_model(
        model,
        **(
            make_save_arguments()
            | {
                "experiment_id": "classification-parent-001",
                "model_version": "1.0.0",
            }
        ),
    )

    child_metadata = artifact_store.save_model(
        model,
        **(
            make_save_arguments()
            | {
                "experiment_id": "classification-child-001",
                "model_version": "1.1.0",
                "parent_experiment_id": parent_metadata.experiment_id,
            }
        ),
    )

    assert child_metadata.model_version == "1.1.0"
    assert child_metadata.parent_experiment_id == parent_metadata.experiment_id

    restored = artifact_store.verify("classification-child-001")

    assert restored.model_version == "1.1.0"
    assert restored.parent_experiment_id == "classification-parent-001"


def test_store_persists_parent_experiment_id_in_metadata_json(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    artifact_store.save_model(
        model,
        **(
            make_save_arguments()
            | {
                "experiment_id": "classification-parent-001",
                "model_version": "1.0.0",
            }
        ),
    )

    child_metadata = artifact_store.save_model(
        model,
        **(
            make_save_arguments()
            | {
                "experiment_id": "classification-child-001",
                "model_version": "1.1.0",
                "parent_experiment_id": "classification-parent-001",
            }
        ),
    )

    metadata_path = (
        artifact_store.root / child_metadata.experiment_id / METADATA_FILENAME
    )

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert payload["parent_experiment_id"] == "classification-parent-001"


def test_store_rejects_missing_parent_artifact(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data
    child_id = "classification-child-001"

    with pytest.raises(ArtifactNotFoundError):
        artifact_store.save_model(
            model,
            **(
                make_save_arguments()
                | {
                    "experiment_id": child_id,
                    "parent_experiment_id": "missing-parent-001",
                }
            ),
        )

    assert not (artifact_store.root / child_id).exists()


def test_store_rejects_parent_artifact_with_different_task_type(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    artifact_store.save_model(
        model,
        **(
            make_save_arguments()
            | {
                "experiment_id": "classification-parent-001",
                "task_type": "classification",
            }
        ),
    )

    with pytest.raises(ValueError, match="mesmo tipo de tarefa"):
        artifact_store.save_model(
            model,
            **(
                make_save_arguments()
                | {
                    "experiment_id": "regression-child-001",
                    "task_type": "regression",
                    "parent_experiment_id": "classification-parent-001",
                }
            ),
        )

    assert not (artifact_store.root / "regression-child-001").exists()


def test_store_rejects_corrupted_parent_artifact(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    parent_metadata = artifact_store.save_model(
        model,
        **(
            make_save_arguments()
            | {
                "experiment_id": "classification-parent-001",
            }
        ),
    )

    parent_model_path = (
        artifact_store.root / parent_metadata.experiment_id / ARTIFACT_FILENAME
    )

    # Mantém o tamanho original para que a verificação alcance o SHA-256.
    parent_model_path.write_bytes(b"x" * parent_metadata.artifact_size_bytes)

    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        artifact_store.save_model(
            model,
            **(
                make_save_arguments()
                | {
                    "experiment_id": "classification-child-001",
                    "parent_experiment_id": parent_metadata.experiment_id,
                }
            ),
        )

    assert not (artifact_store.root / "classification-child-001").exists()


def test_store_rejects_self_parent_before_publication(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data
    experiment_id = "classification-test-001"

    with pytest.raises(ValueError, match="não pode ser igual"):
        artifact_store.save_model(
            model,
            **(
                make_save_arguments()
                | {
                    "parent_experiment_id": experiment_id,
                }
            ),
        )

    assert not (artifact_store.root / experiment_id).exists()


def test_store_saves_parentless_model_without_lineage(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    metadata = artifact_store.save_model(
        model,
        **make_save_arguments(),
    )

    assert metadata.parent_experiment_id is None
    assert metadata.model_version is None


def test_store_does_not_overwrite_existing_experiment(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data
    arguments = make_save_arguments()

    artifact_store.save_model(
        model,
        **arguments,
    )

    with pytest.raises(ArtifactAlreadyExistsError):
        artifact_store.save_model(
            model,
            **arguments,
        )


def test_store_rejects_model_without_fit():
    store = ArtifactStore()

    with pytest.raises(TypeError, match="fit"):
        store.save_model(
            object(),
            **make_save_arguments(),
        )


def test_store_rejects_model_without_predict():
    class InvalidModel:
        def fit(self, X, y):
            return self

    store = ArtifactStore()

    with pytest.raises(TypeError, match="predict"):
        store.save_model(
            InvalidModel(),
            **make_save_arguments(),
        )


def test_store_rejects_invalid_experiment_identifier(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(ValueError, match="experiment_id"):
        artifact_store.save_model(
            model,
            **(make_save_arguments() | {"experiment_id": "../outside"}),
        )


def test_store_rejects_invalid_dataset_fingerprint(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(ValueError, match="dataset_fingerprint"):
        artifact_store.save_model(
            model,
            **(make_save_arguments() | {"dataset_fingerprint": "invalid"}),
        )


def test_store_rejects_invalid_task_type(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(ValueError, match="task_type"):
        artifact_store.save_model(
            model,
            **(make_save_arguments() | {"task_type": "clustering"}),
        )


def test_store_rejects_non_mapping_hyperparameters(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(TypeError, match="mapeamento"):
        artifact_store.save_model(
            model,
            **(make_save_arguments() | {"hyperparameters": ["invalid"]}),
        )


def test_store_rejects_non_serializable_hyperparameters(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(TypeError, match="incompatível com JSON"):
        artifact_store.save_model(
            model,
            **(make_save_arguments() | {"hyperparameters": {"estimator": object()}}),
        )


def test_store_rejects_mapping_as_feature_names(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(TypeError, match="feature_names"):
        artifact_store.save_model(
            model,
            **(make_save_arguments() | {"feature_names": {"city": "city"}}),
        )


@pytest.mark.parametrize(
    "invalid_random_seed",
    [
        -1,
        2**32,
        True,
        1.5,
    ],
)
def test_store_rejects_invalid_random_seed(
    artifact_store,
    fitted_model_and_data,
    invalid_random_seed,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(ValueError, match="random_seed"):
        artifact_store.save_model(
            model,
            **(make_save_arguments() | {"random_seed": invalid_random_seed}),
        )


@pytest.mark.parametrize(
    "invalid_model_version",
    [
        "v1",
        "1",
        "1.2",
        "01.2.3",
    ],
)
def test_store_rejects_invalid_model_version(
    artifact_store,
    fitted_model_and_data,
    invalid_model_version,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(ValueError, match="model_version"):
        artifact_store.save_model(
            model,
            **(
                make_save_arguments()
                | {
                    "model_version": invalid_model_version,
                }
            ),
        )


def test_store_rejects_invalid_parent_experiment_id(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    with pytest.raises(ValueError, match="experiment_id"):
        artifact_store.save_model(
            model,
            **(
                make_save_arguments()
                | {
                    "parent_experiment_id": "../outside",
                }
            ),
        )


# ---------------------------------------------------------------------------
# Leitura e compatibilidade de metadados históricos
# ---------------------------------------------------------------------------


def test_store_loads_legacy_metadata_version_1(
    saved_artifact,
):
    store, metadata = saved_artifact

    metadata_path = store.root / metadata.experiment_id / METADATA_FILENAME

    payload = metadata.to_dict()
    payload["schema_version"] = 1
    payload.pop("model_version", None)
    payload.pop("parent_experiment_id", None)

    metadata_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    restored = store.load_metadata(metadata.experiment_id)

    assert restored.schema_version == 1
    assert restored.model_version is None
    assert restored.parent_experiment_id is None


def test_store_verifies_legacy_metadata_version_1(
    saved_artifact,
):
    store, metadata = saved_artifact

    metadata_path = store.root / metadata.experiment_id / METADATA_FILENAME

    payload = metadata.to_dict()
    payload["schema_version"] = 1
    payload.pop("model_version", None)
    payload.pop("parent_experiment_id", None)

    metadata_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    restored = store.verify(metadata.experiment_id)

    assert restored.schema_version == 1
    assert restored.artifact_sha256 == metadata.artifact_sha256


def test_store_loads_metadata(
    saved_artifact,
):
    store, metadata = saved_artifact

    restored = store.load_metadata(metadata.experiment_id)

    assert restored.to_dict() == metadata.to_dict()


def test_store_loads_metadata_when_experiment_id_has_outer_whitespace(
    artifact_store,
    fitted_model_and_data,
):
    model, _, _ = fitted_model_and_data

    metadata = artifact_store.save_model(
        model,
        **(make_save_arguments() | {"experiment_id": " classification-test-001 "}),
    )

    restored = artifact_store.load_metadata(" classification-test-001 ")

    assert restored.experiment_id == metadata.experiment_id


def test_store_verifies_saved_artifact(
    saved_artifact,
):
    store, metadata = saved_artifact

    verified = store.verify(metadata.experiment_id)

    assert verified.artifact_sha256 == metadata.artifact_sha256
    assert verified.artifact_size_bytes == metadata.artifact_size_bytes


def test_store_raises_when_experiment_does_not_exist(
    artifact_store,
):
    with pytest.raises(ArtifactNotFoundError):
        artifact_store.load_metadata("missing-experiment")


def test_store_raises_when_metadata_file_does_not_exist(
    saved_artifact,
):
    store, metadata = saved_artifact

    metadata_path = store.root / metadata.experiment_id / METADATA_FILENAME

    metadata_path.unlink()

    with pytest.raises(ArtifactNotFoundError):
        store.load_metadata(metadata.experiment_id)


def test_store_rejects_corrupted_metadata_json(
    saved_artifact,
):
    store, metadata = saved_artifact

    metadata_path = store.root / metadata.experiment_id / METADATA_FILENAME

    metadata_path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactIntegrityError, match="ler os metadados"):
        store.load_metadata(metadata.experiment_id)


def test_store_rejects_tampered_experiment_identifier(
    saved_artifact,
):
    store, metadata = saved_artifact

    metadata_path = store.root / metadata.experiment_id / METADATA_FILENAME

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["experiment_id"] = "another-experiment"

    metadata_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(ArtifactIntegrityError, match="não corresponde"):
        store.load_metadata(metadata.experiment_id)


def test_store_rejects_missing_model_file(
    saved_artifact,
):
    store, metadata = saved_artifact

    artifact_path = store.root / metadata.experiment_id / ARTIFACT_FILENAME

    artifact_path.unlink()

    with pytest.raises(ArtifactIntegrityError, match="não existe"):
        store.verify(metadata.experiment_id)


def test_store_rejects_artifact_size_mismatch(
    saved_artifact,
):
    store, metadata = saved_artifact

    artifact_path = store.root / metadata.experiment_id / ARTIFACT_FILENAME

    with artifact_path.open("ab") as file:
        file.write(b"x")

    with pytest.raises(ArtifactIntegrityError, match="tamanho"):
        store.verify(metadata.experiment_id)


def test_store_rejects_artifact_hash_mismatch(
    saved_artifact,
):
    store, metadata = saved_artifact

    artifact_path = store.root / metadata.experiment_id / ARTIFACT_FILENAME

    artifact_path.write_bytes(b"x" * metadata.artifact_size_bytes)

    with pytest.raises(ArtifactIntegrityError, match="SHA-256"):
        store.verify(metadata.experiment_id)


# ---------------------------------------------------------------------------
# Carregamento seguro
# ---------------------------------------------------------------------------


def test_store_requires_explicit_trust_to_load_model(
    saved_artifact,
):
    store, metadata = saved_artifact

    with pytest.raises(ArtifactSecurityError, match="trusted=True"):
        store.load_model(metadata.experiment_id)


def test_store_rejects_non_boolean_trust_flag(
    saved_artifact,
):
    store, metadata = saved_artifact

    with pytest.raises(TypeError, match="trusted"):
        store.load_model(
            metadata.experiment_id,
            trusted="yes",
        )


def test_store_loads_trusted_model_and_preserves_predictions(
    saved_artifact,
    fitted_model_and_data,
):
    store, metadata = saved_artifact
    original_model, X, _ = fitted_model_and_data

    restored_model = store.load_model(
        metadata.experiment_id,
        trusted=True,
    )

    original_predictions = original_model.predict(X)
    restored_predictions = restored_model.predict(X)

    assert np.array_equal(
        original_predictions,
        restored_predictions,
    )


def test_store_returns_independent_loaded_model_instances(
    saved_artifact,
):
    store, metadata = saved_artifact

    first = store.load_model(
        metadata.experiment_id,
        trusted=True,
    )

    second = store.load_model(
        metadata.experiment_id,
        trusted=True,
    )

    assert first is not second
    assert first.named_steps["classifier"] is not second.named_steps["classifier"]


def test_store_verifies_integrity_before_loading(
    saved_artifact,
):
    store, metadata = saved_artifact

    artifact_path = store.root / metadata.experiment_id / ARTIFACT_FILENAME

    artifact_path.write_bytes(b"corrupted")

    with pytest.raises(ArtifactIntegrityError):
        store.load_model(
            metadata.experiment_id,
            trusted=True,
        )
