"""Testes de rastreabilidade do Synthetic Delivery Dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.datasets import (
    FINGERPRINT_ALGORITHM,
    calculate_dataset_fingerprint,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = PROJECT_ROOT / "data" / "dataset_manifest.json"

EXPECTED_DATASET_NAME = "Synthetic Delivery Dataset"
EXPECTED_DATASET_VERSION = "v1"
EXPECTED_DATASET_PERIOD = "2025"

EXPECTED_GENERATOR_MODULE = "ai_analyst.data.generate"
EXPECTED_GENERATOR_FUNCTION = "generate_tables"
EXPECTED_GENERATOR_SOURCE = "src/ai_analyst/data/generate.py"

EXPECTED_SEED = 42
EXPECTED_ORDER_COUNT = 60_000


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    """Carrega o manifesto versionado do dataset."""

    assert MANIFEST_PATH.is_file(), (
        f"Manifesto do dataset não encontrado: {MANIFEST_PATH}"
    )

    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        loaded_manifest = json.load(file)

    assert isinstance(loaded_manifest, dict)

    return loaded_manifest


@pytest.fixture(scope="module")
def generated_tables(
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Regenera o dataset com os parâmetros registrados no manifesto."""

    generation = manifest["generation"]
    parameters = generation["parameters"]

    seed = parameters["seed"]
    n_orders = parameters["n_orders"]

    assert isinstance(seed, int) and not isinstance(seed, bool)
    assert isinstance(n_orders, int) and not isinstance(n_orders, bool)

    return generate_tables(
        seed=seed,
        n_orders=n_orders,
    )


@pytest.fixture(scope="module")
def generated_fingerprint(
    manifest: dict[str, Any],
    generated_tables: dict[str, Any],
):
    """Calcula os fingerprints do dataset regenerado."""

    algorithm = manifest["fingerprints"]["algorithm"]

    return calculate_dataset_fingerprint(
        generated_tables,
        algorithm=algorithm,
    )


def test_manifest_schema_version(
    manifest: dict[str, Any],
) -> None:
    """O manifesto deve declarar uma versão de estrutura suportada."""

    assert manifest["manifest_schema_version"] == 1


def test_manifest_dataset_identity(
    manifest: dict[str, Any],
) -> None:
    """Os metadados devem identificar corretamente o dataset."""

    dataset = manifest["dataset"]

    assert dataset["name"] == EXPECTED_DATASET_NAME
    assert dataset["version"] == EXPECTED_DATASET_VERSION
    assert dataset["period"] == EXPECTED_DATASET_PERIOD

    assert isinstance(dataset["description"], str)
    assert dataset["description"].strip()


def test_manifest_generation_provenance(
    manifest: dict[str, Any],
) -> None:
    """O manifesto deve identificar a origem do gerador."""

    generation = manifest["generation"]

    assert generation["module"] == EXPECTED_GENERATOR_MODULE
    assert generation["function"] == EXPECTED_GENERATOR_FUNCTION
    assert generation["source_file"] == EXPECTED_GENERATOR_SOURCE

    source_path = PROJECT_ROOT / generation["source_file"]

    assert source_path.is_file()


def test_manifest_generation_parameters(
    manifest: dict[str, Any],
) -> None:
    """Os parâmetros de geração da versão v1 devem ser reproduzíveis."""

    parameters = manifest["generation"]["parameters"]

    assert parameters["seed"] == EXPECTED_SEED
    assert parameters["n_orders"] == EXPECTED_ORDER_COUNT


def test_manifest_storage_configuration(
    manifest: dict[str, Any],
) -> None:
    """O manifesto deve identificar o armazenamento esperado."""

    storage = manifest["storage"]

    assert storage["format"] == "DuckDB"
    assert storage["path"] == "data/delivery.duckdb"


def test_manifest_row_counts_match_generated_dataset(
    manifest: dict[str, Any],
    generated_tables: dict[str, Any],
) -> None:
    """As contagens registradas devem corresponder ao dataset regenerado."""

    expected_counts = {
        table_name: len(dataframe) for table_name, dataframe in generated_tables.items()
    }

    assert manifest["row_counts"] == expected_counts

    assert expected_counts == {
        "restaurants": 200,
        "customers": 5_000,
        "couriers": 300,
        "orders": EXPECTED_ORDER_COUNT,
    }


def test_manifest_order_status_counts_match_generated_dataset(
    manifest: dict[str, Any],
    generated_tables: dict[str, Any],
) -> None:
    """A distribuição de status registrada deve corresponder aos pedidos."""

    orders = generated_tables["orders"]

    actual_status_counts = orders["status"].value_counts().sort_index().to_dict()

    assert manifest["order_status_counts"] == actual_status_counts

    assert actual_status_counts == {
        "canceled": 2_172,
        "delivered": 57_828,
    }


def test_manifest_fingerprint_algorithm_is_supported(
    manifest: dict[str, Any],
) -> None:
    """O manifesto deve utilizar o algoritmo canônico atual."""

    fingerprints = manifest["fingerprints"]

    assert fingerprints["algorithm"] == FINGERPRINT_ALGORITHM


def test_manifest_global_fingerprint_matches_generated_dataset(
    manifest: dict[str, Any],
    generated_fingerprint,
) -> None:
    """O fingerprint global deve ser reproduzível a partir do gerador."""

    expected_fingerprint = manifest["fingerprints"]["global_sha256"]

    assert generated_fingerprint.sha256 == expected_fingerprint


def test_manifest_table_fingerprints_match_generated_dataset(
    manifest: dict[str, Any],
    generated_fingerprint,
) -> None:
    """Os fingerprints individuais devem ser reproduzíveis."""

    expected_fingerprints = manifest["fingerprints"]["tables"]

    assert dict(generated_fingerprint.table_sha256) == expected_fingerprints


def test_manifest_contains_all_expected_table_fingerprints(
    manifest: dict[str, Any],
) -> None:
    """O manifesto deve identificar individualmente as quatro tabelas."""

    expected_tables = {
        "restaurants",
        "customers",
        "couriers",
        "orders",
    }

    fingerprints = manifest["fingerprints"]["tables"]

    assert set(fingerprints) == expected_tables
    assert set(manifest["row_counts"]) == expected_tables
