"""Testes do contrato semântico e de proveniência do dataset de ML."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.datasets import (
    DATASET_NAME,
    DATASET_PERIOD,
    DATASET_VERSION,
    FINGERPRINT_ALGORITHM,
    SUPPORTED_FINGERPRINT_ALGORITHMS,
    TABLE_NAMES,
    DatasetIntegrityError,
    DatasetMetadata,
    calculate_dataset_fingerprint,
    validate_delivery_tables,
)

CITIES = {
    "Sao Paulo",
    "Rio de Janeiro",
    "Belo Horizonte",
    "Curitiba",
    "Recife",
}

CATEGORIES = {
    "Pizza",
    "Burger",
    "Japanese",
    "Brazilian",
    "Healthy",
    "Dessert",
    "Grocery",
}

VEHICLES = {"motorcycle", "bicycle", "car"}

PAYMENT_METHODS = {
    "credit_card",
    "debit_card",
    "pix",
    "meal_voucher",
    "cash",
}


@pytest.fixture
def tables() -> dict[str, pd.DataFrame]:
    """Gera um dataset pequeno, válido e reproduzível."""

    return generate_tables(seed=42, n_orders=300)


def copy_tables(
    tables: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Retorna cópias independentes das tabelas."""

    return {name: dataframe.copy(deep=True) for name, dataframe in tables.items()}


def make_metadata(
    tables: dict[str, pd.DataFrame],
) -> DatasetMetadata:
    """Cria metadados coerentes com as tabelas fornecidas."""

    fingerprint = calculate_dataset_fingerprint(tables)

    return DatasetMetadata(
        name=DATASET_NAME,
        version=DATASET_VERSION,
        period=DATASET_PERIOD,
        source_path="data/delivery.duckdb",
        fingerprint=fingerprint.sha256,
        fingerprint_algorithm=FINGERPRINT_ALGORITHM,
        table_fingerprints=fingerprint.table_sha256,
        row_counts={name: len(dataframe) for name, dataframe in tables.items()},
    )


def _different_city(city: str) -> str:
    """Retorna outra cidade válida do domínio."""

    return next(candidate for candidate in sorted(CITIES) if candidate != city)


# ---------------------------------------------------------------------------
# Domínios categóricos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("table_name", "column_name"),
    [
        ("restaurants", "city"),
        ("customers", "city"),
        ("couriers", "city"),
        ("orders", "city"),
    ],
)
def test_validation_rejects_invalid_city(
    tables,
    table_name,
    column_name,
):
    """Todas as cidades devem pertencer ao domínio documentado."""

    modified = copy_tables(tables)
    modified[table_name].loc[
        modified[table_name].index[0],
        column_name,
    ] = "Atlantis"

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


@pytest.mark.parametrize(
    ("table_name", "column_name", "valid_values"),
    [
        ("restaurants", "category", CATEGORIES),
        ("couriers", "vehicle", VEHICLES),
        ("orders", "payment_method", PAYMENT_METHODS),
    ],
)
def test_validation_rejects_invalid_categorical_values(
    tables,
    table_name,
    column_name,
    valid_values,
):
    """Categorizações devem respeitar os domínios do gerador."""

    modified = copy_tables(tables)

    modified[table_name][column_name] = modified[table_name][column_name].astype(
        "object"
    )

    modified[table_name].loc[
        modified[table_name].index[0],
        column_name,
    ] = "__invalid__"

    assert "__invalid__" not in valid_values

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


# ---------------------------------------------------------------------------
# Consistência geográfica dos relacionamentos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "entity",
    ["restaurants", "customers", "couriers"],
)
def test_validation_rejects_order_entity_city_mismatch(
    tables,
    entity,
):
    """Pedidos, restaurantes, clientes e entregadores devem compartilhar cidade."""

    modified = copy_tables(tables)
    order = modified["orders"].iloc[0]

    if entity == "restaurants":
        key_column = "restaurant_id"
        key_value = order["restaurant_id"]
    elif entity == "customers":
        key_column = "customer_id"
        key_value = order["customer_id"]
    else:
        key_column = "courier_id"
        key_value = order["courier_id"]

    entity_index = modified[entity].index[modified[entity][key_column].eq(key_value)][0]

    original_city = modified[entity].loc[entity_index, "city"]

    modified[entity].loc[entity_index, "city"] = _different_city(original_city)

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


# ---------------------------------------------------------------------------
# Integridade numérica
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("table_name", "column_name", "invalid_value"),
    [
        ("restaurants", "avg_rating", 2.9),
        ("restaurants", "avg_rating", 5.1),
        ("orders", "items_total", 0),
        ("orders", "items_total", 600.01),
        ("orders", "delivery_fee", -0.01),
        ("orders", "delivery_fee", 20.50),
        ("orders", "discount", -0.01),
        ("orders", "discount", 200.0),
        ("orders", "distance_km", 0.39),
        ("orders", "distance_km", 15.1),
        ("orders", "prep_minutes", 4.9),
        ("orders", "prep_minutes", 60.1),
    ],
)
def test_validation_rejects_numeric_values_outside_generator_domain(
    tables,
    table_name,
    column_name,
    invalid_value,
):
    """Valores numéricos devem respeitar os limites do gerador v1."""

    modified = copy_tables(tables)

    dataframe = modified[table_name]

    dataframe[column_name] = dataframe[column_name].astype("float64")

    dataframe.loc[
        dataframe.index[0],
        column_name,
    ] = invalid_value

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


@pytest.mark.parametrize(
    ("table_name", "column_name"),
    [
        ("restaurants", "avg_rating"),
        ("orders", "items_total"),
        ("orders", "delivery_fee"),
        ("orders", "discount"),
        ("orders", "distance_km"),
        ("orders", "prep_minutes"),
        ("orders", "delivery_minutes"),
    ],
)
def test_validation_rejects_non_finite_numeric_values(
    tables,
    table_name,
    column_name,
):
    """Valores infinitos não devem ser aceitos pelo contrato do dataset."""

    modified = copy_tables(tables)
    dataframe = modified[table_name]

    dataframe[column_name] = dataframe[column_name].astype("float64")

    if column_name == "delivery_minutes":
        index = dataframe.index[dataframe["status"].eq("delivered")][0]
    else:
        index = dataframe.index[0]

    dataframe.loc[index, column_name] = np.inf

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


def test_validation_rejects_discount_above_thirty_percent_of_items(tables):
    """O desconto não pode ultrapassar o maior percentual permitido."""

    modified = copy_tables(tables)
    orders = modified["orders"]

    index = orders.index[0]
    orders.loc[index, "discount"] = orders.loc[index, "items_total"] * 0.30 + 0.02

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


def test_validation_rejects_non_boolean_weather_values(tables):
    """A variável meteorológica deve ser booleana."""

    modified = copy_tables(tables)
    orders = modified["orders"]

    orders["is_raining"] = orders["is_raining"].astype("object")
    orders.loc[orders.index[0], "is_raining"] = "yes"

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


# ---------------------------------------------------------------------------
# Integridade das avaliações
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_rating",
    [0, 6, 2.5],
)
def test_validation_rejects_invalid_customer_rating(
    tables,
    invalid_rating,
):
    """Notas presentes devem ser inteiras e pertencer ao intervalo de 1 a 5."""

    modified = copy_tables(tables)
    orders = modified["orders"]

    rated_index = orders.index[orders["customer_rating"].notna()][0]

    orders["customer_rating"] = orders["customer_rating"].astype("object")
    orders.loc[rated_index, "customer_rating"] = invalid_rating

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


def test_validation_rejects_rating_on_canceled_order(tables):
    """Pedidos cancelados não podem possuir avaliação do cliente."""

    modified = copy_tables(tables)
    orders = modified["orders"]

    canceled_index = orders.index[orders["status"].eq("canceled")][0]

    orders.loc[canceled_index, "customer_rating"] = 5

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


# ---------------------------------------------------------------------------
# Integridade temporal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_timestamp",
    [
        pd.Timestamp("2024-12-31 23:59:59"),
        pd.Timestamp("2026-01-01 00:00:00"),
    ],
)
def test_validation_rejects_order_outside_dataset_period(
    tables,
    invalid_timestamp,
):
    """Pedidos devem pertencer ao ano civil de 2025."""

    modified = copy_tables(tables)
    orders = modified["orders"]

    orders.loc[
        orders.index[0],
        "order_ts",
    ] = invalid_timestamp

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


def test_validation_rejects_missing_order_timestamp(tables):
    """Todo pedido deve possuir timestamp."""

    modified = copy_tables(tables)

    modified["orders"].loc[
        modified["orders"].index[0],
        "order_ts",
    ] = pd.NaT

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


@pytest.mark.parametrize(
    "invalid_date",
    [
        date(2021, 12, 31),
        date(2025, 1, 1),
    ],
)
def test_validation_rejects_customer_signup_outside_generator_period(
    tables,
    invalid_date,
):
    """Cadastros devem ocorrer entre 2022 e 2024."""

    modified = copy_tables(tables)

    modified["customers"].loc[
        modified["customers"].index[0],
        "signup_date",
    ] = invalid_date

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


def test_validation_rejects_customer_signup_after_order(tables):
    """O cliente deve estar cadastrado antes da criação do pedido."""

    modified = copy_tables(tables)
    order = modified["orders"].iloc[0]

    customer_index = modified["customers"].index[
        modified["customers"]["customer_id"].eq(order["customer_id"])
    ][0]

    modified["customers"].loc[
        customer_index,
        "signup_date",
    ] = pd.Timestamp("2025-01-01")

    with pytest.raises(DatasetIntegrityError):
        validate_delivery_tables(modified)


# ---------------------------------------------------------------------------
# Metadados do dataset
# ---------------------------------------------------------------------------


def test_metadata_rejects_invalid_global_fingerprint(tables):
    """O fingerprint global deve conter um SHA-256 hexadecimal válido."""

    fingerprint = calculate_dataset_fingerprint(tables)

    with pytest.raises(ValueError):
        DatasetMetadata(
            name=DATASET_NAME,
            version=DATASET_VERSION,
            period=DATASET_PERIOD,
            source_path="data/delivery.duckdb",
            fingerprint="z" * 64,
            fingerprint_algorithm=FINGERPRINT_ALGORITHM,
            table_fingerprints=fingerprint.table_sha256,
            row_counts={name: len(dataframe) for name, dataframe in tables.items()},
        )


def test_metadata_rejects_unsupported_fingerprint_algorithm(tables):
    """O metadata deve identificar um algoritmo suportado."""

    fingerprint = calculate_dataset_fingerprint(tables)

    with pytest.raises(ValueError):
        DatasetMetadata(
            name=DATASET_NAME,
            version=DATASET_VERSION,
            period=DATASET_PERIOD,
            source_path="data/delivery.duckdb",
            fingerprint=fingerprint.sha256,
            fingerprint_algorithm="sha256-unknown-v99",
            table_fingerprints=fingerprint.table_sha256,
            row_counts={name: len(dataframe) for name, dataframe in tables.items()},
        )


def test_metadata_rejects_missing_table_fingerprint(tables):
    """O metadata deve conter fingerprint de todas as tabelas."""

    fingerprint = calculate_dataset_fingerprint(tables)
    incomplete = dict(fingerprint.table_sha256)
    incomplete.pop("orders")

    with pytest.raises(ValueError):
        DatasetMetadata(
            name=DATASET_NAME,
            version=DATASET_VERSION,
            period=DATASET_PERIOD,
            source_path="data/delivery.duckdb",
            fingerprint=fingerprint.sha256,
            fingerprint_algorithm=FINGERPRINT_ALGORITHM,
            table_fingerprints=incomplete,
            row_counts={name: len(dataframe) for name, dataframe in tables.items()},
        )


@pytest.mark.parametrize(
    "invalid_count",
    [
        0,
        -1,
        True,
        1.5,
    ],
)
def test_metadata_rejects_invalid_row_count(
    tables,
    invalid_count,
):
    """Contagens de registros devem ser inteiros positivos."""

    fingerprint = calculate_dataset_fingerprint(tables)

    row_counts = {name: len(dataframe) for name, dataframe in tables.items()}
    row_counts["orders"] = invalid_count

    with pytest.raises((TypeError, ValueError)):
        DatasetMetadata(
            name=DATASET_NAME,
            version=DATASET_VERSION,
            period=DATASET_PERIOD,
            source_path="data/delivery.duckdb",
            fingerprint=fingerprint.sha256,
            fingerprint_algorithm=FINGERPRINT_ALGORITHM,
            table_fingerprints=fingerprint.table_sha256,
            row_counts=row_counts,
        )


def test_metadata_rejects_missing_row_count(tables):
    """O metadata deve conter a contagem das quatro tabelas."""

    fingerprint = calculate_dataset_fingerprint(tables)

    row_counts = {name: len(dataframe) for name, dataframe in tables.items()}
    row_counts.pop("orders")

    with pytest.raises(ValueError):
        DatasetMetadata(
            name=DATASET_NAME,
            version=DATASET_VERSION,
            period=DATASET_PERIOD,
            source_path="data/delivery.duckdb",
            fingerprint=fingerprint.sha256,
            fingerprint_algorithm=FINGERPRINT_ALGORITHM,
            table_fingerprints=fingerprint.table_sha256,
            row_counts=row_counts,
        )


def test_metadata_rejects_empty_source_path(tables):
    """A origem do dataset deve ser identificável."""

    fingerprint = calculate_dataset_fingerprint(tables)

    with pytest.raises(ValueError):
        DatasetMetadata(
            name=DATASET_NAME,
            version=DATASET_VERSION,
            period=DATASET_PERIOD,
            source_path=" ",
            fingerprint=fingerprint.sha256,
            fingerprint_algorithm=FINGERPRINT_ALGORITHM,
            table_fingerprints=fingerprint.table_sha256,
            row_counts={name: len(dataframe) for name, dataframe in tables.items()},
        )


def test_metadata_rejects_unsupported_dataset_version(tables):
    """O contrato atual não deve aceitar versão desconhecida do dataset."""

    fingerprint = calculate_dataset_fingerprint(tables)

    with pytest.raises(ValueError):
        DatasetMetadata(
            name=DATASET_NAME,
            version="v99",
            period=DATASET_PERIOD,
            source_path="data/delivery.duckdb",
            fingerprint=fingerprint.sha256,
            fingerprint_algorithm=FINGERPRINT_ALGORITHM,
            table_fingerprints=fingerprint.table_sha256,
            row_counts={name: len(dataframe) for name, dataframe in tables.items()},
        )


# ---------------------------------------------------------------------------
# Fingerprint canônico e compatibilidade
# ---------------------------------------------------------------------------


def test_supported_fingerprint_algorithms_are_explicit():
    """As versões de fingerprint devem ser declaradas explicitamente."""

    assert FINGERPRINT_ALGORITHM == "sha256-canonical-v2"

    assert SUPPORTED_FINGERPRINT_ALGORITHMS == (
        "sha256-canonical-v1",
        "sha256-canonical-v2",
    )


def test_v2_normalizes_date_and_timestamp_representations(tables):
    """DATE e Timestamp à meia-noite devem possuir a mesma identidade lógica."""

    original = copy_tables(tables)
    converted = copy_tables(tables)

    converted["customers"]["signup_date"] = pd.to_datetime(
        converted["customers"]["signup_date"]
    )

    original_v2 = calculate_dataset_fingerprint(
        original,
        algorithm="sha256-canonical-v2",
    )

    converted_v2 = calculate_dataset_fingerprint(
        converted,
        algorithm="sha256-canonical-v2",
    )

    assert original_v2.sha256 == converted_v2.sha256
    assert original_v2.table_sha256 == converted_v2.table_sha256


def test_v1_preserves_legacy_date_representation(tables):
    """O algoritmo v1 deve preservar a distinção histórica de tipos."""

    original = copy_tables(tables)
    converted = copy_tables(tables)

    converted["customers"]["signup_date"] = pd.to_datetime(
        converted["customers"]["signup_date"]
    )

    original_v1 = calculate_dataset_fingerprint(
        original,
        algorithm="sha256-canonical-v1",
    )

    converted_v1 = calculate_dataset_fingerprint(
        converted,
        algorithm="sha256-canonical-v1",
    )

    assert (
        original_v1.table_sha256["customers"] != converted_v1.table_sha256["customers"]
    )


def test_v2_fingerprint_is_independent_of_input_column_types_for_logical_date(
    tables,
):
    """A conversão de DATE para Timestamp não deve alterar o hash v2."""

    original = calculate_dataset_fingerprint(
        tables,
        algorithm="sha256-canonical-v2",
    )

    modified = copy_tables(tables)
    modified["customers"]["signup_date"] = pd.to_datetime(
        modified["customers"]["signup_date"]
    )

    converted = calculate_dataset_fingerprint(
        modified,
        algorithm="sha256-canonical-v2",
    )

    assert original.sha256 == converted.sha256


def test_fingerprint_rejects_unknown_algorithm(tables):
    """Algoritmos não documentados não devem ser aceitos."""

    with pytest.raises(ValueError, match="não suportado"):
        calculate_dataset_fingerprint(
            tables,
            algorithm="sha256-canonical-v999",
        )


def test_small_valid_dataset_remains_supported(tables):
    """A validação geral não deve exigir as contagens completas do dataset v1."""

    assert len(tables["orders"]) == 300

    validate_delivery_tables(tables)

    fingerprint = calculate_dataset_fingerprint(tables)

    assert len(fingerprint.sha256) == 64
    assert set(fingerprint.table_sha256) == set(TABLE_NAMES)
