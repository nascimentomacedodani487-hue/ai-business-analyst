"""Testes de carregamento, integridade e fingerprint dos datasets de ML."""

import re
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import ai_analyst.ml.datasets as datasets_module
from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.datasets import (
    DATASET_NAME,
    DATASET_PERIOD,
    DATASET_VERSION,
    FINGERPRINT_ALGORITHM,
    FOREIGN_KEYS,
    PRIMARY_KEYS,
    TABLE_NAMES,
    DatasetFingerprint,
    DatasetIntegrityError,
    DatasetMetadata,
    DatasetValidationError,
    DeliveryDataset,
    calculate_dataset_fingerprint,
    load_delivery_dataset,
    validate_delivery_tables,
)


@pytest.fixture(scope="module")
def delivery_tables() -> dict[str, pd.DataFrame]:
    """Gera um dataset pequeno e reproduzível para os testes."""

    return generate_tables(seed=42, n_orders=300)


def copy_tables(
    tables: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Retorna cópias independentes das tabelas."""

    return {name: dataframe.copy(deep=True) for name, dataframe in tables.items()}


def make_metadata(
    tables: dict[str, pd.DataFrame],
) -> DatasetMetadata:
    """Cria metadados válidos para testes do objeto DeliveryDataset."""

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


class FakeDuckDBConnection:
    """Simula a interface de conexão DuckDB utilizada pelo carregador."""

    def __init__(
        self,
        tables: dict[str, pd.DataFrame],
        available_tables: set[str] | None = None,
        fail_on_select: bool = False,
    ) -> None:
        self.tables = tables
        self.available_tables = (
            set(available_tables) if available_tables is not None else set(tables)
        )
        self.fail_on_select = fail_on_select

        self.queries: list[str] = []
        self.closed = False
        self.selected_table: str | None = None
        self.result_rows: list[tuple[str]] = []

    def execute(self, query: str) -> "FakeDuckDBConnection":
        self.queries.append(query)

        if query == "SHOW TABLES":
            self.result_rows = [
                (table_name,) for table_name in sorted(self.available_tables)
            ]
            self.selected_table = None
            return self

        if query.startswith("SELECT") and self.fail_on_select:
            raise RuntimeError("Falha simulada durante a leitura.")

        match = re.search(r'FROM "([^"]+)"', query)

        if match is None:
            raise AssertionError(f"Consulta inesperada: {query}")

        self.selected_table = match.group(1)

        return self

    def fetchall(self) -> list[tuple[str]]:
        return self.result_rows

    def fetchdf(self) -> pd.DataFrame:
        if self.selected_table is None:
            raise AssertionError("Nenhuma tabela foi selecionada.")

        return self.tables[self.selected_table].copy(deep=True)

    def close(self) -> None:
        self.closed = True


def install_fake_connection(
    monkeypatch,
    tmp_path: Path,
    tables: dict[str, pd.DataFrame],
    available_tables: set[str] | None = None,
    fail_on_select: bool = False,
):
    """Instala uma conexão falsa e retorna os objetos de controle."""

    database_path = tmp_path / "delivery.duckdb"
    database_path.touch()

    connection = FakeDuckDBConnection(
        tables=tables,
        available_tables=available_tables,
        fail_on_select=fail_on_select,
    )

    received_paths = []

    def fake_connect_readonly(path):
        received_paths.append(path)
        return connection

    monkeypatch.setattr(
        datasets_module,
        "connect_readonly",
        fake_connect_readonly,
    )

    return database_path, connection, received_paths


# ---------------------------------------------------------------------------
# Contrato estrutural das tabelas
# ---------------------------------------------------------------------------


def test_valid_tables_pass_validation(delivery_tables):
    validate_delivery_tables(delivery_tables)


def test_validation_requires_a_mapping():
    with pytest.raises(TypeError, match="mapeamento"):
        validate_delivery_tables(None)


def test_validation_rejects_missing_table(delivery_tables):
    tables = copy_tables(delivery_tables)
    tables.pop("couriers")

    with pytest.raises(DatasetValidationError, match="tabelas ausentes"):
        validate_delivery_tables(tables)


def test_validation_rejects_unexpected_table(delivery_tables):
    tables = copy_tables(delivery_tables)
    tables["unexpected_table"] = pd.DataFrame({"id": [1]})

    with pytest.raises(DatasetValidationError, match="tabelas inesperadas"):
        validate_delivery_tables(tables)


def test_validation_rejects_non_dataframe_table(delivery_tables):
    tables = copy_tables(delivery_tables)
    tables[TABLE_NAMES[0]] = ["not", "a", "dataframe"]

    with pytest.raises(TypeError, match="pandas.DataFrame"):
        validate_delivery_tables(tables)


def test_validation_rejects_empty_table(delivery_tables):
    tables = copy_tables(delivery_tables)
    tables["orders"] = tables["orders"].iloc[0:0].copy()

    with pytest.raises(DatasetValidationError, match="não pode estar vazia"):
        validate_delivery_tables(tables)


def test_validation_rejects_duplicate_columns(delivery_tables):
    tables = copy_tables(delivery_tables)

    orders = tables["orders"]
    tables["orders"] = pd.concat(
        [
            orders,
            orders[["order_id"]],
        ],
        axis=1,
    )

    with pytest.raises(DatasetValidationError, match="colunas duplicadas"):
        validate_delivery_tables(tables)


def test_validation_rejects_missing_column(delivery_tables):
    tables = copy_tables(delivery_tables)
    tables["orders"] = tables["orders"].drop(columns=["order_id"])

    with pytest.raises(DatasetValidationError, match="colunas ausentes"):
        validate_delivery_tables(tables)


def test_validation_rejects_unexpected_column(delivery_tables):
    tables = copy_tables(delivery_tables)
    tables["orders"]["unexpected_column"] = 1

    with pytest.raises(DatasetValidationError, match="colunas inesperadas"):
        validate_delivery_tables(tables)


def test_validation_accepts_different_column_order(delivery_tables):
    tables = copy_tables(delivery_tables)

    tables = {
        name: dataframe.loc[:, list(reversed(dataframe.columns))]
        for name, dataframe in tables.items()
    }

    validate_delivery_tables(tables)


def test_validation_does_not_modify_input_tables(delivery_tables):
    tables = copy_tables(delivery_tables)
    originals = copy_tables(tables)

    validate_delivery_tables(tables)

    for table_name in TABLE_NAMES:
        assert_frame_equal(
            tables[table_name],
            originals[table_name],
        )


# ---------------------------------------------------------------------------
# Chaves primárias
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("table_name", "primary_key"),
    tuple(PRIMARY_KEYS.items()),
)
def test_validation_rejects_null_primary_key(
    delivery_tables,
    table_name,
    primary_key,
):
    tables = copy_tables(delivery_tables)
    dataframe = tables[table_name]

    dataframe[primary_key] = dataframe[primary_key].astype("object")
    dataframe.loc[dataframe.index[0], primary_key] = pd.NA

    with pytest.raises(DatasetIntegrityError, match="valores nulos"):
        validate_delivery_tables(tables)


@pytest.mark.parametrize(
    ("table_name", "primary_key"),
    tuple(PRIMARY_KEYS.items()),
)
def test_validation_rejects_duplicate_primary_key(
    delivery_tables,
    table_name,
    primary_key,
):
    tables = copy_tables(delivery_tables)
    dataframe = tables[table_name]

    first_value = dataframe[primary_key].iloc[0]
    dataframe.loc[dataframe.index[1], primary_key] = first_value

    with pytest.raises(DatasetIntegrityError, match="valores duplicados"):
        validate_delivery_tables(tables)


# ---------------------------------------------------------------------------
# Chaves estrangeiras
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("child_table", "child_column", "parent_table", "parent_column"),
    FOREIGN_KEYS,
)
def test_validation_rejects_null_foreign_key(
    delivery_tables,
    child_table,
    child_column,
    parent_table,
    parent_column,
):
    tables = copy_tables(delivery_tables)
    dataframe = tables[child_table]

    dataframe[child_column] = dataframe[child_column].astype("object")
    dataframe.loc[dataframe.index[0], child_column] = pd.NA

    with pytest.raises(DatasetIntegrityError, match="Relacionamento inválido"):
        validate_delivery_tables(tables)


@pytest.mark.parametrize(
    ("child_table", "child_column", "parent_table", "parent_column"),
    FOREIGN_KEYS,
)
def test_validation_rejects_unmatched_foreign_key(
    delivery_tables,
    child_table,
    child_column,
    parent_table,
    parent_column,
):
    tables = copy_tables(delivery_tables)

    invalid_value = tables[parent_table][parent_column].max() + 1

    tables[child_table].loc[
        tables[child_table].index[0],
        child_column,
    ] = invalid_value

    with pytest.raises(DatasetIntegrityError, match="Relacionamento inválido"):
        validate_delivery_tables(tables)


# ---------------------------------------------------------------------------
# Status e variável-alvo
# ---------------------------------------------------------------------------


def test_validation_rejects_invalid_order_status(delivery_tables):
    tables = copy_tables(delivery_tables)

    orders = tables["orders"]
    orders["status"] = orders["status"].astype("object")
    orders.loc[orders.index[0], "status"] = "pending"

    with pytest.raises(DatasetIntegrityError, match="status inválidos"):
        validate_delivery_tables(tables)


def test_validation_rejects_delivered_order_without_duration(delivery_tables):
    tables = copy_tables(delivery_tables)
    orders = tables["orders"]

    delivered_mask = orders["status"].eq("delivered")
    delivered_index = orders.index[delivered_mask][0]

    orders.loc[delivered_index, "delivery_minutes"] = pd.NA

    with pytest.raises(
        DatasetIntegrityError,
        match="pedidos entregues sem",
    ):
        validate_delivery_tables(tables)


def test_validation_rejects_canceled_order_with_duration(delivery_tables):
    tables = copy_tables(delivery_tables)
    orders = tables["orders"]

    canceled_mask = orders["status"].eq("canceled")
    assert canceled_mask.any(), "A fixture deve possuir pedidos cancelados."

    canceled_index = orders.index[canceled_mask][0]
    orders.loc[canceled_index, "delivery_minutes"] = 10.0

    with pytest.raises(
        DatasetIntegrityError,
        match="pedidos cancelados com",
    ):
        validate_delivery_tables(tables)


@pytest.mark.parametrize(
    "invalid_duration",
    [0, -1, "invalid"],
)
def test_validation_rejects_invalid_delivered_duration(
    delivery_tables,
    invalid_duration,
):
    tables = copy_tables(delivery_tables)
    orders = tables["orders"]

    delivered_mask = orders["status"].eq("delivered")
    delivered_index = orders.index[delivered_mask][0]

    orders["delivery_minutes"] = orders["delivery_minutes"].astype("object")
    orders.loc[delivered_index, "delivery_minutes"] = invalid_duration

    with pytest.raises(
        DatasetIntegrityError,
        match="deve ser numérico e positivo",
    ):
        validate_delivery_tables(tables)


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------


def test_fingerprint_is_reproducible(delivery_tables):
    first = calculate_dataset_fingerprint(delivery_tables)
    second = calculate_dataset_fingerprint(delivery_tables)

    assert first.sha256 == second.sha256
    assert first.table_sha256 == second.table_sha256


def test_fingerprint_is_independent_of_physical_row_order(delivery_tables):
    original = calculate_dataset_fingerprint(delivery_tables)

    reordered_tables = {
        name: dataframe.sample(
            frac=1,
            random_state=42,
        ).reset_index(drop=True)
        for name, dataframe in delivery_tables.items()
    }

    reordered = calculate_dataset_fingerprint(reordered_tables)

    assert original.sha256 == reordered.sha256
    assert original.table_sha256 == reordered.table_sha256


def test_fingerprint_is_independent_of_column_order(delivery_tables):
    original = calculate_dataset_fingerprint(delivery_tables)

    reordered_tables = {
        name: dataframe.loc[:, list(reversed(dataframe.columns))]
        for name, dataframe in delivery_tables.items()
    }

    reordered = calculate_dataset_fingerprint(reordered_tables)

    assert original.sha256 == reordered.sha256
    assert original.table_sha256 == reordered.table_sha256


def test_fingerprint_changes_when_table_content_changes(delivery_tables):
    original = calculate_dataset_fingerprint(delivery_tables)

    modified_tables = copy_tables(delivery_tables)
    orders = modified_tables["orders"]

    first_index = orders.index[0]
    orders.loc[first_index, "delivery_fee"] += 0.01

    modified = calculate_dataset_fingerprint(modified_tables)

    assert original.sha256 != modified.sha256
    assert original.table_sha256["orders"] != modified.table_sha256["orders"]

    for table_name in ("restaurants", "customers", "couriers"):
        assert original.table_sha256[table_name] == modified.table_sha256[table_name]


def test_fingerprint_rejects_infinite_float(delivery_tables):
    tables = copy_tables(delivery_tables)
    tables["orders"].loc[
        tables["orders"].index[0],
        "delivery_fee",
    ] = float("inf")

    with pytest.raises(DatasetIntegrityError, match="infinitos"):
        calculate_dataset_fingerprint(tables)


def test_fingerprint_mapping_is_immutable(delivery_tables):
    fingerprint = calculate_dataset_fingerprint(delivery_tables)

    with pytest.raises(TypeError):
        fingerprint.table_sha256["orders"] = "a" * 64


def test_fingerprint_rejects_invalid_hash_length():
    with pytest.raises(ValueError, match="hash hexadecimal"):
        DatasetFingerprint(
            sha256="invalid",
            table_sha256={},
        )


def test_fingerprint_rejects_invalid_table_hash_length():
    with pytest.raises(ValueError, match="fingerprints de tabela"):
        DatasetFingerprint(
            sha256="a" * 64,
            table_sha256={"orders": "invalid"},
        )


# ---------------------------------------------------------------------------
# Metadados e cópias defensivas
# ---------------------------------------------------------------------------


def test_metadata_mappings_are_defensive_copies():
    table_fingerprints = {"orders": "a" * 64}
    row_counts = {"orders": 300}

    metadata = DatasetMetadata(
        name=DATASET_NAME,
        version=DATASET_VERSION,
        period=DATASET_PERIOD,
        source_path="data/delivery.duckdb",
        fingerprint="b" * 64,
        fingerprint_algorithm=FINGERPRINT_ALGORITHM,
        table_fingerprints=table_fingerprints,
        row_counts=row_counts,
    )

    table_fingerprints["orders"] = "c" * 64
    row_counts["orders"] = 999

    assert metadata.table_fingerprints["orders"] == "a" * 64
    assert metadata.row_counts["orders"] == 300


def test_metadata_mappings_are_immutable(delivery_tables):
    metadata = make_metadata(delivery_tables)

    with pytest.raises(TypeError):
        metadata.table_fingerprints["orders"] = "a" * 64

    with pytest.raises(TypeError):
        metadata.row_counts["orders"] = 999


def test_delivery_dataset_returns_expected_table_names(delivery_tables):
    metadata = make_metadata(delivery_tables)

    dataset = DeliveryDataset(
        _tables=delivery_tables,
        metadata=metadata,
    )

    assert dataset.table_names == TABLE_NAMES


def test_delivery_dataset_properties_return_independent_copies(
    delivery_tables,
):
    metadata = make_metadata(delivery_tables)

    dataset = DeliveryDataset(
        _tables=delivery_tables,
        metadata=metadata,
    )

    original_value = dataset.orders["delivery_fee"].iloc[0]

    orders_copy = dataset.orders
    orders_copy.loc[orders_copy.index[0], "delivery_fee"] = -999

    assert dataset.orders["delivery_fee"].iloc[0] == original_value


def test_delivery_dataset_get_table_returns_independent_copy(
    delivery_tables,
):
    metadata = make_metadata(delivery_tables)

    dataset = DeliveryDataset(
        _tables=delivery_tables,
        metadata=metadata,
    )

    original_value = dataset.get_table("customers").iloc[0, 0]

    customers_copy = dataset.get_table("customers")
    customers_copy.iloc[0, 0] = -999

    assert dataset.get_table("customers").iloc[0, 0] == original_value


def test_delivery_dataset_tables_mapping_is_immutable(delivery_tables):
    metadata = make_metadata(delivery_tables)

    dataset = DeliveryDataset(
        _tables=delivery_tables,
        metadata=metadata,
    )

    with pytest.raises(TypeError):
        dataset.tables["orders"] = pd.DataFrame()


def test_delivery_dataset_tables_returns_independent_dataframes(
    delivery_tables,
):
    metadata = make_metadata(delivery_tables)

    dataset = DeliveryDataset(
        _tables=delivery_tables,
        metadata=metadata,
    )

    original_value = dataset.orders["delivery_fee"].iloc[0]

    tables_copy = dataset.tables
    tables_copy["orders"].loc[
        tables_copy["orders"].index[0],
        "delivery_fee",
    ] = -999

    assert dataset.orders["delivery_fee"].iloc[0] == original_value


def test_delivery_dataset_copies_input_tables(delivery_tables):
    source_tables = copy_tables(delivery_tables)
    metadata = make_metadata(source_tables)

    dataset = DeliveryDataset(
        _tables=source_tables,
        metadata=metadata,
    )

    original_value = dataset.orders["delivery_fee"].iloc[0]

    source_tables["orders"].loc[
        source_tables["orders"].index[0],
        "delivery_fee",
    ] = -999

    assert dataset.orders["delivery_fee"].iloc[0] == original_value


def test_delivery_dataset_rejects_unknown_table(delivery_tables):
    metadata = make_metadata(delivery_tables)

    dataset = DeliveryDataset(
        _tables=delivery_tables,
        metadata=metadata,
    )

    with pytest.raises(KeyError, match="not_found"):
        dataset.get_table("not_found")


# ---------------------------------------------------------------------------
# Carregamento do DuckDB
# ---------------------------------------------------------------------------


def test_loader_rejects_nonexistent_database_before_connecting(
    tmp_path,
    monkeypatch,
):
    def unexpected_connection(path):
        raise AssertionError("A conexão não deveria ser aberta.")

    monkeypatch.setattr(
        datasets_module,
        "connect_readonly",
        unexpected_connection,
    )

    with pytest.raises(FileNotFoundError, match="Banco de dados não encontrado"):
        load_delivery_dataset(tmp_path / "missing.duckdb")


def test_loader_uses_readonly_connector_and_returns_valid_dataset(
    delivery_tables,
    tmp_path,
    monkeypatch,
):
    database_path, connection, received_paths = install_fake_connection(
        monkeypatch,
        tmp_path,
        delivery_tables,
    )

    dataset = load_delivery_dataset(database_path)

    assert received_paths == [database_path.resolve()]
    assert connection.closed

    assert dataset.metadata.name == DATASET_NAME
    assert dataset.metadata.version == DATASET_VERSION
    assert dataset.metadata.period == DATASET_PERIOD
    assert dataset.metadata.source_path == str(database_path.resolve())
    assert dataset.metadata.fingerprint_algorithm == FINGERPRINT_ALGORITHM

    assert dataset.table_names == TABLE_NAMES

    for table_name in TABLE_NAMES:
        assert dataset.metadata.row_counts[table_name] == len(
            delivery_tables[table_name]
        )

    expected_fingerprint = calculate_dataset_fingerprint(delivery_tables)

    assert dataset.metadata.fingerprint == expected_fingerprint.sha256
    assert dataset.metadata.table_fingerprints == expected_fingerprint.table_sha256


def test_loader_queries_all_tables_ordered_by_primary_key(
    delivery_tables,
    tmp_path,
    monkeypatch,
):
    database_path, connection, _ = install_fake_connection(
        monkeypatch,
        tmp_path,
        delivery_tables,
    )

    load_delivery_dataset(database_path)

    select_queries = [
        query for query in connection.queries if query.startswith("SELECT")
    ]

    assert len(select_queries) == len(TABLE_NAMES)

    for table_name, primary_key in PRIMARY_KEYS.items():
        expected_fragment = f'FROM "{table_name}" ORDER BY "{primary_key}"'

        assert any(expected_fragment in query for query in select_queries)


def test_loader_rejects_missing_required_database_table(
    delivery_tables,
    tmp_path,
    monkeypatch,
):
    available_tables = set(TABLE_NAMES) - {"orders"}

    database_path, connection, _ = install_fake_connection(
        monkeypatch,
        tmp_path,
        delivery_tables,
        available_tables=available_tables,
    )

    with pytest.raises(
        DatasetValidationError,
        match="tabelas obrigatórias",
    ):
        load_delivery_dataset(database_path)

    assert connection.closed


def test_loader_closes_connection_when_select_fails(
    delivery_tables,
    tmp_path,
    monkeypatch,
):
    database_path, connection, _ = install_fake_connection(
        monkeypatch,
        tmp_path,
        delivery_tables,
        fail_on_select=True,
    )

    with pytest.raises(RuntimeError, match="Falha simulada"):
        load_delivery_dataset(database_path)

    assert connection.closed


def test_loader_closes_connection_when_dataset_validation_fails(
    delivery_tables,
    tmp_path,
    monkeypatch,
):
    invalid_tables = copy_tables(delivery_tables)

    orders = invalid_tables["orders"]
    orders["status"] = orders["status"].astype("object")
    orders.loc[orders.index[0], "status"] = "invalid"

    database_path, connection, _ = install_fake_connection(
        monkeypatch,
        tmp_path,
        invalid_tables,
    )

    with pytest.raises(DatasetIntegrityError, match="status inválidos"):
        load_delivery_dataset(database_path)

    assert connection.closed
