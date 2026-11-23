"""Carregamento, validação e identificação dos datasets de Machine Learning.

O módulo disponibiliza acesso somente leitura ao Synthetic Delivery Dataset v1.

Responsabilidades:
- Carregar as quatro tabelas do DuckDB existente.
- Validar schema, chaves primárias e relacionamentos.
- Verificar invariantes básicos do dataset.
- Calcular fingerprints SHA-256 reproduzíveis por tabela e globalmente.
- Expor os dados e metadados para os demais componentes de ML.

Este módulo não cria, modifica ou reconstrói o banco de dados.
Não realiza treinamento ou pré-processamento de modelos.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from ai_analyst.data.db import DEFAULT_DB_PATH, connect_readonly
from ai_analyst.data.schema import COLUMN_DOCS, TABLE_DOCS

DATASET_NAME = "Synthetic Delivery Dataset"
DATASET_VERSION = "v1"
DATASET_PERIOD = "2025"
FINGERPRINT_ALGORITHM = "sha256-canonical-v1"

TABLE_NAMES = tuple(TABLE_DOCS)

PRIMARY_KEYS: dict[str, str] = {
    "restaurants": "restaurant_id",
    "customers": "customer_id",
    "couriers": "courier_id",
    "orders": "order_id",
}

FOREIGN_KEYS: tuple[tuple[str, str, str, str], ...] = (
    ("orders", "customer_id", "customers", "customer_id"),
    ("orders", "restaurant_id", "restaurants", "restaurant_id"),
    ("orders", "courier_id", "couriers", "courier_id"),
)


# ---------------------------------------------------------------------------
# Exceções
# ---------------------------------------------------------------------------


class DatasetValidationError(ValueError):
    """Erro de estrutura ou conteúdo incompatível com o contrato do dataset."""


class DatasetIntegrityError(DatasetValidationError):
    """Erro de integridade nas chaves ou nos valores do dataset."""


# ---------------------------------------------------------------------------
# Contratos de metadados
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DatasetFingerprint:
    """Fingerprints SHA-256 do conjunto completo e de suas tabelas."""

    sha256: str
    table_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.sha256, str) or len(self.sha256) != 64:
            raise ValueError("'sha256' deve conter um hash hexadecimal SHA-256.")

        normalized_hashes = dict(self.table_sha256)

        if any(len(value) != 64 for value in normalized_hashes.values()):
            raise ValueError("Todos os fingerprints de tabela devem ser SHA-256.")

        object.__setattr__(
            self,
            "table_sha256",
            MappingProxyType(normalized_hashes),
        )


@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    """Metadados que identificam a origem e o conteúdo do dataset."""

    name: str
    version: str
    period: str
    source_path: str
    fingerprint: str
    fingerprint_algorithm: str
    table_fingerprints: Mapping[str, str]
    row_counts: Mapping[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "table_fingerprints",
            MappingProxyType(dict(self.table_fingerprints)),
        )
        object.__setattr__(
            self,
            "row_counts",
            MappingProxyType(dict(self.row_counts)),
        )


@dataclass(frozen=True, slots=True)
class DeliveryDataset:
    """Dataset de delivery carregado e validado.

    As tabelas são armazenadas internamente como cópias independentes.
    As propriedades públicas retornam cópias para evitar que alterações
    feitas pelo consumidor modifiquem o conteúdo armazenado no objeto.
    """

    _tables: Mapping[str, pd.DataFrame] = field(repr=False, compare=False)
    metadata: DatasetMetadata

    def __post_init__(self) -> None:
        copied_tables = {
            name: dataframe.copy(deep=True) for name, dataframe in self._tables.items()
        }

        object.__setattr__(
            self,
            "_tables",
            MappingProxyType(copied_tables),
        )

    @property
    def table_names(self) -> tuple[str, ...]:
        """Retorna os nomes das tabelas disponíveis."""

        return TABLE_NAMES

    def get_table(self, name: str) -> pd.DataFrame:
        """Retorna uma cópia independente da tabela solicitada."""

        if name not in self._tables:
            raise KeyError(
                f"Tabela '{name}' não encontrada. "
                f"Tabelas disponíveis: {', '.join(self.table_names)}."
            )

        return self._tables[name].copy(deep=True)

    @property
    def orders(self) -> pd.DataFrame:
        """Pedidos do dataset."""

        return self.get_table("orders")

    @property
    def restaurants(self) -> pd.DataFrame:
        """Restaurantes do dataset."""

        return self.get_table("restaurants")

    @property
    def customers(self) -> pd.DataFrame:
        """Clientes do dataset."""

        return self.get_table("customers")

    @property
    def couriers(self) -> pd.DataFrame:
        """Entregadores do dataset."""

        return self.get_table("couriers")

    @property
    def tables(self) -> Mapping[str, pd.DataFrame]:
        """Retorna cópias das quatro tabelas em um mapeamento somente leitura."""

        return MappingProxyType(
            {
                name: dataframe.copy(deep=True)
                for name, dataframe in self._tables.items()
            }
        )


# ---------------------------------------------------------------------------
# Validação estrutural e integridade
# ---------------------------------------------------------------------------


def validate_delivery_tables(
    tables: Mapping[str, pd.DataFrame],
) -> None:
    """Valida o contrato estrutural e relacional do dataset de delivery.

    Validações:
    - Presença das quatro tabelas esperadas.
    - Ausência de tabelas vazias.
    - Correspondência exata das colunas documentadas.
    - Chaves primárias não nulas e sem duplicação.
    - Chaves estrangeiras com correspondência.
    - Domínio válido de status.
    - Consistência básica entre status e duração de entrega.

    Não modifica os DataFrames recebidos.
    """

    if not isinstance(tables, Mapping):
        raise TypeError("'tables' deve ser um mapeamento de DataFrames.")

    received_tables = set(tables)
    expected_tables = set(TABLE_NAMES)

    missing_tables = expected_tables - received_tables
    unexpected_tables = received_tables - expected_tables

    if missing_tables or unexpected_tables:
        details = []

        if missing_tables:
            details.append(f"tabelas ausentes: {', '.join(sorted(missing_tables))}")

        if unexpected_tables:
            details.append(
                f"tabelas inesperadas: {', '.join(sorted(unexpected_tables))}"
            )

        raise DatasetValidationError(
            "Estrutura de tabelas incompatível: " + "; ".join(details) + "."
        )

    # Validação do schema e das chaves primárias.
    for table_name in TABLE_NAMES:
        dataframe = tables[table_name]

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"A tabela '{table_name}' deve ser um pandas.DataFrame.")

        if dataframe.empty:
            raise DatasetValidationError(
                f"A tabela '{table_name}' não pode estar vazia."
            )

        if not dataframe.columns.is_unique:
            raise DatasetValidationError(
                f"A tabela '{table_name}' possui colunas duplicadas."
            )

        expected_columns = set(COLUMN_DOCS[table_name])
        actual_columns = set(dataframe.columns)

        missing_columns = expected_columns - actual_columns
        unexpected_columns = actual_columns - expected_columns

        if missing_columns or unexpected_columns:
            details = []

            if missing_columns:
                details.append(
                    f"colunas ausentes: {', '.join(sorted(missing_columns))}"
                )

            if unexpected_columns:
                details.append(
                    f"colunas inesperadas: {', '.join(sorted(unexpected_columns))}"
                )

            raise DatasetValidationError(
                f"Schema incompatível na tabela '{table_name}': "
                + "; ".join(details)
                + "."
            )

        primary_key = PRIMARY_KEYS[table_name]
        key_values = dataframe[primary_key]

        if key_values.isna().any():
            raise DatasetIntegrityError(
                f"A chave primária '{table_name}.{primary_key}' contém valores nulos."
            )

        if key_values.duplicated().any():
            raise DatasetIntegrityError(
                f"A chave primária '{table_name}.{primary_key}' "
                "contém valores duplicados."
            )

    # Validação das chaves estrangeiras.
    for (
        child_table,
        child_column,
        parent_table,
        parent_column,
    ) in FOREIGN_KEYS:
        child_values = tables[child_table][child_column]

        parent_values = set(tables[parent_table][parent_column].tolist())

        invalid_values = child_values.isna() | ~child_values.isin(parent_values)

        if invalid_values.any():
            examples = (
                child_values.loc[invalid_values].drop_duplicates().head(5).tolist()
            )

            raise DatasetIntegrityError(
                f"Relacionamento inválido: '{child_table}.{child_column}' "
                f"possui referências inexistentes em "
                f"'{parent_table}.{parent_column}'. "
                f"Exemplos: {examples}."
            )

    # Validação dos valores e do alvo de duração.
    orders = tables["orders"]

    invalid_status = ~orders["status"].isin({"delivered", "canceled"})

    if invalid_status.any():
        examples = (
            orders.loc[invalid_status, "status"].drop_duplicates().head(5).tolist()
        )

        raise DatasetIntegrityError(
            f"A tabela 'orders' possui status inválidos: {examples}."
        )

    delivered_mask = orders["status"].eq("delivered")
    canceled_mask = orders["status"].eq("canceled")

    if orders.loc[delivered_mask, "delivery_minutes"].isna().any():
        raise DatasetIntegrityError("Existem pedidos entregues sem 'delivery_minutes'.")

    if orders.loc[canceled_mask, "delivery_minutes"].notna().any():
        raise DatasetIntegrityError(
            "Existem pedidos cancelados com 'delivery_minutes' preenchido."
        )

    delivered_durations = pd.to_numeric(
        orders.loc[delivered_mask, "delivery_minutes"],
        errors="coerce",
    )

    if delivered_durations.isna().any() or not delivered_durations.gt(0).all():
        raise DatasetIntegrityError(
            "'delivery_minutes' deve ser numérico e positivo "
            "para todos os pedidos entregues."
        )


# ---------------------------------------------------------------------------
# Serialização canônica e fingerprints
# ---------------------------------------------------------------------------


def _canonical_scalar(value: Any) -> list[Any]:
    """Converte um valor escalar em representação JSON tipada e estável."""

    if value is None or value is pd.NA or value is pd.NaT:
        return ["null"]

    if isinstance(value, np.generic):
        value = value.item()

    if value is None:
        return ["null"]

    if isinstance(value, pd.Timestamp):
        return ["timestamp", value.isoformat()]

    if isinstance(value, datetime):
        return ["datetime", value.isoformat()]

    if isinstance(value, date):
        return ["date", value.isoformat()]

    if isinstance(value, bool):
        return ["bool", value]

    if isinstance(value, int):
        return ["int", str(value)]

    if isinstance(value, float):
        if math.isnan(value):
            return ["null"]

        if not math.isfinite(value):
            raise DatasetIntegrityError(
                "O dataset contém valores float infinitos, "
                "incompatíveis com o fingerprint."
            )

        return ["float", value.hex()]

    if isinstance(value, Decimal):
        if not value.is_finite():
            raise DatasetIntegrityError("O dataset contém valores Decimal não finitos.")

        return ["decimal", str(value)]

    if isinstance(value, str):
        return ["str", value]

    raise TypeError(
        f"Tipo de valor não suportado no fingerprint: {type(value).__name__}."
    )


def _canonical_json_bytes(value: Any) -> bytes:
    """Serializa estruturas simples em JSON canônico."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _calculate_table_fingerprint(
    table_name: str,
    dataframe: pd.DataFrame,
) -> str:
    """Calcula o SHA-256 de uma tabela em ordem determinística."""

    primary_key = PRIMARY_KEYS[table_name]

    # A ordem física das linhas no banco não afeta o fingerprint.
    sorted_dataframe = dataframe.sort_values(
        primary_key,
        kind="stable",
    )

    # A ordem das colunas também não afeta o fingerprint.
    canonical_columns = tuple(sorted(dataframe.columns))

    digest = hashlib.sha256()

    header = {
        "fingerprint_algorithm": FINGERPRINT_ALGORITHM,
        "table": table_name,
        "columns": canonical_columns,
        "primary_key": primary_key,
        "row_count": len(sorted_dataframe),
    }

    digest.update(_canonical_json_bytes(header))
    digest.update(b"\n")

    selected = sorted_dataframe.loc[:, canonical_columns]

    for row in selected.itertuples(index=False, name=None):
        canonical_row = [_canonical_scalar(value) for value in row]

        digest.update(_canonical_json_bytes(canonical_row))
        digest.update(b"\n")

    return digest.hexdigest()


def calculate_dataset_fingerprint(
    tables: Mapping[str, pd.DataFrame],
) -> DatasetFingerprint:
    """Calcula fingerprints SHA-256 por tabela e para o dataset inteiro.

    A função valida o contrato antes de calcular os hashes.

    A identidade é determinada pelo conteúdo lógico das tabelas, não pelo
    caminho, tamanho ou data de modificação do arquivo DuckDB.
    """

    validate_delivery_tables(tables)

    table_fingerprints = {
        table_name: _calculate_table_fingerprint(
            table_name,
            tables[table_name],
        )
        for table_name in TABLE_NAMES
    }

    global_digest = hashlib.sha256()

    global_header = {
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "period": DATASET_PERIOD,
        "fingerprint_algorithm": FINGERPRINT_ALGORITHM,
        "tables": TABLE_NAMES,
    }

    global_digest.update(_canonical_json_bytes(global_header))
    global_digest.update(b"\n")

    for table_name in TABLE_NAMES:
        table_record = {
            "table": table_name,
            "sha256": table_fingerprints[table_name],
        }

        global_digest.update(_canonical_json_bytes(table_record))
        global_digest.update(b"\n")

    return DatasetFingerprint(
        sha256=global_digest.hexdigest(),
        table_sha256=table_fingerprints,
    )


# ---------------------------------------------------------------------------
# Carregamento somente leitura
# ---------------------------------------------------------------------------


def load_delivery_dataset(
    path: str | Path = DEFAULT_DB_PATH,
) -> DeliveryDataset:
    """Carrega e valida o Synthetic Delivery Dataset existente.

    A conexão é aberta exclusivamente por connect_readonly(), que já aplica
    as restrições de segurança do projeto.

    Nenhuma tabela é criada, alterada, excluída ou reconstruída.

    Args:
        path: Caminho do arquivo DuckDB existente.

    Returns:
        DeliveryDataset contendo cópias independentes das tabelas e
        os respectivos metadados de rastreabilidade.

    Raises:
        FileNotFoundError: Se o arquivo DuckDB não existir.
        DatasetValidationError: Se o schema ou os dados forem incompatíveis.
        duckdb.Error: Se ocorrer uma falha de leitura do banco.
    """

    database_path = Path(path).expanduser().resolve()

    if not database_path.is_file():
        raise FileNotFoundError(f"Banco de dados não encontrado: {database_path}")

    connection = connect_readonly(database_path)

    try:
        available_tables = {
            row[0] for row in connection.execute("SHOW TABLES").fetchall()
        }

        missing_tables = set(TABLE_NAMES) - available_tables

        if missing_tables:
            raise DatasetValidationError(
                "O DuckDB não contém as tabelas obrigatórias: "
                f"{', '.join(sorted(missing_tables))}."
            )

        tables: dict[str, pd.DataFrame] = {}

        for table_name in TABLE_NAMES:
            primary_key = PRIMARY_KEYS[table_name]

            # Os identificadores vêm exclusivamente de constantes internas.
            query = f'SELECT * FROM "{table_name}" ORDER BY "{primary_key}"'

            tables[table_name] = connection.execute(query).fetchdf()

    finally:
        connection.close()

    validate_delivery_tables(tables)

    fingerprint = calculate_dataset_fingerprint(tables)

    row_counts = {
        table_name: len(dataframe) for table_name, dataframe in tables.items()
    }

    metadata = DatasetMetadata(
        name=DATASET_NAME,
        version=DATASET_VERSION,
        period=DATASET_PERIOD,
        source_path=str(database_path),
        fingerprint=fingerprint.sha256,
        fingerprint_algorithm=FINGERPRINT_ALGORITHM,
        table_fingerprints=fingerprint.table_sha256,
        row_counts=row_counts,
    )

    return DeliveryDataset(
        _tables=tables,
        metadata=metadata,
    )


__all__ = [
    "DATASET_NAME",
    "DATASET_PERIOD",
    "DATASET_VERSION",
    "FINGERPRINT_ALGORITHM",
    "DatasetFingerprint",
    "DatasetIntegrityError",
    "DatasetMetadata",
    "DatasetValidationError",
    "DeliveryDataset",
    "calculate_dataset_fingerprint",
    "load_delivery_dataset",
    "validate_delivery_tables",
]
