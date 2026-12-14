"""Carregamento, validação e identificação dos datasets de Machine Learning.

O módulo disponibiliza acesso somente leitura aos Synthetic Delivery
Dataset v1 e v2.

Responsabilidades:
- Carregar as quatro tabelas do DuckDB selecionado.
- Validar schema, chaves primárias e relacionamentos.
- Verificar invariantes estruturais, temporais e semânticos.
- Calcular fingerprints SHA-256 reproduzíveis por tabela e globalmente.
- Identificar explicitamente a versão do dataset.
- Verificar manifestos contra o conteúdo efetivamente carregado.
- Expor dados e metadados para os demais componentes de ML.

A função load_delivery_dataset() preserva a v1 como padrão.
Para selecionar a v2, utilize load_delivery_dataset(version="v2").

Este módulo não cria, modifica ou reconstrói bancos de dados.
Não realiza treinamento ou pré-processamento de modelos.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from ai_analyst.data.db import (
    DEFAULT_DB_PATH,
    DEFAULT_DB_V2_PATH,
    connect_readonly,
)
from ai_analyst.data.generate import (
    CATEGORIES,
    CITIES,
    GENERATOR_VERSION_V2,
    PAYMENTS,
    VEHICLES,
)
from ai_analyst.data.schema import COLUMN_DOCS, TABLE_DOCS

DATASET_NAME = "Synthetic Delivery Dataset"
DATASET_V1_VERSION = "v1"
DATASET_V2_VERSION = "v2"

# Mantém o contrato histórico para consumidores que importam DATASET_VERSION.
DATASET_VERSION = DATASET_V1_VERSION
SUPPORTED_DATASET_VERSIONS = (
    DATASET_V1_VERSION,
    DATASET_V2_VERSION,
)

DATASET_PERIOD = "2025"

LEGACY_FINGERPRINT_ALGORITHM = "sha256-canonical-v1"
FINGERPRINT_ALGORITHM = "sha256-canonical-v2"

SUPPORTED_FINGERPRINT_ALGORITHMS = (
    LEGACY_FINGERPRINT_ALGORITHM,
    FINGERPRINT_ALGORITHM,
)

DEFAULT_MANIFEST_PATH = Path("data") / "dataset_manifest.json"
DEFAULT_MANIFEST_V2_PATH = Path("data") / "dataset_manifest_v2.json"

MANIFEST_SCHEMA_VERSION_BY_DATASET = {
    DATASET_V1_VERSION: 1,
    DATASET_V2_VERSION: 2,
}

GENERATOR_FUNCTION_BY_DATASET = {
    DATASET_V1_VERSION: "generate_tables",
    DATASET_V2_VERSION: "generate_tables_v2",
}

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

# Domínios categóricos definidos pelos geradores Synthetic Delivery.
VALID_CITIES = frozenset(CITIES)
VALID_CATEGORIES = frozenset(CATEGORIES)
VALID_VEHICLES = frozenset(VEHICLES)
VALID_PAYMENT_METHODS = frozenset(PAYMENTS)
VALID_ORDER_STATUSES = frozenset({"delivered", "canceled"})

# Limites numéricos compartilhados pelas versões atuais.
MIN_AVG_RATING = 3.0
MAX_AVG_RATING = 5.0

MIN_ITEMS_TOTAL = 10.0
MAX_ITEMS_TOTAL = 600.0

MIN_DELIVERY_FEE = 0.0
MAX_DELIVERY_FEE = 20.49

MIN_DISCOUNT = 0.0
MAX_DISCOUNT_RATE = 0.30

MIN_DISTANCE_KM = 0.4
MAX_DISTANCE_KM = 15.0

MIN_PREP_MINUTES = 5.0
MAX_PREP_MINUTES = 60.0

MIN_DELIVERY_MINUTES = 0.0

MIN_CUSTOMER_RATING = 1
MAX_CUSTOMER_RATING = 5

CUSTOMER_SIGNUP_START = pd.Timestamp("2022-01-01")
CUSTOMER_SIGNUP_END = pd.Timestamp("2024-12-30")

DATASET_START = pd.Timestamp("2025-01-01")
DATASET_END_EXCLUSIVE = pd.Timestamp("2026-01-01")

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_LOGICAL_DATE_COLUMNS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "customers": frozenset({"signup_date"}),
    }
)

_ALLOWED_NULL_COLUMNS = frozenset(
    {
        ("orders", "delivery_minutes"),
        ("orders", "customer_rating"),
    }
)

IDENTIFIER_COLUMNS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "restaurants": ("restaurant_id",),
        "customers": ("customer_id",),
        "couriers": ("courier_id",),
        "orders": (
            "order_id",
            "customer_id",
            "restaurant_id",
            "courier_id",
        ),
    }
)


# ---------------------------------------------------------------------------
# Exceções
# ---------------------------------------------------------------------------


class DatasetValidationError(ValueError):
    """Erro de estrutura ou conteúdo incompatível com o contrato do dataset."""


class DatasetIntegrityError(DatasetValidationError):
    """Erro de integridade nas chaves ou nos valores do dataset."""


# ---------------------------------------------------------------------------
# Identificação de versões e caminhos
# ---------------------------------------------------------------------------


def _normalize_dataset_version(value: str) -> str:
    """Valida e normaliza a identidade da versão do dataset."""

    if not isinstance(value, str):
        raise TypeError("'version' deve ser uma string.")

    normalized = value.strip()

    if normalized not in SUPPORTED_DATASET_VERSIONS:
        allowed = ", ".join(SUPPORTED_DATASET_VERSIONS)
        raise ValueError(
            f"Versão de dataset não suportada: {value!r}. "
            f"Valores permitidos: {allowed}."
        )

    return normalized


def _default_database_path(version: str) -> Path:
    """Retorna o banco padrão associado à versão solicitada."""

    if version == DATASET_V1_VERSION:
        return DEFAULT_DB_PATH

    if version == DATASET_V2_VERSION:
        return DEFAULT_DB_V2_PATH

    raise ValueError(f"Versão de dataset não suportada: {version!r}.")


def _default_manifest_path(version: str) -> Path:
    """Retorna o manifesto padrão associado à versão solicitada."""

    if version == DATASET_V1_VERSION:
        return DEFAULT_MANIFEST_PATH

    if version == DATASET_V2_VERSION:
        return DEFAULT_MANIFEST_V2_PATH

    raise ValueError(f"Versão de dataset não suportada: {version!r}.")


# ---------------------------------------------------------------------------
# Validação de fingerprints
# ---------------------------------------------------------------------------


def _validate_sha256(value: str, field_name: str) -> str:
    """Valida uma representação hexadecimal SHA-256 em letras minúsculas."""

    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"'{field_name}' deve conter um hash hexadecimal SHA-256 "
            "válido com 64 caracteres."
        )

    return value


# ---------------------------------------------------------------------------
# Serialização JSON canônica
# ---------------------------------------------------------------------------


def _canonical_json_bytes(value: Any) -> bytes:
    """Serializa estruturas simples em JSON canônico."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _calculate_global_fingerprint(
    table_fingerprints: Mapping[str, str],
    algorithm: str,
    *,
    dataset_version: str = DATASET_VERSION,
) -> str:
    """Calcula o hash global a partir da identidade e dos hashes das tabelas.

    A versão v1 mantém exatamente o cabeçalho histórico.
    A versão v2 utiliza o mesmo algoritmo e incorpora sua identidade lógica.
    """

    normalized_version = _normalize_dataset_version(dataset_version)

    global_digest = hashlib.sha256()

    global_header = {
        "dataset_name": DATASET_NAME,
        "dataset_version": normalized_version,
        "period": DATASET_PERIOD,
        "fingerprint_algorithm": algorithm,
        "tables": TABLE_NAMES,
    }

    if algorithm == FINGERPRINT_ALGORITHM:
        global_header["logical_columns"] = {
            f"{table_name}.{column_name}": "date"
            for table_name, column_names in sorted(_LOGICAL_DATE_COLUMNS.items())
            for column_name in sorted(column_names)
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

    return global_digest.hexdigest()


# ---------------------------------------------------------------------------
# Contratos de metadados
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DatasetFingerprint:
    """Fingerprints SHA-256 do conjunto completo e de suas tabelas."""

    sha256: str
    table_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        _validate_sha256(self.sha256, "sha256")

        if not isinstance(self.table_sha256, Mapping):
            raise TypeError("'table_sha256' deve ser um mapeamento.")

        normalized_hashes = dict(self.table_sha256)

        for table_name, fingerprint in normalized_hashes.items():
            if not isinstance(table_name, str) or not table_name.strip():
                raise ValueError(
                    "Os nomes das tabelas dos fingerprints devem ser textos não vazios."
                )

            if (
                not isinstance(fingerprint, str)
                or _SHA256_PATTERN.fullmatch(fingerprint) is None
            ):
                raise ValueError(
                    "Todos os fingerprints de tabela devem conter hashes "
                    "hexadecimais SHA-256 válidos."
                )

        if set(normalized_hashes) != set(TABLE_NAMES):
            raise ValueError(
                "Os fingerprints devem conter exatamente as quatro tabelas "
                "esperadas do dataset."
            )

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
    generator_version: str | None = None

    def __post_init__(self) -> None:
        if self.name != DATASET_NAME:
            raise ValueError(f"'name' deve identificar o dataset {DATASET_NAME!r}.")

        normalized_version = _normalize_dataset_version(self.version)
        object.__setattr__(self, "version", normalized_version)

        if self.period != DATASET_PERIOD:
            raise ValueError(f"'period' deve ser {DATASET_PERIOD!r}.")

        if not isinstance(self.source_path, str) or not self.source_path.strip():
            raise ValueError("'source_path' deve ser um texto não vazio.")

        _validate_sha256(self.fingerprint, "fingerprint")

        if self.fingerprint_algorithm not in SUPPORTED_FINGERPRINT_ALGORITHMS:
            raise ValueError(
                f"Algoritmo de fingerprint não suportado: "
                f"{self.fingerprint_algorithm!r}."
            )

        if not isinstance(self.table_fingerprints, Mapping):
            raise TypeError("'table_fingerprints' deve ser um mapeamento.")

        if not isinstance(self.row_counts, Mapping):
            raise TypeError("'row_counts' deve ser um mapeamento.")

        normalized_hashes = dict(self.table_fingerprints)
        normalized_counts = dict(self.row_counts)

        if not normalized_hashes:
            raise ValueError("'table_fingerprints' não pode estar vazio.")

        if set(normalized_hashes) != set(normalized_counts):
            raise ValueError(
                "As tabelas de 'table_fingerprints' e 'row_counts' "
                "devem ser correspondentes."
            )

        if not set(normalized_hashes).issubset(TABLE_NAMES):
            raise ValueError("'table_fingerprints' contém tabelas não reconhecidas.")

        for table_name, fingerprint in normalized_hashes.items():
            _validate_sha256(
                fingerprint,
                f"table_fingerprints[{table_name}]",
            )

        for table_name, count in normalized_counts.items():
            if (
                isinstance(count, bool)
                or not isinstance(count, (int, np.integer))
                or count <= 0
            ):
                raise ValueError(
                    f"'row_counts[{table_name}]' deve ser um inteiro positivo."
                )

            normalized_counts[table_name] = int(count)

        generator_version = self.generator_version

        if generator_version is not None:
            if not isinstance(generator_version, str) or not generator_version.strip():
                raise ValueError(
                    "'generator_version' deve ser uma string não vazia ou None."
                )

            generator_version = generator_version.strip()

        # Quando o metadata contém as quatro tabelas, o hash global
        # pode ser conferido a partir dos hashes individuais.
        if set(normalized_hashes) == set(TABLE_NAMES):
            expected_fingerprint = _calculate_global_fingerprint(
                normalized_hashes,
                self.fingerprint_algorithm,
                dataset_version=normalized_version,
            )

            if self.fingerprint != expected_fingerprint:
                raise ValueError(
                    "O fingerprint global não corresponde aos fingerprints "
                    "individuais das tabelas."
                )

        object.__setattr__(
            self,
            "table_fingerprints",
            MappingProxyType(normalized_hashes),
        )

        object.__setattr__(
            self,
            "row_counts",
            MappingProxyType(normalized_counts),
        )

        object.__setattr__(
            self,
            "generator_version",
            generator_version,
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
        if not isinstance(self._tables, Mapping):
            raise TypeError("'_tables' deve ser um mapeamento.")

        if not isinstance(self.metadata, DatasetMetadata):
            raise TypeError("'metadata' deve ser DatasetMetadata.")

        if set(self._tables) != set(TABLE_NAMES):
            raise DatasetValidationError(
                "DeliveryDataset deve conter exatamente as quatro tabelas."
            )

        copied_tables = {
            name: dataframe.copy(deep=True) for name, dataframe in self._tables.items()
        }

        for table_name, dataframe in copied_tables.items():
            if len(dataframe) != self.metadata.row_counts.get(table_name):
                raise DatasetIntegrityError(
                    f"A contagem de registros de '{table_name}' "
                    "não corresponde aos metadados."
                )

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
# Utilitários de validação semântica
# ---------------------------------------------------------------------------


def _validate_non_empty_text(
    dataframe: pd.DataFrame,
    table_name: str,
    column_name: str,
) -> None:
    """Valida que todos os valores de uma coluna são textos não vazios."""

    values = dataframe[column_name]

    invalid = values.map(lambda value: not isinstance(value, str) or not value.strip())

    if invalid.any():
        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' deve conter textos não vazios."
        )


def _validate_domain(
    dataframe: pd.DataFrame,
    table_name: str,
    column_name: str,
    allowed_values: frozenset[str],
) -> None:
    """Valida o domínio categórico permitido de uma coluna."""

    invalid = ~dataframe[column_name].isin(allowed_values)

    if invalid.any():
        examples = (
            dataframe.loc[invalid, column_name].drop_duplicates().head(5).tolist()
        )

        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' possui valores fora do domínio "
            f"permitido. Exemplos: {examples}."
        )


def _numeric_series(
    dataframe: pd.DataFrame,
    table_name: str,
    column_name: str,
    *,
    allow_null: bool = False,
    invalid_value_message: str | None = None,
) -> pd.Series:
    """Valida o conteúdo numérico e retorna uma representação numérica."""

    values = dataframe[column_name]

    if not allow_null and values.isna().any():
        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' não pode conter valores nulos."
        )

    if pd.api.types.is_bool_dtype(values.dtype):
        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' não pode ser booleano."
        )

    numeric_types = (int, float, np.integer, np.floating, Decimal)

    invalid_types = values.dropna().map(
        lambda value: isinstance(value, bool) or not isinstance(value, numeric_types)
    )

    if invalid_types.any():
        raise DatasetIntegrityError(
            invalid_value_message
            or f"'{table_name}.{column_name}' deve possuir valores numéricos."
        )

    numeric = pd.to_numeric(values, errors="coerce")

    invalid_conversion = values.notna() & numeric.isna()

    if invalid_conversion.any():
        raise DatasetIntegrityError(
            invalid_value_message
            or f"'{table_name}.{column_name}' contém valores não numéricos."
        )

    non_null_values = numeric.dropna()

    if not non_null_values.empty:
        finite_values = non_null_values.to_numpy(dtype=np.float64)

        if not np.isfinite(finite_values).all():
            raise DatasetIntegrityError(
                f"'{table_name}.{column_name}' contém valores infinitos "
                "ou valores numéricos não finitos."
            )

    return numeric


def _validate_numeric_range(
    dataframe: pd.DataFrame,
    table_name: str,
    column_name: str,
    *,
    minimum: float,
    maximum: float,
    allow_null: bool = False,
) -> pd.Series:
    """Valida limites inclusivos para uma coluna numérica."""

    values = _numeric_series(
        dataframe,
        table_name,
        column_name,
        allow_null=allow_null,
    )

    non_null_values = values.dropna()

    invalid = non_null_values.lt(minimum) | non_null_values.gt(maximum)

    if invalid.any():
        observed_min = non_null_values.min()
        observed_max = non_null_values.max()

        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' deve estar entre "
            f"{minimum} e {maximum}. "
            f"Intervalo observado: {observed_min} a {observed_max}."
        )

    return values


def _validate_identifier_columns(
    tables: Mapping[str, pd.DataFrame],
) -> None:
    """Valida tipos inteiros e valores positivos dos identificadores."""

    for table_name, column_names in IDENTIFIER_COLUMNS.items():
        dataframe = tables[table_name]

        for column_name in column_names:
            values = dataframe[column_name]

            if not pd.api.types.is_integer_dtype(values.dtype):
                raise DatasetIntegrityError(
                    f"'{table_name}.{column_name}' deve possuir tipo inteiro."
                )

            if pd.api.types.is_bool_dtype(values.dtype):
                raise DatasetIntegrityError(
                    f"'{table_name}.{column_name}' não pode ser booleano."
                )

            if not values.gt(0).all():
                raise DatasetIntegrityError(
                    f"'{table_name}.{column_name}' deve possuir "
                    "valores inteiros positivos."
                )


def _normalize_datetime_column(
    dataframe: pd.DataFrame,
    table_name: str,
    column_name: str,
    *,
    allow_date: bool,
    require_midnight: bool,
) -> pd.Series:
    """Valida e normaliza uma coluna de datas ou timestamps."""

    values = dataframe[column_name]

    if values.isna().any():
        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' não pode conter valores nulos."
        )

    valid_types = (
        (date, datetime, pd.Timestamp, np.datetime64)
        if allow_date
        else (datetime, pd.Timestamp, np.datetime64)
    )

    invalid_types = values.map(lambda value: not isinstance(value, valid_types))

    if invalid_types.any():
        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' possui valores que não são "
            "datas ou timestamps válidos."
        )

    try:
        normalized = pd.to_datetime(
            values,
            errors="coerce",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise DatasetIntegrityError(
            f"Não foi possível interpretar '{table_name}.{column_name}'."
        ) from exc

    if normalized.isna().any():
        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' contém datas inválidas."
        )

    if normalized.dt.tz is not None:
        raise DatasetIntegrityError(
            f"'{table_name}.{column_name}' não pode possuir fuso horário."
        )

    if require_midnight:
        normalized_dates = normalized.dt.normalize()

        if not normalized_dates.equals(normalized):
            raise DatasetIntegrityError(
                f"'{table_name}.{column_name}' representa uma data civil "
                "e não pode conter horários."
            )

    return normalized


def _validate_temporal_integrity(
    tables: Mapping[str, pd.DataFrame],
) -> None:
    """Valida o período dos pedidos e as datas de cadastro dos clientes."""

    orders = tables["orders"]
    customers = tables["customers"]

    order_timestamps = _normalize_datetime_column(
        orders,
        "orders",
        "order_ts",
        allow_date=False,
        require_midnight=False,
    )

    outside_period = order_timestamps.lt(DATASET_START) | order_timestamps.ge(
        DATASET_END_EXCLUSIVE
    )

    if outside_period.any():
        raise DatasetIntegrityError("Existem pedidos fora do período de 2025.")

    signup_dates = _normalize_datetime_column(
        customers,
        "customers",
        "signup_date",
        allow_date=True,
        require_midnight=True,
    )

    outside_signup_period = signup_dates.lt(CUSTOMER_SIGNUP_START) | signup_dates.gt(
        CUSTOMER_SIGNUP_END
    )

    if outside_signup_period.any():
        raise DatasetIntegrityError(
            "Existem cadastros de clientes fora do período "
            "permitido entre 2022-01-01 e 2024-12-30."
        )

    customer_signup_by_id = pd.Series(
        signup_dates.to_numpy(),
        index=customers["customer_id"],
    )

    order_signup_dates = orders["customer_id"].map(customer_signup_by_id)

    if order_signup_dates.isna().any():
        raise DatasetIntegrityError(
            "Não foi possível associar todos os pedidos às datas "
            "de cadastro dos respectivos clientes."
        )

    order_dates = order_timestamps.dt.normalize()

    signup_after_order = order_signup_dates.gt(order_dates)

    if signup_after_order.any():
        raise DatasetIntegrityError(
            "Existem pedidos anteriores à data de cadastro dos clientes."
        )


def _validate_geographical_integrity(
    tables: Mapping[str, pd.DataFrame],
) -> None:
    """Verifica a consistência geográfica entre pedido e entidades relacionadas."""

    orders = tables["orders"]

    related_entities = (
        ("restaurant_id", "restaurants", "restaurant_id"),
        ("customer_id", "customers", "customer_id"),
        ("courier_id", "couriers", "courier_id"),
    )

    for order_column, table_name, primary_key in related_entities:
        entity_cities = tables[table_name].set_index(primary_key)["city"]

        related_cities = orders[order_column].map(entity_cities)

        mismatched = related_cities.ne(orders["city"])

        if mismatched.any():
            examples = orders.loc[
                mismatched,
                ["order_id", order_column, "city"],
            ].head(5)

            raise DatasetIntegrityError(
                f"A cidade do pedido não corresponde à cidade da entidade "
                f"'{table_name}'. Registros: {examples.to_dict('records')}."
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
    - Domínios categóricos.
    - Integridade numérica e ausência de infinitos.
    - Consistência temporal e geográfica.
    - Consistência entre status e duração de entrega.

    Não modifica os DataFrames recebidos.

    Datasets menores gerados pelo mesmo contrato continuam válidos
    para testes e experimentos.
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

    # -----------------------------------------------------------------------
    # Schema e chaves primárias
    # -----------------------------------------------------------------------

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

    # -----------------------------------------------------------------------
    # Chaves estrangeiras
    # -----------------------------------------------------------------------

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

    # -----------------------------------------------------------------------
    # Tipos e identificadores
    # -----------------------------------------------------------------------

    _validate_identifier_columns(tables)

    # -----------------------------------------------------------------------
    # Valores obrigatórios
    # -----------------------------------------------------------------------

    for table_name in TABLE_NAMES:
        dataframe = tables[table_name]

        for column_name in dataframe.columns:
            if (table_name, column_name) in _ALLOWED_NULL_COLUMNS:
                continue

            if dataframe[column_name].isna().any():
                raise DatasetIntegrityError(
                    f"'{table_name}.{column_name}' não pode conter valores nulos."
                )

    # -----------------------------------------------------------------------
    # Texto e domínios categóricos
    # -----------------------------------------------------------------------

    restaurants = tables["restaurants"]
    couriers = tables["couriers"]
    orders = tables["orders"]

    _validate_non_empty_text(restaurants, "restaurants", "name")

    for table_name in TABLE_NAMES:
        _validate_domain(
            tables[table_name],
            table_name,
            "city",
            VALID_CITIES,
        )

    _validate_domain(
        restaurants,
        "restaurants",
        "category",
        VALID_CATEGORIES,
    )

    _validate_domain(
        couriers,
        "couriers",
        "vehicle",
        VALID_VEHICLES,
    )

    _validate_domain(
        orders,
        "orders",
        "payment_method",
        VALID_PAYMENT_METHODS,
    )

    # -----------------------------------------------------------------------
    # Status e duração da entrega
    # -----------------------------------------------------------------------

    invalid_statuses = ~orders["status"].isin(VALID_ORDER_STATUSES)

    if invalid_statuses.any():
        examples = (
            orders.loc[invalid_statuses, "status"].drop_duplicates().head(5).tolist()
        )

        raise DatasetIntegrityError(
            f"Existem status inválidos em 'orders.status'. Exemplos: {examples}."
        )

    delivered_mask = orders["status"].eq("delivered")
    canceled_mask = orders["status"].eq("canceled")

    if orders.loc[delivered_mask, "delivery_minutes"].isna().any():
        raise DatasetIntegrityError("Existem pedidos entregues sem 'delivery_minutes'.")

    if orders.loc[canceled_mask, "delivery_minutes"].notna().any():
        raise DatasetIntegrityError(
            "Existem pedidos cancelados com 'delivery_minutes' preenchido."
        )

    delivery_values = _numeric_series(
        orders,
        "orders",
        "delivery_minutes",
        allow_null=True,
        invalid_value_message=(
            "'delivery_minutes' deve ser numérico e positivo "
            "para todos os pedidos entregues."
        ),
    )

    delivered_durations = delivery_values.loc[delivered_mask]

    if not delivered_durations.gt(MIN_DELIVERY_MINUTES).all():
        raise DatasetIntegrityError(
            "'delivery_minutes' deve ser numérico e positivo "
            "para todos os pedidos entregues."
        )

    # -----------------------------------------------------------------------
    # Integridade numérica
    # -----------------------------------------------------------------------

    _validate_numeric_range(
        restaurants,
        "restaurants",
        "avg_rating",
        minimum=MIN_AVG_RATING,
        maximum=MAX_AVG_RATING,
    )

    items_total = _validate_numeric_range(
        orders,
        "orders",
        "items_total",
        minimum=MIN_ITEMS_TOTAL,
        maximum=MAX_ITEMS_TOTAL,
    )

    _validate_numeric_range(
        orders,
        "orders",
        "delivery_fee",
        minimum=MIN_DELIVERY_FEE,
        maximum=MAX_DELIVERY_FEE,
    )

    discount = _numeric_series(
        orders,
        "orders",
        "discount",
    )

    maximum_discount = np.round(
        items_total.to_numpy(dtype=np.float64) * MAX_DISCOUNT_RATE,
        2,
    )

    discount_values = discount.to_numpy(dtype=np.float64)

    invalid_discount = (discount_values < MIN_DISCOUNT) | (
        discount_values > maximum_discount
    )

    if invalid_discount.any():
        raise DatasetIntegrityError(
            "'discount' deve ser igual ou superior a zero e não pode ultrapassar "
            "30% do valor dos itens, considerando o arredondamento para centavos "
            "do gerador."
        )

    _validate_numeric_range(
        orders,
        "orders",
        "distance_km",
        minimum=MIN_DISTANCE_KM,
        maximum=MAX_DISTANCE_KM,
    )

    _validate_numeric_range(
        orders,
        "orders",
        "prep_minutes",
        minimum=MIN_PREP_MINUTES,
        maximum=MAX_PREP_MINUTES,
    )

    # Avaliações podem ser nulas, mas os valores presentes devem ser
    # numéricos, inteiros e pertencer ao domínio de 1 a 5.
    ratings = _numeric_series(
        orders,
        "orders",
        "customer_rating",
        allow_null=True,
    )

    non_null_ratings = ratings.dropna()

    invalid_ratings = (
        non_null_ratings.lt(MIN_CUSTOMER_RATING)
        | non_null_ratings.gt(MAX_CUSTOMER_RATING)
        | non_null_ratings.mod(1).ne(0)
    )

    if invalid_ratings.any():
        raise DatasetIntegrityError(
            "'customer_rating' deve conter notas inteiras entre 1 e 5."
        )

    if orders.loc[canceled_mask, "customer_rating"].notna().any():
        raise DatasetIntegrityError(
            "Pedidos cancelados não podem possuir 'customer_rating'."
        )

    # -----------------------------------------------------------------------
    # Variável meteorológica
    # -----------------------------------------------------------------------

    raining = orders["is_raining"]

    if not pd.api.types.is_bool_dtype(raining.dtype):
        valid_booleans = raining.dropna().map(
            lambda value: isinstance(value, (bool, np.bool_))
        )

        if not valid_booleans.all() or raining.isna().any():
            raise DatasetIntegrityError(
                "'is_raining' deve conter somente valores booleanos."
            )

    # -----------------------------------------------------------------------
    # Integridade temporal e geográfica
    # -----------------------------------------------------------------------

    _validate_temporal_integrity(tables)
    _validate_geographical_integrity(tables)


# ---------------------------------------------------------------------------
# Serialização canônica e fingerprints
# ---------------------------------------------------------------------------


def _canonical_scalar(value: Any) -> list[Any]:
    """Converte um valor escalar em representação JSON tipada e estável.

    Esta implementação corresponde ao algoritmo histórico
    sha256-canonical-v1. Deve permanecer estável para reproduzir
    fingerprints anteriormente registrados.
    """

    if value is None or value is pd.NA or value is pd.NaT:
        return ["null"]

    if isinstance(value, np.generic):
        value = value.item()

    if value is None:
        return ["null"]

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return ["null"]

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


def _canonical_logical_date(value: Any) -> list[Any]:
    """Serializa uma data civil sem depender de sua representação física."""

    if value is None or value is pd.NA or value is pd.NaT:
        return ["null"]

    if isinstance(value, np.generic):
        value = value.item()

    if value is None or value is pd.NaT:
        return ["null"]

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return ["null"]

        if value.tzinfo is not None and value.utcoffset() is not None:
            raise DatasetIntegrityError(
                "A coluna lógica DATE não pode possuir informação de fuso horário."
            )

        if value.time() != datetime.min.time():
            raise DatasetIntegrityError(
                "A coluna lógica DATE contém um horário diferente de meia-noite."
            )

        return ["date", value.date().isoformat()]

    if isinstance(value, datetime):
        if value.tzinfo is not None and value.utcoffset() is not None:
            raise DatasetIntegrityError(
                "A coluna lógica DATE não pode possuir informação de fuso horário."
            )

        if value.time() != datetime.min.time():
            raise DatasetIntegrityError(
                "A coluna lógica DATE contém um horário diferente de meia-noite."
            )

        return ["date", value.date().isoformat()]

    if isinstance(value, date):
        return ["date", value.isoformat()]

    raise DatasetIntegrityError(
        f"A coluna lógica DATE contém um tipo incompatível: {type(value).__name__}."
    )


def _canonical_logical_scalar(
    table_name: str,
    column_name: str,
    value: Any,
) -> list[Any]:
    """Aplica a representação canônica definida para o tipo lógico da coluna."""

    if column_name in _LOGICAL_DATE_COLUMNS.get(table_name, frozenset()):
        return _canonical_logical_date(value)

    return _canonical_scalar(value)


def _calculate_table_fingerprint(
    table_name: str,
    dataframe: pd.DataFrame,
    *,
    algorithm: str = FINGERPRINT_ALGORITHM,
) -> str:
    """Calcula o SHA-256 de uma tabela em ordem determinística."""

    primary_key = PRIMARY_KEYS[table_name]

    sorted_dataframe = dataframe.sort_values(
        primary_key,
        kind="stable",
    )

    canonical_columns = tuple(sorted(dataframe.columns))

    digest = hashlib.sha256()

    header = {
        "fingerprint_algorithm": algorithm,
        "table": table_name,
        "columns": canonical_columns,
        "primary_key": primary_key,
        "row_count": len(sorted_dataframe),
    }

    if algorithm == FINGERPRINT_ALGORITHM:
        header["logical_columns"] = {
            column_name: "date"
            for column_name in sorted(
                _LOGICAL_DATE_COLUMNS.get(table_name, frozenset())
            )
        }

    digest.update(_canonical_json_bytes(header))
    digest.update(b"\n")

    selected = sorted_dataframe.loc[:, canonical_columns]

    for row in selected.itertuples(index=False, name=None):
        if algorithm == LEGACY_FINGERPRINT_ALGORITHM:
            canonical_row = [_canonical_scalar(value) for value in row]
        else:
            canonical_row = [
                _canonical_logical_scalar(
                    table_name,
                    column_name,
                    value,
                )
                for column_name, value in zip(canonical_columns, row, strict=True)
            ]

        digest.update(_canonical_json_bytes(canonical_row))
        digest.update(b"\n")

    return digest.hexdigest()


def calculate_dataset_fingerprint(
    tables: Mapping[str, pd.DataFrame],
    *,
    algorithm: str = FINGERPRINT_ALGORITHM,
    dataset_version: str = DATASET_VERSION,
) -> DatasetFingerprint:
    """Calcula fingerprints SHA-256 por tabela e para o dataset inteiro.

    A função valida o contrato antes de calcular os hashes.

    A identidade é determinada pelo conteúdo lógico das tabelas e pela
    versão declarada do dataset, não pelo caminho ou pelas propriedades
    físicas do arquivo DuckDB.

    Args:
        tables: Mapeamento das quatro tabelas do dataset.
        algorithm: Algoritmo de fingerprint. Padrão sha256-canonical-v2.
        dataset_version: Identidade lógica do dataset, v1 ou v2.
            O padrão v1 preserva os resultados históricos.

    Returns:
        DatasetFingerprint com hash global e hashes individuais.

    Raises:
        ValueError: Se algoritmo ou versão não forem suportados.
        DatasetValidationError: Se a estrutura ou conteúdo forem inválidos.
    """

    if algorithm not in SUPPORTED_FINGERPRINT_ALGORITHMS:
        allowed = ", ".join(SUPPORTED_FINGERPRINT_ALGORITHMS)

        raise ValueError(
            f"Algoritmo de fingerprint não suportado: {algorithm!r}. "
            f"Valores permitidos: {allowed}."
        )

    normalized_version = _normalize_dataset_version(dataset_version)

    validate_delivery_tables(tables)

    table_fingerprints = {
        table_name: _calculate_table_fingerprint(
            table_name,
            tables[table_name],
            algorithm=algorithm,
        )
        for table_name in TABLE_NAMES
    }

    global_fingerprint = _calculate_global_fingerprint(
        table_fingerprints,
        algorithm,
        dataset_version=normalized_version,
    )

    return DatasetFingerprint(
        sha256=global_fingerprint,
        table_sha256=table_fingerprints,
    )


# ---------------------------------------------------------------------------
# Carregamento e validação dos manifestos
# ---------------------------------------------------------------------------


def _reject_duplicate_manifest_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    """Rejeita chaves JSON duplicadas em manifestos."""

    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Chave JSON duplicada: {key!r}.")

        result[key] = value

    return result


def _reject_manifest_constant(value: str) -> Any:
    """Rejeita valores NaN e Infinity não permitidos em JSON estrito."""

    raise ValueError(f"Constante JSON não permitida: {value}.")


def _load_manifest(path: Path) -> dict[str, Any]:
    """Carrega um manifesto e valida sua estrutura JSON básica."""

    if not path.is_file():
        raise FileNotFoundError(f"Manifesto do dataset não encontrado: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            manifest = json.load(
                file,
                parse_constant=_reject_manifest_constant,
                object_pairs_hook=_reject_duplicate_manifest_keys,
            )

    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise DatasetIntegrityError(
            f"Não foi possível interpretar o manifesto do dataset: {path}."
        ) from exc

    if not isinstance(manifest, dict):
        raise DatasetIntegrityError(
            "O manifesto do dataset precisa ser um objeto JSON."
        )

    return manifest


def _require_manifest_mapping(
    manifest: Mapping[str, Any],
    field_name: str,
) -> Mapping[str, Any]:
    """Obtém uma seção obrigatória do manifesto."""

    value = manifest.get(field_name)

    if not isinstance(value, Mapping):
        raise DatasetIntegrityError(
            f"A seção '{field_name}' do manifesto deve ser um objeto."
        )

    return value


def _manifest_database_path(
    manifest_path: Path,
    storage_path: str,
) -> Path:
    """Resolve o caminho registrado no manifesto.

    Os caminhos relativos são interpretados a partir da raiz do repositório,
    considerando o padrão de armazenamento em <raiz>/data/.
    """

    if not isinstance(storage_path, str) or not storage_path.strip():
        raise DatasetIntegrityError(
            "O manifesto precisa declarar um caminho de armazenamento válido."
        )

    declared_path = Path(storage_path).expanduser()

    if declared_path.is_absolute():
        return declared_path.resolve()

    repository_root = manifest_path.resolve().parent.parent
    return (repository_root / declared_path).resolve()


def _validate_manifest_storage(
    storage: Mapping[str, Any],
    manifest_path: Path,
    database_path: Path,
) -> None:
    """Confere formato e caminho físico declarado pelo manifesto."""

    if storage.get("format") != "DuckDB":
        raise DatasetIntegrityError(
            "O formato de armazenamento do manifesto deve ser DuckDB."
        )

    declared_path = _manifest_database_path(
        manifest_path,
        storage.get("path"),
    )

    if declared_path != database_path.resolve():
        raise DatasetIntegrityError(
            "O caminho do DuckDB não corresponde ao caminho registrado no manifesto."
        )


def _validate_manifest_identity(
    manifest: Mapping[str, Any],
    *,
    dataset_version: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    """Valida identidade, versão de estrutura e origem do manifesto."""

    expected_schema_version = MANIFEST_SCHEMA_VERSION_BY_DATASET[dataset_version]

    manifest_schema_version = manifest.get("manifest_schema_version")

    if (
        isinstance(manifest_schema_version, bool)
        or not isinstance(manifest_schema_version, int)
        or manifest_schema_version != expected_schema_version
    ):
        raise DatasetIntegrityError(
            "A versão da estrutura do manifesto não corresponde "
            f"ao dataset {dataset_version}."
        )

    dataset = _require_manifest_mapping(manifest, "dataset")
    generation = _require_manifest_mapping(manifest, "generation")
    storage = _require_manifest_mapping(manifest, "storage")

    if dataset.get("name") != DATASET_NAME:
        raise DatasetIntegrityError("O nome do dataset no manifesto é incompatível.")

    if dataset.get("version") != dataset_version:
        raise DatasetIntegrityError(
            "A versão do dataset no manifesto não corresponde à versão solicitada."
        )

    if dataset.get("period") != DATASET_PERIOD:
        raise DatasetIntegrityError("O período do dataset no manifesto é incompatível.")

    if generation.get("module") != "ai_analyst.data.generate":
        raise DatasetIntegrityError(
            "O módulo gerador registrado no manifesto é incompatível."
        )

    expected_function = GENERATOR_FUNCTION_BY_DATASET[dataset_version]

    if generation.get("function") != expected_function:
        raise DatasetIntegrityError(
            "A função geradora registrada no manifesto é incompatível."
        )

    if generation.get("source_file") != "src/ai_analyst/data/generate.py":
        raise DatasetIntegrityError(
            "O arquivo gerador registrado no manifesto é incompatível."
        )

    if dataset_version == DATASET_V2_VERSION:
        if dataset.get("generator_version") != GENERATOR_VERSION_V2:
            raise DatasetIntegrityError(
                "A versão do gerador declarada no manifesto v2 é incompatível."
            )

        if generation.get("generator_version") != GENERATOR_VERSION_V2:
            raise DatasetIntegrityError(
                "A versão do gerador na seção generation é incompatível."
            )

    return dataset, generation, storage


def _validate_manifest_generation_parameters(
    generation: Mapping[str, Any],
    row_counts: Mapping[str, int],
) -> None:
    """Valida os parâmetros de geração registrados no manifesto."""

    parameters = generation.get("parameters")

    if not isinstance(parameters, Mapping):
        raise DatasetIntegrityError(
            "A seção 'generation.parameters' deve ser um objeto."
        )

    seed = parameters.get("seed")
    n_orders = parameters.get("n_orders")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise DatasetIntegrityError(
            "A seed registrada no manifesto precisa ser um inteiro não negativo."
        )

    if isinstance(n_orders, bool) or not isinstance(n_orders, int) or n_orders <= 0:
        raise DatasetIntegrityError(
            "A quantidade de pedidos registrada no manifesto é inválida."
        )

    if n_orders != row_counts.get("orders"):
        raise DatasetIntegrityError(
            "A quantidade de pedidos do manifesto não corresponde "
            "à contagem efetiva da tabela orders."
        )


def _validate_manifest_counts(
    manifest: Mapping[str, Any],
    tables: Mapping[str, pd.DataFrame],
) -> dict[str, int]:
    """Confere as contagens de linhas e de status contra as tabelas."""

    manifest_counts = _require_manifest_mapping(manifest, "row_counts")

    actual_counts = {table_name: len(tables[table_name]) for table_name in TABLE_NAMES}

    normalized_manifest_counts: dict[str, int] = {}

    for table_name, count in manifest_counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise DatasetIntegrityError(
                f"A contagem registrada para '{table_name}' é inválida."
            )

        normalized_manifest_counts[table_name] = count

    if normalized_manifest_counts != actual_counts:
        raise DatasetIntegrityError(
            "As contagens de registros do DuckDB não correspondem "
            "às contagens registradas no manifesto."
        )

    if set(normalized_manifest_counts) != set(TABLE_NAMES):
        raise DatasetIntegrityError(
            "O manifesto não contém as contagens das quatro tabelas."
        )

    manifest_status_counts = _require_manifest_mapping(
        manifest,
        "order_status_counts",
    )

    actual_status_counts = {
        str(status): int(count)
        for status, count in (
            tables["orders"]["status"].value_counts().sort_index().items()
        )
    }

    normalized_status_counts: dict[str, int] = {}

    for status, count in manifest_status_counts.items():
        if (
            not isinstance(status, str)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            raise DatasetIntegrityError(
                "A distribuição de status registrada no manifesto é inválida."
            )

        normalized_status_counts[status] = count

    if normalized_status_counts != actual_status_counts:
        raise DatasetIntegrityError(
            "A distribuição de status do DuckDB não corresponde "
            "à distribuição registrada no manifesto."
        )

    return normalized_manifest_counts


def _validate_manifest_fingerprints(
    manifest: Mapping[str, Any],
    calculated_fingerprint: DatasetFingerprint,
    *,
    dataset_version: str,
) -> str:
    """Confere algoritmo, fingerprints individuais e hash global."""

    fingerprints = _require_manifest_mapping(manifest, "fingerprints")

    algorithm = fingerprints.get("algorithm")

    if algorithm not in SUPPORTED_FINGERPRINT_ALGORITHMS:
        raise DatasetIntegrityError(
            "O algoritmo de fingerprint registrado no manifesto não é suportado."
        )

    # O fingerprint recebido precisa ter sido calculado com o algoritmo
    # declarado no manifesto. Esta comparação é feita pelo chamador.
    global_hash = fingerprints.get("global_sha256")

    try:
        _validate_sha256(global_hash, "fingerprints.global_sha256")
    except ValueError as exc:
        raise DatasetIntegrityError(
            "O manifesto contém um fingerprint global inválido."
        ) from exc

    manifest_table_hashes = fingerprints.get("tables")

    if not isinstance(manifest_table_hashes, Mapping):
        raise DatasetIntegrityError("A seção 'fingerprints.tables' deve ser um objeto.")

    if set(manifest_table_hashes) != set(TABLE_NAMES):
        raise DatasetIntegrityError(
            "O manifesto precisa conter fingerprints das quatro tabelas."
        )

    normalized_table_hashes: dict[str, str] = {}

    for table_name, value in manifest_table_hashes.items():
        try:
            normalized_table_hashes[table_name] = _validate_sha256(
                value,
                f"fingerprints.tables.{table_name}",
            )
        except ValueError as exc:
            raise DatasetIntegrityError(
                f"O fingerprint da tabela '{table_name}' é inválido."
            ) from exc

    if dict(calculated_fingerprint.table_sha256) != normalized_table_hashes:
        raise DatasetIntegrityError(
            "Os fingerprints individuais do DuckDB não correspondem "
            "aos fingerprints registrados no manifesto."
        )

    expected_global = _calculate_global_fingerprint(
        normalized_table_hashes,
        algorithm,
        dataset_version=dataset_version,
    )

    if global_hash != expected_global:
        raise DatasetIntegrityError(
            "O fingerprint global registrado no manifesto não corresponde "
            "aos fingerprints individuais."
        )

    if calculated_fingerprint.sha256 != global_hash:
        raise DatasetIntegrityError(
            "O fingerprint global calculado a partir do DuckDB não "
            "corresponde ao manifesto."
        )

    return algorithm


def _verify_manifest(
    manifest_path: Path,
    database_path: Path,
    tables: Mapping[str, pd.DataFrame],
    *,
    dataset_version: str,
) -> tuple[str, str | None, dict[str, int]]:
    """Valida completamente o manifesto contra o DuckDB carregado.

    Returns:
        Tupla com algoritmo, versão do gerador e contagens efetivas.
    """

    manifest = _load_manifest(manifest_path)

    dataset, generation, storage = _validate_manifest_identity(
        manifest,
        dataset_version=dataset_version,
    )

    _validate_manifest_storage(
        storage,
        manifest_path,
        database_path,
    )

    row_counts = _validate_manifest_counts(
        manifest,
        tables,
    )

    _validate_manifest_generation_parameters(
        generation,
        row_counts,
    )

    fingerprints = _require_manifest_mapping(manifest, "fingerprints")
    algorithm = fingerprints.get("algorithm")

    if algorithm not in SUPPORTED_FINGERPRINT_ALGORITHMS:
        raise DatasetIntegrityError(
            "O algoritmo de fingerprint registrado no manifesto não é suportado."
        )

    calculated_fingerprint = calculate_dataset_fingerprint(
        tables,
        algorithm=algorithm,
        dataset_version=dataset_version,
    )

    validated_algorithm = _validate_manifest_fingerprints(
        manifest,
        calculated_fingerprint,
        dataset_version=dataset_version,
    )

    generator_version = generation.get(
        "generator_version",
        dataset.get("generator_version"),
    )

    if generator_version is not None:
        if not isinstance(generator_version, str) or not generator_version.strip():
            raise DatasetIntegrityError("A versão do gerador no manifesto é inválida.")

        generator_version = generator_version.strip()

    return validated_algorithm, generator_version, row_counts


# ---------------------------------------------------------------------------
# Carregamento somente leitura
# ---------------------------------------------------------------------------


def load_delivery_dataset(
    path: str | Path | None = None,
    *,
    version: str = DATASET_V1_VERSION,
    manifest_path: str | Path | None = None,
) -> DeliveryDataset:
    """Carrega e valida um Synthetic Delivery Dataset existente.

    A v1 permanece como versão padrão para compatibilidade.

    Exemplos:
        load_delivery_dataset()
            Carrega a v1 e confere seu manifesto padrão.

        load_delivery_dataset(version="v2")
            Carrega a v2 e confere seu manifesto padrão.

        load_delivery_dataset(
            path="data/custom_delivery.duckdb",
        )
            Carrega um banco personalizado sob o contrato v1,
            sem exigir manifesto.

        load_delivery_dataset(
            path="data/custom_delivery_v2.duckdb",
            version="v2",
            manifest_path="data/custom_manifest_v2.json",
        )
            Carrega a v2 personalizada e valida seu manifesto.

    Args:
        path: Caminho do arquivo DuckDB. Se None, seleciona o caminho
            padrão correspondente à versão.
        version: Identidade lógica do dataset: v1 ou v2.
        manifest_path: Caminho opcional do manifesto. Quando informado,
            a validação do manifesto é obrigatória.

    Returns:
        DeliveryDataset contendo cópias independentes das tabelas e
        metadados de rastreabilidade.

    Raises:
        FileNotFoundError: Se o banco ou manifesto exigido não existir.
        DatasetValidationError: Se o schema ou os dados forem incompatíveis.
        DatasetIntegrityError: Se o manifesto divergir do banco.
        ValueError: Se a versão solicitada não for suportada.
        duckdb.Error: Se ocorrer uma falha de leitura do banco.
    """

    normalized_version = _normalize_dataset_version(version)

    if path is not None and not isinstance(path, (str, Path)):
        raise TypeError("'path' deve ser string, pathlib.Path ou None.")

    if isinstance(path, str) and not path.strip():
        raise ValueError("'path' não pode estar vazio.")

    if manifest_path is not None and not isinstance(
        manifest_path,
        (str, Path),
    ):
        raise TypeError("'manifest_path' deve ser string, pathlib.Path ou None.")

    if isinstance(manifest_path, str) and not manifest_path.strip():
        raise ValueError("'manifest_path' não pode estar vazio.")

    selected_path = (
        _default_database_path(normalized_version) if path is None else Path(path)
    )

    database_path = Path(selected_path).expanduser().resolve()

    if not database_path.is_file():
        raise FileNotFoundError(f"Banco de dados não encontrado: {database_path}")

    default_path = _default_database_path(normalized_version).expanduser().resolve()

    # A v2 sempre exige manifesto. A v1 exige manifesto quando o caminho
    # padrão é utilizado. Bancos personalizados da v1 continuam disponíveis
    # para fixtures e experimentos controlados sem exigir manifesto.
    should_verify_manifest = (
        normalized_version == DATASET_V2_VERSION
        or database_path == default_path
        or manifest_path is not None
    )

    selected_manifest_path: Path | None = None

    if should_verify_manifest:
        selected_manifest_path = (
            _default_manifest_path(normalized_version)
            if manifest_path is None
            else Path(manifest_path)
        )

        selected_manifest_path = selected_manifest_path.expanduser().resolve()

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

    if selected_manifest_path is not None:
        algorithm, generator_version, row_counts = _verify_manifest(
            selected_manifest_path,
            database_path,
            tables,
            dataset_version=normalized_version,
        )

        fingerprint = calculate_dataset_fingerprint(
            tables,
            algorithm=algorithm,
            dataset_version=normalized_version,
        )

        name = DATASET_NAME
        period = DATASET_PERIOD

    else:
        # Compatibilidade com datasets personalizados v1 utilizados em
        # testes e experimentos sem manifesto próprio.
        algorithm = FINGERPRINT_ALGORITHM

        fingerprint = calculate_dataset_fingerprint(
            tables,
            algorithm=algorithm,
            dataset_version=normalized_version,
        )

        generator_version = (
            GENERATOR_VERSION_V2 if normalized_version == DATASET_V2_VERSION else None
        )

        row_counts = {
            table_name: len(dataframe) for table_name, dataframe in tables.items()
        }

        name = DATASET_NAME
        period = DATASET_PERIOD

    metadata = DatasetMetadata(
        name=name,
        version=normalized_version,
        period=period,
        source_path=str(database_path),
        fingerprint=fingerprint.sha256,
        fingerprint_algorithm=algorithm,
        table_fingerprints=fingerprint.table_sha256,
        row_counts=row_counts,
        generator_version=generator_version,
    )

    return DeliveryDataset(
        _tables=tables,
        metadata=metadata,
    )


__all__ = [
    "DATASET_NAME",
    "DATASET_PERIOD",
    "DATASET_VERSION",
    "DATASET_V1_VERSION",
    "DATASET_V2_VERSION",
    "SUPPORTED_DATASET_VERSIONS",
    "FINGERPRINT_ALGORITHM",
    "LEGACY_FINGERPRINT_ALGORITHM",
    "SUPPORTED_FINGERPRINT_ALGORITHMS",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_MANIFEST_V2_PATH",
    "MANIFEST_SCHEMA_VERSION_BY_DATASET",
    "GENERATOR_FUNCTION_BY_DATASET",
    "FOREIGN_KEYS",
    "IDENTIFIER_COLUMNS",
    "PRIMARY_KEYS",
    "TABLE_NAMES",
    "VALID_CITIES",
    "VALID_CATEGORIES",
    "VALID_VEHICLES",
    "VALID_PAYMENT_METHODS",
    "DatasetFingerprint",
    "DatasetIntegrityError",
    "DatasetMetadata",
    "DatasetValidationError",
    "DeliveryDataset",
    "calculate_dataset_fingerprint",
    "load_delivery_dataset",
    "validate_delivery_tables",
]
