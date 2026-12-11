"""Cria o manifesto de rastreabilidade do Synthetic Delivery Dataset v2.

O script:
- Abre exclusivamente o DuckDB v2 em modo somente leitura.
- Valida as quatro tabelas e seus relacionamentos.
- Reproduz a geração com os parâmetros declarados.
- Confere os fingerprints da geração reproduzida com o banco persistido.
- Calcula fingerprints canônicos individuais.
- Calcula um fingerprint global identificado como v2.
- Registra origem, parâmetros de geração e contagens.
- Publica o manifesto atomicamente, sem sobrescrita não autorizada.

Execução na raiz do repositório:
    python scripts/create_dataset_manifest_v2.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from ai_analyst.data.db import (
    DEFAULT_DB_PATH,
    DEFAULT_DB_V2_PATH,
    connect_readonly,
)
from ai_analyst.data.generate import (
    GENERATOR_VERSION_V2,
    V2_TARGET_CANCELLATION_RATE,
    generate_tables_v2,
)
from ai_analyst.ml.datasets import (
    FINGERPRINT_ALGORITHM,
    PRIMARY_KEYS,
    TABLE_NAMES,
    calculate_dataset_fingerprint,
    validate_delivery_tables,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "dataset_manifest_v2.json"

DATASET_NAME = "Synthetic Delivery Dataset"
DATASET_VERSION = "v2"
DATASET_PERIOD = "2025"

MANIFEST_SCHEMA_VERSION = 2

DEFAULT_SEED = 42
DEFAULT_ORDER_COUNT = 60_000

EXPECTED_GENERATOR_MODULE = "ai_analyst.data.generate"
EXPECTED_GENERATOR_FUNCTION = "generate_tables_v2"
EXPECTED_GENERATOR_SOURCE = "src/ai_analyst/data/generate.py"

LOGICAL_DATE_COLUMNS = {
    "customers.signup_date": "date",
}


def _validate_parameters(seed: int, n_orders: int) -> None:
    """Valida os parâmetros de geração registrados no manifesto."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("'seed' deve ser um inteiro não negativo.")

    if isinstance(n_orders, bool) or not isinstance(n_orders, int) or n_orders <= 0:
        raise ValueError("'n_orders' deve ser um inteiro positivo.")


def _canonical_json_bytes(value: Any) -> bytes:
    """Serializa objetos em JSON canônico compatível com datasets.py."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _calculate_global_fingerprint(
    table_fingerprints: dict[str, str],
) -> str:
    """Calcula a identidade global do dataset v2."""

    global_digest = hashlib.sha256()

    global_header = {
        "dataset_name": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "period": DATASET_PERIOD,
        "fingerprint_algorithm": FINGERPRINT_ALGORITHM,
        "tables": TABLE_NAMES,
        "logical_columns": LOGICAL_DATE_COLUMNS,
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


def _load_tables(database_path: Path) -> dict[str, Any]:
    """Carrega as quatro tabelas por meio de uma conexão somente leitura."""

    if not database_path.is_file():
        raise FileNotFoundError(f"Banco DuckDB v2 não encontrado: {database_path}")

    connection = connect_readonly(database_path)

    try:
        available_tables = {
            row[0] for row in connection.execute("SHOW TABLES").fetchall()
        }

        expected_tables = set(TABLE_NAMES)

        missing_tables = expected_tables - available_tables
        unexpected_tables = available_tables - expected_tables

        if missing_tables or unexpected_tables:
            raise ValueError(
                "O banco v2 possui estrutura de tabelas incompatível. "
                f"Ausentes: {sorted(missing_tables)}. "
                f"Inesperadas: {sorted(unexpected_tables)}."
            )

        tables = {}

        for table_name in TABLE_NAMES:
            primary_key = PRIMARY_KEYS[table_name]

            query = f'SELECT * FROM "{table_name}" ORDER BY "{primary_key}"'

            tables[table_name] = connection.execute(query).fetchdf()

    finally:
        connection.close()

    validate_delivery_tables(tables)

    return tables


def _verify_generation_parameters(
    observed_fingerprints: dict[str, str],
    *,
    seed: int,
    n_orders: int,
) -> None:
    """Comprova que o banco corresponde à seed e ao volume declarados.

    A geração é reproduzida independentemente. Nenhum rótulo observado
    no banco persistido é usado para ajustar os parâmetros.

    Os fingerprints são comparados tabela a tabela, assegurando que
    dimensões e fatos correspondam à mesma execução determinística.
    """

    expected_tables = generate_tables_v2(
        seed=seed,
        n_orders=n_orders,
    )

    expected_fingerprint = calculate_dataset_fingerprint(
        expected_tables,
        algorithm=FINGERPRINT_ALGORITHM,
    )

    expected_hashes = dict(expected_fingerprint.table_sha256)

    if observed_fingerprints != expected_hashes:
        mismatched_tables = sorted(
            table_name
            for table_name in TABLE_NAMES
            if observed_fingerprints.get(table_name) != expected_hashes.get(table_name)
        )

        raise ValueError(
            "O banco DuckDB não corresponde aos parâmetros de geração "
            f"declarados (seed={seed}, n_orders={n_orders}). "
            f"Tabelas divergentes: {mismatched_tables}."
        )


def _storage_path(database_path: Path) -> str:
    """Retorna caminho relativo ao repositório quando possível."""

    try:
        return database_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(database_path)


def create_v2_manifest(
    database_path: str | Path = DEFAULT_DB_V2_PATH,
    *,
    seed: int = DEFAULT_SEED,
    n_orders: int = DEFAULT_ORDER_COUNT,
) -> dict[str, Any]:
    """Constrói o manifesto v2 a partir do banco persistido."""

    _validate_parameters(seed, n_orders)

    if not isinstance(database_path, (str, Path)):
        raise TypeError("'database_path' deve ser string ou pathlib.Path.")

    resolved_path = Path(database_path).expanduser().resolve()
    legacy_path = DEFAULT_DB_PATH.expanduser().resolve()

    if resolved_path == legacy_path:
        raise ValueError(
            "O manifesto v2 não pode ser construído a partir do banco histórico v1."
        )

    tables = _load_tables(resolved_path)

    actual_order_count = len(tables["orders"])

    if actual_order_count != n_orders:
        raise ValueError(
            "A quantidade de pedidos do banco não corresponde aos "
            f"parâmetros informados. Esperado: {n_orders}; "
            f"observado: {actual_order_count}."
        )

    dataset_fingerprint = calculate_dataset_fingerprint(
        tables,
        algorithm=FINGERPRINT_ALGORITHM,
    )

    table_hashes = dict(dataset_fingerprint.table_sha256)

    _verify_generation_parameters(
        table_hashes,
        seed=seed,
        n_orders=n_orders,
    )

    global_fingerprint = _calculate_global_fingerprint(table_hashes)

    row_counts = {table_name: len(tables[table_name]) for table_name in TABLE_NAMES}

    order_status_counts = {
        str(status): int(count)
        for status, count in (
            tables["orders"]["status"].value_counts().sort_index().items()
        )
    }

    return {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset": {
            "name": DATASET_NAME,
            "version": DATASET_VERSION,
            "period": DATASET_PERIOD,
            "generator_version": GENERATOR_VERSION_V2,
            "description": (
                "Dataset sintético de pedidos, clientes, restaurantes e "
                "entregadores para experimentos de Machine Learning. "
                "A versão v2 utiliza um mecanismo probabilístico de "
                "cancelamento com fatores observáveis em ORDER_CREATED "
                "e componentes operacionais latentes."
            ),
        },
        "generation": {
            "module": EXPECTED_GENERATOR_MODULE,
            "function": EXPECTED_GENERATOR_FUNCTION,
            "source_file": EXPECTED_GENERATOR_SOURCE,
            "generator_version": GENERATOR_VERSION_V2,
            "parameters": {
                "seed": seed,
                "n_orders": n_orders,
                "target_expected_cancellation_rate": (V2_TARGET_CANCELLATION_RATE),
            },
            "cancellation_mechanism": (
                "calibrated_logistic_with_observable_and_latent_components"
            ),
        },
        "storage": {
            "format": "DuckDB",
            "path": _storage_path(resolved_path),
        },
        "row_counts": row_counts,
        "order_status_counts": order_status_counts,
        "fingerprints": {
            "algorithm": FINGERPRINT_ALGORITHM,
            "global_sha256": global_fingerprint,
            "tables": table_hashes,
        },
    }


def write_v2_manifest(
    manifest: dict[str, Any],
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    *,
    overwrite: bool = False,
) -> Path:
    """Publica o manifesto atomicamente, sem sobrescrita implícita."""

    if not isinstance(manifest, dict):
        raise TypeError("'manifest' deve ser um dicionário.")

    if not isinstance(manifest_path, (str, Path)):
        raise TypeError("'manifest_path' deve ser string ou pathlib.Path.")

    if not isinstance(overwrite, bool):
        raise TypeError("'overwrite' deve ser booleano.")

    destination = Path(manifest_path).expanduser().resolve()

    legacy_manifest = (PROJECT_ROOT / "data" / "dataset_manifest.json").resolve()

    legacy_database = DEFAULT_DB_PATH.expanduser().resolve()
    v2_database = DEFAULT_DB_V2_PATH.expanduser().resolve()

    if destination in {
        legacy_manifest,
        legacy_database,
        v2_database,
    }:
        raise ValueError(
            "O caminho de saída do manifesto não pode coincidir "
            "com o manifesto v1 ou com um arquivo DuckDB."
        )

    storage = manifest.get("storage")

    if isinstance(storage, dict) and isinstance(storage.get("path"), str):
        database_reference = Path(storage["path"])

        if not database_reference.is_absolute():
            database_reference = PROJECT_ROOT / database_reference

        if destination == database_reference.resolve():
            raise ValueError(
                "O manifesto não pode sobrescrever o banco de dados "
                "declarado em seus metadados."
            )

    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"O manifesto já existe: {destination}. "
            "Utilize overwrite=True somente quando desejar substituí-lo."
        )

    content = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    temporary_path = destination.with_name(f".{destination.stem}.{uuid4().hex}.tmp")

    try:
        with temporary_path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())

        if overwrite:
            os.replace(temporary_path, destination)
        else:
            try:
                os.link(temporary_path, destination)

            except FileExistsError as exc:
                raise FileExistsError(
                    f"O manifesto já existe: {destination}. "
                    "Nenhum arquivo existente foi sobrescrito."
                ) from exc

            temporary_path.unlink()

    finally:
        temporary_path.unlink(missing_ok=True)

    return destination


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gera o manifesto do Synthetic Delivery Dataset v2."
    )

    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_DB_V2_PATH,
        help="Caminho do DuckDB v2.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Caminho de saída do manifesto.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Seed utilizada na geração.",
    )
    parser.add_argument(
        "--n-orders",
        type=int,
        default=DEFAULT_ORDER_COUNT,
        help="Quantidade de pedidos gerados.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Autoriza sobrescrever o manifesto v2 existente.",
    )

    arguments = parser.parse_args()

    manifest = create_v2_manifest(
        arguments.database,
        seed=arguments.seed,
        n_orders=arguments.n_orders,
    )

    output_path = write_v2_manifest(
        manifest,
        arguments.manifest,
        overwrite=arguments.overwrite,
    )

    print("Manifesto v2 criado e verificado com sucesso.")
    print(f"Arquivo: {output_path}")
    print(f"Versão do dataset: {manifest['dataset']['version']}")
    print(f"Fingerprint global: {manifest['fingerprints']['global_sha256']}")
    print(f"Contagens: {manifest['row_counts']}")
    print(f"Status: {manifest['order_status_counts']}")
    print(f"Parâmetros reproduzidos: {manifest['generation']['parameters']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
