"""Criação dos bancos DuckDB e conexão SOMENTE LEITURA para o agente.

Segurança:
- Conexão read-only.
- Sem acesso a arquivos ou recursos externos.
- Configuração bloqueada após inicialização.
- Limite de memória gerenciada pelo DuckDB.
- Limite de armazenamento temporário.
- Limite de threads.
- Tempo máximo de execução por consulta.

Versionamento:
- build_database(): construtor histórico da v1.
- build_database_v2(): construtor independente da v2.
- A construção da v2 nunca pode utilizar o caminho padrão da v1.
- A publicação da v2 é atômica e não sobrescreve arquivos existentes
  sem autorização explícita.
"""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import duckdb

from .generate import generate_tables, generate_tables_v2

DEFAULT_DB_PATH = Path("data") / "delivery.duckdb"
DEFAULT_DB_V2_PATH = Path("data") / "delivery_v2.duckdb"


# ==========================================================
# LIMITES DE RECURSOS DO DUCKDB
# ==========================================================

DUCKDB_MEMORY_LIMIT = "1GB"

DUCKDB_MAX_TEMP_DIRECTORY_SIZE = "1GB"

DUCKDB_THREADS = 4

DUCKDB_MAX_EXECUTION_TIME_MS = 30_000


# ==========================================================
# VERSÃO DO BANCO
# ==========================================================


def get_database_version(
    path: str | Path = DEFAULT_DB_PATH,
) -> str:
    """Gera uma versão baseada nas propriedades do arquivo do banco."""

    db_path = Path(path)

    if not db_path.exists():
        raise FileNotFoundError(f"Banco de dados não encontrado: {db_path}")

    stats = db_path.stat()

    return f"{stats.st_mtime_ns}-{stats.st_size}"


# ==========================================================
# CONSTRUÇÃO HISTÓRICA DO BANCO V1
# ==========================================================


def build_database(
    path: str | Path = DEFAULT_DB_PATH,
    seed: int = 42,
    n_orders: int = 60_000,
) -> Path:
    """Gera os dados sintéticos v1 e grava o banco.

    O banco existente é recriado.

    Esta operação preserva o comportamento histórico do projeto.
    É destinada ao processo controlado de construção do dataset,
    não à execução de SQL do agente.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if path.exists():
        path.unlink()

    tables = generate_tables(
        seed=seed,
        n_orders=n_orders,
    )

    con = duckdb.connect(str(path))

    try:
        for name, dataframe in tables.items():
            con.register(
                "_df",
                dataframe,
            )

            try:
                con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _df').fetchall()

            finally:
                con.unregister("_df")

    finally:
        con.close()

    return path


# ==========================================================
# CONSTRUÇÃO INDEPENDENTE DO BANCO V2
# ==========================================================


def _write_generated_tables(
    tables: dict,
    path: Path,
) -> None:
    """Grava as tabelas geradas em um novo arquivo DuckDB.

    O caminho recebido deve apontar para um arquivo temporário.
    Nenhum banco existente é aberto para escrita.
    """

    con = duckdb.connect(str(path))

    try:
        for name, dataframe in tables.items():
            con.register(
                "_df",
                dataframe,
            )

            try:
                con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _df').fetchall()

            finally:
                con.unregister("_df")

    finally:
        con.close()


def build_database_v2(
    path: str | Path = DEFAULT_DB_V2_PATH,
    seed: int = 42,
    n_orders: int = 60_000,
    *,
    overwrite: bool = False,
) -> Path:
    """Constrói o Synthetic Delivery Dataset v2 em banco independente.

    A geração ocorre antes da publicação do banco. Os dados são gravados
    em um arquivo temporário no mesmo diretório do destino e, somente
    depois que a conexão DuckDB é encerrada com sucesso, o arquivo é
    publicado atomicamente.

    Por padrão, arquivos existentes nunca são sobrescritos.

    Quando overwrite=True, um banco v2 existente pode ser substituído
    atomicamente, mas o caminho histórico da v1 continua protegido.

    Args:
        path: Caminho do novo banco DuckDB v2.
        seed: Semente determinística da geração v2.
        n_orders: Quantidade de pedidos.
        overwrite: Autoriza a substituição de um banco no destino v2.

    Returns:
        Caminho absoluto do banco v2 construído.

    Raises:
        TypeError: Se os argumentos de caminho ou overwrite forem inválidos.
        ValueError: Se o destino apontar para o banco histórico da v1.
        FileExistsError: Se o destino já existir e overwrite=False.
        OSError: Se houver falha de publicação ou armazenamento.
        duckdb.Error: Se ocorrer uma falha na construção do banco.

    Notes:
        - Não modifica data/delivery.duckdb.
        - Não altera o manifesto da v1.
        - Não grava artefatos ou registros de experimentos.
        - Não publica um banco parcialmente construído.
        - A identidade lógica e os fingerprints serão registrados
          separadamente pelo manifesto da v2.
    """

    if not isinstance(path, (str, Path)):
        raise TypeError("'path' deve ser uma string ou pathlib.Path.")

    if isinstance(path, str) and not path.strip():
        raise ValueError("'path' não pode estar vazio.")

    if not isinstance(overwrite, bool):
        raise TypeError("'overwrite' deve ser booleano.")

    database_path = Path(path).expanduser().resolve()

    legacy_database_path = DEFAULT_DB_PATH.expanduser().resolve()

    if database_path == legacy_database_path:
        raise ValueError(
            "A construção da v2 não pode utilizar o caminho do banco histórico da v1."
        )

    if database_path.exists() and not overwrite:
        raise FileExistsError(
            f"O banco de destino já existe: {database_path}. "
            "Utilize overwrite=True somente quando desejar "
            "substituir explicitamente um banco v2."
        )

    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Toda a geração ocorre em memória, antes de qualquer publicação.
    tables = generate_tables_v2(
        seed=seed,
        n_orders=n_orders,
    )

    # O arquivo temporário fica no mesmo diretório do destino para
    # permitir publicação atômica no mesmo sistema de arquivos.
    temporary_path = database_path.with_name(
        f".{database_path.stem}.{uuid4().hex}.tmp{database_path.suffix}"
    )

    try:
        # O DuckDB é criado exclusivamente no caminho temporário.
        _write_generated_tables(
            tables,
            temporary_path,
        )

        if overwrite:
            # Substituição atômica autorizada para um destino v2.
            os.replace(
                temporary_path,
                database_path,
            )

        else:
            # Hard link publica o arquivo sem substituir um destino
            # que eventualmente tenha sido criado por outro processo.
            # Como origem e destino estão no mesmo diretório, ambos
            # pertencem ao mesmo sistema de arquivos.
            try:
                os.link(
                    temporary_path,
                    database_path,
                )

            except FileExistsError as exc:
                raise FileExistsError(
                    f"O banco de destino já existe: {database_path}. "
                    "Nenhum arquivo existente foi sobrescrito."
                ) from exc

            temporary_path.unlink()

    finally:
        # Remove qualquer arquivo temporário remanescente após sucesso
        # ou falha na construção/publicação.
        temporary_path.unlink(missing_ok=True)

    return database_path


# ==========================================================
# CONEXÃO SEGURA SOMENTE LEITURA
# ==========================================================


def connect_readonly(
    path: str | Path = DEFAULT_DB_PATH,
) -> duckdb.DuckDBPyConnection:
    """Cria uma conexão restrita para executar SQL do agente.

    Configurações aplicadas:

    - read_only: impede modificações no banco.
    - enable_external_access: bloqueia acesso externo.
    - memory_limit: limita memória gerenciada pelo DuckDB.
    - max_temp_directory_size: limita arquivos temporários.
    - threads: restringe paralelismo.
    - max_execution_time: interrompe consultas demoradas.
    - lock_configuration: impede alterações posteriores.

    A configuração de timeout é aplicada antes do bloqueio
    definitivo das configurações.

    Se a configuração falhar, a conexão é fechada antes
    de propagar a exceção.
    """

    db_path = Path(path)

    if not db_path.exists():
        raise FileNotFoundError(f"Banco de dados não encontrado: {db_path}")

    connection_config = {
        "enable_external_access": False,
        "memory_limit": DUCKDB_MEMORY_LIMIT,
        "max_temp_directory_size": DUCKDB_MAX_TEMP_DIRECTORY_SIZE,
        "threads": DUCKDB_THREADS,
    }

    con = duckdb.connect(
        str(db_path),
        read_only=True,
        config=connection_config,
    )

    try:
        # --------------------------------------------------
        # TIMEOUT POR CONSULTA
        # --------------------------------------------------

        con.execute(
            f"SET max_execution_time = {DUCKDB_MAX_EXECUTION_TIME_MS}"
        ).fetchall()

        # --------------------------------------------------
        # BLOQUEIO DE ALTERAÇÃO DAS CONFIGURAÇÕES
        # --------------------------------------------------

        con.execute("SET lock_configuration = true").fetchall()

        return con

    except Exception:
        con.close()
        raise


# ==========================================================
# EXECUÇÃO DIRETA PARA CONSTRUÇÃO E INSPEÇÃO DA V1
# ==========================================================


if __name__ == "__main__":
    db = build_database()

    con = connect_readonly(db)

    try:
        print(f"Banco v1 criado em {db}")

        print("\nConfigurações de segurança:")

        settings = con.execute(
            """
            SELECT name, value
            FROM duckdb_settings()
            WHERE name IN (
                'memory_limit',
                'max_temp_directory_size',
                'threads',
                'max_execution_time',
                'enable_external_access',
                'lock_configuration'
            )
            ORDER BY name
            """
        ).fetchall()

        for name, value in settings:
            print(f"  {name:28s} {value}")

        print("\nQuantidade de registros:")

        for table in (
            "restaurants",
            "customers",
            "couriers",
            "orders",
        ):
            count = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchall()[0][0]

            print(f"  {table:12s} {count:>7,} linhas")

    finally:
        con.close()
