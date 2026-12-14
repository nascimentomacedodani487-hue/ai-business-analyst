"""Auditoria somente leitura para o experimento de classificação de cancelamento.

Carrega o Synthetic Delivery Dataset v1, valida o alvo, resume o desbalanceamento,
inspeciona disponibilidade temporal e produz tabelas descritivas por período,
cidade, categoria e variáveis retrospectivas. Não treina modelos e não grava arquivos.

Execute na raiz do repositório com o ambiente virtual ativado:
    python .\\scripts\\audit_cancellation_dataset.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from ai_analyst.ml.datasets import DeliveryDataset, load_delivery_dataset

DATABASE_PATH = Path("data/delivery.duckdb")
EXPECTED_V1_FINGERPRINT = (
    "afa08c8c3ab9bda658c927b4c9192c169223ef3e1fa7ec038c043618acf4503e"
)
EXPECTED_STATUS_COUNTS = {"delivered": 57_828, "canceled": 2_172}

VALIDATION_WINDOWS: tuple[tuple[str, str], ...] = (
    ("2025-09-01", "2025-09-15"),
    ("2025-09-16", "2025-09-30"),
    ("2025-10-01", "2025-10-15"),
    ("2025-10-16", "2025-10-31"),
)
HOLDOUT_WINDOW = ("2025-11-06", "2025-12-31")

REQUIRED_ORDER_COLUMNS = {
    "order_id",
    "customer_id",
    "order_ts",
    "status",
    "city",
    "restaurant_id",
    "items_total",
    "delivery_fee",
    "discount",
    "payment_method",
    "distance_km",
    "prep_minutes",
    "delivery_minutes",
    "is_raining",
    "customer_rating",
    "courier_id",
}
REQUIRED_RESTAURANT_COLUMNS = {"restaurant_id", "category", "avg_rating"}

# A lista explicita o contrato preliminar da especificação. "Condicional" significa
# que o dataset isoladamente não prova que a variável existia naquele instante.
FEATURE_AVAILABILITY = (
    (
        "order_ts / componentes de calendário",
        "CANDIDATA",
        "Registrada na criação do pedido; usar somente informações derivadas "
        "do próprio timestamp.",
    ),
    (
        "city",
        "CANDIDATA",
        "Cidade associada ao pedido no momento da criação.",
    ),
    (
        "items_total",
        "CANDIDATA",
        "Valor dos itens do pedido.",
    ),
    (
        "delivery_fee",
        "CANDIDATA",
        "Taxa apresentada/registrada no pedido.",
    ),
    (
        "discount",
        "CANDIDATA",
        "Desconto registrado no pedido.",
    ),
    (
        "payment_method",
        "CANDIDATA",
        "Método de pagamento registrado no pedido.",
    ),
    (
        "restaurants.category",
        "CANDIDATA",
        "Categoria do restaurante selecionado; validar se já estava definida "
        "na criação.",
    ),
    (
        "distance_km",
        "CONDICIONAL",
        "Só incluir se a rota/distância já estiver calculada e disponível "
        "na criação do pedido.",
    ),
    (
        "restaurants.avg_rating",
        "PENDENTE DE PROVENIÊNCIA",
        "Não há garantia de que a média foi calculada somente com avaliações "
        "anteriores ao pedido.",
    ),
    (
        "is_raining",
        "RETROSPECTIVA — EXCLUIR",
        "Chuva observada/realizada; não equivale a uma previsão meteorológica "
        "disponível na criação.",
    ),
    (
        "prep_minutes",
        "POSTERIOR — EXCLUIR",
        "Tempo de preparo realizado; a conclusão do preparo não está disponível "
        "na criação.",
    ),
    (
        "delivery_minutes",
        "TARGET/POSTERIOR — EXCLUIR",
        "Duração da entrega, conhecida somente depois do evento e nula em "
        "cancelamentos.",
    ),
    (
        "customer_rating",
        "POSTERIOR — EXCLUIR",
        "Avaliação posterior à entrega; ausente em todos os cancelamentos.",
    ),
    (
        "courier_id / vehicle",
        "DISPONIBILIDADE NÃO COMPROVADA — EXCLUIR",
        "O dataset não registra o timestamp de atribuição do entregador.",
    ),
    (
        "customer_id / restaurant_id / courier_id",
        "IDENTIFICADOR — EXCLUIR",
        "Não utilizar IDs diretamente como preditores.",
    ),
)


def _require_columns(
    dataframe: pd.DataFrame, required: set[str], table_name: str
) -> None:
    missing = sorted(required.difference(dataframe.columns))
    if missing:
        raise ValueError(
            f"A tabela '{table_name}' não possui as colunas necessárias: {missing}."
        )


def _print_table(title: str, dataframe: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    if dataframe.empty:
        print("Sem observações.")
        return
    print(
        dataframe.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )


def _rate_summary(
    dataframe: pd.DataFrame,
    group_columns: Iterable[str],
) -> pd.DataFrame:
    columns = list(group_columns)
    summary = (
        dataframe.groupby(columns, dropna=False, observed=True)
        .agg(
            total_orders=("is_canceled", "size"),
            canceled_orders=("is_canceled", "sum"),
        )
        .reset_index()
    )
    summary["cancel_rate_pct"] = (
        summary["canceled_orders"] / summary["total_orders"] * 100.0
    )
    return summary.sort_values(columns, kind="stable").reset_index(drop=True)


def _window_summary(
    orders: pd.DataFrame,
    timestamps: pd.Series,
    start: str,
    end: str,
    label: str,
) -> dict[str, object]:
    start_ts = pd.Timestamp(start)
    end_exclusive = pd.Timestamp(end) + pd.Timedelta(days=1)
    mask = timestamps.ge(start_ts) & timestamps.lt(end_exclusive)
    selected = orders.loc[mask]
    total = len(selected)
    canceled = int(selected["is_canceled"].sum())
    return {
        "period": label,
        "start": start,
        "end": end,
        "total_orders": total,
        "canceled_orders": canceled,
        "delivered_orders": total - canceled,
        "cancel_rate_pct": (canceled / total * 100.0) if total else 0.0,
    }


def _validate_dataset(dataset: DeliveryDataset) -> pd.DataFrame:
    orders = dataset.orders.copy(deep=True)
    restaurants = dataset.restaurants

    _require_columns(orders, REQUIRED_ORDER_COLUMNS, "orders")
    _require_columns(restaurants, REQUIRED_RESTAURANT_COLUMNS, "restaurants")

    if orders.empty:
        raise ValueError("A tabela orders está vazia.")
    if orders["order_id"].isna().any() or orders["order_id"].duplicated().any():
        raise ValueError("order_id deve ser não nulo e único.")
    if orders["status"].isna().any():
        raise ValueError(
            "status contém valores nulos; o target não pode ser construído."
        )

    observed_statuses = set(orders["status"].astype(str).unique())
    expected_statuses = set(EXPECTED_STATUS_COUNTS)
    if observed_statuses != expected_statuses:
        raise ValueError(
            "Status incompatíveis com o contrato: esperado "
            f"{sorted(expected_statuses)}; observado "
            f"{sorted(observed_statuses)}."
        )

    timestamps = pd.to_datetime(orders["order_ts"], errors="raise")
    if timestamps.isna().any():
        raise ValueError("order_ts contém valores ausentes.")
    if getattr(timestamps.dt, "tz", None) is not None:
        raise ValueError("O contrato atual espera order_ts sem fuso horário.")

    orders["order_ts"] = timestamps
    orders["is_canceled"] = orders["status"].eq("canceled")
    orders["month"] = timestamps.dt.to_period("M").astype(str)
    return orders


def _print_identity(dataset: DeliveryDataset, orders: pd.DataFrame) -> None:
    counts = orders["status"].value_counts().to_dict()
    canceled = int(counts.get("canceled", 0))
    delivered = int(counts.get("delivered", 0))
    total = len(orders)
    prevalence = canceled / total if total else 0.0

    print("=== IDENTIDADE DO DATASET ===")
    print(f"Nome: {dataset.metadata.name}")
    print(f"Versão: {dataset.metadata.version}")
    print(f"Fingerprint: {dataset.metadata.fingerprint}")
    print(f"Linhas: {total:,}")
    print(f"Entregues: {delivered:,}")
    print(f"Cancelados: {canceled:,}")
    print(f"Prevalência positiva: {prevalence:.4%}")
    print(f"Razão entregues/cancelados: {delivered / canceled:.2f}:1")
    print(f"Registros por tabela: {dict(dataset.metadata.row_counts)}")

    if dataset.metadata.version == "v1":
        if dataset.metadata.fingerprint != EXPECTED_V1_FINGERPRINT:
            print("AVISO: fingerprint diferente do v1 de referência desta auditoria.")
        if counts != EXPECTED_STATUS_COUNTS:
            print(
                "AVISO: distribuição de status diferente da referência v1: "
                f"{EXPECTED_STATUS_COUNTS}."
            )

    all_negative_accuracy = delivered / total if total else 0.0
    print(
        "Baseline ingênuo (sempre 'delivered'): "
        f"accuracy={all_negative_accuracy:.4%}, recall_canceled=0.0000."
    )
    print("Acurácia isolada não é critério válido para este problema desbalanceado.")


def _print_target_integrity(orders: pd.DataFrame) -> None:
    print("\n=== INTEGRIDADE DO TARGET ===")
    print("Target: is_canceled = (status == 'canceled').")
    checks = {
        "delivery_minutes nulo em todos os cancelamentos": orders.loc[
            orders["is_canceled"], "delivery_minutes"
        ]
        .isna()
        .all(),
        "delivery_minutes preenchido em todas as entregas": orders.loc[
            ~orders["is_canceled"], "delivery_minutes"
        ]
        .notna()
        .all(),
        "customer_rating nulo em todos os cancelamentos": orders.loc[
            orders["is_canceled"], "customer_rating"
        ]
        .isna()
        .all(),
    }
    for description, passed in checks.items():
        print(f"{'OK' if passed else 'FALHA'}: {description}.")

    if not all(checks.values()):
        raise ValueError(
            "A integridade observada do target diverge do contrato esperado."
        )

    print(
        "Importante: delivery_minutes e customer_rating são verificações de "
        "integridade, "
        "não features candidatas."
    )


def _print_missingness_by_status(orders: pd.DataFrame) -> None:
    fields = (
        "distance_km",
        "prep_minutes",
        "delivery_minutes",
        "customer_rating",
        "courier_id",
        "is_raining",
    )
    rows: list[dict[str, object]] = []
    for status, subset in orders.groupby("status", sort=True):
        for column in fields:
            missing = int(subset[column].isna().sum())
            rows.append(
                {
                    "status": status,
                    "field": column,
                    "rows": len(subset),
                    "missing": missing,
                    "missing_pct": missing / len(subset) * 100.0,
                }
            )
    _print_table("AUSÊNCIA DE DADOS POR STATUS", pd.DataFrame(rows))


def _print_temporal_distribution(orders: pd.DataFrame) -> None:
    monthly = _rate_summary(orders, ["month"])
    _print_table("CANCELAMENTO POR MÊS", monthly)

    rows = [
        _window_summary(
            orders,
            orders["order_ts"],
            start,
            end,
            f"Validação {index}",
        )
        for index, (start, end) in enumerate(VALIDATION_WINDOWS, start=1)
    ]
    rows.append(
        _window_summary(
            orders,
            orders["order_ts"],
            HOLDOUT_WINDOW[0],
            HOLDOUT_WINDOW[1],
            "Holdout proposto",
        )
    )
    _print_table(
        "CONTAGEM DE CLASSES NAS JANELAS TEMPORAIS PROPOSTAS",
        pd.DataFrame(rows),
    )


def _print_segment_distributions(
    orders: pd.DataFrame, restaurants: pd.DataFrame
) -> None:
    _print_table("CANCELAMENTO POR CIDADE", _rate_summary(orders, ["city"]))

    restaurant_dimension = restaurants[["restaurant_id", "category"]].copy()
    if restaurant_dimension["restaurant_id"].duplicated().any():
        raise ValueError("restaurant_id duplicado na dimensão restaurants.")

    enriched = orders.merge(
        restaurant_dimension,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = int(enriched["_merge"].ne("both").sum())
    print(f"\nPedidos sem categoria de restaurante associada: {unmatched:,}")
    if unmatched:
        raise ValueError("Há pedidos sem correspondência na dimensão restaurants.")

    _print_table(
        "CANCELAMENTO POR CATEGORIA DE RESTAURANTE",
        _rate_summary(enriched, ["category"]),
    )
    _print_table(
        "CANCELAMENTO POR MÉTODO DE PAGAMENTO",
        _rate_summary(orders, ["payment_method"]),
    )


def _print_retrospective_diagnostics(orders: pd.DataFrame) -> None:
    # Estas tabelas são apenas diagnóstico do gerador. Não autorizam incluir
    # is_raining observado ou prep_minutes realizado no classificador operacional.
    _print_table(
        "DIAGNÓSTICO RETROSPECTIVO: CHUVA OBSERVADA (NÃO É FEATURE OPERACIONAL)",
        _rate_summary(orders, ["is_raining"]),
    )

    prep = (
        orders.groupby("status", observed=True)["prep_minutes"]
        .agg(
            count="count",
            median="median",
            mean="mean",
            p90=lambda values: values.quantile(0.90),
        )
        .reset_index()
    )
    _print_table(
        "DIAGNÓSTICO RETROSPECTIVO: PREP_MINUTES REALIZADO (NÃO É FEATURE)",
        prep,
    )


def _print_feature_contract() -> None:
    contract = pd.DataFrame(
        FEATURE_AVAILABILITY,
        columns=("feature", "decision", "reason"),
    )
    _print_table("CONTRATO PRELIMINAR DE DISPONIBILIDADE DAS FEATURES", contract)

    print("\n=== DECISÕES AINDA NÃO TOMADAS ===")
    print(
        "1. Confirmar operacionalmente se distance_km existe antes da decisão "
        "de cancelamento."
    )
    print(
        "2. Comprovar a janela histórica usada em restaurants.avg_rating; "
        "até lá, excluir."
    )
    print(
        "3. Definir capacidade máxima de alertas/intervenções (teto), antes "
        "de escolher threshold."
    )
    print(
        "4. Não há timestamp de cancelamento nem de atribuição do entregador "
        "no dataset v1."
    )


def run_audit(database_path: Path = DATABASE_PATH) -> None:
    """Executa auditoria descritiva; não escreve no DuckDB nem treina estimadores."""

    if not isinstance(database_path, Path):
        raise TypeError("database_path deve ser pathlib.Path.")
    if not database_path.is_file():
        raise FileNotFoundError(f"Banco DuckDB não encontrado: {database_path}")

    print(f"Carregando dataset: {database_path}")
    dataset = load_delivery_dataset(database_path)
    orders = _validate_dataset(dataset)

    _print_identity(dataset, orders)
    _print_target_integrity(orders)
    _print_missingness_by_status(orders)
    _print_temporal_distribution(orders)
    _print_segment_distributions(orders, dataset.restaurants)
    _print_retrospective_diagnostics(orders)
    _print_feature_contract()

    print(
        "\nAuditoria concluída. Nenhum modelo foi treinado "
        "e nenhum arquivo foi gravado."
    )


def main() -> int:
    try:
        run_audit()
    except (FileNotFoundError, TypeError, ValueError, KeyError) as exc:
        print(f"FALHA NA AUDITORIA: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
