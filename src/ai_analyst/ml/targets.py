"""Construção e validação de variáveis-alvo para experimentos de ML.

Responsabilidades:
- Construir targets de problemas supervisionados.
- Validar os valores de origem das variáveis-alvo.
- Preservar a ordem e a identidade dos registros.
- Manter as variáveis de resultado separadas da matriz preditora.

Este módulo não realiza treinamento, pré-processamento ou avaliação.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VALID_DELIVERY_STATUSES = frozenset({"delivered", "canceled"})

CANCELLATION_TARGET_NAME = "is_canceled"
DELIVERY_DURATION_TARGET_NAME = "delivery_minutes"
PREPARATION_TIME_TARGET_NAME = "prep_minutes"

ORDER_ID_COLUMN = "order_id"
ORDER_STATUS_COLUMN = "status"
DELIVERY_DURATION_COLUMN = "delivery_minutes"
PREPARATION_TIME_COLUMN = "prep_minutes"


def build_cancellation_target(
    orders: pd.DataFrame,
) -> pd.Series:
    """Constrói o target binário de cancelamento dos pedidos.

    A variável-alvo é derivada exclusivamente de orders.status:

    - delivered -> 0
    - canceled -> 1

    O resultado utiliza order_id como índice, preservando a ordem
    original dos pedidos.

    A coluna status deve ser utilizada exclusivamente como origem
    do target. Ela não deve integrar a matriz de features.

    Args:
        orders: DataFrame original de pedidos contendo order_id e status.

    Returns:
        Série int8 denominada is_canceled, indexada por order_id.

    Raises:
        TypeError: Se orders não for um pandas.DataFrame.
        ValueError: Se houver colunas duplicadas, dados ausentes,
            identificadores duplicados ou status desconhecidos.
    """

    if not isinstance(orders, pd.DataFrame):
        raise TypeError("'orders' deve ser um pandas.DataFrame.")

    if not orders.columns.is_unique:
        raise ValueError("'orders' não pode possuir nomes de colunas duplicados.")

    required_columns = {
        ORDER_ID_COLUMN,
        ORDER_STATUS_COLUMN,
    }

    missing_columns = required_columns.difference(orders.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"A tabela 'orders' não possui as colunas obrigatórias: {missing}."
        )

    if orders.empty:
        raise ValueError("'orders' não pode estar vazia.")

    order_ids = orders[ORDER_ID_COLUMN]
    statuses = orders[ORDER_STATUS_COLUMN]

    if order_ids.isna().any():
        raise ValueError("'orders.order_id' contém valores nulos.")

    if order_ids.duplicated().any():
        raise ValueError("'orders.order_id' contém valores duplicados.")

    if statuses.isna().any():
        raise ValueError("'orders.status' contém valores nulos.")

    invalid_statuses = ~statuses.isin(VALID_DELIVERY_STATUSES)

    if invalid_statuses.any():
        examples = statuses.loc[invalid_statuses].drop_duplicates().head(5).tolist()

        raise ValueError(
            "'orders.status' contém valores desconhecidos. "
            f"Valores permitidos: {sorted(VALID_DELIVERY_STATUSES)}. "
            f"Exemplos encontrados: {examples}."
        )

    target = statuses.eq("canceled").astype("int8")

    target.index = pd.Index(
        order_ids.to_numpy(copy=True),
        name=ORDER_ID_COLUMN,
    )

    target.name = CANCELLATION_TARGET_NAME

    return target


def build_delivery_duration_target(
    orders: pd.DataFrame,
) -> pd.Series:
    """Constrói o target de duração de entrega dos pedidos.

    Somente pedidos com status delivered participam do target.

    Pedidos cancelados são excluídos, pois não representam entregas
    concluídas e não devem receber duração artificial igual a zero.

    A variável delivery_minutes deve conter valores numéricos,
    finitos e estritamente positivos para todos os pedidos entregues.

    O resultado utiliza order_id como índice e preserva a ordem
    original dos pedidos entregues.

    Args:
        orders: DataFrame original de pedidos contendo order_id,
            status e delivery_minutes.

    Returns:
        Série float64 denominada delivery_minutes, indexada por order_id,
        contendo exclusivamente pedidos entregues.

    Raises:
        TypeError: Se orders não for um pandas.DataFrame.
        ValueError: Se houver colunas duplicadas, dados ausentes,
            identificadores duplicados, status desconhecidos ou
            durações inválidas.
    """

    if not isinstance(orders, pd.DataFrame):
        raise TypeError("'orders' deve ser um pandas.DataFrame.")

    if not orders.columns.is_unique:
        raise ValueError("'orders' não pode possuir nomes de colunas duplicados.")

    required_columns = {
        ORDER_ID_COLUMN,
        ORDER_STATUS_COLUMN,
        DELIVERY_DURATION_COLUMN,
    }

    missing_columns = required_columns.difference(orders.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"A tabela 'orders' não possui as colunas obrigatórias: {missing}."
        )

    if orders.empty:
        raise ValueError("'orders' não pode estar vazia.")

    order_ids = orders[ORDER_ID_COLUMN]
    statuses = orders[ORDER_STATUS_COLUMN]

    if order_ids.isna().any():
        raise ValueError("'orders.order_id' contém valores nulos.")

    if order_ids.duplicated().any():
        raise ValueError("'orders.order_id' contém valores duplicados.")

    if statuses.isna().any():
        raise ValueError("'orders.status' contém valores nulos.")

    invalid_statuses = ~statuses.isin(VALID_DELIVERY_STATUSES)

    if invalid_statuses.any():
        examples = statuses.loc[invalid_statuses].drop_duplicates().head(5).tolist()

        raise ValueError(
            "'orders.status' contém valores desconhecidos. "
            f"Valores permitidos: {sorted(VALID_DELIVERY_STATUSES)}. "
            f"Exemplos encontrados: {examples}."
        )

    delivered_mask = statuses.eq("delivered")

    if not delivered_mask.any():
        raise ValueError(
            "Não existem pedidos entregues para construir o target de duração."
        )

    delivered_orders = orders.loc[delivered_mask]

    durations = delivered_orders[DELIVERY_DURATION_COLUMN]

    if durations.isna().any():
        raise ValueError(
            "'orders.delivery_minutes' contém valores nulos nos pedidos entregues."
        )

    if pd.api.types.is_bool_dtype(durations.dtype) or any(
        isinstance(value, (bool, np.bool_)) for value in durations
    ):
        raise ValueError("'orders.delivery_minutes' não pode conter valores booleanos.")

    if any(isinstance(value, (complex, np.complexfloating)) for value in durations):
        raise ValueError("'orders.delivery_minutes' não pode conter valores complexos.")

    try:
        numeric_durations = pd.to_numeric(
            durations,
            errors="raise",
        ).to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "'orders.delivery_minutes' deve conter valores numéricos "
            "nos pedidos entregues."
        ) from exc

    if not np.isfinite(numeric_durations).all():
        raise ValueError(
            "'orders.delivery_minutes' deve conter valores finitos "
            "nos pedidos entregues."
        )

    if np.any(numeric_durations <= 0):
        raise ValueError(
            "'orders.delivery_minutes' deve conter valores "
            "estritamente positivos nos pedidos entregues."
        )

    target = pd.Series(
        numeric_durations,
        index=pd.Index(
            delivered_orders[ORDER_ID_COLUMN].to_numpy(copy=True),
            name=ORDER_ID_COLUMN,
        ),
        name=DELIVERY_DURATION_TARGET_NAME,
        dtype="float64",
    )

    return target


def build_preparation_time_target(
    orders: pd.DataFrame,
) -> pd.Series:
    """Constrói o target de tempo de preparo de todos os pedidos.

    Diferentemente do target de duração de entrega, este target inclui
    pedidos entregues e cancelados.

    No Synthetic Delivery Dataset v1, o tempo de preparo é calculado
    antes da decisão de cancelamento. Portanto, os dois status possuem
    um valor de preparo observado e válido.

    A função não utiliza status para filtrar os registros. O campo é
    validado apenas para garantir a compatibilidade com os estados
    conhecidos do dataset.

    A variável prep_minutes deve conter valores numéricos, finitos e
    estritamente positivos para todos os pedidos.

    O resultado utiliza order_id como índice e preserva a ordem
    original dos pedidos.

    Args:
        orders: DataFrame original de pedidos contendo order_id,
            status e prep_minutes.

    Returns:
        Série float64 denominada prep_minutes, indexada por order_id,
        incluindo pedidos entregues e cancelados.

    Raises:
        TypeError: Se orders não for um pandas.DataFrame.
        ValueError: Se houver colunas duplicadas, dados ausentes,
            identificadores duplicados, status desconhecidos ou
            tempos de preparo inválidos.
    """

    if not isinstance(orders, pd.DataFrame):
        raise TypeError("'orders' deve ser um pandas.DataFrame.")

    if not orders.columns.is_unique:
        raise ValueError("'orders' não pode possuir nomes de colunas duplicados.")

    required_columns = {
        ORDER_ID_COLUMN,
        ORDER_STATUS_COLUMN,
        PREPARATION_TIME_COLUMN,
    }

    missing_columns = required_columns.difference(orders.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"A tabela 'orders' não possui as colunas obrigatórias: {missing}."
        )

    if orders.empty:
        raise ValueError("'orders' não pode estar vazia.")

    order_ids = orders[ORDER_ID_COLUMN]
    statuses = orders[ORDER_STATUS_COLUMN]

    if order_ids.isna().any():
        raise ValueError("'orders.order_id' contém valores nulos.")

    if order_ids.duplicated().any():
        raise ValueError("'orders.order_id' contém valores duplicados.")

    if statuses.isna().any():
        raise ValueError("'orders.status' contém valores nulos.")

    invalid_statuses = ~statuses.isin(VALID_DELIVERY_STATUSES)

    if invalid_statuses.any():
        examples = statuses.loc[invalid_statuses].drop_duplicates().head(5).tolist()

        raise ValueError(
            "'orders.status' contém valores desconhecidos. "
            f"Valores permitidos: {sorted(VALID_DELIVERY_STATUSES)}. "
            f"Exemplos encontrados: {examples}."
        )

    preparation_times = orders[PREPARATION_TIME_COLUMN]

    if preparation_times.isna().any():
        raise ValueError("'orders.prep_minutes' contém valores nulos.")

    if pd.api.types.is_bool_dtype(preparation_times.dtype) or any(
        isinstance(value, (bool, np.bool_)) for value in preparation_times
    ):
        raise ValueError("'orders.prep_minutes' não pode conter valores booleanos.")

    if any(
        isinstance(value, (complex, np.complexfloating)) for value in preparation_times
    ):
        raise ValueError("'orders.prep_minutes' não pode conter valores complexos.")

    try:
        numeric_preparation_times = pd.to_numeric(
            preparation_times,
            errors="raise",
        ).to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "'orders.prep_minutes' deve conter valores numéricos."
        ) from exc

    if not np.isfinite(numeric_preparation_times).all():
        raise ValueError("'orders.prep_minutes' deve conter valores finitos.")

    if np.any(numeric_preparation_times <= 0):
        raise ValueError(
            "'orders.prep_minutes' deve conter valores estritamente positivos."
        )

    target = pd.Series(
        numeric_preparation_times,
        index=pd.Index(
            order_ids.to_numpy(copy=True),
            name=ORDER_ID_COLUMN,
        ),
        name=PREPARATION_TIME_TARGET_NAME,
        dtype="float64",
    )

    return target


__all__ = [
    "CANCELLATION_TARGET_NAME",
    "DELIVERY_DURATION_COLUMN",
    "DELIVERY_DURATION_TARGET_NAME",
    "ORDER_ID_COLUMN",
    "ORDER_STATUS_COLUMN",
    "PREPARATION_TIME_COLUMN",
    "PREPARATION_TIME_TARGET_NAME",
    "VALID_DELIVERY_STATUSES",
    "build_cancellation_target",
    "build_delivery_duration_target",
    "build_preparation_time_target",
]
