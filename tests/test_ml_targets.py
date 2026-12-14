"""Testes de construção e validação das variáveis-alvo de ML."""

import numpy as np
import pandas as pd
import pytest

from ai_analyst.ml.targets import (
    CANCELLATION_TARGET_NAME,
    DELIVERY_DURATION_COLUMN,
    DELIVERY_DURATION_TARGET_NAME,
    ORDER_ID_COLUMN,
    ORDER_STATUS_COLUMN,
    PREPARATION_TIME_COLUMN,
    PREPARATION_TIME_TARGET_NAME,
    VALID_DELIVERY_STATUSES,
    build_cancellation_target,
    build_delivery_duration_target,
    build_preparation_time_target,
)


def make_orders(
    order_ids: list | None = None,
    statuses: list | None = None,
) -> pd.DataFrame:
    """Cria uma tabela de pedidos válida para os testes."""

    if order_ids is None:
        order_ids = [101, 102, 103]

    if statuses is None:
        statuses = ["canceled", "delivered", "canceled"]

    return pd.DataFrame(
        {
            "order_id": order_ids,
            "status": statuses,
        }
    )


def make_delivery_orders() -> pd.DataFrame:
    """Cria pedidos com entregas concluídas e cancelamentos."""

    return pd.DataFrame(
        {
            "order_id": [101, 102, 103, 104, 105],
            "status": [
                "canceled",
                "delivered",
                "delivered",
                "canceled",
                "delivered",
            ],
            "delivery_minutes": [
                None,
                35.5,
                42.0,
                np.nan,
                28.0,
            ],
        }
    )


def make_preparation_orders(
    order_ids: list | None = None,
    statuses: list | None = None,
    preparation_times: list | None = None,
) -> pd.DataFrame:
    """Cria pedidos com tempos de preparo válidos para os testes."""

    if order_ids is None:
        order_ids = [101, 102, 103, 104, 105]

    if statuses is None:
        statuses = [
            "canceled",
            "delivered",
            "delivered",
            "canceled",
            "delivered",
        ]

    if preparation_times is None:
        preparation_times = [18.0, 35.5, 42.0, 21.0, 28.0]

    return pd.DataFrame(
        {
            "order_id": order_ids,
            "status": statuses,
            "prep_minutes": preparation_times,
        }
    )


# ---------------------------------------------------------------------------
# Contrato básico do target de cancelamento
# ---------------------------------------------------------------------------


def test_build_cancellation_target_returns_expected_values():
    orders = make_orders()

    target = build_cancellation_target(orders)

    assert target.tolist() == [1, 0, 1]


def test_build_cancellation_target_returns_int8_dtype():
    target = build_cancellation_target(make_orders())

    assert target.dtype == np.dtype("int8")


def test_build_cancellation_target_uses_expected_name():
    target = build_cancellation_target(make_orders())

    assert target.name == CANCELLATION_TARGET_NAME
    assert target.name == "is_canceled"


def test_build_cancellation_target_uses_order_id_as_index():
    target = build_cancellation_target(make_orders())

    assert target.index.name == ORDER_ID_COLUMN
    assert target.index.tolist() == [101, 102, 103]


def test_build_cancellation_target_preserves_original_order():
    orders = make_orders(
        order_ids=[305, 102, 701, 204],
        statuses=[
            "delivered",
            "canceled",
            "delivered",
            "canceled",
        ],
    )

    target = build_cancellation_target(orders)

    assert target.index.tolist() == [305, 102, 701, 204]
    assert target.tolist() == [0, 1, 0, 1]


def test_build_cancellation_target_does_not_use_dataframe_index():
    orders = make_orders(
        order_ids=[900, 200, 500],
        statuses=["canceled", "delivered", "canceled"],
    )

    orders.index = [50, 10, 30]

    target = build_cancellation_target(orders)

    assert target.index.tolist() == [900, 200, 500]
    assert target.index.name == "order_id"


def test_build_cancellation_target_returns_only_target_values():
    orders = make_orders()

    orders["delivery_minutes"] = [None, 35.0, None]
    orders["customer_rating"] = [None, 5, None]

    target = build_cancellation_target(orders)

    assert isinstance(target, pd.Series)
    assert target.name == "is_canceled"
    assert target.tolist() == [1, 0, 1]


def test_build_cancellation_target_preserves_order_ids_and_alignment():
    orders = make_orders(
        order_ids=["order-c", "order-a", "order-b"],
        statuses=["canceled", "delivered", "canceled"],
    )

    target = build_cancellation_target(orders)

    expected_index = pd.Index(
        ["order-c", "order-a", "order-b"],
        name="order_id",
    )

    pd.testing.assert_index_equal(target.index, expected_index)


def test_build_cancellation_target_does_not_modify_source_dataframe():
    orders = make_orders()
    original = orders.copy(deep=True)

    build_cancellation_target(orders)

    pd.testing.assert_frame_equal(orders, original)


# ---------------------------------------------------------------------------
# Validação da tabela de entrada do target de cancelamento
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        [],
        {},
        "orders",
    ],
)
def test_build_cancellation_target_rejects_non_dataframe_input(invalid_input):
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        build_cancellation_target(invalid_input)


def test_build_cancellation_target_rejects_empty_dataframe():
    orders = pd.DataFrame(
        columns=[
            "order_id",
            "status",
        ]
    )

    with pytest.raises(ValueError, match="não pode estar vazia"):
        build_cancellation_target(orders)


@pytest.mark.parametrize(
    "missing_column",
    [
        "order_id",
        "status",
    ],
)
def test_build_cancellation_target_rejects_missing_columns(missing_column):
    columns = {
        "order_id": [101, 102],
        "status": ["canceled", "delivered"],
    }

    del columns[missing_column]

    orders = pd.DataFrame(columns)

    with pytest.raises(ValueError, match="colunas obrigatórias"):
        build_cancellation_target(orders)


def test_build_cancellation_target_rejects_duplicate_column_names():
    orders = pd.DataFrame(
        [
            [101, "canceled", "delivered"],
            [102, "delivered", "canceled"],
        ],
        columns=["order_id", "status", "status"],
    )

    with pytest.raises(ValueError, match="colunas duplicados"):
        build_cancellation_target(orders)


# ---------------------------------------------------------------------------
# Integridade dos identificadores do target de cancelamento
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_order_id",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_cancellation_target_rejects_null_order_ids(invalid_order_id):
    orders = make_orders(
        order_ids=[101, invalid_order_id, 103],
    )

    with pytest.raises(ValueError, match="order_id.*nulos"):
        build_cancellation_target(orders)


def test_build_cancellation_target_rejects_duplicate_order_ids():
    orders = make_orders(
        order_ids=[101, 102, 101],
    )

    with pytest.raises(ValueError, match="order_id.*duplicados"):
        build_cancellation_target(orders)


# ---------------------------------------------------------------------------
# Integridade do status do target de cancelamento
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_status",
    [
        "pending",
        "in_transit",
        "cancelled",
        "unknown",
        "",
        " ",
        "canceled ",
        " delivered",
        1,
        0,
    ],
)
def test_build_cancellation_target_rejects_unknown_status(invalid_status):
    orders = make_orders(
        statuses=[
            "delivered",
            invalid_status,
            "canceled",
        ],
    )

    with pytest.raises(ValueError, match="valores desconhecidos"):
        build_cancellation_target(orders)


@pytest.mark.parametrize(
    "missing_status",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_cancellation_target_rejects_null_status(missing_status):
    orders = make_orders(
        statuses=[
            "delivered",
            missing_status,
            "canceled",
        ],
    )

    with pytest.raises(ValueError, match="status.*nulos"):
        build_cancellation_target(orders)


def test_build_cancellation_target_accepts_only_declared_statuses():
    assert VALID_DELIVERY_STATUSES == frozenset(
        {
            "delivered",
            "canceled",
        }
    )


def test_build_cancellation_target_rejects_entirely_invalid_status_column():
    orders = make_orders(
        statuses=[
            "pending",
            "in_transit",
            "unknown",
        ],
    )

    with pytest.raises(ValueError, match="status"):
        build_cancellation_target(orders)


def test_build_cancellation_target_identifies_invalid_status_examples():
    orders = make_orders(
        statuses=[
            "delivered",
            "pending",
            "in_transit",
        ],
    )

    with pytest.raises(ValueError, match="pending"):
        build_cancellation_target(orders)


# ---------------------------------------------------------------------------
# Contrato dos nomes de origem
# ---------------------------------------------------------------------------


def test_target_contract_uses_expected_source_columns():
    assert ORDER_ID_COLUMN == "order_id"
    assert ORDER_STATUS_COLUMN == "status"
    assert CANCELLATION_TARGET_NAME == "is_canceled"


# ---------------------------------------------------------------------------
# Resultado determinístico do target de cancelamento
# ---------------------------------------------------------------------------


def test_build_cancellation_target_is_deterministic():
    orders = make_orders()

    first = build_cancellation_target(orders)
    second = build_cancellation_target(orders)

    pd.testing.assert_series_equal(first, second)


# ---------------------------------------------------------------------------
# Contrato básico do target de duração de entrega
# ---------------------------------------------------------------------------


def test_build_delivery_duration_target_returns_only_delivered_orders():
    target = build_delivery_duration_target(make_delivery_orders())

    assert target.index.tolist() == [102, 103, 105]
    assert target.tolist() == [35.5, 42.0, 28.0]


def test_build_delivery_duration_target_returns_float64_dtype():
    target = build_delivery_duration_target(make_delivery_orders())

    assert target.dtype == np.dtype("float64")


def test_build_delivery_duration_target_uses_expected_name():
    target = build_delivery_duration_target(make_delivery_orders())

    assert target.name == DELIVERY_DURATION_TARGET_NAME
    assert target.name == "delivery_minutes"


def test_build_delivery_duration_target_uses_order_id_as_index():
    target = build_delivery_duration_target(make_delivery_orders())

    assert target.index.name == ORDER_ID_COLUMN
    assert target.index.tolist() == [102, 103, 105]


def test_build_delivery_duration_target_preserves_original_order():
    orders = pd.DataFrame(
        {
            "order_id": [305, 102, 701, 204],
            "status": [
                "delivered",
                "canceled",
                "delivered",
                "delivered",
            ],
            "delivery_minutes": [
                47.5,
                None,
                31.0,
                25.0,
            ],
        }
    )

    target = build_delivery_duration_target(orders)

    assert target.index.tolist() == [305, 701, 204]
    assert target.tolist() == [47.5, 31.0, 25.0]


def test_build_delivery_duration_target_does_not_use_dataframe_index():
    orders = make_delivery_orders()
    orders.index = [50, 10, 30, 20, 40]

    target = build_delivery_duration_target(orders)

    expected_index = pd.Index(
        [102, 103, 105],
        name="order_id",
    )

    pd.testing.assert_index_equal(target.index, expected_index)


def test_build_delivery_duration_target_returns_only_target_values():
    orders = make_delivery_orders()

    orders["customer_rating"] = [None, 5, 4, None, 5]
    orders["delivery_fee"] = [5, 7, 8, 6, 9]

    target = build_delivery_duration_target(orders)

    assert isinstance(target, pd.Series)
    assert target.name == DELIVERY_DURATION_TARGET_NAME
    assert target.tolist() == [35.5, 42.0, 28.0]


def test_build_delivery_duration_target_excludes_cancelled_orders_with_null_duration():
    orders = make_delivery_orders()

    target = build_delivery_duration_target(orders)

    assert 101 not in target.index
    assert 104 not in target.index
    assert target.notna().all()


def test_build_delivery_duration_target_ignores_invalid_duration_of_cancelled_orders():
    orders = pd.DataFrame(
        {
            "order_id": [101, 102, 103],
            "status": [
                "canceled",
                "delivered",
                "canceled",
            ],
            "delivery_minutes": [
                "not-applicable",
                35.5,
                -100,
            ],
        }
    )

    target = build_delivery_duration_target(orders)

    assert target.index.tolist() == [102]
    assert target.iloc[0] == pytest.approx(35.5)


def test_build_delivery_duration_target_preserves_index_alignment():
    orders = make_delivery_orders()

    target = build_delivery_duration_target(orders)

    expected_index = pd.Index(
        [102, 103, 105],
        name="order_id",
    )

    pd.testing.assert_index_equal(target.index, expected_index)


def test_build_delivery_duration_target_does_not_modify_source_dataframe():
    orders = make_delivery_orders()
    original = orders.copy(deep=True)

    build_delivery_duration_target(orders)

    pd.testing.assert_frame_equal(orders, original)


def test_build_delivery_duration_target_is_deterministic():
    orders = make_delivery_orders()

    first = build_delivery_duration_target(orders)
    second = build_delivery_duration_target(orders)

    pd.testing.assert_series_equal(first, second)


# ---------------------------------------------------------------------------
# Validação da tabela de entrada do target de duração
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        [],
        {},
        "orders",
    ],
)
def test_build_delivery_duration_target_rejects_non_dataframe_input(
    invalid_input,
):
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        build_delivery_duration_target(invalid_input)


def test_build_delivery_duration_target_rejects_empty_dataframe():
    orders = pd.DataFrame(
        columns=[
            "order_id",
            "status",
            "delivery_minutes",
        ]
    )

    with pytest.raises(ValueError, match="não pode estar vazia"):
        build_delivery_duration_target(orders)


@pytest.mark.parametrize(
    "missing_column",
    [
        "order_id",
        "status",
        "delivery_minutes",
    ],
)
def test_build_delivery_duration_target_rejects_missing_columns(missing_column):
    orders = make_delivery_orders().drop(columns=missing_column)

    with pytest.raises(ValueError, match="colunas obrigatórias"):
        build_delivery_duration_target(orders)


def test_build_delivery_duration_target_rejects_duplicate_column_names():
    orders = pd.DataFrame(
        [
            [101, "delivered", 30.0, 35.0],
            [102, "canceled", None, None],
        ],
        columns=[
            "order_id",
            "status",
            "delivery_minutes",
            "delivery_minutes",
        ],
    )

    with pytest.raises(ValueError, match="colunas duplicados"):
        build_delivery_duration_target(orders)


# ---------------------------------------------------------------------------
# Integridade dos identificadores do target de duração
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_order_id",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_delivery_duration_target_rejects_null_order_ids(
    invalid_order_id,
):
    orders = make_delivery_orders()
    orders.loc[1, "order_id"] = invalid_order_id

    with pytest.raises(ValueError, match="order_id.*nulos"):
        build_delivery_duration_target(orders)


def test_build_delivery_duration_target_rejects_duplicate_order_ids():
    orders = make_delivery_orders()
    orders.loc[1, "order_id"] = orders.loc[0, "order_id"]

    with pytest.raises(ValueError, match="order_id.*duplicados"):
        build_delivery_duration_target(orders)


# ---------------------------------------------------------------------------
# Integridade do status do target de duração
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_status",
    [
        "pending",
        "in_transit",
        "cancelled",
        "unknown",
        "",
        " ",
        "delivered ",
        " canceled",
        1,
        0,
    ],
)
def test_build_delivery_duration_target_rejects_unknown_status(
    invalid_status,
):
    orders = make_delivery_orders()

    # Permite representar valores não textuais inválidos no status.
    # A coluna StringDtype do pandas não aceita atribuição de inteiros.
    orders["status"] = orders["status"].astype(object)
    orders.loc[1, "status"] = invalid_status

    with pytest.raises(ValueError, match="valores desconhecidos"):
        build_delivery_duration_target(orders)


@pytest.mark.parametrize(
    "missing_status",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_delivery_duration_target_rejects_null_status(missing_status):
    orders = make_delivery_orders()
    orders.loc[1, "status"] = missing_status

    with pytest.raises(ValueError, match="status.*nulos"):
        build_delivery_duration_target(orders)


def test_build_delivery_duration_target_rejects_no_delivered_orders():
    orders = pd.DataFrame(
        {
            "order_id": [101, 102],
            "status": ["canceled", "canceled"],
            "delivery_minutes": [None, None],
        }
    )

    with pytest.raises(ValueError, match="Não existem pedidos entregues"):
        build_delivery_duration_target(orders)


# ---------------------------------------------------------------------------
# Integridade da duração de entrega
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_duration",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_delivery_duration_target_rejects_null_delivered_duration(
    missing_duration,
):
    orders = pd.DataFrame(
        {
            "order_id": [101, 102],
            "status": ["delivered", "canceled"],
            "delivery_minutes": [missing_duration, None],
        }
    )

    with pytest.raises(ValueError, match="delivery_minutes.*nulos"):
        build_delivery_duration_target(orders)


def test_build_delivery_duration_target_rejects_non_numeric_delivered_duration():
    orders = pd.DataFrame(
        {
            "order_id": [101, 102],
            "status": ["delivered", "canceled"],
            "delivery_minutes": ["not-a-number", None],
        }
    )

    with pytest.raises(ValueError, match="valores numéricos"):
        build_delivery_duration_target(orders)


@pytest.mark.parametrize(
    "invalid_duration",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
    ],
)
def test_build_delivery_duration_target_rejects_boolean_duration(
    invalid_duration,
):
    orders = pd.DataFrame(
        {
            "order_id": [101, 102],
            "status": ["delivered", "canceled"],
            "delivery_minutes": [invalid_duration, None],
        }
    )

    with pytest.raises(ValueError, match="booleanos"):
        build_delivery_duration_target(orders)


@pytest.mark.parametrize(
    "invalid_duration",
    [
        35 + 2j,
        np.complex64(42 + 1j),
        np.complex128(28 + 3j),
    ],
)
def test_build_delivery_duration_target_rejects_complex_duration(
    invalid_duration,
):
    orders = pd.DataFrame(
        {
            "order_id": [101, 102],
            "status": ["delivered", "canceled"],
            "delivery_minutes": [invalid_duration, None],
        }
    )

    with pytest.raises(ValueError, match="valores complexos"):
        build_delivery_duration_target(orders)


@pytest.mark.parametrize(
    "invalid_duration",
    [
        np.inf,
        -np.inf,
    ],
)
def test_build_delivery_duration_target_rejects_non_finite_duration(
    invalid_duration,
):
    orders = pd.DataFrame(
        {
            "order_id": [101, 102],
            "status": ["delivered", "canceled"],
            "delivery_minutes": [invalid_duration, None],
        }
    )

    with pytest.raises(ValueError, match="valores finitos"):
        build_delivery_duration_target(orders)


@pytest.mark.parametrize(
    "invalid_duration",
    [
        0,
        -1,
        -0.1,
    ],
)
def test_build_delivery_duration_target_rejects_non_positive_duration(
    invalid_duration,
):
    orders = pd.DataFrame(
        {
            "order_id": [101, 102],
            "status": ["delivered", "canceled"],
            "delivery_minutes": [invalid_duration, None],
        }
    )

    with pytest.raises(ValueError, match="estritamente positivos"):
        build_delivery_duration_target(orders)


# ---------------------------------------------------------------------------
# Contrato dos nomes de origem
# ---------------------------------------------------------------------------


def test_delivery_duration_target_contract_uses_expected_source_columns():
    assert ORDER_ID_COLUMN == "order_id"
    assert ORDER_STATUS_COLUMN == "status"
    assert DELIVERY_DURATION_COLUMN == "delivery_minutes"
    assert DELIVERY_DURATION_TARGET_NAME == "delivery_minutes"


def test_delivery_duration_target_uses_same_name_as_source_column():
    target = build_delivery_duration_target(make_delivery_orders())

    assert target.name == DELIVERY_DURATION_COLUMN


# ---------------------------------------------------------------------------
# Contrato básico do target de tempo de preparo
# ---------------------------------------------------------------------------


def test_build_preparation_time_target_returns_all_orders():
    orders = make_preparation_orders()

    target = build_preparation_time_target(orders)

    assert target.index.tolist() == [101, 102, 103, 104, 105]
    assert target.tolist() == [18.0, 35.5, 42.0, 21.0, 28.0]


def test_build_preparation_time_target_includes_delivered_and_cancelled_orders():
    orders = make_preparation_orders()

    target = build_preparation_time_target(orders)

    assert target.index.tolist() == orders["order_id"].tolist()
    assert 101 in target.index
    assert 104 in target.index
    assert target.notna().all()


def test_build_preparation_time_target_returns_float64_dtype():
    target = build_preparation_time_target(make_preparation_orders())

    assert target.dtype == np.dtype("float64")


def test_build_preparation_time_target_uses_expected_name():
    target = build_preparation_time_target(make_preparation_orders())

    assert target.name == PREPARATION_TIME_TARGET_NAME
    assert target.name == "prep_minutes"


def test_build_preparation_time_target_uses_order_id_as_index():
    target = build_preparation_time_target(make_preparation_orders())

    assert target.index.name == ORDER_ID_COLUMN
    assert target.index.tolist() == [101, 102, 103, 104, 105]


def test_build_preparation_time_target_preserves_original_order():
    orders = make_preparation_orders(
        order_ids=[305, 102, 701, 204],
        statuses=[
            "canceled",
            "delivered",
            "canceled",
            "delivered",
        ],
        preparation_times=[24.5, 32.0, 17.0, 21.5],
    )

    target = build_preparation_time_target(orders)

    assert target.index.tolist() == [305, 102, 701, 204]
    assert target.tolist() == [24.5, 32.0, 17.0, 21.5]


def test_build_preparation_time_target_does_not_use_dataframe_index():
    orders = make_preparation_orders()
    orders.index = [50, 10, 30, 20, 40]

    target = build_preparation_time_target(orders)

    expected_index = pd.Index(
        [101, 102, 103, 104, 105],
        name="order_id",
    )

    pd.testing.assert_index_equal(target.index, expected_index)


def test_build_preparation_time_target_preserves_index_alignment():
    orders = make_preparation_orders(
        order_ids=["order-c", "order-a", "order-b"],
        statuses=["canceled", "delivered", "canceled"],
        preparation_times=[20.0, 35.0, 18.0],
    )

    target = build_preparation_time_target(orders)

    expected_index = pd.Index(
        ["order-c", "order-a", "order-b"],
        name="order_id",
    )

    pd.testing.assert_index_equal(target.index, expected_index)
    assert target.tolist() == [20.0, 35.0, 18.0]


def test_build_preparation_time_target_returns_only_target_values():
    orders = make_preparation_orders()

    orders["delivery_minutes"] = [None, 35.0, 42.0, None, 28.0]
    orders["customer_rating"] = [None, 5, 4, None, 5]
    orders["delivery_fee"] = [5, 7, 8, 6, 9]

    target = build_preparation_time_target(orders)

    assert isinstance(target, pd.Series)
    assert target.name == PREPARATION_TIME_TARGET_NAME
    assert target.tolist() == [18.0, 35.5, 42.0, 21.0, 28.0]


def test_build_preparation_time_target_accepts_only_cancelled_orders():
    orders = make_preparation_orders(
        order_ids=[101, 102, 103],
        statuses=["canceled", "canceled", "canceled"],
        preparation_times=[18.0, 22.5, 30.0],
    )

    target = build_preparation_time_target(orders)

    assert target.index.tolist() == [101, 102, 103]
    assert target.tolist() == [18.0, 22.5, 30.0]


def test_build_preparation_time_target_accepts_only_delivered_orders():
    orders = make_preparation_orders(
        order_ids=[101, 102],
        statuses=["delivered", "delivered"],
        preparation_times=[18.0, 22.5],
    )

    target = build_preparation_time_target(orders)

    assert target.index.tolist() == [101, 102]
    assert target.tolist() == [18.0, 22.5]


def test_build_preparation_time_target_does_not_modify_source_dataframe():
    orders = make_preparation_orders()
    original = orders.copy(deep=True)

    build_preparation_time_target(orders)

    pd.testing.assert_frame_equal(orders, original)


def test_build_preparation_time_target_is_deterministic():
    orders = make_preparation_orders()

    first = build_preparation_time_target(orders)
    second = build_preparation_time_target(orders)

    pd.testing.assert_series_equal(first, second)


# ---------------------------------------------------------------------------
# Validação da tabela de entrada do target de preparo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        [],
        {},
        "orders",
    ],
)
def test_build_preparation_time_target_rejects_non_dataframe_input(
    invalid_input,
):
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        build_preparation_time_target(invalid_input)


def test_build_preparation_time_target_rejects_empty_dataframe():
    orders = pd.DataFrame(
        columns=[
            "order_id",
            "status",
            "prep_minutes",
        ]
    )

    with pytest.raises(ValueError, match="não pode estar vazia"):
        build_preparation_time_target(orders)


@pytest.mark.parametrize(
    "missing_column",
    [
        "order_id",
        "status",
        "prep_minutes",
    ],
)
def test_build_preparation_time_target_rejects_missing_columns(missing_column):
    orders = make_preparation_orders().drop(columns=missing_column)

    with pytest.raises(ValueError, match="colunas obrigatórias"):
        build_preparation_time_target(orders)


def test_build_preparation_time_target_rejects_duplicate_column_names():
    orders = pd.DataFrame(
        [
            [101, "canceled", 18.0, 19.0],
            [102, "delivered", 35.0, 36.0],
        ],
        columns=[
            "order_id",
            "status",
            "prep_minutes",
            "prep_minutes",
        ],
    )

    with pytest.raises(ValueError, match="colunas duplicados"):
        build_preparation_time_target(orders)


# ---------------------------------------------------------------------------
# Integridade dos identificadores do target de preparo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_order_id",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_preparation_time_target_rejects_null_order_ids(invalid_order_id):
    orders = make_preparation_orders(
        order_ids=[101, invalid_order_id, 103],
        statuses=["canceled", "delivered", "canceled"],
        preparation_times=[18.0, 22.0, 30.0],
    )

    with pytest.raises(ValueError, match="order_id.*nulos"):
        build_preparation_time_target(orders)


def test_build_preparation_time_target_rejects_duplicate_order_ids():
    orders = make_preparation_orders(
        order_ids=[101, 102, 101],
        statuses=["canceled", "delivered", "canceled"],
        preparation_times=[18.0, 22.0, 30.0],
    )

    with pytest.raises(ValueError, match="order_id.*duplicados"):
        build_preparation_time_target(orders)


# ---------------------------------------------------------------------------
# Integridade do status do target de preparo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_status",
    [
        "pending",
        "in_transit",
        "cancelled",
        "unknown",
        "",
        " ",
        "canceled ",
        " delivered",
        1,
        0,
    ],
)
def test_build_preparation_time_target_rejects_unknown_status(invalid_status):
    orders = make_preparation_orders(
        statuses=[
            "delivered",
            invalid_status,
            "canceled",
        ],
        preparation_times=[18.0, 22.0, 30.0],
        order_ids=[101, 102, 103],
    )

    with pytest.raises(ValueError, match="valores desconhecidos"):
        build_preparation_time_target(orders)


@pytest.mark.parametrize(
    "missing_status",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_preparation_time_target_rejects_null_status(missing_status):
    orders = make_preparation_orders(
        statuses=[
            "delivered",
            missing_status,
            "canceled",
        ],
        preparation_times=[18.0, 22.0, 30.0],
        order_ids=[101, 102, 103],
    )

    with pytest.raises(ValueError, match="status.*nulos"):
        build_preparation_time_target(orders)


# ---------------------------------------------------------------------------
# Integridade do tempo de preparo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_preparation_time",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_preparation_time_target_rejects_null_preparation_time(
    missing_preparation_time,
):
    orders = make_preparation_orders(
        order_ids=[101, 102],
        statuses=["delivered", "canceled"],
        preparation_times=[18.0, missing_preparation_time],
    )

    with pytest.raises(ValueError, match="prep_minutes.*nulos"):
        build_preparation_time_target(orders)


def test_build_preparation_time_target_rejects_non_numeric_preparation_time():
    orders = make_preparation_orders(
        order_ids=[101, 102],
        statuses=["delivered", "canceled"],
        preparation_times=[18.0, "not-a-number"],
    )

    with pytest.raises(ValueError, match="valores numéricos"):
        build_preparation_time_target(orders)


@pytest.mark.parametrize(
    "invalid_preparation_time",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
    ],
)
def test_build_preparation_time_target_rejects_boolean_preparation_time(
    invalid_preparation_time,
):
    orders = make_preparation_orders(
        order_ids=[101, 102],
        statuses=["delivered", "canceled"],
        preparation_times=[18.0, invalid_preparation_time],
    )

    with pytest.raises(ValueError, match="booleanos"):
        build_preparation_time_target(orders)


@pytest.mark.parametrize(
    "invalid_preparation_time",
    [
        18 + 2j,
        np.complex64(22 + 1j),
        np.complex128(28 + 3j),
    ],
)
def test_build_preparation_time_target_rejects_complex_preparation_time(
    invalid_preparation_time,
):
    orders = make_preparation_orders(
        order_ids=[101, 102],
        statuses=["delivered", "canceled"],
        preparation_times=[18.0, invalid_preparation_time],
    )

    with pytest.raises(ValueError, match="valores complexos"):
        build_preparation_time_target(orders)


@pytest.mark.parametrize(
    "invalid_preparation_time",
    [
        np.inf,
        -np.inf,
    ],
)
def test_build_preparation_time_target_rejects_non_finite_preparation_time(
    invalid_preparation_time,
):
    orders = make_preparation_orders(
        order_ids=[101, 102],
        statuses=["delivered", "canceled"],
        preparation_times=[18.0, invalid_preparation_time],
    )

    with pytest.raises(ValueError, match="valores finitos"):
        build_preparation_time_target(orders)


@pytest.mark.parametrize(
    "invalid_preparation_time",
    [
        0,
        -1,
        -0.1,
    ],
)
def test_build_preparation_time_target_rejects_non_positive_preparation_time(
    invalid_preparation_time,
):
    orders = make_preparation_orders(
        order_ids=[101, 102],
        statuses=["delivered", "canceled"],
        preparation_times=[18.0, invalid_preparation_time],
    )

    with pytest.raises(ValueError, match="estritamente positivos"):
        build_preparation_time_target(orders)


# ---------------------------------------------------------------------------
# Contrato dos nomes de origem do target de preparo
# ---------------------------------------------------------------------------


def test_preparation_time_target_contract_uses_expected_source_columns():
    assert ORDER_ID_COLUMN == "order_id"
    assert ORDER_STATUS_COLUMN == "status"
    assert PREPARATION_TIME_COLUMN == "prep_minutes"
    assert PREPARATION_TIME_TARGET_NAME == "prep_minutes"


def test_preparation_time_target_uses_same_name_as_source_column():
    target = build_preparation_time_target(make_preparation_orders())

    assert target.name == PREPARATION_TIME_COLUMN
