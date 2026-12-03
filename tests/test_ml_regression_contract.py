"""Testes integrados do contrato de regressão de duração de entrega."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.features import (
    build_delivery_feature_frame,
    get_delivery_feature_definitions,
)
from ai_analyst.ml.schemas import (
    FeatureAvailabilityMode,
    PredictionMoment,
)
from ai_analyst.ml.targets import build_delivery_duration_target


@pytest.fixture(scope="module")
def delivery_tables() -> dict[str, pd.DataFrame]:
    """Gera dados reproduzíveis para validar o contrato integrado."""

    return generate_tables(seed=42, n_orders=300)


def build_delivery_regression_xy(
    tables: dict[str, pd.DataFrame],
    orders: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Constrói X e y usando exclusivamente pedidos entregues.

    A seleção é feita antes da construção das features. O target é
    construído a partir da tabela original selecionada e realiza sua
    própria filtragem de pedidos entregues.

    Ambos devem preservar a identidade e a ordem dos pedidos.

    O instante de previsão é ORDER_CREATED. Assim, somente atributos
    operacionais disponíveis na criação do pedido são utilizados.
    """

    selected_orders = tables["orders"] if orders is None else orders

    delivered_orders = selected_orders.loc[
        selected_orders["status"].eq("delivered")
    ].copy()

    features = build_delivery_feature_frame(
        delivered_orders,
        tables["restaurants"],
        tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    target = build_delivery_duration_target(selected_orders)

    return features, target


# ---------------------------------------------------------------------------
# Estrutura da matriz preditora
# ---------------------------------------------------------------------------


def test_delivery_regression_features_match_order_created_catalog(
    delivery_tables,
):
    features, _ = build_delivery_regression_xy(delivery_tables)

    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
    )

    expected_columns = tuple(definition.name for definition in definitions)

    assert tuple(features.columns) == expected_columns


def test_delivery_regression_features_contain_twelve_columns(delivery_tables):
    features, _ = build_delivery_regression_xy(delivery_tables)

    assert features.shape[1] == 12


def test_delivery_regression_features_are_available_at_order_creation():
    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
    )

    assert all(
        definition.available_at is PredictionMoment.ORDER_CREATED
        for definition in definitions
    )

    assert all(
        definition.availability_mode is FeatureAvailabilityMode.OPERATIONAL
        for definition in definitions
    )


def test_delivery_regression_features_exclude_conditional_information(
    delivery_tables,
):
    features, _ = build_delivery_regression_xy(delivery_tables)

    conditional_columns = {
        "distance_km",
        "vehicle",
    }

    assert conditional_columns.isdisjoint(features.columns)


def test_delivery_regression_features_exclude_future_information(
    delivery_tables,
):
    features, _ = build_delivery_regression_xy(delivery_tables)

    forbidden_columns = {
        "distance_km",
        "vehicle",
        "prep_minutes",
        "is_raining",
    }

    assert forbidden_columns.isdisjoint(features.columns)


def test_delivery_regression_features_exclude_identifiers_and_outcomes(
    delivery_tables,
):
    features, _ = build_delivery_regression_xy(delivery_tables)

    forbidden_columns = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "courier_id",
        "status",
        "delivery_minutes",
        "customer_rating",
    }

    assert forbidden_columns.isdisjoint(features.columns)
    assert features.index.name == "order_id"


# ---------------------------------------------------------------------------
# Estrutura da variável-alvo
# ---------------------------------------------------------------------------


def test_delivery_duration_target_is_named_and_float64(delivery_tables):
    _, target = build_delivery_regression_xy(delivery_tables)

    assert target.name == "delivery_minutes"
    assert target.dtype == pd.api.types.pandas_dtype("float64")


def test_delivery_duration_target_contains_only_positive_values(delivery_tables):
    _, target = build_delivery_regression_xy(delivery_tables)

    assert target.notna().all()
    assert (target > 0).all()


def test_delivery_duration_target_matches_original_delivery_values(
    delivery_tables,
):
    orders = delivery_tables["orders"]

    delivered_orders = orders.loc[orders["status"].eq("delivered")]

    _, target = build_delivery_regression_xy(delivery_tables)

    expected = delivered_orders["delivery_minutes"].astype("float64")

    expected.index = pd.Index(
        delivered_orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    expected.name = "delivery_minutes"

    assert_series_equal(target, expected)


def test_delivery_duration_target_uses_only_delivered_order_ids(
    delivery_tables,
):
    orders = delivery_tables["orders"]

    delivered_ids = set(
        orders.loc[
            orders["status"].eq("delivered"),
            "order_id",
        ]
    )

    canceled_ids = set(
        orders.loc[
            orders["status"].eq("canceled"),
            "order_id",
        ]
    )

    _, target = build_delivery_regression_xy(delivery_tables)

    assert set(target.index) == delivered_ids
    assert set(target.index).isdisjoint(canceled_ids)


# ---------------------------------------------------------------------------
# Alinhamento entre X e y
# ---------------------------------------------------------------------------


def test_delivery_regression_features_and_target_have_same_index(
    delivery_tables,
):
    features, target = build_delivery_regression_xy(delivery_tables)

    assert features.index.equals(target.index)
    assert features.index.name == "order_id"
    assert target.index.name == "order_id"


def test_delivery_regression_features_and_target_have_same_row_count(
    delivery_tables,
):
    features, target = build_delivery_regression_xy(delivery_tables)

    delivered_count = delivery_tables["orders"]["status"].eq("delivered").sum()

    assert len(features) == len(target)
    assert len(features) == delivered_count


def test_delivery_regression_contract_excludes_cancelled_rows_from_predictors(
    delivery_tables,
):
    orders = delivery_tables["orders"]

    canceled_ids = set(
        orders.loc[
            orders["status"].eq("canceled"),
            "order_id",
        ]
    )

    features, _ = build_delivery_regression_xy(delivery_tables)

    assert set(features.index).isdisjoint(canceled_ids)


def test_delivery_regression_contract_preserves_reordered_subset(
    delivery_tables,
):
    orders = delivery_tables["orders"]

    selected_orders = orders.iloc[[25, 3, 17, 1, 70]].copy()

    delivered_orders = selected_orders.loc[selected_orders["status"].eq("delivered")]

    if delivered_orders.empty:
        pytest.skip("O subconjunto selecionado não contém pedidos entregues.")

    features, target = build_delivery_regression_xy(
        delivery_tables,
        selected_orders,
    )

    expected_index = pd.Index(
        delivered_orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    assert features.index.equals(expected_index)
    assert target.index.equals(expected_index)
    assert features.index.equals(target.index)


def test_delivery_regression_contract_preserves_non_default_dataframe_index(
    delivery_tables,
):
    orders = delivery_tables["orders"].iloc[[10, 2, 5, 1]].copy()
    orders.index = [100, 200, 300, 400]

    delivered_orders = orders.loc[orders["status"].eq("delivered")]

    if delivered_orders.empty:
        pytest.skip("O subconjunto selecionado não contém pedidos entregues.")

    features, target = build_delivery_regression_xy(
        delivery_tables,
        orders,
    )

    expected_index = pd.Index(
        delivered_orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    assert features.index.equals(expected_index)
    assert target.index.equals(expected_index)


# ---------------------------------------------------------------------------
# Integridade das tabelas originais
# ---------------------------------------------------------------------------


def test_delivery_regression_contract_does_not_modify_source_tables(
    delivery_tables,
):
    snapshots = {
        name: dataframe.copy(deep=True) for name, dataframe in delivery_tables.items()
    }

    build_delivery_regression_xy(delivery_tables)

    for name, original in snapshots.items():
        assert_frame_equal(
            delivery_tables[name],
            original,
        )


def test_delivery_regression_contract_does_not_include_target_in_predictors(
    delivery_tables,
):
    orders = delivery_tables["orders"]

    features, target = build_delivery_regression_xy(delivery_tables)

    assert "delivery_minutes" in orders.columns
    assert "delivery_minutes" not in features.columns
    assert target.name == "delivery_minutes"

    expected_ids = orders.loc[
        orders["status"].eq("delivered"),
        "order_id",
    ].tolist()

    assert target.index.tolist() == expected_ids


def test_delivery_regression_contract_does_not_expose_status_as_feature(
    delivery_tables,
):
    orders = delivery_tables["orders"]

    features, target = build_delivery_regression_xy(delivery_tables)

    assert "status" in orders.columns
    assert "status" not in features.columns

    assert set(features.index).issubset(
        set(
            orders.loc[
                orders["status"].eq("delivered"),
                "order_id",
            ]
        )
    )

    assert target.index.equals(features.index)
