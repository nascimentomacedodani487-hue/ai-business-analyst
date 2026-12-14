"""Testes integrados do contrato de classificação de cancelamentos."""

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
from ai_analyst.ml.targets import build_cancellation_target


@pytest.fixture(scope="module")
def delivery_tables() -> dict[str, pd.DataFrame]:
    """Gera dados reproduzíveis para validar o contrato integrado."""

    return generate_tables(seed=42, n_orders=300)


def build_cancellation_xy(
    tables: dict[str, pd.DataFrame],
    orders: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Constrói X e y utilizando o mesmo conjunto e a mesma ordem de pedidos."""

    selected_orders = tables["orders"] if orders is None else orders

    features = build_delivery_feature_frame(
        selected_orders,
        tables["restaurants"],
        tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    target = build_cancellation_target(selected_orders)

    return features, target


# ---------------------------------------------------------------------------
# Estrutura da matriz preditora
# ---------------------------------------------------------------------------


def test_cancellation_features_contain_exactly_twelve_columns(delivery_tables):
    features, _ = build_cancellation_xy(delivery_tables)

    assert features.shape[1] == 12


def test_cancellation_features_match_order_created_catalog(delivery_tables):
    features, _ = build_cancellation_xy(delivery_tables)

    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
    )

    expected_columns = tuple(definition.name for definition in definitions)

    assert tuple(features.columns) == expected_columns


def test_cancellation_features_are_available_at_order_creation():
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


def test_cancellation_features_exclude_future_information(delivery_tables):
    features, _ = build_cancellation_xy(delivery_tables)

    forbidden_columns = {
        "distance_km",
        "vehicle",
        "prep_minutes",
        "is_raining",
    }

    assert forbidden_columns.isdisjoint(features.columns)


def test_cancellation_features_exclude_identifiers_and_outcomes(delivery_tables):
    features, _ = build_cancellation_xy(delivery_tables)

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


def test_cancellation_target_is_named_and_uses_int8(delivery_tables):
    _, target = build_cancellation_xy(delivery_tables)

    assert target.name == "is_canceled"
    assert target.dtype == pd.api.types.pandas_dtype("int8")


def test_cancellation_target_contains_only_binary_values(delivery_tables):
    _, target = build_cancellation_xy(delivery_tables)

    assert set(target.unique()).issubset({0, 1})


def test_cancellation_target_matches_original_order_status(delivery_tables):
    orders = delivery_tables["orders"]

    _, target = build_cancellation_xy(delivery_tables)

    expected = orders["status"].eq("canceled").astype("int8")

    expected.index = pd.Index(
        orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    expected.name = "is_canceled"

    assert_series_equal(target, expected)


# ---------------------------------------------------------------------------
# Alinhamento entre X e y
# ---------------------------------------------------------------------------


def test_cancellation_features_and_target_have_same_index(delivery_tables):
    features, target = build_cancellation_xy(delivery_tables)

    assert features.index.equals(target.index)
    assert features.index.name == "order_id"
    assert target.index.name == "order_id"


def test_cancellation_features_and_target_have_same_row_count(delivery_tables):
    features, target = build_cancellation_xy(delivery_tables)

    assert len(features) == len(target)
    assert len(features) == len(delivery_tables["orders"])


def test_cancellation_contract_preserves_reordered_subset(delivery_tables):
    orders = delivery_tables["orders"].iloc[[25, 3, 17, 1, 70]].copy()

    features, target = build_cancellation_xy(
        delivery_tables,
        orders,
    )

    expected_index = pd.Index(
        orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    assert features.index.equals(expected_index)
    assert target.index.equals(expected_index)
    assert features.index.equals(target.index)


def test_cancellation_contract_preserves_non_default_dataframe_index(
    delivery_tables,
):
    orders = delivery_tables["orders"].iloc[[10, 2, 5, 1]].copy()
    orders.index = [100, 200, 300, 400]

    features, target = build_cancellation_xy(
        delivery_tables,
        orders,
    )

    expected_index = pd.Index(
        orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    assert features.index.equals(expected_index)
    assert target.index.equals(expected_index)


# ---------------------------------------------------------------------------
# Integridade das tabelas originais
# ---------------------------------------------------------------------------


def test_cancellation_contract_does_not_modify_source_tables(delivery_tables):
    snapshots = {
        name: dataframe.copy(deep=True) for name, dataframe in delivery_tables.items()
    }

    build_cancellation_xy(delivery_tables)

    for name, original in snapshots.items():
        assert_frame_equal(
            delivery_tables[name],
            original,
        )


def test_cancellation_contract_does_not_include_status_in_predictors(
    delivery_tables,
):
    orders = delivery_tables["orders"]

    features, target = build_cancellation_xy(delivery_tables)

    assert "status" in orders.columns
    assert "status" not in features.columns
    assert target.name == "is_canceled"

    # A origem do target permanece na tabela original,
    # mas não é exposta como variável preditora.
    assert target.tolist() == (orders["status"].eq("canceled").astype("int8").tolist())
