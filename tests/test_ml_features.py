"""Testes de engenharia de atributos do módulo de Machine Learning."""

from datetime import date

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.features import (
    build_delivery_feature_frame,
    get_delivery_feature_definitions,
)
from ai_analyst.ml.schemas import PredictionMoment


@pytest.fixture(scope="module")
def delivery_tables() -> dict[str, pd.DataFrame]:
    """Gera um dataset pequeno e reproduzível para os testes."""

    return generate_tables(seed=42, n_orders=300)


# ---------------------------------------------------------------------------
# Catálogo e disponibilidade temporal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prediction_moment", "expected_count"),
    [
        (PredictionMoment.ORDER_CREATED, 12),
        (PredictionMoment.COURIER_ASSIGNED, 14),
        (PredictionMoment.RESTAURANT_DEPARTURE, 15),
    ],
)
def test_feature_catalog_returns_expected_features(
    prediction_moment,
    expected_count,
):
    definitions = get_delivery_feature_definitions(prediction_moment)

    assert len(definitions) == expected_count
    assert len({feature.name for feature in definitions}) == expected_count


def test_feature_catalog_matches_created_order_matrix(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    definitions = get_delivery_feature_definitions(PredictionMoment.ORDER_CREATED)

    assert tuple(feature.name for feature in definitions) == tuple(features.columns)


def test_feature_catalog_matches_assigned_courier_matrix(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.COURIER_ASSIGNED,
    )

    definitions = get_delivery_feature_definitions(PredictionMoment.COURIER_ASSIGNED)

    assert tuple(feature.name for feature in definitions) == tuple(features.columns)


def test_feature_catalog_matches_restaurant_departure_matrix(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
    )

    definitions = get_delivery_feature_definitions(
        PredictionMoment.RESTAURANT_DEPARTURE
    )

    assert tuple(feature.name for feature in definitions) == tuple(features.columns)


def test_retrospective_feature_is_excluded_by_default():
    definitions = get_delivery_feature_definitions(
        PredictionMoment.RESTAURANT_DEPARTURE
    )

    assert "is_raining" not in {feature.name for feature in definitions}


def test_retrospective_feature_requires_explicit_authorization():
    definitions = get_delivery_feature_definitions(
        PredictionMoment.RESTAURANT_DEPARTURE,
        allow_retrospective_features=True,
    )

    names = {feature.name for feature in definitions}

    assert "is_raining" in names
    assert len(definitions) == 16


def test_retrospective_feature_is_excluded_even_at_delivery_completion():
    definitions = get_delivery_feature_definitions(PredictionMoment.DELIVERY_COMPLETED)

    assert "is_raining" not in {feature.name for feature in definitions}


def test_retrospective_feature_can_be_requested_for_earlier_moment():
    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
        allow_retrospective_features=True,
    )

    assert "is_raining" in {feature.name for feature in definitions}


def test_forecast_origin_is_rejected_for_order_features():
    with pytest.raises(ValueError, match="FORECAST_ORIGIN"):
        get_delivery_feature_definitions(PredictionMoment.FORECAST_ORIGIN)


def test_invalid_prediction_moment_is_rejected():
    with pytest.raises(ValueError, match="prediction_moment"):
        get_delivery_feature_definitions("unknown_moment")


def test_retrospective_authorization_must_be_boolean():
    with pytest.raises(TypeError, match="booleano"):
        get_delivery_feature_definitions(
            PredictionMoment.RESTAURANT_DEPARTURE,
            allow_retrospective_features="yes",
        )


# ---------------------------------------------------------------------------
# Construção das matrizes de atributos
# ---------------------------------------------------------------------------


def test_build_created_order_features(delivery_tables):
    orders = delivery_tables["orders"]

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    assert len(features) == len(orders)
    assert len(features.columns) == 12
    assert features.index.name == "order_id"

    assert "order_hour" in features.columns
    assert "order_day_of_week" in features.columns
    assert "restaurant_category" in features.columns
    assert "restaurant_avg_rating" in features.columns

    assert "distance_km" not in features.columns
    assert "vehicle" not in features.columns
    assert "prep_minutes" not in features.columns
    assert "is_raining" not in features.columns


def test_build_assigned_courier_features(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.COURIER_ASSIGNED,
    )

    assert len(features.columns) == 14
    assert "distance_km" in features.columns
    assert "vehicle" in features.columns
    assert "prep_minutes" not in features.columns
    assert "is_raining" not in features.columns


def test_build_restaurant_departure_features(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
    )

    assert len(features.columns) == 15
    assert "prep_minutes" in features.columns
    assert "distance_km" in features.columns
    assert "vehicle" in features.columns
    assert "is_raining" not in features.columns


def test_build_retrospective_features(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
        allow_retrospective_features=True,
    )

    assert len(features.columns) == 16
    assert "is_raining" in features.columns


def test_created_order_features_do_not_require_couriers(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        couriers=None,
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    assert len(features) == len(delivery_tables["orders"])


def test_assigned_courier_features_require_couriers(delivery_tables):
    with pytest.raises(ValueError, match="couriers"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            couriers=None,
            prediction_moment=PredictionMoment.COURIER_ASSIGNED,
        )


def test_restaurant_departure_features_require_couriers(delivery_tables):
    with pytest.raises(ValueError, match="couriers"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            couriers=None,
            prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
        )


def test_build_preserves_order_id_as_index(delivery_tables):
    orders = delivery_tables["orders"]

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    expected_index = pd.Index(
        orders["order_id"].to_numpy(),
        name="order_id",
    )

    assert features.index.equals(expected_index)
    assert features.index.is_unique


def test_build_preserves_original_row_order_after_merges(delivery_tables):
    orders = delivery_tables["orders"].iloc[[10, 2, 5]].copy()

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    expected_index = pd.Index(
        orders["order_id"].to_numpy(),
        name="order_id",
    )

    assert features.index.equals(expected_index)


def test_vehicle_values_match_courier_dimension(delivery_tables):
    orders = delivery_tables["orders"]
    couriers = delivery_tables["couriers"]

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        couriers,
        prediction_moment=PredictionMoment.COURIER_ASSIGNED,
    )

    vehicle_lookup = couriers.set_index("courier_id")["vehicle"]
    expected = orders["courier_id"].map(vehicle_lookup)

    expected.index = features.index
    expected.name = "vehicle"

    assert_series_equal(features["vehicle"], expected)


def test_distance_values_match_orders(delivery_tables):
    orders = delivery_tables["orders"]

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.COURIER_ASSIGNED,
    )

    expected = orders["distance_km"].reset_index(drop=True)
    actual = features["distance_km"].reset_index(drop=True)

    assert_series_equal(actual, expected)


# ---------------------------------------------------------------------------
# Derivação dos atributos
# ---------------------------------------------------------------------------


def test_temporal_features_are_derived_from_order_timestamp(delivery_tables):
    orders = delivery_tables["orders"]

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    first_order = orders.iloc[0]
    first_features = features.iloc[0]
    timestamp = pd.Timestamp(first_order["order_ts"])

    assert first_features["order_hour"] == timestamp.hour
    assert first_features["order_day_of_week"] == timestamp.day_of_week
    assert first_features["order_month"] == timestamp.month
    assert first_features["is_weekend"] == (timestamp.day_of_week >= 5)


def test_customer_tenure_is_derived_from_signup_date(delivery_tables):
    orders = delivery_tables["orders"]
    customers = delivery_tables["customers"]

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        customers,
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    first_order = orders.iloc[0]
    signup_date = customers.loc[
        customers["customer_id"] == first_order["customer_id"],
        "signup_date",
    ].iloc[0]

    expected_days = (
        pd.Timestamp(first_order["order_ts"]) - pd.Timestamp(signup_date)
    ).days

    assert features.iloc[0]["customer_tenure_days"] == expected_days


def test_customer_tenure_is_non_negative_integer(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    assert features["customer_tenure_days"].ge(0).all()
    assert pd.api.types.is_integer_dtype(features["customer_tenure_days"])


def test_identifiers_and_outcomes_are_not_predictors(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
        allow_retrospective_features=True,
    )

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


def test_feature_frame_does_not_modify_input_tables(delivery_tables):
    orders = delivery_tables["orders"].copy(deep=True)
    restaurants = delivery_tables["restaurants"].copy(deep=True)
    customers = delivery_tables["customers"].copy(deep=True)
    couriers = delivery_tables["couriers"].copy(deep=True)

    snapshots = {
        "orders": orders.copy(deep=True),
        "restaurants": restaurants.copy(deep=True),
        "customers": customers.copy(deep=True),
        "couriers": couriers.copy(deep=True),
    }

    build_delivery_feature_frame(
        orders,
        restaurants,
        customers,
        couriers,
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
    )

    assert_frame_equal(orders, snapshots["orders"])
    assert_frame_equal(restaurants, snapshots["restaurants"])
    assert_frame_equal(customers, snapshots["customers"])
    assert_frame_equal(couriers, snapshots["couriers"])


# ---------------------------------------------------------------------------
# Validação das entradas principais
# ---------------------------------------------------------------------------


def test_orders_must_be_dataframe(delivery_tables):
    with pytest.raises(TypeError, match="orders"):
        build_delivery_feature_frame(
            [],
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_cannot_be_empty(delivery_tables):
    with pytest.raises(ValueError, match="vazia"):
        build_delivery_feature_frame(
            delivery_tables["orders"].iloc[0:0],
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


@pytest.mark.parametrize(
    "missing_column",
    [
        "items_total",
        "payment_method",
        "restaurant_id",
        "customer_id",
    ],
)
def test_orders_reject_missing_required_columns(delivery_tables, missing_column):
    orders = delivery_tables["orders"].drop(columns=[missing_column])

    with pytest.raises(ValueError, match=missing_column):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_reject_duplicate_column_names(delivery_tables):
    orders = delivery_tables["orders"]

    duplicated = pd.concat(
        [orders, orders[["items_total"]]],
        axis=1,
    )

    with pytest.raises(ValueError, match="duplicados"):
        build_delivery_feature_frame(
            duplicated,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_reject_duplicate_order_ids(delivery_tables):
    orders = delivery_tables["orders"].copy()

    orders.loc[orders.index[1], "order_id"] = orders.iloc[0]["order_id"]

    with pytest.raises(ValueError, match="duplicados"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_reject_null_order_ids(delivery_tables):
    orders = delivery_tables["orders"].copy()
    orders.loc[orders.index[0], "order_id"] = None

    with pytest.raises(ValueError, match="nulos"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_reject_invalid_timestamps(delivery_tables):
    orders = delivery_tables["orders"].copy()
    orders["order_ts"] = orders["order_ts"].astype(object)
    orders.loc[orders.index[0], "order_ts"] = "invalid-date"

    with pytest.raises(ValueError, match="datas inválidas"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_reject_missing_timestamps(delivery_tables):
    orders = delivery_tables["orders"].copy()
    orders.loc[orders.index[0], "order_ts"] = pd.NaT

    with pytest.raises(ValueError, match="datas ausentes"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_reject_reserved_internal_columns(delivery_tables):
    orders = delivery_tables["orders"].copy()
    orders["__ml_feature_row_position__"] = 0

    with pytest.raises(ValueError, match="reservada"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_reject_reserved_merge_indicator_column(delivery_tables):
    orders = delivery_tables["orders"].copy()
    orders["__ml_feature_merge_status__"] = "both"

    with pytest.raises(ValueError, match="reservada"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_reject_collision_with_restaurant_feature_alias(delivery_tables):
    orders = delivery_tables["orders"].copy()
    orders["restaurant_category"] = "unexpected"

    with pytest.raises(ValueError, match="restaurant_category"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


# ---------------------------------------------------------------------------
# Integridade da dimensão de restaurantes
# ---------------------------------------------------------------------------


def test_restaurants_must_be_dataframe(delivery_tables):
    with pytest.raises(TypeError, match="restaurants"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            None,
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_restaurants_reject_missing_required_columns(delivery_tables):
    restaurants = delivery_tables["restaurants"].drop(columns=["category"])

    with pytest.raises(ValueError, match="category"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            restaurants,
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_restaurants_reject_duplicate_keys(delivery_tables):
    restaurants = delivery_tables["restaurants"]
    duplicated = pd.concat(
        [restaurants, restaurants.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicados"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            duplicated,
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_restaurants_reject_null_keys(delivery_tables):
    restaurants = delivery_tables["restaurants"].copy()
    restaurants.loc[restaurants.index[0], "restaurant_id"] = None

    with pytest.raises(ValueError, match="nulos"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            restaurants,
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_restaurants_reject_unmatched_order_relationship(delivery_tables):
    orders = delivery_tables["orders"].copy()
    restaurants = delivery_tables["restaurants"].copy()

    missing_restaurant_id = orders.iloc[0]["restaurant_id"]

    restaurants = restaurants.loc[restaurants["restaurant_id"] != missing_restaurant_id]

    with pytest.raises(ValueError, match="sem correspondência"):
        build_delivery_feature_frame(
            orders,
            restaurants,
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


# ---------------------------------------------------------------------------
# Integridade da dimensão de clientes
# ---------------------------------------------------------------------------


def test_customers_reject_missing_required_columns(delivery_tables):
    customers = delivery_tables["customers"].drop(columns=["signup_date"])

    with pytest.raises(ValueError, match="signup_date"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            delivery_tables["restaurants"],
            customers,
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_customers_reject_duplicate_keys(delivery_tables):
    customers = delivery_tables["customers"]
    duplicated = pd.concat(
        [customers, customers.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicados"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            delivery_tables["restaurants"],
            duplicated,
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_customers_reject_unmatched_order_relationship(delivery_tables):
    orders = delivery_tables["orders"].copy()

    orders.loc[orders.index[0], "customer_id"] = 999_999

    with pytest.raises(ValueError, match="sem correspondência"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_customers_reject_signup_after_order_date(delivery_tables):
    orders = delivery_tables["orders"]
    customers = delivery_tables["customers"].copy()

    first_customer_id = orders.iloc[0]["customer_id"]

    customer_index = customers.index[customers["customer_id"] == first_customer_id][0]

    customers.loc[customer_index, "signup_date"] = date(2030, 1, 1)

    with pytest.raises(ValueError, match="anterior ao cadastro"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            customers,
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_customers_reject_incompatible_timezones(delivery_tables):
    orders = delivery_tables["orders"].copy()
    orders["order_ts"] = pd.to_datetime(
        orders["order_ts"],
        utc=True,
    )

    with pytest.raises(ValueError, match="fusos horários compatíveis"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


# ---------------------------------------------------------------------------
# Integridade da dimensão de entregadores
# ---------------------------------------------------------------------------


def test_assigned_orders_reject_missing_courier_id(delivery_tables):
    orders = delivery_tables["orders"].drop(columns=["courier_id"])

    with pytest.raises(ValueError, match="courier_id"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            delivery_tables["couriers"],
            prediction_moment=PredictionMoment.COURIER_ASSIGNED,
        )


def test_couriers_reject_missing_required_columns(delivery_tables):
    couriers = delivery_tables["couriers"].drop(columns=["vehicle"])

    with pytest.raises(ValueError, match="vehicle"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            couriers,
            prediction_moment=PredictionMoment.COURIER_ASSIGNED,
        )


def test_couriers_reject_duplicate_keys(delivery_tables):
    couriers = delivery_tables["couriers"]
    duplicated = pd.concat(
        [couriers, couriers.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicados"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            duplicated,
            prediction_moment=PredictionMoment.COURIER_ASSIGNED,
        )


def test_couriers_reject_unmatched_order_relationship(delivery_tables):
    orders = delivery_tables["orders"].copy()

    orders.loc[orders.index[0], "courier_id"] = 999_999

    with pytest.raises(ValueError, match="sem correspondência"):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            delivery_tables["couriers"],
            prediction_moment=PredictionMoment.COURIER_ASSIGNED,
        )


def test_courier_dimension_rejects_reserved_merge_column(delivery_tables):
    couriers = delivery_tables["couriers"].copy()
    couriers["__ml_feature_merge_status__"] = "both"

    with pytest.raises(ValueError, match="reservada"):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            couriers,
            prediction_moment=PredictionMoment.COURIER_ASSIGNED,
        )
