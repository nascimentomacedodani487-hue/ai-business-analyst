"""Testes de engenharia de atributos do módulo de Machine Learning."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.features import (
    PREPARATION_PEAK_HOURS,
    build_delivery_feature_frame,
    build_preparation_feature_frame,
    get_delivery_feature_definitions,
    get_preparation_feature_definitions,
)
from ai_analyst.ml.schemas import FeatureAvailabilityMode, PredictionMoment


@pytest.fixture(scope="module")
def delivery_tables() -> dict[str, pd.DataFrame]:
    """Gera um dataset pequeno e reproduzível para os testes."""

    return generate_tables(seed=42, n_orders=300)


def _invalid_datetime_series(index: pd.Index, kind: str) -> pd.Series:
    """Cria uma série com valores que não devem ser aceitos como datas."""

    size = len(index)

    if kind == "integer":
        return pd.Series(
            np.arange(size, dtype=np.int64),
            index=index,
            dtype="int64",
        )

    if kind == "float":
        return pd.Series(
            np.arange(size, dtype=np.float64),
            index=index,
            dtype="float64",
        )

    if kind == "boolean":
        return pd.Series(
            [position % 2 == 0 for position in range(size)],
            index=index,
            dtype="bool",
        )

    if kind == "object_numeric":
        return pd.Series(
            list(range(size)),
            index=index,
            dtype=object,
        )

    if kind == "mixed_object":
        values = ["2025-01-01", *range(1, size)]

        return pd.Series(
            values,
            index=index,
            dtype=object,
        )

    raise ValueError(f"Tipo de teste desconhecido: {kind}")


def make_preparation_feature_tables(
    hours: list[int] | None = None,
    order_ids: list[int] | None = None,
    restaurant_ids: list[int] | None = None,
    *,
    include_outcomes: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cria pedidos e restaurantes mínimos para os testes de preparo."""

    default_hours = [11, 12, 13, 18, 19, 20, 21]

    if hours is None:
        if order_ids is not None:
            inferred_size = len(order_ids)
        elif restaurant_ids is not None:
            inferred_size = len(restaurant_ids)
        else:
            inferred_size = len(default_hours)

        hours = [
            default_hours[position % len(default_hours)]
            for position in range(inferred_size)
        ]

    if order_ids is None:
        order_ids = list(range(101, 101 + len(hours)))

    if restaurant_ids is None:
        restaurant_ids = [100 + position % 3 for position in range(len(hours))]

    if not (len(hours) == len(order_ids) == len(restaurant_ids)):
        raise ValueError("As listas de dados de teste devem ter o mesmo tamanho.")

    base_timestamp = pd.Timestamp("2025-01-15")

    orders = pd.DataFrame(
        {
            "order_id": order_ids,
            "order_ts": [base_timestamp + pd.Timedelta(hours=hour) for hour in hours],
            "restaurant_id": restaurant_ids,
        }
    )

    if include_outcomes:
        orders["status"] = [
            "canceled" if position % 2 == 0 else "delivered"
            for position in range(len(hours))
        ]
        orders["prep_minutes"] = [18.0 + position for position in range(len(hours))]

    category_lookup = {
        100: "Pizza",
        200: "Burger",
        300: "Japanese",
    }

    unique_restaurant_ids = list(dict.fromkeys(restaurant_ids))

    restaurants = pd.DataFrame(
        {
            "restaurant_id": unique_restaurant_ids,
            "category": [
                category_lookup.get(restaurant_id, "Brazilian")
                for restaurant_id in unique_restaurant_ids
            ],
        }
    )

    return orders, restaurants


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


def test_delivery_completed_catalog_excludes_retrospective_feature_by_default():
    definitions = get_delivery_feature_definitions(PredictionMoment.DELIVERY_COMPLETED)

    names = {feature.name for feature in definitions}

    assert len(definitions) == 15
    assert "distance_km" in names
    assert "vehicle" in names
    assert "prep_minutes" in names
    assert "is_raining" not in names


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


def test_build_delivery_completed_features(delivery_tables):
    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.DELIVERY_COMPLETED,
    )

    assert len(features.columns) == 15
    assert "distance_km" in features.columns
    assert "vehicle" in features.columns
    assert "prep_minutes" in features.columns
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


def test_retrospective_rain_values_preserve_original_order(delivery_tables):
    orders = delivery_tables["orders"].iloc[[10, 2, 5]].copy()

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        delivery_tables["couriers"],
        prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
        allow_retrospective_features=True,
    )

    expected = pd.Series(
        orders["is_raining"].to_numpy(copy=True),
        index=features.index,
        name="is_raining",
    )

    assert_series_equal(features["is_raining"], expected)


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


@pytest.mark.parametrize(
    ("elapsed", "expected_days"),
    [
        pytest.param(
            pd.Timedelta(hours=23, minutes=59),
            0,
            id="less-than-one-complete-day",
        ),
        pytest.param(
            pd.Timedelta(days=1),
            1,
            id="exactly-one-complete-day",
        ),
        pytest.param(
            pd.Timedelta(days=1, hours=23, minutes=59),
            1,
            id="almost-two-complete-days",
        ),
        pytest.param(
            pd.Timedelta(days=2),
            2,
            id="exactly-two-complete-days",
        ),
    ],
)
def test_customer_tenure_counts_only_complete_elapsed_days(
    delivery_tables,
    elapsed,
    expected_days,
):
    orders = delivery_tables["orders"].iloc[[0]].copy()
    customers = delivery_tables["customers"].copy()

    order = orders.iloc[0]
    order_timestamp = pd.Timestamp(order["order_ts"])
    customer_id = order["customer_id"]

    customer_index = customers.index[customers["customer_id"] == customer_id][0]

    customers.loc[customer_index, "signup_date"] = order_timestamp - elapsed

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        customers,
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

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


def test_assigned_orders_reject_null_courier_id(delivery_tables):
    orders = delivery_tables["orders"].copy()
    orders.loc[orders.index[0], "courier_id"] = pd.NA

    with pytest.raises(ValueError, match="sem correspondência"):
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


# ---------------------------------------------------------------------------
# Validação explícita dos tipos de dados temporais
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_kind",
    [
        "integer",
        "float",
        "boolean",
        "object_numeric",
        "mixed_object",
    ],
)
def test_orders_reject_numeric_or_incompatible_timestamp_values(
    delivery_tables,
    invalid_kind,
):
    orders = delivery_tables["orders"].copy()

    orders["order_ts"] = _invalid_datetime_series(
        orders.index,
        invalid_kind,
    )

    with pytest.raises(
        ValueError,
        match="numéricos|datas explícitas",
    ):
        build_delivery_feature_frame(
            orders,
            delivery_tables["restaurants"],
            delivery_tables["customers"],
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


@pytest.mark.parametrize(
    "invalid_kind",
    [
        "integer",
        "float",
        "boolean",
        "object_numeric",
        "mixed_object",
    ],
)
def test_customers_reject_numeric_or_incompatible_signup_date_values(
    delivery_tables,
    invalid_kind,
):
    customers = delivery_tables["customers"].copy()

    customers["signup_date"] = _invalid_datetime_series(
        customers.index,
        invalid_kind,
    )

    with pytest.raises(
        ValueError,
        match="numéricos|datas explícitas",
    ):
        build_delivery_feature_frame(
            delivery_tables["orders"],
            delivery_tables["restaurants"],
            customers,
            prediction_moment=PredictionMoment.ORDER_CREATED,
        )


def test_orders_accept_explicit_date_strings_in_object_column(delivery_tables):
    orders = delivery_tables["orders"].copy()

    orders["order_ts"] = (
        orders["order_ts"]
        .map(lambda value: pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S"))
        .astype(object)
    )

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    assert len(features) == len(orders)
    assert features["order_hour"].between(0, 23).all()


def test_customers_accept_explicit_signup_date_strings_in_object_column(
    delivery_tables,
):
    customers = delivery_tables["customers"].copy()

    customers["signup_date"] = (
        customers["signup_date"]
        .map(lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
        .astype(object)
    )

    features = build_delivery_feature_frame(
        delivery_tables["orders"],
        delivery_tables["restaurants"],
        customers,
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    assert len(features) == len(delivery_tables["orders"])
    assert features["customer_tenure_days"].ge(0).all()


# ---------------------------------------------------------------------------
# Catálogo específico de features para previsão do preparo
# ---------------------------------------------------------------------------


def test_preparation_feature_catalog_contains_only_approved_features():
    definitions = get_preparation_feature_definitions()

    assert tuple(feature.name for feature in definitions) == (
        "restaurant_category",
        "is_peak",
    )


def test_preparation_feature_catalog_has_unique_names():
    definitions = get_preparation_feature_definitions()

    names = [feature.name for feature in definitions]

    assert len(names) == len(set(names))


def test_preparation_feature_catalog_uses_order_created_moment():
    definitions = get_preparation_feature_definitions()

    assert all(
        feature.available_at is PredictionMoment.ORDER_CREATED
        for feature in definitions
    )


def test_preparation_feature_catalog_uses_operational_features():
    definitions = get_preparation_feature_definitions()

    assert all(
        feature.availability_mode is FeatureAvailabilityMode.OPERATIONAL
        for feature in definitions
    )


def test_preparation_feature_catalog_does_not_include_target_or_retrospective_data():
    definitions = get_preparation_feature_definitions()

    names = {feature.name for feature in definitions}

    forbidden_features = {
        "prep_minutes",
        "status",
        "delivery_minutes",
        "is_raining",
        "distance_km",
        "vehicle",
    }

    assert forbidden_features.isdisjoint(names)


def test_preparation_peak_hours_match_generator_contract():
    assert PREPARATION_PEAK_HOURS == (12, 13, 19, 20)


# ---------------------------------------------------------------------------
# Construção das features específicas para previsão do preparo
# ---------------------------------------------------------------------------


def test_build_preparation_feature_frame_returns_expected_columns():
    orders, restaurants = make_preparation_feature_tables()

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    assert tuple(features.columns) == (
        "restaurant_category",
        "is_peak",
    )


def test_build_preparation_feature_frame_matches_catalog():
    orders, restaurants = make_preparation_feature_tables()

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    definitions = get_preparation_feature_definitions()

    assert tuple(feature.name for feature in definitions) == tuple(features.columns)


def test_build_preparation_feature_frame_marks_exact_peak_hours():
    hours = list(range(24))
    orders, restaurants = make_preparation_feature_tables(
        hours=hours,
        restaurant_ids=[100] * len(hours),
    )

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    expected = np.isin(
        hours,
        (12, 13, 19, 20),
    ).astype("int8")

    np.testing.assert_array_equal(
        features["is_peak"].to_numpy(),
        expected,
    )


@pytest.mark.parametrize(
    ("hour", "expected"),
    [
        (11, 0),
        (12, 1),
        (13, 1),
        (14, 0),
        (18, 0),
        (19, 1),
        (20, 1),
        (21, 0),
    ],
)
def test_build_preparation_feature_frame_handles_peak_boundaries(
    hour,
    expected,
):
    orders, restaurants = make_preparation_feature_tables(
        hours=[hour],
        restaurant_ids=[100],
    )

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    assert features.iloc[0]["is_peak"] == expected


def test_build_preparation_feature_frame_returns_int8_peak_indicator():
    orders, restaurants = make_preparation_feature_tables()

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    assert features["is_peak"].dtype == np.dtype("int8")


def test_build_preparation_feature_frame_maps_restaurant_category():
    orders, restaurants = make_preparation_feature_tables(
        hours=[12, 14, 19],
        order_ids=[301, 302, 303],
        restaurant_ids=[300, 100, 200],
    )

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    assert features["restaurant_category"].tolist() == [
        "Japanese",
        "Pizza",
        "Burger",
    ]


def test_build_preparation_feature_frame_preserves_order_id_as_index():
    orders, restaurants = make_preparation_feature_tables(
        order_ids=[305, 102, 701, 204],
    )

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    expected_index = pd.Index(
        orders["order_id"].to_numpy(),
        name="order_id",
    )

    pd.testing.assert_index_equal(features.index, expected_index)
    assert features.index.is_unique


def test_build_preparation_feature_frame_preserves_order_after_merge():
    orders, restaurants = make_preparation_feature_tables()

    orders = orders.iloc[[3, 1, 5, 0]].copy()

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    expected_index = pd.Index(
        orders["order_id"].to_numpy(),
        name="order_id",
    )

    pd.testing.assert_index_equal(features.index, expected_index)


def test_build_preparation_feature_frame_does_not_require_status_or_target():
    orders, restaurants = make_preparation_feature_tables()

    assert "status" not in orders.columns
    assert "prep_minutes" not in orders.columns

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    assert len(features) == len(orders)
    assert tuple(features.columns) == (
        "restaurant_category",
        "is_peak",
    )


def test_build_preparation_feature_frame_includes_delivered_and_cancelled_orders():
    orders, restaurants = make_preparation_feature_tables(
        include_outcomes=True,
    )

    assert set(orders["status"]) == {"delivered", "canceled"}

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    assert len(features) == len(orders)
    assert features.index.tolist() == orders["order_id"].tolist()


def test_build_preparation_feature_frame_does_not_leak_outcome_columns():
    orders, restaurants = make_preparation_feature_tables(
        include_outcomes=True,
    )

    orders["delivery_minutes"] = [30.0 + position for position in range(len(orders))]
    orders["is_raining"] = [position % 2 == 0 for position in range(len(orders))]

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    forbidden_columns = {
        "order_id",
        "restaurant_id",
        "status",
        "prep_minutes",
        "delivery_minutes",
        "is_raining",
    }

    assert forbidden_columns.isdisjoint(features.columns)
    assert features.index.name == "order_id"


def test_build_preparation_feature_frame_does_not_modify_input_tables():
    orders, restaurants = make_preparation_feature_tables(
        include_outcomes=True,
    )

    original_orders = orders.copy(deep=True)
    original_restaurants = restaurants.copy(deep=True)

    build_preparation_feature_frame(
        orders,
        restaurants,
    )

    assert_frame_equal(orders, original_orders)
    assert_frame_equal(restaurants, original_restaurants)


def test_build_preparation_feature_frame_accepts_explicit_timestamp_strings():
    orders, restaurants = make_preparation_feature_tables()

    orders["order_ts"] = (
        orders["order_ts"]
        .map(lambda value: pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S"))
        .astype(object)
    )

    features = build_preparation_feature_frame(
        orders,
        restaurants,
    )

    assert len(features) == len(orders)
    assert features["is_peak"].isin([0, 1]).all()


# ---------------------------------------------------------------------------
# Validação das entradas de previsão do preparo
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
def test_build_preparation_feature_frame_rejects_non_dataframe_orders(
    invalid_input,
):
    _, restaurants = make_preparation_feature_tables()

    with pytest.raises(TypeError, match="orders"):
        build_preparation_feature_frame(
            invalid_input,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_empty_orders():
    _, restaurants = make_preparation_feature_tables()

    orders = pd.DataFrame(
        columns=[
            "order_id",
            "order_ts",
            "restaurant_id",
        ]
    )

    with pytest.raises(ValueError, match="vazia"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


@pytest.mark.parametrize(
    "missing_column",
    [
        "order_id",
        "order_ts",
        "restaurant_id",
    ],
)
def test_build_preparation_feature_frame_rejects_missing_order_columns(
    missing_column,
):
    orders, restaurants = make_preparation_feature_tables()

    orders = orders.drop(columns=[missing_column])

    with pytest.raises(ValueError, match=missing_column):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_duplicate_order_columns():
    orders, restaurants = make_preparation_feature_tables()

    duplicated = pd.concat(
        [
            orders,
            orders[["order_id"]],
        ],
        axis=1,
    )

    with pytest.raises(ValueError, match="duplicados"):
        build_preparation_feature_frame(
            duplicated,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_duplicate_order_ids():
    orders, restaurants = make_preparation_feature_tables()

    orders.loc[orders.index[1], "order_id"] = orders.iloc[0]["order_id"]

    with pytest.raises(ValueError, match="duplicados"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


@pytest.mark.parametrize(
    "invalid_order_id",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_build_preparation_feature_frame_rejects_null_order_ids(
    invalid_order_id,
):
    orders, restaurants = make_preparation_feature_tables()

    orders.loc[orders.index[0], "order_id"] = invalid_order_id

    with pytest.raises(ValueError, match="nulos"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_invalid_timestamps():
    orders, restaurants = make_preparation_feature_tables()

    orders["order_ts"] = orders["order_ts"].astype(object)
    orders.loc[orders.index[0], "order_ts"] = "invalid-date"

    with pytest.raises(ValueError, match="datas inválidas"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_missing_timestamps():
    orders, restaurants = make_preparation_feature_tables()

    orders.loc[orders.index[0], "order_ts"] = pd.NaT

    with pytest.raises(ValueError, match="datas ausentes"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


@pytest.mark.parametrize(
    "invalid_kind",
    [
        "integer",
        "float",
        "boolean",
        "object_numeric",
        "mixed_object",
    ],
)
def test_build_preparation_feature_frame_rejects_numeric_or_incompatible_timestamps(
    invalid_kind,
):
    orders, restaurants = make_preparation_feature_tables()

    orders["order_ts"] = _invalid_datetime_series(
        orders.index,
        invalid_kind,
    )

    with pytest.raises(
        ValueError,
        match="numéricos|datas explícitas",
    ):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_reserved_row_position_column():
    orders, restaurants = make_preparation_feature_tables()

    orders["__ml_feature_row_position__"] = 0

    with pytest.raises(ValueError, match="reservada"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_reserved_merge_indicator():
    orders, restaurants = make_preparation_feature_tables()

    orders["__ml_feature_merge_status__"] = "both"

    with pytest.raises(ValueError, match="reservada"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


# ---------------------------------------------------------------------------
# Integridade da dimensão de restaurantes para previsão do preparo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_restaurants",
    [
        None,
        [],
        {},
        "restaurants",
    ],
)
def test_build_preparation_feature_frame_rejects_non_dataframe_restaurants(
    invalid_restaurants,
):
    orders, _ = make_preparation_feature_tables()

    with pytest.raises(TypeError, match="restaurants"):
        build_preparation_feature_frame(
            orders,
            invalid_restaurants,
        )


@pytest.mark.parametrize(
    "missing_column",
    [
        "restaurant_id",
        "category",
    ],
)
def test_build_preparation_feature_frame_rejects_missing_restaurant_columns(
    missing_column,
):
    orders, restaurants = make_preparation_feature_tables()

    restaurants = restaurants.drop(columns=[missing_column])

    with pytest.raises(ValueError, match=missing_column):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_duplicate_restaurant_columns():
    orders, restaurants = make_preparation_feature_tables()

    duplicated = pd.concat(
        [
            restaurants,
            restaurants[["category"]],
        ],
        axis=1,
    )

    with pytest.raises(ValueError, match="duplicados"):
        build_preparation_feature_frame(
            orders,
            duplicated,
        )


def test_build_preparation_feature_frame_rejects_duplicate_restaurant_ids():
    orders, restaurants = make_preparation_feature_tables()

    duplicated = pd.concat(
        [
            restaurants,
            restaurants.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicados"):
        build_preparation_feature_frame(
            orders,
            duplicated,
        )


def test_build_preparation_feature_frame_rejects_null_restaurant_ids():
    orders, restaurants = make_preparation_feature_tables()

    restaurants.loc[restaurants.index[0], "restaurant_id"] = None

    with pytest.raises(ValueError, match="nulos"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_unmatched_restaurant():
    orders, restaurants = make_preparation_feature_tables()

    missing_restaurant_id = orders.iloc[0]["restaurant_id"]

    restaurants = restaurants.loc[restaurants["restaurant_id"] != missing_restaurant_id]

    with pytest.raises(ValueError, match="sem correspondência"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_reserved_dimension_column():
    orders, restaurants = make_preparation_feature_tables()

    restaurants["__ml_feature_merge_status__"] = "both"

    with pytest.raises(ValueError, match="reservada"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )


def test_build_preparation_feature_frame_rejects_category_alias_collision():
    orders, restaurants = make_preparation_feature_tables()

    orders["restaurant_category"] = "unexpected"

    with pytest.raises(ValueError, match="restaurant_category"):
        build_preparation_feature_frame(
            orders,
            restaurants,
        )
