"""Testes das features experimentais para classificação de cancelamentos."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ai_analyst.ml.features import (
    CANCELLATION_PEAK_HOURS,
    build_delivery_feature_frame,
    get_delivery_feature_definitions,
)
from ai_analyst.ml.preprocessing import create_preprocessor
from ai_analyst.ml.schemas import (
    FeatureAvailabilityMode,
    PredictionMoment,
)

BASE_FEATURE_NAMES = (
    "order_hour",
    "order_day_of_week",
    "order_month",
    "is_weekend",
    "city",
    "items_total",
    "delivery_fee",
    "discount",
    "payment_method",
    "restaurant_category",
    "restaurant_avg_rating",
    "customer_tenure_days",
)

CANCELLATION_FEATURE_NAMES = (
    "is_peak_hour",
    "is_friday_to_sunday",
    "log_items_total",
    "has_discount",
    "discount_rate",
)

EXPECTED_EXPERIMENTAL_FEATURE_NAMES = (
    *BASE_FEATURE_NAMES,
    *CANCELLATION_FEATURE_NAMES,
)


# ---------------------------------------------------------------------------
# Dados auxiliares
# ---------------------------------------------------------------------------


@pytest.fixture
def cancellation_tables():
    """Cria pedidos controlados para validar as transformações."""

    timestamps = [
        "2025-01-06 11:00:00",  # Segunda-feira, fora do pico.
        "2025-01-07 12:00:00",  # Terça-feira, pico.
        "2025-01-08 13:00:00",  # Quarta-feira, pico.
        "2025-01-09 14:00:00",  # Quinta-feira, fora do pico.
        "2025-01-10 19:00:00",  # Sexta-feira, pico.
        "2025-01-11 20:00:00",  # Sábado, pico.
        "2025-01-12 21:00:00",  # Domingo, fora do pico.
    ]

    orders = pd.DataFrame(
        {
            "order_id": [101, 102, 103, 104, 105, 106, 107],
            "order_ts": pd.to_datetime(timestamps),
            "restaurant_id": [1] * 7,
            "customer_id": [1] * 7,
            "city": ["Sao Paulo"] * 7,
            "items_total": [
                10.0,
                20.0,
                40.0,
                80.0,
                100.0,
                200.0,
                400.0,
            ],
            "delivery_fee": [
                3.99,
                4.99,
                5.99,
                6.99,
                7.99,
                8.99,
                9.99,
            ],
            "discount": [
                0.0,
                2.0,
                0.0,
                8.0,
                10.0,
                20.0,
                120.0,
            ],
            "payment_method": [
                "pix",
                "credit_card",
                "debit_card",
                "cash",
                "pix",
                "meal_voucher",
                "credit_card",
            ],
            # Campos de resultado devem permanecer fora da matriz preditora.
            "status": [
                "delivered",
                "canceled",
                "delivered",
                "delivered",
                "canceled",
                "delivered",
                "delivered",
            ],
            "prep_minutes": [15.0, 20.0, 25.0, 18.0, 30.0, 22.0, 17.0],
            "delivery_minutes": [
                30.0,
                np.nan,
                40.0,
                35.0,
                np.nan,
                45.0,
                32.0,
            ],
            "is_raining": [False, True, False, False, True, False, False],
        }
    )

    restaurants = pd.DataFrame(
        {
            "restaurant_id": [1],
            "category": ["Pizza"],
            "avg_rating": [4.5],
        }
    )

    customers = pd.DataFrame(
        {
            "customer_id": [1],
            "signup_date": [pd.Timestamp("2024-01-01")],
        }
    )

    return orders, restaurants, customers


def build_experimental_features(
    orders: pd.DataFrame,
    restaurants: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """Constrói as features com o perfil experimental habilitado."""

    return build_delivery_feature_frame(
        orders,
        restaurants,
        customers,
        prediction_moment=PredictionMoment.ORDER_CREATED,
        include_cancellation_features=True,
    )


# ---------------------------------------------------------------------------
# Contrato do catálogo
# ---------------------------------------------------------------------------


def test_default_order_created_catalog_remains_unchanged():
    """O perfil padrão deve preservar as 12 features originais."""

    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
    )

    observed_names = tuple(feature.name for feature in definitions)

    assert observed_names == BASE_FEATURE_NAMES
    assert len(definitions) == 12


def test_cancellation_catalog_adds_exactly_five_features():
    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
        include_cancellation_features=True,
    )

    observed_names = tuple(feature.name for feature in definitions)

    assert observed_names == EXPECTED_EXPERIMENTAL_FEATURE_NAMES
    assert len(definitions) == 17


def test_cancellation_catalog_has_unique_feature_names():
    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
        include_cancellation_features=True,
    )

    names = [feature.name for feature in definitions]

    assert len(names) == len(set(names))


def test_cancellation_features_are_available_at_order_created():
    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
        include_cancellation_features=True,
    )

    experimental_definitions = definitions[-len(CANCELLATION_FEATURE_NAMES) :]

    assert (
        tuple(feature.name for feature in experimental_definitions)
        == CANCELLATION_FEATURE_NAMES
    )

    assert all(
        feature.available_at is PredictionMoment.ORDER_CREATED
        for feature in experimental_definitions
    )


def test_cancellation_features_are_operational():
    definitions = get_delivery_feature_definitions(
        PredictionMoment.ORDER_CREATED,
        include_cancellation_features=True,
    )

    experimental_definitions = definitions[-len(CANCELLATION_FEATURE_NAMES) :]

    assert all(
        feature.availability_mode is FeatureAvailabilityMode.OPERATIONAL
        for feature in experimental_definitions
    )


@pytest.mark.parametrize(
    "prediction_moment",
    [
        PredictionMoment.COURIER_ASSIGNED,
        PredictionMoment.RESTAURANT_DEPARTURE,
        PredictionMoment.DELIVERY_COMPLETED,
    ],
)
def test_cancellation_catalog_rejects_later_prediction_moments(
    prediction_moment,
):
    with pytest.raises(ValueError, match="exclusivamente"):
        get_delivery_feature_definitions(
            prediction_moment,
            include_cancellation_features=True,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        1,
        0,
        "true",
        [],
    ],
)
def test_cancellation_profile_flag_must_be_boolean(invalid_value):
    with pytest.raises(TypeError, match="include_cancellation_features"):
        get_delivery_feature_definitions(
            PredictionMoment.ORDER_CREATED,
            include_cancellation_features=invalid_value,
        )


def test_cancellation_peak_hours_match_generator_contract():
    assert CANCELLATION_PEAK_HOURS == (12, 13, 19, 20)


# ---------------------------------------------------------------------------
# Construção e preservação do contrato original
# ---------------------------------------------------------------------------


def test_default_builder_does_not_include_experimental_features(
    cancellation_tables,
):
    orders, restaurants, customers = cancellation_tables

    features = build_delivery_feature_frame(
        orders,
        restaurants,
        customers,
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    assert tuple(features.columns) == BASE_FEATURE_NAMES
    assert len(features.columns) == 12

    assert set(CANCELLATION_FEATURE_NAMES).isdisjoint(features.columns)


def test_experimental_builder_returns_seventeen_features(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert tuple(features.columns) == EXPECTED_EXPERIMENTAL_FEATURE_NAMES
    assert features.shape == (7, 17)


def test_experimental_builder_preserves_order_id_as_index(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    expected_index = pd.Index(
        orders["order_id"].to_numpy(),
        name="order_id",
    )

    pd.testing.assert_index_equal(features.index, expected_index)
    assert features.index.is_unique


def test_experimental_builder_does_not_include_identifiers_or_outcomes(
    cancellation_tables,
):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    forbidden_columns = {
        "order_id",
        "restaurant_id",
        "customer_id",
        "courier_id",
        "status",
        "prep_minutes",
        "delivery_minutes",
        "customer_rating",
        "is_raining",
    }

    assert forbidden_columns.isdisjoint(features.columns)


def test_experimental_builder_does_not_modify_input_tables(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    original_orders = orders.copy(deep=True)
    original_restaurants = restaurants.copy(deep=True)
    original_customers = customers.copy(deep=True)

    build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert_frame_equal(orders, original_orders)
    assert_frame_equal(restaurants, original_restaurants)
    assert_frame_equal(customers, original_customers)


# ---------------------------------------------------------------------------
# Indicadores de horário e calendário
# ---------------------------------------------------------------------------


def test_is_peak_hour_matches_exact_generator_hours(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    expected = np.array(
        [0, 1, 1, 0, 1, 1, 0],
        dtype=np.int8,
    )

    np.testing.assert_array_equal(
        features["is_peak_hour"].to_numpy(),
        expected,
    )


def test_is_peak_hour_uses_int8_dtype(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert features["is_peak_hour"].dtype == np.dtype("int8")


def test_is_friday_to_sunday_includes_friday(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    expected = np.array(
        [0, 0, 0, 0, 1, 1, 1],
        dtype=np.int8,
    )

    np.testing.assert_array_equal(
        features["is_friday_to_sunday"].to_numpy(),
        expected,
    )


def test_is_friday_to_sunday_uses_int8_dtype(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert features["is_friday_to_sunday"].dtype == np.dtype("int8")


# ---------------------------------------------------------------------------
# Transformação logarítmica do valor dos itens
# ---------------------------------------------------------------------------


def test_log_items_total_uses_natural_logarithm(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    expected = np.log(
        np.array(
            [10.0, 20.0, 40.0, 80.0, 100.0, 200.0, 400.0],
            dtype=np.float64,
        )
    )

    np.testing.assert_allclose(
        features["log_items_total"].to_numpy(),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_log_items_total_uses_float_dtype(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert pd.api.types.is_float_dtype(features["log_items_total"])


@pytest.mark.parametrize(
    "invalid_items_total",
    [
        0.0,
        -0.01,
        -10.0,
    ],
)
def test_log_items_total_rejects_non_positive_values(
    cancellation_tables,
    invalid_items_total,
):
    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[0], "items_total"] = invalid_items_total

    with pytest.raises(ValueError, match="items_total.*positivo"):
        build_experimental_features(
            orders,
            restaurants,
            customers,
        )


@pytest.mark.parametrize(
    "invalid_items_total",
    [
        np.inf,
        -np.inf,
    ],
)
def test_log_items_total_rejects_infinite_values(
    cancellation_tables,
    invalid_items_total,
):
    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[0], "items_total"] = invalid_items_total

    with pytest.raises(ValueError, match="infinitos"):
        build_experimental_features(
            orders,
            restaurants,
            customers,
        )


def test_log_items_total_rejects_boolean_values(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    orders["items_total"] = orders["items_total"].astype(object)
    orders.loc[orders.index[0], "items_total"] = True

    with pytest.raises(ValueError, match="booleanos"):
        build_experimental_features(
            orders,
            restaurants,
            customers,
        )


# ---------------------------------------------------------------------------
# Indicador e proporção de desconto
# ---------------------------------------------------------------------------


def test_has_discount_identifies_positive_discounts(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    expected = [
        False,
        True,
        False,
        True,
        True,
        True,
        True,
    ]

    assert features["has_discount"].tolist() == expected


def test_has_discount_uses_nullable_boolean_dtype(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert isinstance(features["has_discount"].dtype, pd.BooleanDtype)


def test_discount_rate_is_discount_divided_by_items_total(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    expected = np.array(
        [
            0.0,
            0.10,
            0.0,
            0.10,
            0.10,
            0.10,
            0.30,
        ],
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        features["discount_rate"].to_numpy(),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_discount_rate_uses_float_dtype(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert pd.api.types.is_float_dtype(features["discount_rate"])


@pytest.mark.parametrize(
    "invalid_discount",
    [
        -0.01,
        -1.0,
    ],
)
def test_discount_rate_rejects_negative_discounts(
    cancellation_tables,
    invalid_discount,
):
    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[0], "discount"] = invalid_discount

    with pytest.raises(ValueError, match="discount.*negativos"):
        build_experimental_features(
            orders,
            restaurants,
            customers,
        )


@pytest.mark.parametrize(
    "invalid_discount",
    [
        np.inf,
        -np.inf,
    ],
)
def test_discount_rate_rejects_infinite_discounts(
    cancellation_tables,
    invalid_discount,
):
    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[0], "discount"] = invalid_discount

    with pytest.raises(ValueError, match="infinitos"):
        build_experimental_features(
            orders,
            restaurants,
            customers,
        )


def test_discount_rate_rejects_boolean_discounts(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    orders["discount"] = orders["discount"].astype(object)
    orders.loc[orders.index[0], "discount"] = True

    with pytest.raises(ValueError, match="booleanos"):
        build_experimental_features(
            orders,
            restaurants,
            customers,
        )


# ---------------------------------------------------------------------------
# Tratamento de valores ausentes
# ---------------------------------------------------------------------------


def test_missing_items_total_preserves_missing_derived_values(
    cancellation_tables,
):
    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[1], "items_total"] = np.nan

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert pd.isna(features.iloc[1]["log_items_total"])
    assert pd.isna(features.iloc[1]["discount_rate"])


def test_missing_discount_preserves_missing_indicator_and_rate(
    cancellation_tables,
):
    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[2], "discount"] = np.nan

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert pd.isna(features.iloc[2]["has_discount"])
    assert pd.isna(features.iloc[2]["discount_rate"])


def test_missing_discount_does_not_make_has_discount_false(
    cancellation_tables,
):
    """Ausência de desconto desconhecido não deve ser confundida com zero."""

    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[0], "discount"] = np.nan

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert pd.isna(features.iloc[0]["has_discount"])


def test_missing_financial_inputs_are_preserved_without_creating_infinity(
    cancellation_tables,
):
    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[1], "items_total"] = np.nan
    orders.loc[orders.index[2], "discount"] = np.nan

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert features["log_items_total"].isna().sum() == 1
    assert features["has_discount"].isna().sum() == 1
    assert features["discount_rate"].isna().sum() == 2

    numeric_values = features[
        [
            "log_items_total",
            "discount_rate",
        ]
    ].to_numpy(dtype=np.float64)

    assert not np.isinf(numeric_values).any()


def test_zero_discount_is_valid_and_has_zero_rate(cancellation_tables):
    orders, restaurants, customers = cancellation_tables

    orders["discount"] = 0.0

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert not features["has_discount"].any()
    assert features["discount_rate"].eq(0.0).all()


# ---------------------------------------------------------------------------
# Integridade e compatibilidade com o pré-processador
# ---------------------------------------------------------------------------


def test_experimental_features_can_be_processed_by_preprocessor(
    cancellation_tables,
):
    orders, restaurants, customers = cancellation_tables

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    preprocessor = create_preprocessor(
        features,
        scale_numeric=True,
    )

    transformed = preprocessor.fit_transform(features)

    assert transformed.shape[0] == len(features)
    assert transformed.shape[1] > 0
    assert np.isfinite(transformed).all()


def test_experimental_features_with_missing_values_can_be_imputed(
    cancellation_tables,
):
    orders, restaurants, customers = cancellation_tables

    orders.loc[orders.index[1], "items_total"] = np.nan
    orders.loc[orders.index[2], "discount"] = np.nan

    features = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    preprocessor = create_preprocessor(
        features,
        scale_numeric=True,
    )

    transformed = preprocessor.fit_transform(features)

    assert transformed.shape[0] == len(features)
    assert np.isfinite(transformed).all()


def test_experimental_profile_keeps_base_features_unchanged(
    cancellation_tables,
):
    orders, restaurants, customers = cancellation_tables

    baseline = build_delivery_feature_frame(
        orders,
        restaurants,
        customers,
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    experimental = build_experimental_features(
        orders,
        restaurants,
        customers,
    )

    assert_frame_equal(
        experimental.loc[:, list(BASE_FEATURE_NAMES)],
        baseline,
    )
