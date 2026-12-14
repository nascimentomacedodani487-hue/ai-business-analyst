"""Testes integrados de validação temporal para dados supervisionados de ML."""

import pandas as pd
import pytest
from pandas.testing import assert_index_equal, assert_series_equal

from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.features import build_delivery_feature_frame
from ai_analyst.ml.schemas import PredictionMoment
from ai_analyst.ml.splitting import (
    expanding_window_splits,
    temporal_train_test_split,
)
from ai_analyst.ml.targets import (
    build_cancellation_target,
    build_delivery_duration_target,
)

TIME_COLUMN = "__ml_split_timestamp__"
TARGET_COLUMN = "is_canceled"
DELIVERY_TARGET_COLUMN = "delivery_minutes"


@pytest.fixture(scope="module")
def delivery_tables():
    """Gera dados reproduzíveis compartilhados pelos contratos."""

    return generate_tables(seed=42, n_orders=300)


@pytest.fixture(scope="module")
def supervised_delivery_data(delivery_tables):
    """Constrói dados supervisionados para classificação de cancelamentos."""

    orders = delivery_tables["orders"]

    features = build_delivery_feature_frame(
        orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    target = build_cancellation_target(orders)

    assert features.index.equals(target.index)

    timestamps = (
        orders.set_index("order_id").loc[features.index, "order_ts"].rename(TIME_COLUMN)
    )

    supervised = pd.concat(
        [
            timestamps,
            features,
            target,
        ],
        axis=1,
    )

    return supervised


@pytest.fixture(scope="module")
def supervised_regression_data(delivery_tables):
    """Constrói dados supervisionados para regressão de duração.

    Somente pedidos entregues entram em X e y. As datas originais
    são mantidas separadamente para realizar a divisão temporal.

    O timestamp não faz parte das features preditoras.
    """

    orders = delivery_tables["orders"]

    delivered_orders = orders.loc[orders["status"].eq("delivered")].copy()

    features = build_delivery_feature_frame(
        delivered_orders,
        delivery_tables["restaurants"],
        delivery_tables["customers"],
        prediction_moment=PredictionMoment.ORDER_CREATED,
    )

    target = build_delivery_duration_target(orders)

    assert features.index.equals(target.index)

    timestamps = (
        orders.set_index("order_id").loc[features.index, "order_ts"].rename(TIME_COLUMN)
    )

    supervised = pd.concat(
        [
            timestamps,
            features,
            target,
        ],
        axis=1,
    )

    return supervised


@pytest.fixture(scope="module")
def available_days(supervised_delivery_data):
    """Retorna as datas distintas disponíveis no dataset de classificação."""

    return (
        pd.to_datetime(supervised_delivery_data[TIME_COLUMN])
        .dt.normalize()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )


@pytest.fixture(scope="module")
def available_regression_days(supervised_regression_data):
    """Retorna as datas distintas disponíveis no dataset de regressão."""

    return (
        pd.to_datetime(supervised_regression_data[TIME_COLUMN])
        .dt.normalize()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )


def _model_features(
    split_dataframe,
    target_column=TARGET_COLUMN,
):
    """Remove metadados temporais e target, retornando somente X."""

    return split_dataframe.drop(
        columns=[
            TIME_COLUMN,
            target_column,
        ]
    )


def _build_expanding_test_windows(available_days):
    """Constrói duas janelas cronológicas para validação expanding."""

    total_days = len(available_days)

    if total_days < 8:
        raise ValueError(
            "São necessárias pelo menos oito datas para construir "
            "as janelas de validação."
        )

    return [
        (
            available_days.iloc[total_days // 2].strftime("%Y-%m-%d"),
            available_days.iloc[(total_days * 2) // 3].strftime("%Y-%m-%d"),
        ),
        (
            available_days.iloc[(total_days * 3) // 4].strftime("%Y-%m-%d"),
            available_days.iloc[-1].strftime("%Y-%m-%d"),
        ),
    ]


# ---------------------------------------------------------------------------
# Integridade da matriz supervisionada de classificação
# ---------------------------------------------------------------------------


def test_supervised_dataset_has_unique_order_index(supervised_delivery_data):
    assert supervised_delivery_data.index.name == "order_id"
    assert supervised_delivery_data.index.is_unique


def test_supervised_dataset_contains_expected_target(supervised_delivery_data):
    target = supervised_delivery_data[TARGET_COLUMN]

    assert target.name == TARGET_COLUMN
    assert target.dtype == pd.api.types.pandas_dtype("int8")
    assert set(target.unique()).issubset({0, 1})


def test_supervised_dataset_contains_only_created_order_features(
    supervised_delivery_data,
):
    forbidden_columns = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "courier_id",
        "status",
        "delivery_minutes",
        "customer_rating",
        "distance_km",
        "vehicle",
        "prep_minutes",
        "is_raining",
    }

    assert forbidden_columns.isdisjoint(supervised_delivery_data.columns)


def test_supervised_dataset_has_separate_time_and_target_columns(
    supervised_delivery_data,
):
    assert TIME_COLUMN in supervised_delivery_data.columns
    assert TARGET_COLUMN in supervised_delivery_data.columns
    assert TIME_COLUMN != TARGET_COLUMN


# ---------------------------------------------------------------------------
# Holdout supervisionado de classificação
# ---------------------------------------------------------------------------


def test_temporal_holdout_preserves_features_and_target_alignment(
    supervised_delivery_data,
    available_days,
):
    assert len(available_days) >= 4

    train_end = available_days.iloc[len(available_days) // 2]
    test_start = available_days.iloc[(len(available_days) // 2) + 1]
    test_end = available_days.iloc[-1]

    split = temporal_train_test_split(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
        test_end=test_end.strftime("%Y-%m-%d"),
    )

    train_x = _model_features(split.train)
    train_y = split.train[TARGET_COLUMN]

    test_x = _model_features(split.test)
    test_y = split.test[TARGET_COLUMN]

    assert train_x.index.equals(train_y.index)
    assert test_x.index.equals(test_y.index)

    assert train_x.index.equals(split.train.index)
    assert test_x.index.equals(split.test.index)

    assert len(train_x) == len(train_y)
    assert len(test_x) == len(test_y)


def test_temporal_holdout_does_not_overlap_order_ids(
    supervised_delivery_data,
    available_days,
):
    train_end = available_days.iloc[len(available_days) // 2]
    test_start = available_days.iloc[(len(available_days) // 2) + 1]

    split = temporal_train_test_split(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    assert set(split.train.index).isdisjoint(set(split.test.index))


def test_temporal_holdout_keeps_calendar_dates_disjoint(
    supervised_delivery_data,
    available_days,
):
    train_end = available_days.iloc[len(available_days) // 2]
    test_start = available_days.iloc[(len(available_days) // 2) + 1]

    split = temporal_train_test_split(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    train_dates = set(pd.to_datetime(split.train[TIME_COLUMN]).dt.date)

    test_dates = set(pd.to_datetime(split.test[TIME_COLUMN]).dt.date)

    assert train_dates.isdisjoint(test_dates)


def test_temporal_holdout_removes_time_metadata_from_model_features(
    supervised_delivery_data,
    available_days,
):
    train_end = available_days.iloc[len(available_days) // 2]
    test_start = available_days.iloc[(len(available_days) // 2) + 1]

    split = temporal_train_test_split(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    train_x = _model_features(split.train)
    test_x = _model_features(split.test)

    assert TIME_COLUMN not in train_x.columns
    assert TARGET_COLUMN not in train_x.columns

    assert TIME_COLUMN not in test_x.columns
    assert TARGET_COLUMN not in test_x.columns

    assert tuple(train_x.columns) == tuple(test_x.columns)


def test_temporal_holdout_keeps_target_values_attached_to_orders(
    supervised_delivery_data,
    available_days,
):
    train_end = available_days.iloc[len(available_days) // 2]
    test_start = available_days.iloc[(len(available_days) // 2) + 1]

    split = temporal_train_test_split(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    expected = supervised_delivery_data.loc[
        split.test.index,
        TARGET_COLUMN,
    ]

    assert_series_equal(
        split.test[TARGET_COLUMN],
        expected,
    )


# ---------------------------------------------------------------------------
# Expanding validation supervisionada de classificação
# ---------------------------------------------------------------------------


def test_expanding_validation_preserves_features_and_target_alignment(
    supervised_delivery_data,
    available_days,
):
    test_windows = _build_expanding_test_windows(available_days)

    splits = expanding_window_splits(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    assert len(splits) == 2

    for split in splits:
        train_x = _model_features(split.train)
        train_y = split.train[TARGET_COLUMN]

        test_x = _model_features(split.test)
        test_y = split.test[TARGET_COLUMN]

        assert train_x.index.equals(train_y.index)
        assert test_x.index.equals(test_y.index)

        assert len(train_x) == len(train_y)
        assert len(test_x) == len(test_y)

        assert tuple(train_x.columns) == tuple(test_x.columns)


def test_expanding_validation_grows_training_history(
    supervised_delivery_data,
    available_days,
):
    test_windows = _build_expanding_test_windows(available_days)

    splits = expanding_window_splits(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    assert len(splits[1].train) > len(splits[0].train)


def test_expanding_validation_includes_previous_test_in_next_training(
    supervised_delivery_data,
    available_days,
):
    test_windows = _build_expanding_test_windows(available_days)

    splits = expanding_window_splits(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    previous_test_ids = set(splits[0].test.index)
    next_train_ids = set(splits[1].train.index)

    assert previous_test_ids.issubset(next_train_ids)


def test_expanding_validation_keeps_test_windows_disjoint(
    supervised_delivery_data,
    available_days,
):
    test_windows = _build_expanding_test_windows(available_days)

    splits = expanding_window_splits(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    first_test_ids = set(splits[0].test.index)
    second_test_ids = set(splits[1].test.index)

    assert first_test_ids.isdisjoint(second_test_ids)


def test_expanding_validation_never_trains_on_future_timestamps(
    supervised_delivery_data,
    available_days,
):
    test_windows = _build_expanding_test_windows(available_days)

    splits = expanding_window_splits(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    for split in splits:
        assert split.train[TIME_COLUMN].max() < split.test[TIME_COLUMN].min()


def test_expanding_validation_preserves_target_by_original_order_id(
    supervised_delivery_data,
    available_days,
):
    test_windows = _build_expanding_test_windows(available_days)

    splits = expanding_window_splits(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    for split in splits:
        expected = supervised_delivery_data.loc[
            split.test.index,
            TARGET_COLUMN,
        ]

        assert_series_equal(
            split.test[TARGET_COLUMN],
            expected,
        )


# ---------------------------------------------------------------------------
# Integridade dos índices de classificação
# ---------------------------------------------------------------------------


def test_temporal_validation_preserves_original_order_id_index(
    supervised_delivery_data,
    available_days,
):
    train_end = available_days.iloc[len(available_days) // 2]
    test_start = available_days.iloc[(len(available_days) // 2) + 1]

    split = temporal_train_test_split(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    assert_index_equal(
        split.train.index,
        supervised_delivery_data.loc[split.train.index].index,
    )

    assert_index_equal(
        split.test.index,
        supervised_delivery_data.loc[split.test.index].index,
    )

    assert split.train.index.name == "order_id"
    assert split.test.index.name == "order_id"


# ---------------------------------------------------------------------------
# Integridade da distribuição do target de classificação
# ---------------------------------------------------------------------------


def test_temporal_splits_preserve_original_target_encoding(
    supervised_delivery_data,
    available_days,
):
    train_end = available_days.iloc[len(available_days) // 2]
    test_start = available_days.iloc[(len(available_days) // 2) + 1]

    split = temporal_train_test_split(
        supervised_delivery_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    for partition in (split.train, split.test):
        assert partition[TARGET_COLUMN].dtype == pd.api.types.pandas_dtype("int8")
        assert set(partition[TARGET_COLUMN].unique()).issubset({0, 1})


# ---------------------------------------------------------------------------
# Integridade da matriz supervisionada de regressão
# ---------------------------------------------------------------------------


def test_regression_supervised_dataset_has_unique_order_index(
    supervised_regression_data,
):
    assert supervised_regression_data.index.name == "order_id"
    assert supervised_regression_data.index.is_unique


def test_regression_supervised_dataset_contains_expected_target(
    supervised_regression_data,
):
    target = supervised_regression_data[DELIVERY_TARGET_COLUMN]

    assert target.name == DELIVERY_TARGET_COLUMN
    assert target.dtype == pd.api.types.pandas_dtype("float64")
    assert target.notna().all()
    assert (target > 0).all()


def test_regression_supervised_dataset_contains_only_delivered_orders(
    supervised_regression_data,
    delivery_tables,
):
    delivered_ids = set(
        delivery_tables["orders"].loc[
            delivery_tables["orders"]["status"].eq("delivered"),
            "order_id",
        ]
    )

    canceled_ids = set(
        delivery_tables["orders"].loc[
            delivery_tables["orders"]["status"].eq("canceled"),
            "order_id",
        ]
    )

    assert set(supervised_regression_data.index) == delivered_ids
    assert set(supervised_regression_data.index).isdisjoint(canceled_ids)


def test_regression_supervised_dataset_excludes_outcomes_from_features(
    supervised_regression_data,
):
    feature_columns = set(
        _model_features(
            supervised_regression_data,
            DELIVERY_TARGET_COLUMN,
        ).columns
    )

    forbidden_columns = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "courier_id",
        "status",
        "delivery_minutes",
        "customer_rating",
        "distance_km",
        "vehicle",
        "prep_minutes",
        "is_raining",
    }

    assert forbidden_columns.isdisjoint(feature_columns)

    # O target deve permanecer na tabela supervisionada,
    # mas separado da matriz de atributos.
    assert DELIVERY_TARGET_COLUMN in supervised_regression_data.columns
    assert DELIVERY_TARGET_COLUMN not in feature_columns


def test_regression_supervised_dataset_has_separate_time_and_target_columns(
    supervised_regression_data,
):
    assert TIME_COLUMN in supervised_regression_data.columns
    assert DELIVERY_TARGET_COLUMN in supervised_regression_data.columns
    assert TIME_COLUMN != DELIVERY_TARGET_COLUMN


def test_regression_supervised_dataset_preserves_original_delivery_durations(
    supervised_regression_data,
    delivery_tables,
):
    orders = delivery_tables["orders"]

    delivered_orders = orders.loc[orders["status"].eq("delivered")]

    expected = delivered_orders["delivery_minutes"].astype("float64")

    expected.index = pd.Index(
        delivered_orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    expected.name = DELIVERY_TARGET_COLUMN

    assert_series_equal(
        supervised_regression_data[DELIVERY_TARGET_COLUMN],
        expected,
    )


# ---------------------------------------------------------------------------
# Holdout supervisionado de regressão
# ---------------------------------------------------------------------------


def test_regression_temporal_holdout_preserves_features_and_target_alignment(
    supervised_regression_data,
    available_regression_days,
):
    assert len(available_regression_days) >= 4

    train_end = available_regression_days.iloc[len(available_regression_days) // 2]

    test_start = available_regression_days.iloc[
        (len(available_regression_days) // 2) + 1
    ]

    test_end = available_regression_days.iloc[-1]

    split = temporal_train_test_split(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
        test_end=test_end.strftime("%Y-%m-%d"),
    )

    train_x = _model_features(
        split.train,
        DELIVERY_TARGET_COLUMN,
    )
    train_y = split.train[DELIVERY_TARGET_COLUMN]

    test_x = _model_features(
        split.test,
        DELIVERY_TARGET_COLUMN,
    )
    test_y = split.test[DELIVERY_TARGET_COLUMN]

    assert train_x.index.equals(train_y.index)
    assert test_x.index.equals(test_y.index)

    assert train_x.index.equals(split.train.index)
    assert test_x.index.equals(split.test.index)

    assert len(train_x) == len(train_y)
    assert len(test_x) == len(test_y)


def test_regression_temporal_holdout_does_not_overlap_order_ids(
    supervised_regression_data,
    available_regression_days,
):
    train_end = available_regression_days.iloc[len(available_regression_days) // 2]

    test_start = available_regression_days.iloc[
        (len(available_regression_days) // 2) + 1
    ]

    split = temporal_train_test_split(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    assert set(split.train.index).isdisjoint(set(split.test.index))


def test_regression_temporal_holdout_keeps_calendar_dates_disjoint(
    supervised_regression_data,
    available_regression_days,
):
    train_end = available_regression_days.iloc[len(available_regression_days) // 2]

    test_start = available_regression_days.iloc[
        (len(available_regression_days) // 2) + 1
    ]

    split = temporal_train_test_split(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    train_dates = set(pd.to_datetime(split.train[TIME_COLUMN]).dt.date)

    test_dates = set(pd.to_datetime(split.test[TIME_COLUMN]).dt.date)

    assert train_dates.isdisjoint(test_dates)


def test_regression_temporal_holdout_removes_time_metadata_and_target_from_features(
    supervised_regression_data,
    available_regression_days,
):
    train_end = available_regression_days.iloc[len(available_regression_days) // 2]

    test_start = available_regression_days.iloc[
        (len(available_regression_days) // 2) + 1
    ]

    split = temporal_train_test_split(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    train_x = _model_features(
        split.train,
        DELIVERY_TARGET_COLUMN,
    )
    test_x = _model_features(
        split.test,
        DELIVERY_TARGET_COLUMN,
    )

    assert TIME_COLUMN not in train_x.columns
    assert DELIVERY_TARGET_COLUMN not in train_x.columns

    assert TIME_COLUMN not in test_x.columns
    assert DELIVERY_TARGET_COLUMN not in test_x.columns

    assert tuple(train_x.columns) == tuple(test_x.columns)


def test_regression_temporal_holdout_keeps_target_values_attached_to_orders(
    supervised_regression_data,
    available_regression_days,
):
    train_end = available_regression_days.iloc[len(available_regression_days) // 2]

    test_start = available_regression_days.iloc[
        (len(available_regression_days) // 2) + 1
    ]

    split = temporal_train_test_split(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    expected = supervised_regression_data.loc[
        split.test.index,
        DELIVERY_TARGET_COLUMN,
    ]

    assert_series_equal(
        split.test[DELIVERY_TARGET_COLUMN],
        expected,
    )


def test_regression_temporal_holdout_preserves_positive_target_values(
    supervised_regression_data,
    available_regression_days,
):
    train_end = available_regression_days.iloc[len(available_regression_days) // 2]

    test_start = available_regression_days.iloc[
        (len(available_regression_days) // 2) + 1
    ]

    split = temporal_train_test_split(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    for partition in (split.train, split.test):
        assert partition[DELIVERY_TARGET_COLUMN].notna().all()
        assert (partition[DELIVERY_TARGET_COLUMN] > 0).all()


# ---------------------------------------------------------------------------
# Expanding validation supervisionada de regressão
# ---------------------------------------------------------------------------


def test_regression_expanding_validation_preserves_features_and_target_alignment(
    supervised_regression_data,
    available_regression_days,
):
    test_windows = _build_expanding_test_windows(available_regression_days)

    splits = expanding_window_splits(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    assert len(splits) == 2

    for split in splits:
        train_x = _model_features(
            split.train,
            DELIVERY_TARGET_COLUMN,
        )
        train_y = split.train[DELIVERY_TARGET_COLUMN]

        test_x = _model_features(
            split.test,
            DELIVERY_TARGET_COLUMN,
        )
        test_y = split.test[DELIVERY_TARGET_COLUMN]

        assert train_x.index.equals(train_y.index)
        assert test_x.index.equals(test_y.index)

        assert len(train_x) == len(train_y)
        assert len(test_x) == len(test_y)

        assert tuple(train_x.columns) == tuple(test_x.columns)


def test_regression_expanding_validation_grows_training_history(
    supervised_regression_data,
    available_regression_days,
):
    test_windows = _build_expanding_test_windows(available_regression_days)

    splits = expanding_window_splits(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    assert len(splits[1].train) > len(splits[0].train)


def test_regression_expanding_validation_includes_previous_test_in_next_training(
    supervised_regression_data,
    available_regression_days,
):
    test_windows = _build_expanding_test_windows(available_regression_days)

    splits = expanding_window_splits(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    previous_test_ids = set(splits[0].test.index)
    next_train_ids = set(splits[1].train.index)

    assert previous_test_ids.issubset(next_train_ids)


def test_regression_expanding_validation_keeps_test_windows_disjoint(
    supervised_regression_data,
    available_regression_days,
):
    test_windows = _build_expanding_test_windows(available_regression_days)

    splits = expanding_window_splits(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    first_test_ids = set(splits[0].test.index)
    second_test_ids = set(splits[1].test.index)

    assert first_test_ids.isdisjoint(second_test_ids)


def test_regression_expanding_validation_never_trains_on_future_timestamps(
    supervised_regression_data,
    available_regression_days,
):
    test_windows = _build_expanding_test_windows(available_regression_days)

    splits = expanding_window_splits(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    for split in splits:
        assert split.train[TIME_COLUMN].max() < split.test[TIME_COLUMN].min()


def test_regression_expanding_validation_preserves_target_by_original_order_id(
    supervised_regression_data,
    available_regression_days,
):
    test_windows = _build_expanding_test_windows(available_regression_days)

    splits = expanding_window_splits(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    for split in splits:
        expected = supervised_regression_data.loc[
            split.test.index,
            DELIVERY_TARGET_COLUMN,
        ]

        assert_series_equal(
            split.test[DELIVERY_TARGET_COLUMN],
            expected,
        )


def test_regression_expanding_validation_preserves_positive_target_values(
    supervised_regression_data,
    available_regression_days,
):
    test_windows = _build_expanding_test_windows(available_regression_days)

    splits = expanding_window_splits(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        test_windows=test_windows,
    )

    for split in splits:
        for partition in (split.train, split.test):
            assert partition[DELIVERY_TARGET_COLUMN].notna().all()
            assert (partition[DELIVERY_TARGET_COLUMN] > 0).all()


# ---------------------------------------------------------------------------
# Integridade dos índices de regressão
# ---------------------------------------------------------------------------


def test_regression_temporal_validation_preserves_original_order_id_index(
    supervised_regression_data,
    available_regression_days,
):
    train_end = available_regression_days.iloc[len(available_regression_days) // 2]

    test_start = available_regression_days.iloc[
        (len(available_regression_days) // 2) + 1
    ]

    split = temporal_train_test_split(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    assert_index_equal(
        split.train.index,
        supervised_regression_data.loc[split.train.index].index,
    )

    assert_index_equal(
        split.test.index,
        supervised_regression_data.loc[split.test.index].index,
    )

    assert split.train.index.name == "order_id"
    assert split.test.index.name == "order_id"


def test_regression_temporal_splits_preserve_target_dtype(
    supervised_regression_data,
    available_regression_days,
):
    train_end = available_regression_days.iloc[len(available_regression_days) // 2]

    test_start = available_regression_days.iloc[
        (len(available_regression_days) // 2) + 1
    ]

    split = temporal_train_test_split(
        supervised_regression_data,
        time_column=TIME_COLUMN,
        train_end=train_end.strftime("%Y-%m-%d"),
        test_start=test_start.strftime("%Y-%m-%d"),
    )

    for partition in (split.train, split.test):
        assert partition[DELIVERY_TARGET_COLUMN].dtype == pd.api.types.pandas_dtype(
            "float64"
        )
