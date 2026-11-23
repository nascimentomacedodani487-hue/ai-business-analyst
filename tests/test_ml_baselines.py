"""Testes dos modelos de referência do módulo de Machine Learning."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from ai_analyst.ml.baselines import (
    CityWeekdayMeanBaseline,
    MeanRegressor,
    SeasonalNaiveBaseline,
)

CITIES = ("SP", "RJ", "BH")


def make_forecasting_data(
    start: str = "2025-01-01",
    end: str = "2025-04-30",
    cities: tuple[str, ...] = CITIES,
) -> pd.DataFrame:
    """Gera uma série diária reproduzível por cidade."""

    dates = pd.date_range(start, end, freq="D")

    return pd.DataFrame(
        [
            {
                "date": day,
                "city": city,
                "orders": float(
                    100 + day.day_of_year * 0.5 + day.day_of_week * 3 + city_index * 25
                ),
            }
            for day in dates
            for city_index, city in enumerate(cities)
        ]
    )


@pytest.fixture(scope="module")
def forecasting_data() -> pd.DataFrame:
    """Dataset diário reproduzível para os testes de forecasting."""

    return make_forecasting_data()


@pytest.fixture
def regression_data() -> tuple[pd.DataFrame, pd.Series]:
    """Dados numéricos simples para os testes de regressão."""

    X = pd.DataFrame(
        {
            "feature_a": [1.0, 2.0, 3.0, 4.0],
            "feature_b": [10.0, 20.0, 30.0, 40.0],
        }
    )

    y = pd.Series(
        [10.0, 20.0, 30.0, 40.0],
        name="target",
    )

    return X, y


# ---------------------------------------------------------------------------
# MeanRegressor
# ---------------------------------------------------------------------------


def test_mean_regressor_returns_mean_of_training_target(regression_data):
    X, y = regression_data

    model = MeanRegressor()
    model.fit(X, y)

    assert model.mean_ == 25.0
    assert model.n_samples_seen_ == 4
    assert model.n_features_in_ == 2


def test_mean_regressor_returns_constant_predictions(regression_data):
    X, y = regression_data

    model = MeanRegressor().fit(X, y)

    predictions = model.predict(X)

    assert isinstance(predictions, np.ndarray)
    assert predictions.dtype == float
    assert len(predictions) == len(y)
    assert np.all(predictions == 25.0)


def test_mean_regressor_ignores_feature_values(regression_data):
    X, y = regression_data

    model = MeanRegressor().fit(X, y)

    alternative_X = pd.DataFrame(
        {
            "different_a": [-100, 0, 100],
            "different_b": [999, 888, 777],
        }
    )

    predictions = model.predict(alternative_X)

    np.testing.assert_array_equal(
        predictions,
        np.full(3, 25.0),
    )


def test_mean_regressor_supports_numpy_arrays():
    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([5.0, 10.0, 15.0])

    model = MeanRegressor().fit(X, y)

    predictions = model.predict(np.array([[100.0], [200.0]]))

    np.testing.assert_array_equal(
        predictions,
        np.array([10.0, 10.0]),
    )

    assert model.n_features_in_ == 1


def test_mean_regressor_supports_one_dimensional_features():
    X = np.array([1.0, 2.0, 3.0])
    y = np.array([10.0, 20.0, 30.0])

    model = MeanRegressor().fit(X, y)

    assert model.n_features_in_ == 1
    assert model.n_samples_seen_ == 3


def test_mean_regressor_returns_itself_after_fit(regression_data):
    X, y = regression_data

    model = MeanRegressor()

    result = model.fit(X, y)

    assert result is model


def test_mean_regressor_rejects_prediction_before_fit(regression_data):
    X, _ = regression_data

    with pytest.raises(RuntimeError, match="ainda não foi ajustado"):
        MeanRegressor().predict(X)


def test_mean_regressor_rejects_target_with_wrong_length():
    X = pd.DataFrame({"feature": [1, 2, 3]})
    y = [10, 20]

    with pytest.raises(ValueError, match="mesmo número de linhas"):
        MeanRegressor().fit(X, y)


def test_mean_regressor_rejects_empty_target():
    X = pd.DataFrame({"feature": []})
    y = np.array([])

    with pytest.raises(ValueError, match="não pode estar vazio"):
        MeanRegressor().fit(X, y)


def test_mean_regressor_rejects_multidimensional_target():
    X = np.array([[1], [2], [3]])
    y = np.array([[10], [20], [30]])

    with pytest.raises(ValueError, match="unidimensional"):
        MeanRegressor().fit(X, y)


def test_mean_regressor_rejects_boolean_target():
    X = np.array([[1], [2], [3]])
    y = np.array([True, False, True])

    with pytest.raises(TypeError, match="booleanos"):
        MeanRegressor().fit(X, y)


def test_mean_regressor_rejects_non_numeric_target():
    X = np.array([[1], [2], [3]])
    y = ["low", "medium", "high"]

    with pytest.raises(ValueError, match="valores numéricos"):
        MeanRegressor().fit(X, y)


@pytest.mark.parametrize(
    "invalid_target",
    [
        [1.0, np.nan, 3.0],
        [1.0, np.inf, 3.0],
        [1.0, -np.inf, 3.0],
    ],
)
def test_mean_regressor_rejects_non_finite_target(invalid_target):
    X = np.array([[1], [2], [3]])

    with pytest.raises(ValueError, match="finitos"):
        MeanRegressor().fit(X, invalid_target)


def test_mean_regressor_rejects_invalid_feature_dimensions():
    X = np.zeros((2, 2, 2))
    y = [10, 20]

    with pytest.raises(ValueError, match="unidimensional ou bidimensional"):
        MeanRegressor().fit(X, y)


# ---------------------------------------------------------------------------
# CityWeekdayMeanBaseline
# ---------------------------------------------------------------------------


def test_city_weekday_baseline_learns_expected_groups(forecasting_data):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    model = CityWeekdayMeanBaseline()

    result = model.fit(train)

    assert result is model
    assert model.n_samples_seen_ == len(train)
    assert len(model.group_means_) == len(CITIES) * 7


def test_city_weekday_baseline_calculates_group_means(forecasting_data):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    model = CityWeekdayMeanBaseline().fit(train)

    expected = (
        train.assign(weekday=train["date"].dt.day_of_week)
        .groupby(["city", "weekday"])["orders"]
        .mean()
    )

    for (city, weekday), expected_mean in expected.items():
        assert model.group_means_[(city, weekday)] == pytest.approx(expected_mean)


def test_city_weekday_baseline_predicts_from_training_history(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] > "2025-03-31"]

    model = CityWeekdayMeanBaseline().fit(train)

    predictions = model.predict(test)

    assert isinstance(predictions, pd.Series)
    assert predictions.name == "prediction"
    assert len(predictions) == len(test)
    assert np.isfinite(predictions.to_numpy()).all()


def test_city_weekday_baseline_does_not_require_target_during_prediction(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] > "2025-03-31"].drop(
        columns="orders"
    )

    model = CityWeekdayMeanBaseline().fit(train)

    predictions = model.predict(test)

    assert len(predictions) == len(test)


def test_city_weekday_baseline_preserves_original_index(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] > "2025-03-31"].sample(
        frac=1,
        random_state=42,
    )

    model = CityWeekdayMeanBaseline().fit(train)

    predictions = model.predict(test)

    assert predictions.index.equals(test.index)


def test_city_weekday_baseline_predictions_ignore_test_target(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] > "2025-03-31"].copy()

    model = CityWeekdayMeanBaseline().fit(train)

    original_predictions = model.predict(test)

    test["orders"] = -999999.0

    changed_predictions = model.predict(test)

    assert_series_equal(
        original_predictions,
        changed_predictions,
    )


def test_city_weekday_baseline_falls_back_to_global_mean(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    model = CityWeekdayMeanBaseline().fit(train)

    unknown_city = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-04-01")],
            "city": ["UNKNOWN"],
        }
    )

    predictions = model.predict(unknown_city)

    assert predictions.iloc[0] == pytest.approx(train["orders"].mean())


def test_city_weekday_baseline_keeps_city_specific_predictions(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    prediction_date = pd.Timestamp("2025-04-01")

    test = pd.DataFrame(
        {
            "date": [prediction_date, prediction_date],
            "city": ["SP", "RJ"],
        }
    )

    model = CityWeekdayMeanBaseline().fit(train)

    predictions = model.predict(test)

    assert predictions.iloc[0] != predictions.iloc[1]


def test_city_weekday_baseline_rejects_prediction_before_fit(
    forecasting_data,
):
    test = forecasting_data.head(3).drop(columns="orders")

    with pytest.raises(RuntimeError, match="ainda não foi ajustado"):
        CityWeekdayMeanBaseline().predict(test)


def test_city_weekday_baseline_rejects_duplicate_city_date(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"].copy()

    duplicated = pd.concat(
        [train, train.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="uma observação"):
        CityWeekdayMeanBaseline().fit(duplicated)


def test_city_weekday_baseline_rejects_missing_training_column(
    forecasting_data,
):
    train = forecasting_data.drop(columns="city")

    with pytest.raises(ValueError, match="colunas obrigatórias"):
        CityWeekdayMeanBaseline().fit(train)


def test_city_weekday_baseline_rejects_null_city():
    dataframe = make_forecasting_data(
        start="2025-01-01",
        end="2025-01-14",
    )

    dataframe.loc[dataframe.index[0], "city"] = None

    with pytest.raises(ValueError, match="valores nulos"):
        CityWeekdayMeanBaseline().fit(dataframe)


def test_city_weekday_baseline_rejects_null_date():
    dataframe = make_forecasting_data(
        start="2025-01-01",
        end="2025-01-14",
    )

    dataframe["date"] = dataframe["date"].astype("object")
    dataframe.loc[dataframe.index[0], "date"] = None

    with pytest.raises(ValueError, match="valores nulos"):
        CityWeekdayMeanBaseline().fit(dataframe)


@pytest.mark.parametrize(
    "invalid_target",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_city_weekday_baseline_rejects_non_finite_target(
    forecasting_data,
    invalid_target,
):
    train = forecasting_data.head(30).copy()

    train.loc[train.index[0], "orders"] = invalid_target

    with pytest.raises(ValueError, match="finitos"):
        CityWeekdayMeanBaseline().fit(train)


def test_city_weekday_baseline_rejects_non_numeric_target():
    dataframe = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=3),
            "city": ["SP", "SP", "SP"],
            "orders": ["low", "medium", "high"],
        }
    )

    with pytest.raises(ValueError, match="valores numéricos"):
        CityWeekdayMeanBaseline().fit(dataframe)


def test_city_weekday_baseline_does_not_modify_input(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"].copy()

    original = train.copy(deep=True)

    model = CityWeekdayMeanBaseline().fit(train)

    test = forecasting_data.loc[forecasting_data["date"] > "2025-03-31"]

    model.predict(test)

    pd.testing.assert_frame_equal(train, original)


# ---------------------------------------------------------------------------
# SeasonalNaiveBaseline
# ---------------------------------------------------------------------------


def test_seasonal_naive_learns_training_history(forecasting_data):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    model = SeasonalNaiveBaseline()

    result = model.fit(train)

    assert result is model
    assert model.n_samples_seen_ == len(train)
    assert model.training_max_date_ == pd.Timestamp("2025-03-31")
    assert len(model.history_) == len(train)


def test_seasonal_naive_predicts_using_previous_week(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[
        (forecasting_data["date"] >= "2025-04-01")
        & (forecasting_data["date"] <= "2025-04-07")
    ]

    model = SeasonalNaiveBaseline().fit(train)

    predictions = model.predict(test)

    expected = []

    for row in test.itertuples():
        reference_date = row.date - pd.Timedelta(days=7)

        historical_value = train.loc[
            (train["date"] == reference_date) & (train["city"] == row.city),
            "orders",
        ].iloc[0]

        expected.append(historical_value)

    np.testing.assert_allclose(
        predictions.to_numpy(),
        expected,
    )


def test_seasonal_naive_recurses_without_test_actual_values(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[
        (forecasting_data["date"] >= "2025-04-01")
        & (forecasting_data["date"] <= "2025-04-14")
    ].copy()

    model = SeasonalNaiveBaseline().fit(train)

    predictions = model.predict(test)

    predictions_frame = test[["date", "city"]].copy()
    predictions_frame["prediction"] = predictions.to_numpy()

    first_week = predictions_frame.loc[predictions_frame["date"] <= "2025-04-07"]

    second_week = predictions_frame.loc[predictions_frame["date"] >= "2025-04-08"]

    first_week_predictions = first_week.set_index(["date", "city"])["prediction"]

    expected_second_week = [
        first_week_predictions.loc[
            (
                row.date - pd.Timedelta(days=7),
                row.city,
            )
        ]
        for row in second_week.itertuples(index=False)
    ]

    # A segunda semana deve utilizar as previsões da primeira,
    # não os valores reais observados na primeira semana de teste.
    np.testing.assert_allclose(
        second_week["prediction"].to_numpy(),
        expected_second_week,
    )


def test_seasonal_naive_predictions_ignore_test_target(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] >= "2025-04-01"].copy()

    model = SeasonalNaiveBaseline().fit(train)

    original_predictions = model.predict(test)

    test["orders"] = -999999.0

    changed_predictions = model.predict(test)

    assert_series_equal(
        original_predictions,
        changed_predictions,
    )


def test_seasonal_naive_does_not_require_target_during_prediction(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] >= "2025-04-01"].drop(
        columns="orders"
    )

    model = SeasonalNaiveBaseline().fit(train)

    predictions = model.predict(test)

    assert len(predictions) == len(test)
    assert np.isfinite(predictions.to_numpy()).all()


def test_seasonal_naive_preserves_input_index(forecasting_data):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] >= "2025-04-01"].sample(
        frac=1,
        random_state=42,
    )

    model = SeasonalNaiveBaseline().fit(train)

    predictions = model.predict(test)

    assert predictions.index.equals(test.index)


def test_seasonal_naive_sorts_predictions_chronologically(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] >= "2025-04-01"]

    shuffled_test = test.sample(frac=1, random_state=42)

    model = SeasonalNaiveBaseline().fit(train)

    original_predictions = model.predict(test)
    shuffled_predictions = model.predict(shuffled_test)

    original_by_id = pd.Series(
        original_predictions.to_numpy(),
        index=test.index,
    ).sort_index()

    shuffled_by_id = pd.Series(
        shuffled_predictions.to_numpy(),
        index=shuffled_test.index,
    ).sort_index()

    assert_series_equal(original_by_id, shuffled_by_id)


def test_seasonal_naive_uses_city_specific_history(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    prediction_date = pd.Timestamp("2025-04-01")

    test = pd.DataFrame(
        {
            "date": [prediction_date, prediction_date],
            "city": ["SP", "RJ"],
        }
    )

    model = SeasonalNaiveBaseline().fit(train)

    predictions = model.predict(test)

    assert predictions.iloc[0] != predictions.iloc[1]


def test_seasonal_naive_respects_custom_season_length():
    dataframe = make_forecasting_data(
        start="2025-01-01",
        end="2025-01-20",
        cities=("SP",),
    )

    train = dataframe.loc[dataframe["date"] <= "2025-01-10"]
    test = dataframe.loc[dataframe["date"] == "2025-01-11"]

    model = SeasonalNaiveBaseline(season_length_days=3).fit(train)

    prediction = model.predict(test)

    expected = train.loc[
        train["date"] == pd.Timestamp("2025-01-08"),
        "orders",
    ].iloc[0]

    assert prediction.iloc[0] == pytest.approx(expected)


def test_seasonal_naive_rejects_invalid_season_length():
    for invalid_value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="inteiro positivo"):
            SeasonalNaiveBaseline(season_length_days=invalid_value)


def test_seasonal_naive_rejects_prediction_before_fit(
    forecasting_data,
):
    test = forecasting_data.head(3).drop(columns="orders")

    with pytest.raises(RuntimeError, match="ainda não foi ajustado"):
        SeasonalNaiveBaseline().predict(test)


def test_seasonal_naive_rejects_dates_inside_training_period(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] == "2025-03-31"].drop(
        columns="orders"
    )

    model = SeasonalNaiveBaseline().fit(train)

    with pytest.raises(ValueError, match="posteriores"):
        model.predict(test)


def test_seasonal_naive_rejects_missing_historical_reference():
    train = make_forecasting_data(
        start="2025-01-01",
        end="2025-01-10",
        cities=("SP",),
    )

    test = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-01-18")],
            "city": ["SP"],
        }
    )

    model = SeasonalNaiveBaseline().fit(train)

    with pytest.raises(ValueError, match="Não existe observação histórica"):
        model.predict(test)


def test_seasonal_naive_rejects_duplicate_training_city_date(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"].copy()

    duplicated = pd.concat(
        [train, train.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="uma observação"):
        SeasonalNaiveBaseline().fit(duplicated)


def test_seasonal_naive_rejects_duplicate_prediction_city_date(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"]

    test = forecasting_data.loc[forecasting_data["date"] >= "2025-04-01"].head(2)

    duplicated = pd.concat(
        [test, test.iloc[[0]]],
        ignore_index=True,
    ).drop(columns="orders")

    model = SeasonalNaiveBaseline().fit(train)

    with pytest.raises(ValueError, match="uma observação"):
        model.predict(duplicated)


def test_seasonal_naive_rejects_missing_training_column(
    forecasting_data,
):
    train = forecasting_data.drop(columns="orders")

    with pytest.raises(ValueError, match="colunas obrigatórias"):
        SeasonalNaiveBaseline().fit(train)


def test_seasonal_naive_rejects_timezone_mismatch():
    train = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                periods=10,
                freq="D",
                tz="UTC",
            ),
            "city": ["SP"] * 10,
            "orders": np.arange(10, dtype=float),
        }
    )

    test = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-01-11")],
            "city": ["SP"],
        }
    )

    model = SeasonalNaiveBaseline().fit(train)

    with pytest.raises(ValueError, match="fuso horário"):
        model.predict(test)


def test_seasonal_naive_supports_timezone_aware_data():
    train = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                periods=14,
                freq="D",
                tz="UTC",
            ),
            "city": ["SP"] * 14,
            "orders": np.arange(14, dtype=float),
        }
    )

    test = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-15",
                periods=3,
                freq="D",
                tz="UTC",
            ),
            "city": ["SP"] * 3,
        }
    )

    model = SeasonalNaiveBaseline().fit(train)

    predictions = model.predict(test)

    assert len(predictions) == 3
    assert np.isfinite(predictions.to_numpy()).all()


def test_seasonal_naive_does_not_modify_training_data(
    forecasting_data,
):
    train = forecasting_data.loc[forecasting_data["date"] <= "2025-03-31"].copy()

    original = train.copy(deep=True)

    SeasonalNaiveBaseline().fit(train)

    pd.testing.assert_frame_equal(train, original)
