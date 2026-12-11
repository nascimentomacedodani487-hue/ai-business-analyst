"""Testes das baselines sazonais de previsão de demanda."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ai_analyst.ml.forecasting_baselines import (
    CITY_WEEKDAY_MEAN_MODEL_NAME,
    SEASONAL_NAIVE_MODEL_NAME,
    CityWeekdayMeanDemandBaseline,
    SeasonalNaiveDemandBaseline,
)

CITIES = ("Sao Paulo", "Rio de Janeiro", "Curitiba")


def make_demand_data(
    periods: int = 35,
    cities: tuple[str, ...] = CITIES,
) -> pd.DataFrame:
    """Gera histórico diário determinístico com padrões semanais distintos."""

    dates = pd.date_range(
        "2025-01-01",
        periods=periods,
        freq="D",
    )

    rows = []

    for day_index, day in enumerate(dates):
        for city_index, city in enumerate(cities):
            orders = 20 + city_index * 7 + day.day_of_week * 2 + (day_index // 7) * 10

            rows.append(
                {
                    "date": day,
                    "city": city,
                    "orders": orders,
                }
            )

    return pd.DataFrame(rows)


def make_future_data(
    history: pd.DataFrame,
    periods: int = 14,
) -> pd.DataFrame:
    """Cria horizonte futuro para todas as cidades do histórico."""

    last_date = history["date"].max()

    dates = pd.date_range(
        last_date + pd.Timedelta(days=1),
        periods=periods,
        freq="D",
    )

    cities = tuple(history["city"].unique())

    return pd.DataFrame(
        [
            {
                "date": day,
                "city": city,
            }
            for day in dates
            for city in cities
        ]
    )


@pytest.fixture
def demand_data() -> pd.DataFrame:
    """Histórico diário compartilhado pelos testes."""

    return make_demand_data()


@pytest.fixture
def future_data(demand_data: pd.DataFrame) -> pd.DataFrame:
    """Horizonte futuro compartilhado pelos testes."""

    return make_future_data(demand_data)


@pytest.fixture(
    params=[
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
    ids=[
        "seasonal-naive",
        "city-weekday-mean",
    ],
)
def baseline(request):
    """Fornece ambas as implementações para testes de contrato."""

    return request.param()


# ---------------------------------------------------------------------------
# Contratos gerais
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("baseline_class", "expected_name"),
    [
        (
            SeasonalNaiveDemandBaseline,
            SEASONAL_NAIVE_MODEL_NAME,
        ),
        (
            CityWeekdayMeanDemandBaseline,
            CITY_WEEKDAY_MEAN_MODEL_NAME,
        ),
    ],
)
def test_baseline_model_names_are_available(
    baseline_class,
    expected_name,
):
    assert isinstance(expected_name, str)
    assert expected_name.strip()
    assert isinstance(baseline_class(), baseline_class)


def test_baseline_fit_returns_itself(
    baseline,
    demand_data,
):
    result = baseline.fit(demand_data)

    assert result is baseline


def test_baseline_records_training_metadata(
    baseline,
    demand_data,
):
    baseline.fit(demand_data)

    assert baseline.is_fitted_ is True
    assert baseline.city_levels_ == tuple(sorted(CITIES))
    assert baseline.n_samples_seen_ == len(demand_data)
    assert baseline.training_max_date_ == demand_data["date"].max()


def test_baseline_predictions_are_finite_and_nonnegative(
    baseline,
    demand_data,
    future_data,
):
    baseline.fit(demand_data)

    predictions = baseline.predict(future_data)

    assert isinstance(predictions, pd.Series)
    assert predictions.name == "prediction"
    assert len(predictions) == len(future_data)
    assert np.isfinite(predictions.to_numpy()).all()
    assert (predictions >= 0).all()


def test_baseline_preserves_index_after_chronological_sorting(
    baseline,
    demand_data,
):
    future = make_future_data(demand_data).sample(
        frac=1,
        random_state=42,
    )

    baseline.fit(demand_data)

    predictions = baseline.predict(future)

    expected_index = future.sort_values(
        ["date", "city"],
        kind="stable",
    ).index

    assert predictions.index.equals(expected_index)


def test_baseline_does_not_modify_training_data(
    baseline,
    demand_data,
):
    original = demand_data.copy(deep=True)

    baseline.fit(demand_data)

    assert_frame_equal(demand_data, original)


def test_baseline_does_not_modify_future_data(
    baseline,
    demand_data,
    future_data,
):
    baseline.fit(demand_data)

    original = future_data.copy(deep=True)

    baseline.predict(future_data)

    assert_frame_equal(future_data, original)


def test_baseline_predictions_ignore_future_target_values(
    baseline,
    demand_data,
    future_data,
):
    baseline.fit(demand_data)

    original_predictions = baseline.predict(future_data)

    altered_future = future_data.copy()
    altered_future["orders"] = -999999

    altered_predictions = baseline.predict(altered_future)

    np.testing.assert_array_equal(
        original_predictions.to_numpy(),
        altered_predictions.to_numpy(),
    )


def test_baseline_rejects_prediction_before_fit(future_data):
    baseline = SeasonalNaiveDemandBaseline()

    with pytest.raises(RuntimeError, match="ainda não foi ajustada"):
        baseline.predict(future_data)


# ---------------------------------------------------------------------------
# SeasonalNaiveDemandBaseline
# ---------------------------------------------------------------------------


def test_seasonal_naive_repeats_last_complete_week(
    demand_data,
    future_data,
):
    baseline = SeasonalNaiveDemandBaseline().fit(demand_data)

    predictions = baseline.predict(future_data)

    last_week_start = demand_data["date"].max() - pd.Timedelta(days=6)

    last_week = demand_data.loc[demand_data["date"] >= last_week_start]

    expected_by_city_weekday = {
        (row.city, row.date.day_of_week): float(row.orders)
        for row in last_week.itertuples(index=False)
    }

    ordered_future = future_data.sort_values(
        ["date", "city"],
        kind="stable",
    )

    expected = [
        expected_by_city_weekday[(row.city, row.date.day_of_week)]
        for row in ordered_future.itertuples(index=False)
    ]

    np.testing.assert_allclose(
        predictions.to_numpy(),
        expected,
    )


def test_seasonal_naive_repeats_pattern_for_horizon_above_seven_days(
    demand_data,
):
    future = make_future_data(
        demand_data,
        periods=21,
    )

    baseline = SeasonalNaiveDemandBaseline().fit(demand_data)

    predictions = baseline.predict(future)

    result = future.copy()
    result["prediction"] = predictions

    result["weekday"] = result["date"].dt.day_of_week

    for city, group in result.groupby("city"):
        weekly_patterns = group.groupby("weekday")["prediction"].apply(list)

        for values in weekly_patterns:
            assert len(values) == 3
            assert values[0] == pytest.approx(values[1])
            assert values[1] == pytest.approx(values[2])


def test_seasonal_naive_stores_last_week_independently_by_city(
    demand_data,
):
    baseline = SeasonalNaiveDemandBaseline().fit(demand_data)

    last_date = demand_data["date"].max()
    first_weekday_date = last_date - pd.Timedelta(days=6)

    last_week = demand_data.loc[
        demand_data["date"].between(
            first_weekday_date,
            last_date,
            inclusive="both",
        )
    ]

    for row in last_week.itertuples(index=False):
        key = (row.city, row.date.day_of_week)

        assert baseline.last_week_values_[key] == float(row.orders)


def test_seasonal_naive_supports_zero_order_days(
    demand_data,
):
    training = demand_data.copy()

    city = CITIES[0]
    last_date = training.loc[
        training["city"] == city,
        "date",
    ].max()

    training.loc[
        (training["city"] == city) & (training["date"] == last_date),
        "orders",
    ] = 0

    baseline = SeasonalNaiveDemandBaseline().fit(training)

    future = make_future_data(training, periods=7)

    predictions = baseline.predict(future)

    assert np.any(predictions.to_numpy() == 0)


# ---------------------------------------------------------------------------
# CityWeekdayMeanDemandBaseline
# ---------------------------------------------------------------------------


def test_city_weekday_mean_calculates_historical_means(
    demand_data,
):
    baseline = CityWeekdayMeanDemandBaseline().fit(demand_data)

    expected = (
        demand_data.assign(weekday=demand_data["date"].dt.day_of_week)
        .groupby(["city", "weekday"])["orders"]
        .mean()
    )

    for (city, weekday), value in expected.items():
        assert baseline.city_weekday_means_[(city, int(weekday))] == pytest.approx(
            value
        )


def test_city_weekday_mean_predicts_expected_values(
    demand_data,
    future_data,
):
    baseline = CityWeekdayMeanDemandBaseline().fit(demand_data)

    predictions = baseline.predict(future_data)

    expected_means = (
        demand_data.assign(weekday=demand_data["date"].dt.day_of_week)
        .groupby(["city", "weekday"])["orders"]
        .mean()
    )

    ordered_future = future_data.sort_values(
        ["date", "city"],
        kind="stable",
    )

    expected = [
        expected_means.loc[(row.city, row.date.day_of_week)]
        for row in ordered_future.itertuples(index=False)
    ]

    np.testing.assert_allclose(
        predictions.to_numpy(),
        expected,
    )


def test_city_weekday_mean_uses_only_training_history(
    demand_data,
    future_data,
):
    baseline = CityWeekdayMeanDemandBaseline().fit(demand_data)

    original_predictions = baseline.predict(future_data)

    future_with_extreme_values = future_data.copy()
    future_with_extreme_values["orders"] = 1_000_000

    changed_predictions = baseline.predict(future_with_extreme_values)

    np.testing.assert_array_equal(
        original_predictions.to_numpy(),
        changed_predictions.to_numpy(),
    )


def test_city_weekday_mean_returns_fractional_expected_counts(
    demand_data,
):
    training = demand_data.copy()

    baseline = CityWeekdayMeanDemandBaseline().fit(training)

    future = make_future_data(training, periods=7)

    predictions = baseline.predict(future)

    assert np.isfinite(predictions.to_numpy()).all()


# ---------------------------------------------------------------------------
# Validação das cidades e datas futuras
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_unknown_cities(
    baseline_class,
    demand_data,
):
    baseline = baseline_class().fit(demand_data)

    future = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-02-06")],
            "city": ["Unknown City"],
        }
    )

    with pytest.raises(ValueError, match="cidades sem histórico"):
        baseline.predict(future)


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_dates_inside_training_period(
    baseline_class,
    demand_data,
):
    baseline = baseline_class().fit(demand_data)

    historical = demand_data[["date", "city"]].tail(1).copy()

    with pytest.raises(ValueError, match="posteriores"):
        baseline.predict(historical)


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_incompatible_timezones(
    baseline_class,
    demand_data,
):
    training = demand_data.copy()
    training["date"] = training["date"].dt.tz_localize("UTC")

    baseline = baseline_class().fit(training)

    future = make_future_data(demand_data, periods=2)
    future["date"] = future["date"].dt.tz_localize("America/Sao_Paulo")

    with pytest.raises(ValueError, match="fuso horário"):
        baseline.predict(future)


# ---------------------------------------------------------------------------
# Validação de entrada e calendário diário
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_non_dataframe(
    baseline_class,
):
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        baseline_class().fit(None)


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_empty_dataframe(
    baseline_class,
):
    with pytest.raises(ValueError, match="não pode estar vazio"):
        baseline_class().fit(pd.DataFrame(columns=["date", "city", "orders"]))


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_missing_columns(
    baseline_class,
):
    dataframe = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                periods=10,
                freq="D",
            ),
            "city": ["A"] * 10,
        }
    )

    with pytest.raises(ValueError, match="Colunas obrigatórias"):
        baseline_class().fit(dataframe)


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_duplicate_city_date(
    baseline_class,
    demand_data,
):
    duplicated = pd.concat(
        [
            demand_data,
            demand_data.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="somente uma observação"):
        baseline_class().fit(duplicated)


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_incomplete_daily_calendar(
    baseline_class,
    demand_data,
):
    incomplete = demand_data.drop(demand_data.index[10]).copy()

    with pytest.raises(ValueError, match="possui lacunas"):
        baseline_class().fit(incomplete)


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_require_at_least_seven_days(
    baseline_class,
):
    short_history = make_demand_data(
        periods=6,
        cities=("Sao Paulo",),
    )

    with pytest.raises(ValueError, match="pelo menos 7 dias"):
        baseline_class().fit(short_history)


@pytest.mark.parametrize(
    "invalid_date",
    [
        1,
        1.5,
        True,
    ],
)
@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_numeric_or_boolean_dates(
    baseline_class,
    demand_data,
    invalid_date,
):
    training = demand_data.copy()
    training["date"] = training["date"].astype(object)
    training.loc[training.index[0], "date"] = invalid_date

    with pytest.raises(ValueError, match="numéricos ou booleanos|incompatíveis"):
        baseline_class().fit(training)


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_null_dates(
    baseline_class,
    demand_data,
):
    training = demand_data.copy()
    training["date"] = training["date"].astype(object)
    training.loc[training.index[0], "date"] = None

    with pytest.raises(ValueError, match="datas ausentes"):
        baseline_class().fit(training)


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_invalid_city_names(
    baseline_class,
    demand_data,
):
    training = demand_data.copy()
    training.loc[training.index[0], "city"] = " "

    with pytest.raises(ValueError, match="cidades"):
        baseline_class().fit(training)


# ---------------------------------------------------------------------------
# Validação do target de contagem
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_target",
    [
        -1,
        1.5,
        np.nan,
        np.inf,
        -np.inf,
        True,
        1 + 2j,
        None,
    ],
)
@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_reject_invalid_count_targets(
    baseline_class,
    demand_data,
    invalid_target,
):
    training = demand_data.copy()

    training["orders"] = training["orders"].astype(object)

    training.loc[
        training.index[0],
        "orders",
    ] = invalid_target

    with pytest.raises(ValueError):
        baseline_class().fit(training)


# ---------------------------------------------------------------------------
# Configuração e nomes de colunas
# ---------------------------------------------------------------------------


def test_baseline_rejects_invalid_column_names():
    with pytest.raises(ValueError, match="date_column"):
        SeasonalNaiveDemandBaseline(date_column=" ")

    with pytest.raises(ValueError, match="city_column"):
        SeasonalNaiveDemandBaseline(city_column="")

    with pytest.raises(ValueError, match="target_column"):
        SeasonalNaiveDemandBaseline(target_column=" ")


def test_baseline_rejects_repeated_column_names():
    with pytest.raises(ValueError, match="devem ser distintos"):
        SeasonalNaiveDemandBaseline(
            date_column="value",
            city_column="value",
            target_column="orders",
        )


@pytest.mark.parametrize(
    "baseline_class",
    [
        SeasonalNaiveDemandBaseline,
        CityWeekdayMeanDemandBaseline,
    ],
)
def test_baselines_support_custom_column_names(
    baseline_class,
):
    original = make_demand_data(
        periods=28,
        cities=("A",),
    )

    renamed = original.rename(
        columns={
            "date": "day",
            "city": "municipality",
            "orders": "quantity",
        }
    )

    baseline = baseline_class(
        date_column="day",
        city_column="municipality",
        target_column="quantity",
    ).fit(renamed)

    future = make_future_data(original, periods=7).rename(
        columns={
            "date": "day",
            "city": "municipality",
        }
    )

    predictions = baseline.predict(future)

    assert len(predictions) == len(future)
    assert np.isfinite(predictions.to_numpy()).all()
