"""Testes de agregação e modelos de previsão de demanda."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from ai_analyst.ml.forecasting import (
    CountDispersionReport,
    NegativeBinomialDemandRegressor,
    PoissonDemandRegressor,
    _DemandDesignEncoder,
    aggregate_daily_demand,
    assess_count_dispersion,
)

CITIES = ("Sao Paulo", "Rio de Janeiro", "Curitiba")

TRAIN_END = pd.Timestamp("2025-03-31")


def make_orders() -> pd.DataFrame:
    """Cria pedidos com dias e cidades sem observações."""

    return pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "order_ts": pd.to_datetime(
                [
                    "2025-01-01 08:00:00",
                    "2025-01-01 14:00:00",
                    "2025-01-03 09:00:00",
                    "2025-01-03 11:00:00",
                ]
            ),
            "city": [
                "A",
                "A",
                "A",
                "B",
            ],
            "status": [
                "delivered",
                "canceled",
                "delivered",
                "canceled",
            ],
        }
    )


def make_demand_data(
    periods: int = 150,
    cities: tuple[str, ...] = CITIES,
    seed: int = 42,
) -> pd.DataFrame:
    """Gera contagens diárias sintéticas e reproduzíveis."""

    rng = np.random.default_rng(seed)

    dates = pd.date_range(
        "2025-01-01",
        periods=periods,
        freq="D",
    )

    rows = []

    for day in dates:
        for city_index, city in enumerate(cities):
            annual_component = 1.5 * np.sin(2.0 * np.pi * (day.day_of_year - 1) / 365.0)

            rate = 18.0 + city_index * 4.0 + day.day_of_week * 1.2 + annual_component

            rows.append(
                {
                    "date": day,
                    "city": city,
                    "orders": int(rng.poisson(rate)),
                }
            )

    return pd.DataFrame(rows)


def make_invalid_datetime_series(
    index: pd.Index,
    kind: str,
) -> pd.Series:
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
        values = [1 if position == 0 else "2025-01-01" for position in range(size)]

        return pd.Series(
            values,
            index=index,
            dtype=object,
        )

    raise ValueError(f"Tipo de teste desconhecido: {kind}")


@pytest.fixture(scope="module")
def demand_data() -> pd.DataFrame:
    """Dataset diário para os testes dos modelos estatísticos."""

    return make_demand_data()


@pytest.fixture(scope="module")
def fitted_glm_models(demand_data):
    """Ajusta os GLMs uma vez para reutilização nos testes."""

    train = demand_data.loc[demand_data["date"] <= TRAIN_END].copy()

    test = demand_data.loc[demand_data["date"] > TRAIN_END].copy()

    poisson = PoissonDemandRegressor(
        max_iter=200,
    ).fit(train)

    negative_binomial = NegativeBinomialDemandRegressor(
        alpha=0.5,
        max_iter=200,
    ).fit(train)

    return {
        "train": train,
        "test": test,
        "poisson": poisson,
        "negative_binomial": negative_binomial,
    }


# ---------------------------------------------------------------------------
# Agregação diária de pedidos
# ---------------------------------------------------------------------------


def test_aggregate_daily_demand_counts_orders_by_city_and_date():
    orders = make_orders()

    result = aggregate_daily_demand(orders)

    assert len(result) == 4
    assert list(result.columns) == ["city", "date", "orders"]


def test_aggregate_daily_demand_preserves_total_orders():
    orders = make_orders()

    result = aggregate_daily_demand(orders)

    assert int(result["orders"].sum()) == len(orders)


def test_aggregate_daily_demand_includes_canceled_orders():
    orders = make_orders()

    result = aggregate_daily_demand(orders)

    assert result["orders"].sum() == 4

    assert (
        result.loc[
            (result["city"] == "A") & (result["date"] == pd.Timestamp("2025-01-01")),
            "orders",
        ].iloc[0]
        == 2
    )


def test_aggregate_daily_demand_preserves_zero_order_days():
    orders = make_orders()

    result = aggregate_daily_demand(orders)

    zero_rows = result.loc[result["orders"] == 0]

    assert len(zero_rows) == 1
    assert zero_rows.iloc[0]["city"] == "A"
    assert zero_rows.iloc[0]["date"] == pd.Timestamp("2025-01-02")


def test_aggregate_daily_demand_creates_calendar_from_first_city_observation():
    orders = make_orders()

    result = aggregate_daily_demand(orders)

    assert result["city"].nunique() == 2
    assert result["date"].nunique() == 3
    assert len(result) == 4

    city_dates = (
        result.groupby("city")["date"]
        .agg(["min", "max", "count"])
        .to_dict(orient="index")
    )

    assert city_dates == {
        "A": {
            "min": pd.Timestamp("2025-01-01"),
            "max": pd.Timestamp("2025-01-03"),
            "count": 3,
        },
        "B": {
            "min": pd.Timestamp("2025-01-03"),
            "max": pd.Timestamp("2025-01-03"),
            "count": 1,
        },
    }


def test_aggregate_daily_demand_returns_chronologically_sorted_data():
    orders = make_orders()

    result = aggregate_daily_demand(orders.sample(frac=1, random_state=42))

    expected = result.sort_values(
        ["date", "city"],
        kind="stable",
    ).reset_index(drop=True)

    assert_frame_equal(result, expected)


def test_aggregate_daily_demand_returns_integer_counts():
    result = aggregate_daily_demand(make_orders())

    assert pd.api.types.is_integer_dtype(result["orders"])


def test_aggregate_daily_demand_supports_custom_target_name():
    result = aggregate_daily_demand(
        make_orders(),
        target_column="daily_orders",
    )

    assert "daily_orders" in result.columns
    assert "orders" not in result.columns


def test_aggregate_daily_demand_supports_custom_source_columns():
    orders = pd.DataFrame(
        {
            "id": [1, 2],
            "created_at": pd.to_datetime(
                [
                    "2025-01-01 10:00:00",
                    "2025-01-01 11:00:00",
                ]
            ),
            "municipality": ["A", "A"],
        }
    )

    result = aggregate_daily_demand(
        orders,
        date_column="created_at",
        city_column="municipality",
        order_id_column="id",
        target_column="quantity",
    )

    assert len(result) == 1
    assert result["quantity"].iloc[0] == 2


def test_aggregate_daily_demand_accepts_missing_order_id_column():
    orders = make_orders().drop(columns="order_id")

    result = aggregate_daily_demand(orders)

    assert result["orders"].sum() == 4


def test_aggregate_daily_demand_does_not_modify_input():
    orders = make_orders()
    original = orders.copy(deep=True)

    aggregate_daily_demand(orders)

    assert_frame_equal(orders, original)


def test_aggregate_daily_demand_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        aggregate_daily_demand(None)


def test_aggregate_daily_demand_rejects_empty_dataframe():
    orders = pd.DataFrame(columns=["order_id", "order_ts", "city"])

    with pytest.raises(ValueError, match="não pode estar vazio"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_missing_columns():
    orders = pd.DataFrame(
        {
            "order_ts": pd.to_datetime(["2025-01-01"]),
        }
    )

    with pytest.raises(ValueError, match="colunas obrigatórias"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_duplicate_columns():
    orders = pd.DataFrame(
        [
            [1, pd.Timestamp("2025-01-01"), "A", "B"],
        ],
        columns=["order_id", "order_ts", "city", "city"],
    )

    with pytest.raises(ValueError, match="colunas duplicadas"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_duplicate_order_ids():
    orders = make_orders()
    orders.loc[1, "order_id"] = orders.loc[0, "order_id"]

    with pytest.raises(ValueError, match="identificadores duplicados"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_null_order_ids():
    orders = make_orders()
    orders["order_id"] = orders["order_id"].astype("object")
    orders.loc[0, "order_id"] = pd.NA

    with pytest.raises(ValueError, match="identificadores nulos"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_invalid_dates():
    orders = make_orders()
    orders["order_ts"] = orders["order_ts"].astype("object")
    orders.loc[0, "order_ts"] = "invalid-date"

    with pytest.raises(ValueError, match="valores inválidos"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_null_dates():
    orders = make_orders()
    orders["order_ts"] = orders["order_ts"].astype("object")
    orders.loc[0, "order_ts"] = None

    with pytest.raises(ValueError, match="valores nulos"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_empty_city_names():
    orders = make_orders()
    orders.loc[0, "city"] = " "

    with pytest.raises(ValueError, match="nomes de cidade"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_invalid_city_types():
    orders = make_orders()
    orders["city"] = orders["city"].astype("object")
    orders.loc[0, "city"] = 123

    with pytest.raises(ValueError, match="nomes de cidade"):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_rejects_invalid_target_name():
    with pytest.raises(ValueError, match="target_column"):
        aggregate_daily_demand(
            make_orders(),
            target_column="date",
        )


def test_aggregate_daily_demand_does_not_create_future_city_in_training():
    orders = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "order_ts": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-04",
                    "2025-01-05",
                ]
            ),
            "city": [
                "Historical City",
                "Historical City",
                "Future City",
                "Future City",
            ],
        }
    )

    demand = aggregate_daily_demand(orders)

    cutoff = pd.Timestamp("2025-01-03")

    train = demand.loc[demand["date"] <= cutoff]
    validation = demand.loc[demand["date"] > cutoff]

    assert set(train["city"]) == {"Historical City"}
    assert "Future City" not in set(train["city"])
    assert "Future City" in set(validation["city"])

    future_city_dates = validation.loc[
        validation["city"] == "Future City",
        "date",
    ]

    assert future_city_dates.tolist() == [
        pd.Timestamp("2025-01-04"),
        pd.Timestamp("2025-01-05"),
    ]


def test_demand_encoder_does_not_learn_city_first_seen_after_cutoff():
    orders = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "order_ts": pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-04",
                    "2025-01-05",
                ]
            ),
            "city": [
                "Historical City",
                "Historical City",
                "Future City",
                "Future City",
            ],
        }
    )

    demand = aggregate_daily_demand(orders)

    cutoff = pd.Timestamp("2025-01-03")

    train = demand.loc[demand["date"] <= cutoff].copy()
    validation = demand.loc[
        (demand["date"] > cutoff) & (demand["city"] == "Future City"),
        ["date", "city"],
    ].copy()

    encoder = _DemandDesignEncoder(
        date_column="date",
        city_column="city",
    ).fit(train)

    assert encoder.city_levels_ == ("Historical City",)

    with pytest.raises(ValueError, match="cidades sem histórico"):
        encoder.transform(validation)


# ---------------------------------------------------------------------------
# Diagnóstico de dispersão
# ---------------------------------------------------------------------------


def test_count_dispersion_without_expected_values():
    report = assess_count_dispersion(
        [1, 2, 3, 4],
    )

    assert isinstance(report, CountDispersionReport)
    assert report.n_observations == 4
    assert report.mean == pytest.approx(2.5)
    assert report.variance == pytest.approx(5.0 / 3.0)
    assert report.variance_to_mean == pytest.approx(2.0 / 3.0)
    assert report.pearson_chi2 is None
    assert report.residual_degrees_of_freedom is None


def test_count_dispersion_identifies_overdispersion():
    report = assess_count_dispersion(
        [0, 20, 0, 20],
        expected=[10, 10, 10, 10],
        model_degrees_of_freedom=1,
    )

    assert report.is_overdispersed is True
    assert report.pearson_chi2 == pytest.approx(40.0)
    assert report.residual_degrees_of_freedom == 3
    assert report.dispersion_ratio == pytest.approx(40.0 / 3.0)


def test_count_dispersion_does_not_identify_overdispersion():
    report = assess_count_dispersion(
        [10, 12, 8, 9],
        expected=[10, 10, 10, 10],
        model_degrees_of_freedom=1,
    )

    assert report.is_overdispersed is False
    assert report.dispersion_ratio == pytest.approx(0.3)


def test_count_dispersion_uses_custom_threshold():
    report = assess_count_dispersion(
        [0, 20, 0, 20],
        expected=[10, 10, 10, 10],
        model_degrees_of_freedom=1,
        threshold=15.0,
    )

    assert report.is_overdispersed is False
    assert report.threshold == 15.0


def test_count_dispersion_supports_all_zero_counts():
    report = assess_count_dispersion([0, 0, 0, 0])

    assert report.mean == 0
    assert report.variance == 0
    assert report.variance_to_mean == 0
    assert report.is_overdispersed is False


def test_count_dispersion_supports_single_observation():
    report = assess_count_dispersion([5])

    assert report.n_observations == 1
    assert report.variance == 0
    assert report.dispersion_ratio == 0


def test_count_dispersion_rejects_empty_values():
    with pytest.raises(ValueError, match="vetor não vazio"):
        assess_count_dispersion([])


def test_count_dispersion_rejects_multidimensional_values():
    with pytest.raises(ValueError, match="vetor não vazio"):
        assess_count_dispersion([[1, 2], [3, 4]])


@pytest.mark.parametrize(
    "invalid_values",
    [
        [-1, 2, 3],
        [1, np.nan, 3],
        [1, np.inf, 3],
        [1, -np.inf, 3],
        [1, 2.5, 3],
    ],
)
def test_count_dispersion_rejects_invalid_counts(invalid_values):
    with pytest.raises(ValueError):
        assess_count_dispersion(invalid_values)


def test_count_dispersion_rejects_non_numeric_actual():
    with pytest.raises(ValueError, match="contagens numéricas"):
        assess_count_dispersion(["one", "two", "three"])


def test_count_dispersion_rejects_expected_length_mismatch():
    with pytest.raises(ValueError, match="mesmo número de observações"):
        assess_count_dispersion(
            [1, 2, 3],
            expected=[1, 2],
        )


def test_count_dispersion_rejects_non_positive_expected():
    with pytest.raises(ValueError, match="médias positivas"):
        assess_count_dispersion(
            [1, 2, 3],
            expected=[1, 0, 3],
        )


def test_count_dispersion_rejects_invalid_degrees_of_freedom():
    with pytest.raises(ValueError, match="graus de liberdade"):
        assess_count_dispersion(
            [1, 2],
            expected=[1, 2],
            model_degrees_of_freedom=2,
        )


def test_count_dispersion_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="threshold"):
        assess_count_dispersion(
            [1, 2, 3],
            threshold=0,
        )


def test_count_dispersion_rejects_boolean_threshold():
    with pytest.raises(ValueError, match="threshold"):
        assess_count_dispersion(
            [1, 2, 3],
            threshold=True,
        )


def test_count_dispersion_report_is_immutable():
    report = assess_count_dispersion([1, 2, 3])

    with pytest.raises(AttributeError):
        report.mean = 100


# ---------------------------------------------------------------------------
# Engenharia de atributos temporais
# ---------------------------------------------------------------------------


def test_poisson_encoder_contains_cyclic_annual_features(
    fitted_glm_models,
):
    poisson = fitted_glm_models["poisson"]

    names = set(poisson.encoder_.feature_names_)

    assert "annual_sin" in names
    assert "annual_cos" in names
    assert "trend_years" in names


def test_poisson_encoder_does_not_create_month_dummy_features(
    fitted_glm_models,
):
    poisson = fitted_glm_models["poisson"]

    names = poisson.encoder_.feature_names_

    assert not any(name.startswith("month_") for name in names)


def test_poisson_design_matrix_has_full_column_rank(
    fitted_glm_models,
):
    train = fitted_glm_models["train"]
    encoder = fitted_glm_models["poisson"].encoder_

    design = encoder.transform(train)

    rank = np.linalg.matrix_rank(design.to_numpy(dtype=float))

    assert rank == design.shape[1]


def test_poisson_design_matrix_is_finite(
    fitted_glm_models,
):
    train = fitted_glm_models["train"]
    encoder = fitted_glm_models["poisson"].encoder_

    design = encoder.transform(train)

    assert np.isfinite(design.to_numpy()).all()


def test_poisson_encoder_supports_future_months(
    fitted_glm_models,
):
    poisson = fitted_glm_models["poisson"]

    future = pd.DataFrame(
        {
            "date": [
                pd.Timestamp("2025-12-15"),
                pd.Timestamp("2025-12-16"),
            ],
            "city": [
                CITIES[0],
                CITIES[1],
            ],
        }
    )

    design = poisson.encoder_.transform(future)

    assert len(design) == 2
    assert np.isfinite(design.to_numpy()).all()
    assert "annual_sin" in design.columns
    assert "annual_cos" in design.columns


def test_poisson_encoder_rejects_unknown_city(
    fitted_glm_models,
):
    poisson = fitted_glm_models["poisson"]

    unknown_city = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-04-01")],
            "city": ["Unknown City"],
        }
    )

    with pytest.raises(ValueError, match="cidades sem histórico"):
        poisson.encoder_.transform(unknown_city)


def test_poisson_encoder_rejects_duplicate_city_date(
    demand_data,
):
    train = demand_data.loc[demand_data["date"] <= TRAIN_END].copy()

    duplicated = pd.concat(
        [train, train.iloc[[0]]],
        ignore_index=True,
    )

    model = PoissonDemandRegressor()

    with pytest.raises(ValueError, match="uma observação"):
        model.fit(duplicated)


def test_poisson_encoder_rejects_different_aware_timezones():
    train = make_demand_data(periods=100)
    train["date"] = train["date"].dt.tz_localize("America/New_York")

    encoder = _DemandDesignEncoder(
        date_column="date",
        city_column="city",
    ).fit(train)

    future = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(
                ["2025-04-12"],
                tz="UTC",
            ),
            "city": [CITIES[0]],
        }
    )

    with pytest.raises(ValueError, match="mesmo fuso horário"):
        encoder.transform(future)


def test_poisson_encoder_rejects_duplicate_city_date_during_transform(
    fitted_glm_models,
):
    encoder = fitted_glm_models["poisson"].encoder_

    original = fitted_glm_models["test"][["date", "city"]].iloc[[0]]

    duplicated = pd.concat(
        [original, original],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="uma observação"):
        encoder.transform(duplicated)


def test_poisson_encoder_trend_uses_calendar_days_across_dst():
    train = make_demand_data(periods=100)
    train["date"] = train["date"].dt.tz_localize("America/New_York")

    encoder = _DemandDesignEncoder(
        date_column="date",
        city_column="city",
    ).fit(train)

    future = pd.DataFrame(
        {
            "date": pd.DatetimeIndex(
                [
                    "2025-03-08",
                    "2025-03-10",
                ],
                tz="America/New_York",
            ),
            "city": [
                CITIES[0],
                CITIES[0],
            ],
        }
    )

    design = encoder.transform(future)

    trend_difference = design["trend_years"].iloc[1] - design["trend_years"].iloc[0]

    assert trend_difference == pytest.approx(2.0 / 365.25)


# ---------------------------------------------------------------------------
# PoissonDemandRegressor
# ---------------------------------------------------------------------------


def test_poisson_model_converges(fitted_glm_models):
    model = fitted_glm_models["poisson"]

    assert model.results_.converged is True
    assert model.n_samples_seen_ == 270
    assert model.results_.family.__class__.__name__ == "Poisson"


def test_poisson_model_returns_itself_after_fit(demand_data):
    train = demand_data.loc[demand_data["date"] <= TRAIN_END]

    model = PoissonDemandRegressor()

    result = model.fit(train)

    assert result is model


def test_poisson_model_produces_finite_predictions(
    fitted_glm_models,
):
    model = fitted_glm_models["poisson"]
    test = fitted_glm_models["test"]

    predictions = model.predict(test)

    assert isinstance(predictions, pd.Series)
    assert predictions.name == "prediction"
    assert len(predictions) == len(test)
    assert np.isfinite(predictions.to_numpy()).all()
    assert (predictions >= 0).all()


def test_poisson_model_preserves_prediction_index(
    fitted_glm_models,
):
    model = fitted_glm_models["poisson"]
    test = fitted_glm_models["test"].sample(
        frac=1,
        random_state=42,
    )

    predictions = model.predict(test)

    assert predictions.index.equals(test.index)


def test_poisson_model_does_not_require_target_during_prediction(
    fitted_glm_models,
):
    model = fitted_glm_models["poisson"]

    test = fitted_glm_models["test"][["date", "city"]]

    predictions = model.predict(test)

    assert len(predictions) == len(test)


def test_poisson_model_predictions_ignore_actual_test_values(
    fitted_glm_models,
):
    model = fitted_glm_models["poisson"]

    test = fitted_glm_models["test"].copy()

    original_predictions = model.predict(test)

    test["orders"] = -999999

    changed_predictions = model.predict(test)

    assert_series_equal(
        original_predictions,
        changed_predictions,
    )


def test_poisson_model_reports_pearson_dispersion(
    fitted_glm_models,
):
    report = fitted_glm_models["poisson"].dispersion_report_

    assert isinstance(report, CountDispersionReport)
    assert report.pearson_chi2 is not None
    assert report.residual_degrees_of_freedom is not None
    assert report.dispersion_ratio >= 0


def test_poisson_model_rejects_prediction_before_fit(
    demand_data,
):
    test = demand_data[["date", "city"]].tail(3)

    with pytest.raises(RuntimeError, match="ainda não foi ajustado"):
        PoissonDemandRegressor().predict(test)


def test_poisson_model_rejects_prediction_inside_training_period(
    fitted_glm_models,
):
    model = fitted_glm_models["poisson"]

    historical = fitted_glm_models["train"][["date", "city"]].tail(3)

    with pytest.raises(ValueError, match="posteriores"):
        model.predict(historical)


def test_poisson_model_rejects_all_zero_training_target(
    demand_data,
):
    train = demand_data.head(30).copy()
    train["orders"] = 0

    with pytest.raises(ValueError, match="pedido positivo"):
        PoissonDemandRegressor().fit(train)


def test_poisson_model_rejects_rank_deficient_design(
    demand_data,
):
    train = demand_data.head(21).copy()

    with pytest.raises(ValueError, match="não possui posto completo"):
        PoissonDemandRegressor().fit(train)


def test_poisson_model_does_not_modify_training_data(
    demand_data,
):
    train = demand_data.loc[demand_data["date"] <= TRAIN_END].copy()

    original = train.copy(deep=True)

    PoissonDemandRegressor().fit(train)

    assert_frame_equal(train, original)


def test_poisson_model_rejects_non_dataframe_prediction(
    fitted_glm_models,
):
    model = fitted_glm_models["poisson"]

    with pytest.raises(TypeError, match="pandas.DataFrame"):
        model.predict(None)


@pytest.mark.parametrize(
    "invalid_target",
    [
        -1,
        1.5,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_poisson_model_rejects_invalid_count_target(
    demand_data,
    invalid_target,
):
    train = demand_data.loc[demand_data["date"] <= TRAIN_END].copy()

    train["orders"] = train["orders"].astype(float)
    train.loc[train.index[0], "orders"] = invalid_target

    with pytest.raises(ValueError):
        PoissonDemandRegressor().fit(train)


# ---------------------------------------------------------------------------
# NegativeBinomialDemandRegressor
# ---------------------------------------------------------------------------


def test_negative_binomial_model_converges(fitted_glm_models):
    model = fitted_glm_models["negative_binomial"]

    assert model.results_.converged is True
    assert model.n_samples_seen_ == 270
    assert model.alpha == 0.5
    assert model.results_.family.__class__.__name__ == "NegativeBinomial"


def test_negative_binomial_model_returns_itself_after_fit(
    demand_data,
):
    train = demand_data.loc[demand_data["date"] <= TRAIN_END]

    model = NegativeBinomialDemandRegressor(alpha=0.5)

    result = model.fit(train)

    assert result is model


def test_negative_binomial_model_produces_finite_predictions(
    fitted_glm_models,
):
    model = fitted_glm_models["negative_binomial"]
    test = fitted_glm_models["test"]

    predictions = model.predict(test)

    assert isinstance(predictions, pd.Series)
    assert predictions.name == "prediction"
    assert len(predictions) == len(test)
    assert np.isfinite(predictions.to_numpy()).all()
    assert (predictions >= 0).all()


def test_negative_binomial_model_preserves_prediction_index(
    fitted_glm_models,
):
    model = fitted_glm_models["negative_binomial"]

    test = fitted_glm_models["test"].sample(
        frac=1,
        random_state=42,
    )

    predictions = model.predict(test)

    assert predictions.index.equals(test.index)


def test_negative_binomial_does_not_require_target_during_prediction(
    fitted_glm_models,
):
    model = fitted_glm_models["negative_binomial"]

    test = fitted_glm_models["test"][["date", "city"]]

    predictions = model.predict(test)

    assert len(predictions) == len(test)


def test_negative_binomial_predictions_ignore_test_target(
    fitted_glm_models,
):
    model = fitted_glm_models["negative_binomial"]
    test = fitted_glm_models["test"].copy()

    original_predictions = model.predict(test)

    test["orders"] = -999999

    changed_predictions = model.predict(test)

    assert_series_equal(
        original_predictions,
        changed_predictions,
    )


def test_negative_binomial_rejects_prediction_before_fit(
    demand_data,
):
    test = demand_data[["date", "city"]].tail(3)

    with pytest.raises(RuntimeError, match="ainda não foi ajustado"):
        NegativeBinomialDemandRegressor().predict(test)


def test_negative_binomial_rejects_non_dataframe_prediction(
    fitted_glm_models,
):
    model = fitted_glm_models["negative_binomial"]

    with pytest.raises(TypeError, match="pandas.DataFrame"):
        model.predict(None)


def test_negative_binomial_rejects_invalid_alpha():
    for invalid_alpha in (
        0,
        -1,
        True,
        np.nan,
        np.inf,
    ):
        with pytest.raises(ValueError, match="alpha"):
            NegativeBinomialDemandRegressor(alpha=invalid_alpha)


def test_negative_binomial_rejects_invalid_iterations():
    with pytest.raises(ValueError, match="max_iter"):
        NegativeBinomialDemandRegressor(max_iter=0)


def test_negative_binomial_rejects_invalid_tolerance():
    with pytest.raises(ValueError, match="tolerance"):
        NegativeBinomialDemandRegressor(tolerance=0)


def test_negative_binomial_rejects_all_zero_training_target(
    demand_data,
):
    train = demand_data.head(30).copy()
    train["orders"] = 0

    with pytest.raises(ValueError, match="pedido positivo"):
        NegativeBinomialDemandRegressor().fit(train)


def test_negative_binomial_rejects_rank_deficient_design(
    demand_data,
):
    train = demand_data.head(21).copy()

    with pytest.raises(ValueError, match="não possui posto completo"):
        NegativeBinomialDemandRegressor().fit(train)


def test_negative_binomial_does_not_modify_training_data(
    demand_data,
):
    train = demand_data.loc[demand_data["date"] <= TRAIN_END].copy()

    original = train.copy(deep=True)

    NegativeBinomialDemandRegressor(alpha=0.5).fit(train)

    assert_frame_equal(train, original)


# ---------------------------------------------------------------------------
# Compatibilidade de fuso horário durante previsão
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_key",
    [
        "poisson",
        "negative_binomial",
    ],
)
def test_glm_models_reject_prediction_with_incompatible_timezone(
    fitted_glm_models,
    model_key,
):
    model = fitted_glm_models[model_key]

    prediction = fitted_glm_models["test"][["date", "city"]].iloc[[0]].copy()
    prediction["date"] = prediction["date"].dt.tz_localize("UTC")

    with pytest.raises(ValueError, match="mesmo fuso horário"):
        model.predict(prediction)


# ---------------------------------------------------------------------------
# Regressão: validação explícita dos tipos temporais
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
def test_aggregate_daily_demand_rejects_numeric_or_incompatible_dates(
    invalid_kind,
):
    orders = make_orders()

    orders["order_ts"] = make_invalid_datetime_series(
        orders.index,
        invalid_kind,
    )

    with pytest.raises(
        ValueError,
        match="numéricos|datas explícitas",
    ):
        aggregate_daily_demand(orders)


def test_aggregate_daily_demand_accepts_explicit_date_strings_in_object_column():
    orders = make_orders()

    orders["order_ts"] = (
        orders["order_ts"].dt.strftime("%Y-%m-%d %H:%M:%S").astype(object)
    )

    result = aggregate_daily_demand(orders)

    assert result["orders"].sum() == len(orders)
    assert pd.api.types.is_datetime64_any_dtype(result["date"].dtype)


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
def test_demand_encoder_rejects_numeric_or_incompatible_dates_during_fit(
    invalid_kind,
):
    dataframe = make_demand_data(
        periods=28,
        cities=("SP",),
    )

    dataframe["date"] = make_invalid_datetime_series(
        dataframe.index,
        invalid_kind,
    )

    encoder = _DemandDesignEncoder(
        date_column="date",
        city_column="city",
    )

    with pytest.raises(
        ValueError,
        match="numéricos|datas explícitas",
    ):
        encoder.fit(dataframe)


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
def test_demand_encoder_rejects_numeric_or_incompatible_dates_during_transform(
    invalid_kind,
):
    train = make_demand_data(
        periods=28,
        cities=("SP",),
    )

    encoder = _DemandDesignEncoder(
        date_column="date",
        city_column="city",
    ).fit(train)

    future = pd.DataFrame(
        {
            "date": [pd.Timestamp("2025-01-29")],
            "city": ["SP"],
        }
    )

    future["date"] = make_invalid_datetime_series(
        future.index,
        invalid_kind,
    )

    with pytest.raises(
        ValueError,
        match="numéricos|datas explícitas",
    ):
        encoder.transform(future)


def test_demand_encoder_accepts_explicit_date_strings_in_object_columns():
    train = make_demand_data(
        periods=28,
        cities=("SP",),
    )

    train["date"] = train["date"].dt.strftime("%Y-%m-%d").astype(object)

    encoder = _DemandDesignEncoder(
        date_column="date",
        city_column="city",
    ).fit(train)

    future = pd.DataFrame(
        {
            "date": pd.Series(["2025-01-29"], dtype=object),
            "city": ["SP"],
        }
    )

    design = encoder.transform(future)

    assert len(design) == 1
    assert np.isfinite(design.to_numpy()).all()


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
@pytest.mark.parametrize(
    "model_class",
    [
        PoissonDemandRegressor,
        NegativeBinomialDemandRegressor,
    ],
)
def test_glm_models_reject_numeric_or_incompatible_dates_during_fit(
    demand_data,
    model_class,
    invalid_kind,
):
    train = demand_data.loc[demand_data["date"] <= TRAIN_END].copy()

    train["date"] = make_invalid_datetime_series(
        train.index,
        invalid_kind,
    )

    with pytest.raises(
        ValueError,
        match="numéricos|datas explícitas",
    ):
        model_class().fit(train)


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
@pytest.mark.parametrize(
    ("model_key", "target_class"),
    [
        ("poisson", PoissonDemandRegressor),
        ("negative_binomial", NegativeBinomialDemandRegressor),
    ],
)
def test_glm_models_reject_numeric_or_incompatible_dates_during_prediction(
    fitted_glm_models,
    invalid_kind,
    model_key,
    target_class,
):
    model = fitted_glm_models[model_key]

    prediction = fitted_glm_models["test"][["date", "city"]].iloc[[0]].copy()

    prediction["date"] = make_invalid_datetime_series(
        prediction.index,
        invalid_kind,
    )

    assert isinstance(model, target_class)

    with pytest.raises(
        ValueError,
        match="numéricos|datas explícitas",
    ):
        model.predict(prediction)
