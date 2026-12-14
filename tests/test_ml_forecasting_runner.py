"""Testes do runner de avaliação temporal de previsão de demanda."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import ai_analyst.ml.forecasting_runner as forecasting_runner
from ai_analyst.ml.forecasting import CountDispersionReport
from ai_analyst.ml.forecasting_baselines import (
    CITY_WEEKDAY_MEAN_MODEL_NAME,
    SEASONAL_NAIVE_MODEL_NAME,
)

CITIES = ("Sao Paulo", "Rio de Janeiro")
CITY_FACTORS = {
    "Sao Paulo": 0,
    "Rio de Janeiro": 1,
}
START_DATE = pd.Timestamp("2025-01-01")

VALIDATION_WINDOWS = (
    ("2025-01-29", "2025-02-02"),
    ("2025-02-19", "2025-02-27"),
)

ALPHA_CANDIDATES = (0.25, 0.5, 1.0)


def expected_demand(
    day: pd.Timestamp,
    city: str,
) -> float:
    """Retorna o valor determinístico usado para gerar o painel."""

    day_index = (day.normalize() - START_DATE).days

    return float(20 + CITY_FACTORS[city] * 13 + day.day_of_week * 2 + day_index // 7)


def make_demand_panel(
    start: str = "2025-01-01",
    end: str = "2025-02-28",
    cities: tuple[str, ...] = CITIES,
) -> pd.DataFrame:
    """Cria um painel diário determinístico com múltiplas cidades."""

    dates = pd.date_range(
        start,
        end,
        freq="D",
    )

    return pd.DataFrame(
        [
            {
                "date": day,
                "city": city,
                "orders": int(expected_demand(day, city)),
            }
            for day in dates
            for city in cities
        ]
    )


@pytest.fixture
def demand_panel() -> pd.DataFrame:
    """Painel diário compartilhado pelos testes."""

    return make_demand_panel()


@pytest.fixture
def runner() -> forecasting_runner.DemandForecastingRunner:
    """Runner com candidatos NB2 pequenos para testes rápidos."""

    return forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=ALPHA_CANDIDATES,
    )


@pytest.fixture
def patched_statistical_models(monkeypatch):
    """Substitui GLMs por modelos determinísticos controlados."""

    class FakePoissonDemandRegressor:
        fit_ends: list[pd.Timestamp] = []
        prediction_calls = 0
        prediction_columns: list[tuple[str, ...]] = []

        def __init__(
            self,
            date_column="date",
            city_column="city",
            target_column="orders",
            **kwargs,
        ):
            self.date_column = date_column
            self.city_column = city_column
            self.target_column = target_column

        def fit(self, dataframe):
            assert self.target_column in dataframe.columns

            self.fit_ends.append(dataframe[self.date_column].max())

            target = dataframe[self.target_column].to_numpy(dtype=float)

            self.dispersion_report_ = CountDispersionReport(
                n_observations=len(target),
                mean=float(np.mean(target)),
                variance=float(np.var(target, ddof=1)),
                variance_to_mean=1.8,
                dispersion_ratio=1.8,
                threshold=1.5,
                is_overdispersed=True,
                pearson_chi2=1.8 * max(len(target) - 1, 1),
                residual_degrees_of_freedom=max(len(target) - 1, 1),
            )

            return self

        def predict(self, dataframe):
            assert self.target_column not in dataframe.columns

            type(self).prediction_calls += 1
            type(self).prediction_columns.append(tuple(dataframe.columns))

            values = [
                expected_demand(row[self.date_column], row[self.city_column]) + 6.0
                for _, row in dataframe.iterrows()
            ]

            return pd.Series(
                values,
                index=dataframe.index,
                name="prediction",
                dtype=float,
            )

    class FakeNegativeBinomialDemandRegressor:
        fit_ends: list[tuple[float, pd.Timestamp]] = []
        prediction_calls = 0
        prediction_columns: list[tuple[str, ...]] = []

        def __init__(
            self,
            date_column="date",
            city_column="city",
            target_column="orders",
            alpha=1.0,
            **kwargs,
        ):
            self.date_column = date_column
            self.city_column = city_column
            self.target_column = target_column
            self.alpha = float(alpha)

        def fit(self, dataframe):
            assert self.target_column in dataframe.columns

            type(self).fit_ends.append(
                (
                    self.alpha,
                    dataframe[self.date_column].max(),
                )
            )

            return self

        def predict(self, dataframe):
            assert self.target_column not in dataframe.columns

            type(self).prediction_calls += 1
            type(self).prediction_columns.append(tuple(dataframe.columns))

            offset = 0.0 if self.alpha == 0.5 else 2.0 + abs(self.alpha - 0.5) * 4.0

            values = [
                expected_demand(row[self.date_column], row[self.city_column]) + offset
                for _, row in dataframe.iterrows()
            ]

            return pd.Series(
                values,
                index=dataframe.index,
                name="prediction",
                dtype=float,
            )

    monkeypatch.setattr(
        forecasting_runner,
        "PoissonDemandRegressor",
        FakePoissonDemandRegressor,
    )
    monkeypatch.setattr(
        forecasting_runner,
        "NegativeBinomialDemandRegressor",
        FakeNegativeBinomialDemandRegressor,
    )

    return {
        "poisson": FakePoissonDemandRegressor,
        "negative_binomial": FakeNegativeBinomialDemandRegressor,
    }


def make_model_result(
    model_name: str,
    *,
    score: float,
    family: str = "baseline",
    mae: float | None = None,
) -> forecasting_runner.ForecastingModelResult:
    """Cria resultado imutável para testar a seleção isoladamente."""

    effective_mae = score if mae is None else mae

    window = forecasting_runner.ForecastingWindowResult(
        window_index=1,
        train_start="2025-01-01T00:00:00",
        train_end="2025-01-31T00:00:00",
        test_start="2025-02-01T00:00:00",
        test_end="2025-02-07T00:00:00",
        train_count=31,
        test_count=7,
        metrics={
            "mae": effective_mae,
            "rmse": effective_mae,
        },
    )

    return forecasting_runner.ForecastingModelResult(
        model_name=model_name,
        model_family=family,
        hyperparameters={},
        windows=(window,),
        mean_window_metrics={
            "mae": effective_mae,
            "rmse": effective_mae,
            "r2": score,
        },
        pooled_validation_metrics={
            "mae": effective_mae,
            "rmse": effective_mae,
            "r2": score,
        },
        selection_score=score,
    )


# ---------------------------------------------------------------------------
# Configuração do runner
# ---------------------------------------------------------------------------


def test_runner_has_expected_default_selection_metric():
    runner = forecasting_runner.DemandForecastingRunner()

    assert runner.selection_metric == "mae"


def test_runner_has_expected_default_alpha_candidates():
    runner = forecasting_runner.DemandForecastingRunner()

    assert runner.negative_binomial_alphas == (
        0.1,
        0.25,
        0.5,
        1.0,
        2.0,
    )


def test_runner_accepts_custom_selection_metric():
    runner = forecasting_runner.DemandForecastingRunner(
        selection_metric="rmse",
    )

    assert runner.selection_metric == "rmse"


def test_runner_has_expected_default_feature_importance_configuration():
    runner = forecasting_runner.DemandForecastingRunner()

    assert (
        runner.feature_importance_repeats
        == forecasting_runner.DEFAULT_FORECASTING_FEATURE_IMPORTANCE_REPEATS
        == 10
    )

    assert (
        runner.feature_importance_random_seed
        == forecasting_runner.DEFAULT_FORECASTING_FEATURE_IMPORTANCE_RANDOM_SEED
        == 42
    )


def test_runner_accepts_custom_feature_importance_configuration():
    runner = forecasting_runner.DemandForecastingRunner(
        feature_importance_repeats=5,
        feature_importance_random_seed=123,
    )

    assert runner.feature_importance_repeats == 5
    assert runner.feature_importance_random_seed == 123


@pytest.mark.parametrize(
    "repeats",
    [
        0,
        -1,
        1.5,
        True,
        None,
    ],
)
def test_runner_rejects_invalid_feature_importance_repeats(repeats):
    with pytest.raises(ValueError, match="feature_importance_repeats"):
        forecasting_runner.DemandForecastingRunner(
            feature_importance_repeats=repeats,
        )


@pytest.mark.parametrize(
    "seed",
    [
        -1,
        2**32,
        1.5,
        True,
        None,
    ],
)
def test_runner_rejects_invalid_feature_importance_random_seed(seed):
    with pytest.raises(ValueError, match="feature_importance_random_seed"):
        forecasting_runner.DemandForecastingRunner(
            feature_importance_random_seed=seed,
        )


@pytest.mark.parametrize(
    "metric",
    [
        "",
        "accuracy",
        "mse",
        "MAPE",
        None,
    ],
)
def test_runner_rejects_unsupported_selection_metric(metric):
    with pytest.raises(ValueError, match="selection_metric"):
        forecasting_runner.DemandForecastingRunner(
            selection_metric=metric,
        )


@pytest.mark.parametrize(
    "alphas",
    [
        (),
        (0,),
        (-0.5,),
        (np.nan,),
        (np.inf,),
        (True,),
        (0.5, 0.5),
    ],
)
def test_runner_rejects_invalid_alpha_candidates(alphas):
    with pytest.raises(ValueError):
        forecasting_runner.DemandForecastingRunner(
            negative_binomial_alphas=alphas,
        )


@pytest.mark.parametrize(
    "alphas",
    [
        "0.1",
        0.5,
        None,
    ],
)
def test_runner_rejects_non_sequence_alpha_candidates(alphas):
    with pytest.raises(TypeError, match="sequência"):
        forecasting_runner.DemandForecastingRunner(
            negative_binomial_alphas=alphas,
        )


def test_runner_rejects_boolean_max_iter():
    with pytest.raises(ValueError, match="max_iter"):
        forecasting_runner.DemandForecastingRunner(
            max_iter=True,
        )


@pytest.mark.parametrize(
    "max_iter",
    [
        0,
        -1,
        1.5,
    ],
)
def test_runner_rejects_invalid_max_iter(max_iter):
    with pytest.raises(ValueError, match="max_iter"):
        forecasting_runner.DemandForecastingRunner(
            max_iter=max_iter,
        )


@pytest.mark.parametrize(
    "tolerance",
    [
        0,
        -1,
        np.nan,
        np.inf,
        True,
    ],
)
def test_runner_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        forecasting_runner.DemandForecastingRunner(
            tolerance=tolerance,
        )


def test_runner_rejects_invalid_column_names():
    with pytest.raises(ValueError, match="nomes das colunas"):
        forecasting_runner.DemandForecastingRunner(
            date_column=" ",
        )

    with pytest.raises(ValueError, match="distintas"):
        forecasting_runner.DemandForecastingRunner(
            date_column="value",
            city_column="value",
            target_column="orders",
        )


def test_runner_builds_expected_model_candidates(runner):
    specifications = runner._build_model_specifications()

    assert [item.name for item in specifications] == [
        SEASONAL_NAIVE_MODEL_NAME,
        CITY_WEEKDAY_MEAN_MODEL_NAME,
        forecasting_runner.POISSON_DEMAND_MODEL_NAME,
        "negative_binomial_alpha_0.25",
        "negative_binomial_alpha_0.5",
        "negative_binomial_alpha_1",
    ]

    assert [item.family for item in specifications] == [
        "baseline",
        "baseline",
        "poisson",
        "negative_binomial",
        "negative_binomial",
        "negative_binomial",
    ]


def test_runner_preserves_alpha_as_model_hyperparameter(runner):
    specifications = runner._build_model_specifications()

    negative_binomial = [
        item for item in specifications if item.family == "negative_binomial"
    ]

    assert [item.hyperparameters["alpha"] for item in negative_binomial] == list(
        ALPHA_CANDIDATES
    )


# ---------------------------------------------------------------------------
# Execução e estrutura do relatório
# ---------------------------------------------------------------------------


def test_runner_returns_complete_experiment_report(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert isinstance(
        report,
        forecasting_runner.ForecastingExperimentReport,
    )

    assert report.validation_window_count == 2
    assert report.input_row_count == len(demand_panel)
    assert report.validation_row_count == 28

    assert report.data_start == "2025-01-01T00:00:00"
    assert report.data_end == "2025-02-28T00:00:00"

    assert len(report.model_results) == 6
    assert len(report.poisson_dispersion) == 2


def test_runner_evaluates_both_baselines_poisson_and_nb2(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    model_names = [result.model_name for result in report.model_results]

    assert model_names == [
        SEASONAL_NAIVE_MODEL_NAME,
        CITY_WEEKDAY_MEAN_MODEL_NAME,
        forecasting_runner.POISSON_DEMAND_MODEL_NAME,
        "negative_binomial_alpha_0.25",
        "negative_binomial_alpha_0.5",
        "negative_binomial_alpha_1",
    ]


def test_runner_evaluates_every_candidate_in_every_window(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    for result in report.model_results:
        assert len(result.windows) == len(VALIDATION_WINDOWS)
        assert [window.window_index for window in result.windows] == [1, 2]


def test_runner_records_train_and_test_sizes_per_window(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    selected = report.selected_model_result

    assert selected.windows[0].train_count == 56
    assert selected.windows[0].test_count == 10

    assert selected.windows[1].train_count == 98
    assert selected.windows[1].test_count == 18


def test_runner_records_exact_validation_boundaries(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    windows = report.selected_model_result.windows

    assert windows[0].train_end == "2025-01-28T00:00:00"
    assert windows[0].test_start == "2025-01-29T00:00:00"
    assert windows[0].test_end == "2025-02-02T00:00:00"

    assert windows[1].train_end == "2025-02-18T00:00:00"
    assert windows[1].test_start == "2025-02-19T00:00:00"
    assert windows[1].test_end == "2025-02-27T00:00:00"


def test_runner_uses_only_training_history_before_each_window(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    poisson = patched_statistical_models["poisson"]
    negative_binomial = patched_statistical_models["negative_binomial"]

    expected_train_ends = [
        pd.Timestamp("2025-01-28"),
        pd.Timestamp("2025-02-18"),
    ]

    assert poisson.fit_ends == expected_train_ends

    # Primeiro ocorrem os ajustes de todos os candidatos durante a seleção.
    expected_nb_fits = [
        (alpha, train_end)
        for alpha in ALPHA_CANDIDATES
        for train_end in expected_train_ends
    ]

    # Depois, o modelo selecionado é reajustado uma vez em cada janela
    # exclusivamente para calcular a importância por permutação.
    selected_alpha = float(report.selected_model.rsplit("_", 1)[-1])

    assert report.selected_model == "negative_binomial_alpha_0.5"

    expected_nb_fits.extend(
        (selected_alpha, train_end) for train_end in expected_train_ends
    )

    assert negative_binomial.fit_ends == expected_nb_fits
    assert report.validation_window_count == len(expected_train_ends)


def test_runner_does_not_pass_future_targets_to_predict(
    runner,
    demand_panel,
    patched_statistical_models,
):
    runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    poisson = patched_statistical_models["poisson"]
    negative_binomial = patched_statistical_models["negative_binomial"]

    assert poisson.prediction_calls == 2

    # Seis previsões da comparação dos candidatos e 42 previsões adicionais
    # para a importância: uma referência mais duas features x dez repetições
    # em cada uma das duas janelas.
    expected_nb_predictions = len(ALPHA_CANDIDATES) * len(VALIDATION_WINDOWS) + len(
        VALIDATION_WINDOWS
    ) * (1 + 2 * forecasting_runner.DEFAULT_FORECASTING_FEATURE_IMPORTANCE_REPEATS)

    assert negative_binomial.prediction_calls == expected_nb_predictions == 48

    for prediction_columns in (
        poisson.prediction_columns + negative_binomial.prediction_columns
    ):
        assert prediction_columns == ("date", "city")
        assert "orders" not in prediction_columns


def test_runner_does_not_modify_input_dataframe(
    runner,
    demand_panel,
    patched_statistical_models,
):
    original = demand_panel.copy(deep=True)

    runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert_frame_equal(demand_panel, original)


# ---------------------------------------------------------------------------
# Importância temporal por permutação
# ---------------------------------------------------------------------------


def test_runner_returns_temporal_feature_importance(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert report.feature_importance_model == report.selected_model
    assert report.feature_importance_method == (
        forecasting_runner.FORECASTING_FEATURE_IMPORTANCE_METHOD
    )
    assert report.feature_importance_scoring == (
        forecasting_runner.FORECASTING_FEATURE_IMPORTANCE_SCORING
    )
    assert report.feature_importance_repeats == 10

    assert {result.feature_name for result in report.feature_importance} == {
        "date",
        "city",
    }


def test_runner_calculates_importance_for_every_validation_window(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    for result in report.feature_importance:
        assert len(result.windows) == len(VALIDATION_WINDOWS)

        assert [window.window_index for window in result.windows] == [1, 2]

        for window in result.windows:
            assert len(window.repeat_importances) == 10
            assert window.baseline_mae >= 0
            assert window.standard_deviation >= 0
            assert 0 <= window.positive_repeat_rate <= 1
            assert window.rank in {1, 2}


def test_runner_calculates_importance_only_for_the_selected_model(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert report.selected_model == "negative_binomial_alpha_0.5"
    assert report.feature_importance_model == "negative_binomial_alpha_0.5"

    negative_binomial = patched_statistical_models["negative_binomial"]

    importance_fit_count = sum(alpha == 0.5 for alpha, _ in negative_binomial.fit_ends)

    assert importance_fit_count == len(VALIDATION_WINDOWS) + len(VALIDATION_WINDOWS)

    # O modelo selecionado é o único reajustado após a comparação.
    assert len(negative_binomial.fit_ends) == (
        len(ALPHA_CANDIDATES) * len(VALIDATION_WINDOWS) + len(VALIDATION_WINDOWS)
    )


@pytest.mark.parametrize(
    "selected_model_name",
    [
        SEASONAL_NAIVE_MODEL_NAME,
        CITY_WEEKDAY_MEAN_MODEL_NAME,
        forecasting_runner.POISSON_DEMAND_MODEL_NAME,
        "negative_binomial_alpha_0.5",
    ],
)
def test_runner_supports_temporal_importance_for_each_model_family(
    runner,
    demand_panel,
    patched_statistical_models,
    selected_model_name,
):
    specifications = runner._build_model_specifications()
    original_select = runner._select_model

    def select_requested_model(results):
        selected = next(
            result for result in results if result.model_name == selected_model_name
        )
        assert selected is not None
        return selected

    runner._select_model = select_requested_model

    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    runner._select_model = original_select

    assert report.selected_model == selected_model_name
    assert report.feature_importance_model == selected_model_name
    assert len(report.feature_importance) == 2

    selected_specification = next(
        specification
        for specification in specifications
        if specification.name == selected_model_name
    )

    assert selected_specification.name == report.feature_importance_model


def test_runner_feature_importance_is_reproducible(
    demand_panel,
    patched_statistical_models,
):
    first_runner = forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=ALPHA_CANDIDATES,
        feature_importance_repeats=5,
        feature_importance_random_seed=123,
    )

    second_runner = forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=ALPHA_CANDIDATES,
        feature_importance_repeats=5,
        feature_importance_random_seed=123,
    )

    first_report = first_runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    second_report = second_runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert first_report.feature_importance == second_report.feature_importance


def test_runner_feature_importance_respects_custom_repeat_count(
    demand_panel,
    patched_statistical_models,
):
    runner = forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=ALPHA_CANDIDATES,
        feature_importance_repeats=3,
    )

    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert report.feature_importance_repeats == 3

    for result in report.feature_importance:
        for window in result.windows:
            assert len(window.repeat_importances) == 3


def test_runner_keeps_feature_importance_separate_from_model_selection(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    selected_result = report.selected_model_result

    assert report.selected_model == selected_result.model_name
    assert report.selection_score == pytest.approx(selected_result.selection_score)

    assert len(report.feature_importance) == 2

    # A análise complementar não altera a lista de candidatos comparados.
    assert len(report.model_results) == 6


def test_runner_feature_importance_report_is_immutable(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    feature_result = report.feature_importance[0]

    with pytest.raises((AttributeError, TypeError)):
        feature_result.mean_importance = 999.0

    with pytest.raises((AttributeError, TypeError)):
        feature_result.windows[0].mean_importance = 999.0


# ---------------------------------------------------------------------------
# Integridade das permutações restritas
# ---------------------------------------------------------------------------


def test_date_permutation_preserves_future_date_set_and_city_date_uniqueness(
    demand_panel,
):
    future_frame = demand_panel.loc[
        demand_panel["date"].between(
            pd.Timestamp("2025-01-29"),
            pd.Timestamp("2025-02-02"),
        ),
        ["date", "city"],
    ].copy()

    original = future_frame.copy(deep=True)

    permuted = forecasting_runner._permute_forecasting_input(
        future_frame,
        feature_name="date",
        date_column="date",
        city_column="city",
        random_generator=np.random.default_rng(123),
    )

    assert set(permuted["date"]) == set(future_frame["date"])
    assert_frame_equal(future_frame, original)

    assert not permuted.duplicated(["date", "city"]).any()

    for city in CITIES:
        original_dates = set(future_frame.loc[future_frame["city"] == city, "date"])
        permuted_dates = set(permuted.loc[permuted["city"] == city, "date"])

        assert permuted_dates == original_dates

    assert (permuted["date"] > pd.Timestamp("2025-01-28")).all()


def test_city_permutation_preserves_city_set_within_each_date(
    demand_panel,
):
    future_frame = demand_panel.loc[
        demand_panel["date"].between(
            pd.Timestamp("2025-01-29"),
            pd.Timestamp("2025-02-02"),
        ),
        ["date", "city"],
    ].copy()

    original = future_frame.copy(deep=True)

    permuted = forecasting_runner._permute_forecasting_input(
        future_frame,
        feature_name="city",
        date_column="date",
        city_column="city",
        random_generator=np.random.default_rng(123),
    )

    assert_frame_equal(future_frame, original)
    assert not permuted.duplicated(["date", "city"]).any()

    for day in future_frame["date"].unique():
        original_cities = set(future_frame.loc[future_frame["date"] == day, "city"])
        permuted_cities = set(permuted.loc[permuted["date"] == day, "city"])

        assert permuted_cities == original_cities


def test_permutation_rejects_unsupported_feature(demand_panel):
    future_frame = demand_panel.loc[
        demand_panel["date"].between(
            pd.Timestamp("2025-01-29"),
            pd.Timestamp("2025-02-02"),
        ),
        ["date", "city"],
    ].copy()

    with pytest.raises(ValueError, match="não suportada"):
        forecasting_runner._permute_forecasting_input(
            future_frame,
            feature_name="orders",
            date_column="date",
            city_column="city",
            random_generator=np.random.default_rng(42),
        )


def test_permutation_rejects_duplicate_indexes(demand_panel):
    future_frame = demand_panel.loc[
        demand_panel["date"].between(
            pd.Timestamp("2025-01-29"),
            pd.Timestamp("2025-02-02"),
        ),
        ["date", "city"],
    ].copy()

    future_frame.index = [0] * len(future_frame)

    with pytest.raises(ValueError, match="índices únicos"):
        forecasting_runner._permute_forecasting_input(
            future_frame,
            feature_name="date",
            date_column="date",
            city_column="city",
            random_generator=np.random.default_rng(42),
        )


def test_permutation_rejects_missing_feature(demand_panel):
    future_frame = demand_panel.loc[
        demand_panel["date"].between(
            pd.Timestamp("2025-01-29"),
            pd.Timestamp("2025-02-02"),
        ),
        ["date", "city"],
    ].copy()

    with pytest.raises(ValueError, match="não suportada"):
        forecasting_runner._permute_forecasting_input(
            future_frame,
            feature_name="unknown",
            date_column="date",
            city_column="city",
            random_generator=np.random.default_rng(42),
        )


# ---------------------------------------------------------------------------
# Seleção de modelos e hiperparâmetros
# ---------------------------------------------------------------------------


def test_runner_selects_negative_binomial_alpha_with_best_mae(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert report.selected_model == "negative_binomial_alpha_0.5"
    assert report.selected_model_family == "negative_binomial"
    assert report.selection_metric == "mae"
    assert report.selection_score == pytest.approx(0.0)


def test_runner_selects_highest_r2_when_configured(
    demand_panel,
    patched_statistical_models,
):
    runner = forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=ALPHA_CANDIDATES,
        selection_metric="r2",
    )

    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert report.selected_model == "negative_binomial_alpha_0.5"
    assert report.selection_metric == "r2"
    assert report.selection_score == pytest.approx(1.0)


def test_runner_prefers_lower_mae_when_selection_scores_tie(runner):
    first = make_model_result(
        "model_b",
        score=5.0,
        mae=4.0,
    )
    second = make_model_result(
        "model_a",
        score=5.0,
        mae=3.0,
    )

    selected = runner._select_model((first, second))

    assert selected.model_name == "model_a"


def test_runner_uses_model_name_as_final_tie_breaker(runner):
    first = make_model_result(
        "model_b",
        score=5.0,
        mae=3.0,
    )
    second = make_model_result(
        "model_a",
        score=5.0,
        mae=3.0,
    )

    selected = runner._select_model((first, second))

    assert selected.model_name == "model_a"


def test_runner_selects_highest_r2_instead_of_lowest(
    demand_panel,
    patched_statistical_models,
):
    runner = forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=ALPHA_CANDIDATES,
        selection_metric="r2",
    )

    lower_r2 = make_model_result(
        "lower_r2",
        score=0.50,
        mae=1.0,
    )
    higher_r2 = make_model_result(
        "higher_r2",
        score=0.90,
        mae=2.0,
    )

    selected = runner._select_model((lower_r2, higher_r2))

    assert selected.model_name == "higher_r2"


def test_runner_rejects_empty_candidate_selection(runner):
    with pytest.raises(ValueError, match="Nenhum candidato"):
        runner._select_model(())


# ---------------------------------------------------------------------------
# Métricas e diagnóstico de dispersão
# ---------------------------------------------------------------------------


def test_runner_records_metrics_for_each_window(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    for model_result in report.model_results:
        for window in model_result.windows:
            assert window.metrics["mae"] is not None
            assert window.metrics["rmse"] is not None
            assert window.metrics["medae"] is not None
            assert window.metrics["wape"] is not None
            assert window.metrics["sample_count"] == window.test_count


def test_runner_records_pooled_metrics(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    for model_result in report.model_results:
        assert (
            model_result.pooled_validation_metrics["sample_count"]
            == report.validation_row_count
        )

        assert model_result.pooled_validation_metrics["mae"] is not None
        assert model_result.pooled_validation_metrics["rmse"] is not None


def test_runner_records_mean_metrics_across_windows(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    for model_result in report.model_results:
        expected_mae = np.mean(
            [window.metrics["mae"] for window in model_result.windows]
        )

        assert model_result.mean_window_metrics["mae"] == pytest.approx(expected_mae)


def test_runner_keeps_window_mean_separate_from_pooled_metrics(
    demand_panel,
    patched_statistical_models,
):
    runner = forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=(0.25, 1.0),
    )

    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    seasonal_result = next(
        result
        for result in report.model_results
        if result.model_name == SEASONAL_NAIVE_MODEL_NAME
    )

    mean_mae = seasonal_result.mean_window_metrics["mae"]
    pooled_mae = seasonal_result.pooled_validation_metrics["mae"]

    assert mean_mae is not None
    assert pooled_mae is not None
    assert mean_mae != pytest.approx(pooled_mae)


def test_runner_records_poisson_dispersion_by_window(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    assert len(report.poisson_dispersion) == 2

    for result in report.poisson_dispersion:
        assert isinstance(
            result,
            forecasting_runner.ForecastingDispersionResult,
        )
        assert isinstance(result.report, CountDispersionReport)
        assert result.report.is_overdispersed is True


def test_runner_does_not_attach_poisson_diagnostics_to_other_models(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    poisson_results = [
        result for result in report.model_results if result.model_family == "poisson"
    ]

    other_results = [
        result for result in report.model_results if result.model_family != "poisson"
    ]

    assert len(poisson_results) == 1
    assert poisson_results[0].model_name == forecasting_runner.POISSON_DEMAND_MODEL_NAME

    assert len(report.poisson_dispersion) == report.validation_window_count

    assert all(
        result.model_family in {"baseline", "negative_binomial"}
        for result in other_results
    )


# ---------------------------------------------------------------------------
# Contratos imutáveis dos resultados
# ---------------------------------------------------------------------------


def test_window_result_freezes_metrics():
    result = forecasting_runner.ForecastingWindowResult(
        window_index=1,
        train_start="2025-01-01",
        train_end="2025-01-31",
        test_start="2025-02-01",
        test_end="2025-02-07",
        train_count=31,
        test_count=7,
        metrics={"mae": 2.0},
    )

    with pytest.raises(TypeError):
        result.metrics["mae"] = 3.0


def test_model_result_freezes_hyperparameters_and_metrics():
    result = make_model_result(
        "candidate",
        score=2.0,
    )

    with pytest.raises(TypeError):
        result.hyperparameters["alpha"] = 1.0

    with pytest.raises(TypeError):
        result.mean_window_metrics["mae"] = 3.0


def test_report_exposes_selected_model_result(
    runner,
    demand_panel,
    patched_statistical_models,
):
    report = runner.run(
        demand_panel,
        test_windows=VALIDATION_WINDOWS,
    )

    selected = report.selected_model_result

    assert selected.model_name == report.selected_model
    assert selected.model_family == report.selected_model_family


def test_report_rejects_missing_selected_model():
    result = make_model_result(
        "candidate",
        score=2.0,
    )

    with pytest.raises(ValueError, match="selected_model"):
        forecasting_runner.ForecastingExperimentReport(
            selected_model="missing",
            selected_model_family="baseline",
            selection_metric="mae",
            selection_score=2.0,
            model_results=(result,),
            poisson_dispersion=(),
            validation_window_count=1,
            input_row_count=38,
            validation_row_count=7,
            data_start="2025-01-01",
            data_end="2025-02-07",
        )


def test_report_rejects_feature_importance_from_another_model():
    result = make_model_result(
        "candidate",
        score=2.0,
    )

    with pytest.raises(ValueError, match="modelo selecionado"):
        forecasting_runner.ForecastingExperimentReport(
            selected_model="candidate",
            selected_model_family="baseline",
            selection_metric="mae",
            selection_score=2.0,
            model_results=(result,),
            poisson_dispersion=(),
            validation_window_count=1,
            input_row_count=38,
            validation_row_count=7,
            data_start="2025-01-01",
            data_end="2025-02-07",
            feature_importance_model="another_model",
        )


def test_feature_importance_window_result_rejects_invalid_repeat_values():
    with pytest.raises(ValueError, match="valores finitos"):
        forecasting_runner.ForecastingFeatureImportanceWindowResult(
            feature_name="date",
            window_index=1,
            validation_start="2025-02-01",
            validation_end="2025-02-07",
            baseline_mae=1.0,
            mean_importance=1.0,
            standard_deviation=0.0,
            positive_repeat_rate=1.0,
            rank=1,
            repeat_importances=(float("nan"),),
        )


def test_feature_importance_result_rejects_empty_windows():
    with pytest.raises(ValueError, match="janelas"):
        forecasting_runner.ForecastingFeatureImportanceResult(
            feature_name="date",
            mean_importance=1.0,
            temporal_standard_deviation=0.0,
            mean_within_window_standard_deviation=0.0,
            minimum_window_importance=1.0,
            maximum_window_importance=1.0,
            positive_window_rate=1.0,
            mean_rank=1.0,
            rank_standard_deviation=0.0,
            windows=(),
        )


# ---------------------------------------------------------------------------
# Validação do painel de entrada
# ---------------------------------------------------------------------------


def test_runner_rejects_non_dataframe(runner):
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        runner.run(
            None,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_empty_dataframe(runner):
    with pytest.raises(ValueError, match="não pode estar vazio"):
        runner.run(
            pd.DataFrame(columns=["date", "city", "orders"]),
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_missing_columns(
    runner,
    demand_panel,
):
    incomplete = demand_panel.drop(columns=["orders"])

    with pytest.raises(ValueError, match="colunas obrigatórias"):
        runner.run(
            incomplete,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_duplicate_column_names(
    runner,
    demand_panel,
):
    duplicated = pd.concat(
        [
            demand_panel,
            demand_panel[["orders"]],
        ],
        axis=1,
    )

    with pytest.raises(ValueError, match="colunas duplicadas"):
        runner.run(
            duplicated,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_duplicate_city_date_observations(
    runner,
    demand_panel,
):
    duplicated = pd.concat(
        [
            demand_panel,
            demand_panel.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="somente uma observação"):
        runner.run(
            duplicated,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_gaps_in_city_daily_calendar(
    runner,
    demand_panel,
):
    incomplete = demand_panel.drop(
        demand_panel.index[10],
    )

    with pytest.raises(ValueError, match="lacunas"):
        runner.run(
            incomplete,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_non_normalized_daily_timestamps(
    runner,
    demand_panel,
):
    invalid = demand_panel.copy()
    invalid.loc[0, "date"] = invalid.loc[0, "date"] + pd.Timedelta(hours=2)

    with pytest.raises(ValueError, match="datas diárias normalizadas"):
        runner.run(
            invalid,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_numeric_date_values(
    runner,
    demand_panel,
):
    invalid = demand_panel.copy()
    invalid["date"] = invalid["date"].astype(object)
    invalid.loc[0, "date"] = 1

    with pytest.raises(ValueError, match="tipos incompatíveis com datas"):
        runner.run(
            invalid,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_null_dates(
    runner,
    demand_panel,
):
    invalid = demand_panel.copy()
    invalid["date"] = invalid["date"].astype(object)
    invalid.loc[0, "date"] = None

    with pytest.raises(ValueError, match="datas ausentes"):
        runner.run(
            invalid,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_invalid_city_names(
    runner,
    demand_panel,
):
    invalid = demand_panel.copy()
    invalid.loc[0, "city"] = " "

    with pytest.raises(ValueError, match="nomes de cidade"):
        runner.run(
            invalid,
            test_windows=VALIDATION_WINDOWS,
        )


@pytest.mark.parametrize(
    "invalid_target",
    [
        -1,
        1.5,
        np.nan,
        np.inf,
        -np.inf,
        True,
    ],
)
def test_runner_rejects_invalid_count_targets(
    runner,
    demand_panel,
    invalid_target,
):
    invalid = demand_panel.copy()
    invalid["orders"] = invalid["orders"].astype(object)
    invalid.loc[0, "orders"] = invalid_target

    with pytest.raises(ValueError):
        runner.run(
            invalid,
            test_windows=VALIDATION_WINDOWS,
        )


def test_runner_rejects_duplicate_required_column_names():
    with pytest.raises(ValueError, match="distintas"):
        forecasting_runner.DemandForecastingRunner(
            date_column="value",
            city_column="value",
            target_column="orders",
        )


# ---------------------------------------------------------------------------
# Validação das janelas e do histórico
# ---------------------------------------------------------------------------


def test_runner_rejects_missing_training_history(
    demand_panel,
):
    runner = forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=(0.5,),
    )

    with pytest.raises(ValueError, match="pelo menos sete dias"):
        runner.run(
            demand_panel,
            test_windows=[
                ("2025-01-05", "2025-01-07"),
            ],
        )


def test_runner_rejects_city_without_training_history(
    demand_panel,
):
    first_city = make_demand_panel(
        cities=("Sao Paulo",),
    )

    second_city = make_demand_panel(
        start="2025-01-29",
        cities=("Rio de Janeiro",),
    )

    panel = pd.concat(
        [
            first_city,
            second_city,
        ],
        ignore_index=True,
    )

    runner = forecasting_runner.DemandForecastingRunner(
        negative_binomial_alphas=(0.5,),
    )

    with pytest.raises(ValueError, match="cidades sem histórico"):
        runner.run(
            panel,
            test_windows=[
                ("2025-01-29", "2025-02-02"),
            ],
        )


def test_runner_rejects_overlapping_validation_windows(
    runner,
    demand_panel,
):
    with pytest.raises(ValueError, match="não podem se sobrepor"):
        runner.run(
            demand_panel,
            test_windows=[
                ("2025-01-29", "2025-02-05"),
                ("2025-02-03", "2025-02-10"),
            ],
        )


def test_runner_rejects_empty_validation_windows(
    runner,
    demand_panel,
):
    with pytest.raises(ValueError, match="pelo menos uma janela"):
        runner.run(
            demand_panel,
            test_windows=[],
        )


def test_runner_rejects_non_sequence_validation_windows(
    runner,
    demand_panel,
):
    with pytest.raises(TypeError, match="sequência"):
        runner.run(
            demand_panel,
            test_windows="2025-01-29",
        )
