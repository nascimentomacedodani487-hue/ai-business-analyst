"""Testes de integração do runner com GLMs estatísticos reais."""

import numpy as np
import pandas as pd
import pytest

from ai_analyst.ml.forecasting import CountDispersionReport
from ai_analyst.ml.forecasting_baselines import (
    CITY_WEEKDAY_MEAN_MODEL_NAME,
    SEASONAL_NAIVE_MODEL_NAME,
)
from ai_analyst.ml.forecasting_runner import (
    POISSON_DEMAND_MODEL_NAME,
    DemandForecastingRunner,
)

CITIES = (
    "Sao Paulo",
    "Rio de Janeiro",
    "Curitiba",
)

VALIDATION_WINDOWS = (
    ("2025-04-01", "2025-04-07"),
    ("2025-04-16", "2025-04-22"),
)

NEGATIVE_BINOMIAL_ALPHA = 0.5


def make_realistic_demand_data(
    periods: int = 150,
    seed: int = 42,
) -> pd.DataFrame:
    """Gera contagens diárias reproduzíveis para três cidades."""

    rng = np.random.default_rng(seed)

    dates = pd.date_range(
        "2025-01-01",
        periods=periods,
        freq="D",
    )

    rows = []

    for day in dates:
        for city_index, city in enumerate(CITIES):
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


@pytest.fixture(scope="module")
def real_integration_report():
    """Executa os quatro ajustes GLM reais em duas janelas expansivas."""

    demand = make_realistic_demand_data()

    runner = DemandForecastingRunner(
        negative_binomial_alphas=(NEGATIVE_BINOMIAL_ALPHA,),
        max_iter=200,
    )

    return runner.run(
        demand,
        test_windows=VALIDATION_WINDOWS,
    )


def test_real_runner_evaluates_all_model_families(
    real_integration_report,
):
    report = real_integration_report

    model_by_name = {result.model_name: result for result in report.model_results}

    assert set(model_by_name) == {
        SEASONAL_NAIVE_MODEL_NAME,
        CITY_WEEKDAY_MEAN_MODEL_NAME,
        POISSON_DEMAND_MODEL_NAME,
        "negative_binomial_alpha_0.5",
    }

    assert model_by_name[SEASONAL_NAIVE_MODEL_NAME].model_family == "baseline"
    assert model_by_name[CITY_WEEKDAY_MEAN_MODEL_NAME].model_family == "baseline"
    assert model_by_name[POISSON_DEMAND_MODEL_NAME].model_family == "poisson"
    assert (
        model_by_name["negative_binomial_alpha_0.5"].model_family == "negative_binomial"
    )


def test_real_runner_refits_models_across_expanding_windows(
    real_integration_report,
):
    report = real_integration_report

    assert report.validation_window_count == 2

    for result in report.model_results:
        assert len(result.windows) == 2

        first_window, second_window = result.windows

        assert first_window.train_count == 270
        assert second_window.train_count == 315

        assert first_window.test_count == 21
        assert second_window.test_count == 21

        assert first_window.train_end == "2025-03-31T00:00:00"
        assert second_window.train_end == "2025-04-15T00:00:00"

        assert first_window.test_start == "2025-04-01T00:00:00"
        assert second_window.test_start == "2025-04-16T00:00:00"


def test_real_runner_produces_finite_metrics_for_all_candidates(
    real_integration_report,
):
    report = real_integration_report

    for result in report.model_results:
        assert np.isfinite(result.selection_score)

        for window in result.windows:
            assert window.metrics["mae"] is not None
            assert window.metrics["rmse"] is not None
            assert window.metrics["medae"] is not None
            assert window.metrics["wape"] is not None

            assert np.isfinite(window.metrics["mae"])
            assert np.isfinite(window.metrics["rmse"])
            assert np.isfinite(window.metrics["medae"])
            assert np.isfinite(window.metrics["wape"])

        assert np.isfinite(result.pooled_validation_metrics["mae"])


def test_real_runner_records_poisson_pearson_dispersion(
    real_integration_report,
):
    report = real_integration_report

    assert len(report.poisson_dispersion) == 2

    for dispersion in report.poisson_dispersion:
        assert isinstance(
            dispersion.report,
            CountDispersionReport,
        )

        assert dispersion.report.pearson_chi2 is not None
        assert dispersion.report.residual_degrees_of_freedom is not None
        assert dispersion.report.residual_degrees_of_freedom > 0

        assert np.isfinite(dispersion.report.dispersion_ratio)
        assert dispersion.report.dispersion_ratio >= 0


def test_real_runner_preserves_negative_binomial_alpha(
    real_integration_report,
):
    result = next(
        item
        for item in real_integration_report.model_results
        if item.model_name == "negative_binomial_alpha_0.5"
    )

    assert result.hyperparameters["alpha"] == NEGATIVE_BINOMIAL_ALPHA
    assert result.model_family == "negative_binomial"


def test_real_runner_selects_a_model_present_in_report(
    real_integration_report,
):
    report = real_integration_report

    assert report.selection_metric == "mae"

    assert report.selected_model in {
        result.model_name for result in report.model_results
    }

    assert report.selected_model_result.selection_score == pytest.approx(
        report.selection_score
    )

    assert report.selection_score >= 0
