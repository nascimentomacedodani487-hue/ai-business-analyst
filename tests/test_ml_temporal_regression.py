"""Testes de integração entre modelos de regressão e validação temporal."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from ai_analyst.ml.baselines import MeanRegressor, MedianRegressor
from ai_analyst.ml.metrics import calculate_regression_metrics
from ai_analyst.ml.preprocessing import create_preprocessor
from ai_analyst.ml.regression import (
    DEFAULT_REGRESSION_MODELS,
    create_regression_model,
)
from ai_analyst.ml.splitting import expanding_window_splits

TIME_COLUMN = "order_date"
TARGET_COLUMN = "delivery_minutes"
FEATURE_COLUMNS = (
    "items_total",
    "delivery_fee",
    "city",
)


def make_temporal_regression_data() -> pd.DataFrame:
    """Gera dados positivos e categorias que surgem em períodos futuros."""

    sample_count = 41
    positions = np.arange(sample_count)

    cities = (
        ["SP" if position % 2 == 0 else "RJ" for position in range(35)]
        + ["BH"] * 3
        + ["BSB"] * 3
    )

    city_effects = {
        "SP": 3.0,
        "RJ": 6.0,
        "BH": 9.0,
        "BSB": 12.0,
    }

    items_total = 1.0 + (positions % 8)
    delivery_fee = 3.0 + (positions % 6) * 0.5

    delivery_minutes = (
        14.0
        + 1.2 * items_total
        + 0.3 * delivery_fee
        + np.array([city_effects[city] for city in cities])
        + positions * 0.1
    )

    return pd.DataFrame(
        {
            TIME_COLUMN: pd.date_range(
                "2025-01-01",
                periods=sample_count,
                freq="D",
            ),
            "items_total": items_total,
            "delivery_fee": delivery_fee,
            "city": cities,
            TARGET_COLUMN: delivery_minutes,
        }
    )


@pytest.fixture
def temporal_regression_data():
    """Dados sintéticos reproduzíveis para avaliação temporal."""

    return make_temporal_regression_data()


@pytest.fixture
def temporal_regression_splits(temporal_regression_data):
    """Duas janelas temporais com treino expansivo."""

    dataframe = temporal_regression_data

    first_test_start = dataframe.iloc[35][TIME_COLUMN]
    first_test_end = dataframe.iloc[37][TIME_COLUMN]

    second_test_start = dataframe.iloc[38][TIME_COLUMN]
    second_test_end = dataframe.iloc[40][TIME_COLUMN]

    return expanding_window_splits(
        dataframe,
        time_column=TIME_COLUMN,
        test_windows=(
            (first_test_start, first_test_end),
            (second_test_start, second_test_end),
        ),
    )


def _model_parameters(model_name: str) -> dict:
    """Reduz o custo dos modelos durante os testes de integração."""

    if model_name == "random_forest":
        return {
            "n_estimators": 20,
            "min_samples_leaf": 2,
        }

    if model_name in {
        "hist_gradient_boosting",
        "hist_gradient_boosting_gamma",
    }:
        return {
            "max_iter": 20,
            "max_leaf_nodes": 7,
            "min_samples_leaf": 5,
        }

    if model_name == "gamma_regressor":
        return {
            "max_iter": 100,
        }

    return {}


def _create_temporal_model_pipeline(
    model_name: str,
    X_train: pd.DataFrame,
) -> Pipeline:
    """Cria um pipeline independente utilizando somente X_train."""

    preprocessor = create_preprocessor(
        X_train,
        scale_numeric=True,
    )

    estimator = create_regression_model(
        model_name,
        n_jobs=1,
        random_state=42,
        model_params=_model_parameters(model_name),
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


# ---------------------------------------------------------------------------
# Contrato das partições temporais
# ---------------------------------------------------------------------------


def test_temporal_regression_uses_expected_training_sizes(
    temporal_regression_splits,
):
    first_split, second_split = temporal_regression_splits

    assert len(first_split.train) == 35
    assert len(first_split.test) == 3

    assert len(second_split.train) == 38
    assert len(second_split.test) == 3


def test_temporal_regression_keeps_future_targets_out_of_training(
    temporal_regression_splits,
):
    first_split, second_split = temporal_regression_splits

    first_test_target = first_split.test[TARGET_COLUMN].to_numpy()
    second_test_target = second_split.test[TARGET_COLUMN].to_numpy()

    assert not set(first_test_target).intersection(
        first_split.train[TARGET_COLUMN].to_numpy()
    )

    assert not set(second_test_target).intersection(
        second_split.train[TARGET_COLUMN].to_numpy()
    )

    assert set(first_test_target).issubset(second_split.train[TARGET_COLUMN].to_numpy())


# ---------------------------------------------------------------------------
# Integração dos modelos candidatos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", DEFAULT_REGRESSION_MODELS)
def test_default_regression_model_trains_and_evaluates_each_temporal_window(
    temporal_regression_splits,
    model_name,
):
    """Cada modelo deve treinar, prever e produzir métricas nas duas janelas."""

    fitted_pipelines = []

    for split in temporal_regression_splits:
        X_train = split.train.loc[:, FEATURE_COLUMNS]
        y_train = split.train[TARGET_COLUMN]

        X_test = split.test.loc[:, FEATURE_COLUMNS]
        y_test = split.test[TARGET_COLUMN]

        pipeline = _create_temporal_model_pipeline(
            model_name,
            X_train,
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        metrics = calculate_regression_metrics(
            y_test,
            predictions,
        )

        fitted_pipelines.append(pipeline)

        assert predictions.shape == (len(split.test),)
        assert np.isfinite(predictions).all()

        assert metrics["sample_count"] == len(split.test)

        for metric_name in ("mae", "rmse", "medae", "wape"):
            assert np.isfinite(metrics[metric_name])

    assert fitted_pipelines[0] is not fitted_pipelines[1]


@pytest.mark.parametrize("model_name", DEFAULT_REGRESSION_MODELS)
def test_default_regression_models_use_independent_estimators_per_window(
    temporal_regression_splits,
    model_name,
):
    pipelines = []

    for split in temporal_regression_splits:
        X_train = split.train.loc[:, FEATURE_COLUMNS]

        pipeline = _create_temporal_model_pipeline(
            model_name,
            X_train,
        )

        pipelines.append(pipeline)

    first_estimator = pipelines[0].named_steps["model"]
    second_estimator = pipelines[1].named_steps["model"]

    assert first_estimator is not second_estimator


# ---------------------------------------------------------------------------
# Pré-processamento dentro dos experimentos
# ---------------------------------------------------------------------------


def test_real_regression_pipeline_learns_scaling_only_from_training(
    temporal_regression_splits,
):
    first_split, second_split = temporal_regression_splits

    pipelines = []

    for split in (first_split, second_split):
        X_train = split.train.loc[:, FEATURE_COLUMNS]

        pipeline = _create_temporal_model_pipeline(
            "ridge",
            X_train,
        )

        pipeline.fit(
            X_train,
            split.train[TARGET_COLUMN],
        )

        pipelines.append(pipeline)

    for split, pipeline in zip(
        (first_split, second_split),
        pipelines,
        strict=True,
    ):
        preprocessor = pipeline.named_steps["preprocessor"]
        numeric_pipeline = preprocessor.named_transformers_["numeric"]
        scaler = numeric_pipeline.named_steps["scaler"]

        expected_means = split.train[["items_total", "delivery_fee"]].mean().to_numpy()

        np.testing.assert_allclose(
            scaler.mean_,
            expected_means,
        )


def test_real_regression_pipeline_does_not_learn_future_categories(
    temporal_regression_splits,
):
    first_split, second_split = temporal_regression_splits

    first_pipeline = _create_temporal_model_pipeline(
        "ridge",
        first_split.train.loc[:, FEATURE_COLUMNS],
    )

    second_pipeline = _create_temporal_model_pipeline(
        "ridge",
        second_split.train.loc[:, FEATURE_COLUMNS],
    )

    first_pipeline.fit(
        first_split.train.loc[:, FEATURE_COLUMNS],
        first_split.train[TARGET_COLUMN],
    )

    second_pipeline.fit(
        second_split.train.loc[:, FEATURE_COLUMNS],
        second_split.train[TARGET_COLUMN],
    )

    first_encoder = (
        first_pipeline.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    second_encoder = (
        second_pipeline.named_steps["preprocessor"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    first_categories = set(first_encoder.categories_[0])
    second_categories = set(second_encoder.categories_[0])

    assert "BH" not in first_categories
    assert "BSB" not in first_categories

    assert "BH" in second_categories
    assert "BSB" not in second_categories


# ---------------------------------------------------------------------------
# Comparação dos baselines com os modelos candidatos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "baseline_class",
    [
        MeanRegressor,
        MedianRegressor,
    ],
)
def test_regression_baselines_are_evaluated_on_same_temporal_windows(
    temporal_regression_splits,
    baseline_class,
):
    for split in temporal_regression_splits:
        X_train = split.train.loc[:, FEATURE_COLUMNS]
        y_train = split.train[TARGET_COLUMN]

        X_test = split.test.loc[:, FEATURE_COLUMNS]
        y_test = split.test[TARGET_COLUMN]

        model = baseline_class().fit(
            X_train,
            y_train,
        )

        predictions = model.predict(X_test)

        metrics = calculate_regression_metrics(
            y_test,
            predictions,
        )

        assert predictions.shape == (len(split.test),)
        assert np.isfinite(predictions).all()
        assert metrics["sample_count"] == len(split.test)
        assert np.isfinite(metrics["mae"])
        assert np.isfinite(metrics["rmse"])
        assert np.isfinite(metrics["medae"])
        assert np.isfinite(metrics["wape"])


def test_regression_candidates_and_baselines_use_identical_test_observations(
    temporal_regression_splits,
):
    for split in temporal_regression_splits:
        X_train = split.train.loc[:, FEATURE_COLUMNS]
        y_train = split.train[TARGET_COLUMN]

        X_test = split.test.loc[:, FEATURE_COLUMNS]
        y_test = split.test[TARGET_COLUMN]

        candidate = _create_temporal_model_pipeline(
            "ridge",
            X_train,
        )

        candidate.fit(X_train, y_train)

        candidate_predictions = candidate.predict(X_test)

        baseline = MedianRegressor().fit(
            X_train,
            y_train,
        )

        baseline_predictions = baseline.predict(X_test)

        candidate_metrics = calculate_regression_metrics(
            y_test,
            candidate_predictions,
        )

        baseline_metrics = calculate_regression_metrics(
            y_test,
            baseline_predictions,
        )

        assert candidate_metrics["sample_count"] == baseline_metrics["sample_count"]
        assert len(candidate_predictions) == len(baseline_predictions)
        assert np.isfinite(candidate_metrics["mae"])
        assert np.isfinite(baseline_metrics["mae"])


# ---------------------------------------------------------------------------
# Integridade dos dados de entrada
# ---------------------------------------------------------------------------


def test_temporal_regression_experiments_do_not_modify_split_data(
    temporal_regression_splits,
):
    for split in temporal_regression_splits:
        original_train = split.train.copy(deep=True)
        original_test = split.test.copy(deep=True)

        X_train = split.train.loc[:, FEATURE_COLUMNS]
        y_train = split.train[TARGET_COLUMN]

        X_test = split.test.loc[:, FEATURE_COLUMNS]

        pipeline = _create_temporal_model_pipeline(
            "ridge",
            X_train,
        )

        pipeline.fit(X_train, y_train)
        pipeline.predict(X_test)

        pd.testing.assert_frame_equal(
            split.train,
            original_train,
        )

        pd.testing.assert_frame_equal(
            split.test,
            original_test,
        )
