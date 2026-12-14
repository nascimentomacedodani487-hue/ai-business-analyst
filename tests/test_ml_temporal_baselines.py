"""Testes de integração entre baselines de regressão e splits temporais."""

import numpy as np
import pandas as pd
import pytest

from ai_analyst.ml.baselines import MeanRegressor, MedianRegressor
from ai_analyst.ml.splitting import expanding_window_splits

TIME_COLUMN = "order_date"
TARGET_COLUMN = "delivery_minutes"
FEATURE_COLUMNS = ("items_total",)


@pytest.fixture
def temporal_regression_splits():
    """Cria duas janelas expansivas com durações de entrega distintas."""

    dataframe = pd.DataFrame(
        {
            TIME_COLUMN: pd.date_range(
                "2025-01-01",
                periods=5,
                freq="D",
            ),
            "items_total": [1.0, 2.0, 3.0, 4.0, 5.0],
            TARGET_COLUMN: [10.0, 20.0, 30.0, 100.0, 10000.0],
        }
    )

    return expanding_window_splits(
        dataframe,
        time_column=TIME_COLUMN,
        test_windows=(
            ("2025-01-04", "2025-01-04"),
            ("2025-01-05", "2025-01-05"),
        ),
    )


# ---------------------------------------------------------------------------
# Ajuste independente por janela temporal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("baseline_class", "expected_predictions"),
    [
        (MeanRegressor, [20.0, 40.0]),
        (MedianRegressor, [20.0, 25.0]),
    ],
)
def test_temporal_baseline_is_refitted_for_each_expanding_window(
    temporal_regression_splits,
    baseline_class,
    expected_predictions,
):
    """Cada janela deve aprender exclusivamente seu próprio treinamento."""

    models = []

    for split, expected_prediction in zip(
        temporal_regression_splits,
        expected_predictions,
        strict=True,
    ):
        X_train = split.train.loc[:, FEATURE_COLUMNS]
        y_train = split.train[TARGET_COLUMN]

        X_test = split.test.loc[:, FEATURE_COLUMNS]

        model = baseline_class().fit(X_train, y_train)
        predictions = model.predict(X_test)

        models.append(model)

        assert predictions.shape == (len(split.test),)
        assert predictions == pytest.approx([expected_prediction])
        assert model.n_samples_seen_ == len(split.train)

    assert models[0] is not models[1]


def test_temporal_mean_baseline_uses_only_first_training_window(
    temporal_regression_splits,
):
    first_split = temporal_regression_splits[0]

    model = MeanRegressor().fit(
        first_split.train.loc[:, FEATURE_COLUMNS],
        first_split.train[TARGET_COLUMN],
    )

    assert model.mean_ == pytest.approx(20.0)
    assert model.n_samples_seen_ == 3

    # O target de 100 minutos pertence à primeira janela de teste.
    assert 100.0 not in first_split.train[TARGET_COLUMN].to_numpy()


def test_temporal_median_baseline_uses_only_first_training_window(
    temporal_regression_splits,
):
    first_split = temporal_regression_splits[0]

    model = MedianRegressor().fit(
        first_split.train.loc[:, FEATURE_COLUMNS],
        first_split.train[TARGET_COLUMN],
    )

    assert model.median_ == pytest.approx(20.0)
    assert model.n_samples_seen_ == 3

    # O target de 100 minutos ainda não pode influenciar o treinamento.
    assert 100.0 not in first_split.train[TARGET_COLUMN].to_numpy()


# ---------------------------------------------------------------------------
# Expansão correta do conjunto de treinamento
# ---------------------------------------------------------------------------


def test_previous_test_target_enters_next_training_window(
    temporal_regression_splits,
):
    first_split, second_split = temporal_regression_splits

    first_test_target = first_split.test[TARGET_COLUMN].iloc[0]

    assert first_test_target == pytest.approx(100.0)

    assert first_test_target not in first_split.train[TARGET_COLUMN].to_numpy()

    assert first_test_target in second_split.train[TARGET_COLUMN].to_numpy()

    assert 10000.0 not in second_split.train[TARGET_COLUMN].to_numpy()


@pytest.mark.parametrize(
    ("baseline_class", "expected_value"),
    [
        (MeanRegressor, 40.0),
        (MedianRegressor, 25.0),
    ],
)
def test_expanding_baseline_learns_previous_test_but_not_future_test(
    temporal_regression_splits,
    baseline_class,
    expected_value,
):
    second_split = temporal_regression_splits[1]

    model = baseline_class().fit(
        second_split.train.loc[:, FEATURE_COLUMNS],
        second_split.train[TARGET_COLUMN],
    )

    learned_value = model.mean_ if baseline_class is MeanRegressor else model.median_

    assert learned_value == pytest.approx(expected_value)
    assert model.n_samples_seen_ == 4

    # O quinto dia permanece fora do conjunto de treinamento.
    assert 10000.0 not in second_split.train[TARGET_COLUMN].to_numpy()


# ---------------------------------------------------------------------------
# Previsões e alinhamento temporal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("baseline_class", "expected_predictions"),
    [
        (MeanRegressor, [20.0, 40.0]),
        (MedianRegressor, [20.0, 25.0]),
    ],
)
def test_temporal_baseline_predictions_match_each_test_partition(
    temporal_regression_splits,
    baseline_class,
    expected_predictions,
):
    for split, expected_prediction in zip(
        temporal_regression_splits,
        expected_predictions,
        strict=True,
    ):
        X_train = split.train.loc[:, FEATURE_COLUMNS]
        y_train = split.train[TARGET_COLUMN]

        X_test = split.test.loc[:, FEATURE_COLUMNS]

        model = baseline_class().fit(X_train, y_train)

        predictions = model.predict(X_test)

        assert len(predictions) == len(split.test)
        assert np.isfinite(predictions).all()
        np.testing.assert_allclose(
            predictions,
            np.full(len(split.test), expected_prediction),
        )


def test_temporal_baselines_do_not_modify_split_dataframes(
    temporal_regression_splits,
):
    for split in temporal_regression_splits:
        original_train = split.train.copy(deep=True)
        original_test = split.test.copy(deep=True)

        X_train = split.train.loc[:, FEATURE_COLUMNS]
        y_train = split.train[TARGET_COLUMN]
        X_test = split.test.loc[:, FEATURE_COLUMNS]

        for baseline_class in (MeanRegressor, MedianRegressor):
            model = baseline_class().fit(X_train, y_train)
            model.predict(X_test)

        pd.testing.assert_frame_equal(split.train, original_train)
        pd.testing.assert_frame_equal(split.test, original_test)
