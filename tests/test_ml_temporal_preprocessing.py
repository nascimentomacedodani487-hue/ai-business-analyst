"""Testes de integração entre pré-processamento e splits temporais."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from ai_analyst.ml.preprocessing import create_preprocessor
from ai_analyst.ml.splitting import expanding_window_splits

TIME_COLUMN = "order_date"
TARGET_COLUMN = "delivery_minutes"
FEATURE_COLUMNS = ("items_total", "city")


@pytest.fixture
def temporal_regression_splits():
    """Gera duas janelas expansivas com categorias futuras distintas."""

    dataframe = pd.DataFrame(
        {
            TIME_COLUMN: pd.to_datetime(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                    "2025-01-04",
                    "2025-01-05",
                ]
            ),
            "items_total": [10.0, 20.0, 30.0, 40.0, 100.0],
            "city": [
                "Sao Paulo",
                "Recife",
                "Sao Paulo",
                "Curitiba",
                "Brasilia",
            ],
            TARGET_COLUMN: [15.0, 20.0, 25.0, 30.0, 35.0],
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


@pytest.fixture
def fitted_temporal_pipelines(temporal_regression_splits):
    """Ajusta um pipeline independente para cada janela temporal."""

    pipelines = []

    for split in temporal_regression_splits:
        X_train = split.train.loc[:, FEATURE_COLUMNS]
        y_train = split.train[TARGET_COLUMN]

        pipeline = Pipeline(
            [
                (
                    "preprocessor",
                    create_preprocessor(
                        X_train,
                        scale_numeric=True,
                    ),
                ),
                (
                    "model",
                    DummyRegressor(strategy="mean"),
                ),
            ]
        )

        pipeline.fit(X_train, y_train)
        pipelines.append(pipeline)

    return pipelines


# ---------------------------------------------------------------------------
# Isolamento do pré-processamento entre janelas
# ---------------------------------------------------------------------------


def test_each_temporal_window_uses_an_independent_pipeline(
    fitted_temporal_pipelines,
):
    first_pipeline, second_pipeline = fitted_temporal_pipelines

    assert first_pipeline is not second_pipeline

    first_preprocessor = first_pipeline.named_steps["preprocessor"]
    second_preprocessor = second_pipeline.named_steps["preprocessor"]

    assert first_preprocessor is not second_preprocessor


def test_numeric_imputation_and_scaling_use_only_each_training_window(
    fitted_temporal_pipelines,
):
    first_pipeline, second_pipeline = fitted_temporal_pipelines

    first_preprocessor = first_pipeline.named_steps["preprocessor"]
    second_preprocessor = second_pipeline.named_steps["preprocessor"]

    first_numeric = first_preprocessor.named_transformers_["numeric"]
    second_numeric = second_preprocessor.named_transformers_["numeric"]

    first_imputer = first_numeric.named_steps["imputer"]
    second_imputer = second_numeric.named_steps["imputer"]

    first_scaler = first_numeric.named_steps["scaler"]
    second_scaler = second_numeric.named_steps["scaler"]

    # Primeira janela: [10, 20, 30].
    assert first_imputer.statistics_[0] == pytest.approx(20.0)
    assert first_scaler.mean_[0] == pytest.approx(20.0)

    # Segunda janela: [10, 20, 30, 40].
    # O dia 04/01 passa a integrar o treinamento expansivo.
    assert second_imputer.statistics_[0] == pytest.approx(25.0)
    assert second_scaler.mean_[0] == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# Aprendizado de categorias por janela
# ---------------------------------------------------------------------------


def test_each_temporal_window_learns_only_its_training_categories(
    fitted_temporal_pipelines,
):
    first_pipeline, second_pipeline = fitted_temporal_pipelines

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

    # Curitiba aparece somente na primeira janela de teste.
    assert "Curitiba" not in first_categories

    # Na segunda janela, Curitiba já pertence ao treinamento.
    assert "Curitiba" in second_categories

    # Brasília continua sendo uma categoria futura.
    assert "Brasilia" not in second_categories


# ---------------------------------------------------------------------------
# Transformação e previsão fora da amostra
# ---------------------------------------------------------------------------


def test_temporal_pipelines_predict_test_windows_without_learning_them(
    temporal_regression_splits,
    fitted_temporal_pipelines,
):
    for split, pipeline in zip(
        temporal_regression_splits,
        fitted_temporal_pipelines,
        strict=True,
    ):
        X_test = split.test.loc[:, FEATURE_COLUMNS]

        predictions = pipeline.predict(X_test)

        assert predictions.shape == (len(split.test),)
        assert np.isfinite(predictions).all()


def test_expanding_window_previous_test_enters_next_training(
    temporal_regression_splits,
):
    first_split, second_split = temporal_regression_splits

    assert len(first_split.train) == 3
    assert len(first_split.test) == 1

    assert len(second_split.train) == 4
    assert len(second_split.test) == 1

    previous_test_date = pd.Timestamp("2025-01-04")

    assert previous_test_date in set(second_split.train[TIME_COLUMN])
