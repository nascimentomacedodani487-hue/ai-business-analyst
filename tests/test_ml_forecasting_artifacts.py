"""Testes de persistência dos modelos estatísticos de previsão de demanda."""

import numpy as np
import pandas as pd
import pytest

from ai_analyst.ml.artifacts import ArtifactStore
from ai_analyst.ml.forecasting import (
    NegativeBinomialDemandRegressor,
    PoissonDemandRegressor,
)

CITIES = ("Sao Paulo", "Rio de Janeiro", "Curitiba")
TRAIN_END = pd.Timestamp("2025-03-31")


def make_demand_data(
    periods: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    """Gera contagens diárias sintéticas reproduzíveis por cidade."""

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=periods, freq="D")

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


@pytest.mark.parametrize(
    "model_kind",
    ("poisson", "negative_binomial"),
    ids=("poisson", "negative-binomial"),
)
def test_artifact_store_round_trips_statsmodels_demand_estimators(
    tmp_path,
    model_kind,
):
    """Persiste e recupera GLMs sem alterar suas previsões futuras."""

    demand = make_demand_data()

    train = demand.loc[demand["date"] <= TRAIN_END].copy()

    future = demand.loc[
        demand["date"] > TRAIN_END,
        ["date", "city"],
    ].copy()

    if model_kind == "poisson":
        model = PoissonDemandRegressor(max_iter=200)
        model_name = "poisson_demand"
        hyperparameters = {
            "max_iter": 200,
        }
    else:
        model = NegativeBinomialDemandRegressor(
            alpha=0.5,
            max_iter=200,
        )
        model_name = "negative_binomial_demand"
        hyperparameters = {
            "alpha": 0.5,
            "max_iter": 200,
        }

    model.fit(train)

    original_predictions = model.predict(future)

    assert len(original_predictions) == len(future)
    assert np.isfinite(original_predictions.to_numpy()).all()

    store = ArtifactStore(tmp_path / "artifacts")

    metadata = store.save_model(
        model,
        experiment_id=f"demand-{model_kind}-001",
        model_name=model_name,
        task_type="forecasting",
        dataset_name="Synthetic Delivery Dataset",
        dataset_version="v2",
        dataset_fingerprint="a" * 64,
        feature_names=tuple(model.encoder_.feature_names_),
        hyperparameters=hyperparameters,
        random_seed=42,
    )

    assert metadata.task_type == "forecasting"
    assert metadata.model_name == model_name
    assert metadata.feature_names == tuple(model.encoder_.feature_names_)

    verified_metadata = store.verify(metadata.experiment_id)

    assert verified_metadata.artifact_sha256 == metadata.artifact_sha256

    restored_model = store.load_model(
        metadata.experiment_id,
        trusted=True,
    )

    restored_predictions = restored_model.predict(future)

    assert type(restored_model) is type(model)

    assert restored_predictions.index.equals(original_predictions.index)

    assert restored_predictions.name == original_predictions.name

    np.testing.assert_allclose(
        restored_predictions.to_numpy(),
        original_predictions.to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
