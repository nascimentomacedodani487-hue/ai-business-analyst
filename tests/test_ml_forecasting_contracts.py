"""Testes adicionais de contrato para previsão de demanda."""

import numpy as np
import pandas as pd
import pytest

from ai_analyst.ml.forecasting import (
    NegativeBinomialDemandRegressor,
    PoissonDemandRegressor,
    assess_count_dispersion,
)


def make_boolean_target_training_data() -> pd.DataFrame:
    """Cria histórico suficiente para validar o alvo antes do ajuste do GLM."""

    periods = 70

    return pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                periods=periods,
                freq="D",
            ),
            "city": ["Sao Paulo"] * periods,
            "orders": np.arange(periods) % 2 == 0,
        }
    )


# ---------------------------------------------------------------------------
# Validação de variáveis booleanas como contagens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "actual",
    [
        [True, False, True],
        np.array([True, False, True], dtype=bool),
        pd.Series([True, False, True], dtype=bool),
    ],
    ids=[
        "lista",
        "numpy-array",
        "pandas-series",
    ],
)
def test_count_dispersion_rejects_boolean_actual(actual):
    with pytest.raises(ValueError, match="boolean"):
        assess_count_dispersion(actual)


def test_count_dispersion_rejects_boolean_expected():
    with pytest.raises(ValueError, match="boolean"):
        assess_count_dispersion(
            [1, 2, 3],
            expected=[True, True, True],
        )


@pytest.mark.parametrize(
    "model_class",
    [
        PoissonDemandRegressor,
        NegativeBinomialDemandRegressor,
    ],
    ids=[
        "poisson",
        "negative-binomial",
    ],
)
def test_glm_models_reject_boolean_count_targets(model_class):
    training = make_boolean_target_training_data()

    assert pd.api.types.is_bool_dtype(training["orders"])

    with pytest.raises(ValueError, match="boolean"):
        model_class().fit(training)


# ---------------------------------------------------------------------------
# Validação compartilhada de configuração dos GLMs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_class",
    [
        PoissonDemandRegressor,
        NegativeBinomialDemandRegressor,
    ],
    ids=[
        "poisson",
        "negative-binomial",
    ],
)
@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("max_iter", True),
        ("max_iter", 1.5),
        ("tolerance", True),
        ("tolerance", np.nan),
    ],
    ids=[
        "boolean-max-iterations",
        "fractional-max-iterations",
        "boolean-tolerance",
        "non-finite-tolerance",
    ],
)
def test_glm_models_reject_invalid_common_configuration(
    model_class,
    parameter,
    value,
):
    with pytest.raises(ValueError, match=parameter):
        model_class(**{parameter: value})


# ---------------------------------------------------------------------------
# Validação do horizonte histórico no Negative Binomial
# ---------------------------------------------------------------------------


class _FittedEncoderStub:
    """Encoder mínimo para testar a validação do horizonte de previsão."""

    training_timezone_ = None
    training_max_date_ = pd.Timestamp("2025-01-02")

    def transform(self, dataframe):
        return pd.DataFrame(
            {
                "intercept": np.ones(
                    len(dataframe),
                    dtype=float,
                )
            },
            index=dataframe.index,
        )


class _FittedResultsStub:
    """Resultado mínimo para simular um modelo já ajustado."""

    def predict(self, *, exog):
        return np.ones(
            len(exog),
            dtype=float,
        )


def test_negative_binomial_rejects_prediction_inside_training_period():
    model = NegativeBinomialDemandRegressor()

    model.encoder_ = _FittedEncoderStub()
    model.results_ = _FittedResultsStub()

    historical = pd.DataFrame(
        {
            "date": [
                pd.Timestamp("2025-01-02"),
            ],
            "city": [
                "Sao Paulo",
            ],
        }
    )

    with pytest.raises(ValueError, match="posteriores"):
        model.predict(historical)
