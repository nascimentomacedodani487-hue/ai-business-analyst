"""Testes do catálogo e da fábrica de modelos de regressão."""

import builtins
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import GammaRegressor, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from ai_analyst.ml.regression import (
    ADVANCED_REGRESSION_MODELS,
    DEFAULT_REGRESSION_MODELS,
    EXPERIMENTAL_REGRESSION_MODELS,
    REGRESSION_MODEL_CATALOG,
    RegressionModelSpec,
    create_regression_model,
    create_regression_model_suite,
    get_regression_model_catalog,
)

ADVANCED_DEPENDENCIES = {
    "catboost": "catboost",
    "lightgbm": "lightgbm",
    "xgboost": "xgboost",
}


def make_regression_data(
    n_samples: int = 160,
) -> tuple[pd.DataFrame, pd.Series]:
    """Gera dados numéricos positivos e reproduzíveis."""

    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        {
            "distance_km": rng.uniform(1, 20, n_samples),
            "items_total": rng.integers(1, 10, n_samples).astype(float),
            "delivery_fee": rng.uniform(3, 20, n_samples),
            "restaurant_rating": rng.uniform(3, 5, n_samples),
        }
    )

    noise = rng.normal(0, 2, n_samples)

    y = pd.Series(
        (
            15
            + 1.8 * X["distance_km"]
            + 2.5 * X["items_total"]
            - 0.2 * X["delivery_fee"]
            - 1.5 * X["restaurant_rating"]
            + noise
        ).clip(lower=1),
        name="delivery_minutes",
    )

    return X, y


@pytest.fixture(scope="module")
def regression_data():
    """Dados sintéticos compartilhados pelos testes."""

    return make_regression_data()


@pytest.fixture(scope="module")
def regression_train_test(regression_data):
    """Separação determinística para testes de treinamento e previsão."""

    X, y = regression_data

    return (
        X.iloc[:120].copy(),
        X.iloc[120:].copy(),
        y.iloc[:120].copy(),
        y.iloc[120:].copy(),
    )


# ---------------------------------------------------------------------------
# Catálogo de modelos
# ---------------------------------------------------------------------------


def test_catalog_contains_unique_model_names():
    names = [specification.name for specification in REGRESSION_MODEL_CATALOG]

    assert len(names) == len(set(names))


def test_catalog_contains_fourteen_models():
    assert len(REGRESSION_MODEL_CATALOG) == 14


def test_catalog_contains_expected_default_models():
    names = {specification.name for specification in REGRESSION_MODEL_CATALOG}

    assert set(DEFAULT_REGRESSION_MODELS).issubset(names)


def test_catalog_contains_advanced_models():
    names = {specification.name for specification in REGRESSION_MODEL_CATALOG}

    assert set(ADVANCED_REGRESSION_MODELS).issubset(names)


def test_catalog_contains_experimental_models():
    names = {specification.name for specification in REGRESSION_MODEL_CATALOG}

    assert set(EXPERIMENTAL_REGRESSION_MODELS).issubset(names)


def test_catalog_has_expected_default_priority():
    models = get_regression_model_catalog(priority="baseline")

    assert {model.name for model in models} == {
        "linear_regression",
        "ridge",
    }


def test_catalog_has_expected_core_priority():
    models = get_regression_model_catalog(priority="core")

    assert {model.name for model in models} == {
        "gamma_regressor",
        "random_forest",
        "hist_gradient_boosting",
        "hist_gradient_boosting_gamma",
    }


def test_catalog_has_expected_advanced_priority():
    models = get_regression_model_catalog(priority="advanced")

    assert {model.name for model in models} == {
        "hist_gradient_boosting_quantile",
        "catboost",
        "lightgbm",
        "xgboost",
    }


def test_catalog_has_expected_experimental_priority():
    models = get_regression_model_catalog(priority="experimental")

    assert {model.name for model in models} == set(EXPERIMENTAL_REGRESSION_MODELS)


def test_catalog_without_priority_returns_all_models():
    catalog = get_regression_model_catalog()

    assert catalog == REGRESSION_MODEL_CATALOG
    assert len(catalog) == 14


def test_catalog_rejects_invalid_priority():
    with pytest.raises(ValueError, match="Prioridade inválida"):
        get_regression_model_catalog(priority="unknown")


@pytest.mark.parametrize("priority", ["", " ", None])
def test_catalog_rejects_invalid_priority_input(priority):
    if priority is None:
        return

    with pytest.raises(ValueError, match="priority"):
        get_regression_model_catalog(priority=priority)


def test_catalog_specification_is_immutable():
    specification = REGRESSION_MODEL_CATALOG[0]

    assert isinstance(specification, RegressionModelSpec)

    with pytest.raises(FrozenInstanceError):
        specification.name = "modified"


# ---------------------------------------------------------------------------
# Fábrica de modelos tradicionais
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("linear_regression", LinearRegression),
        ("ridge", Ridge),
        ("gamma_regressor", GammaRegressor),
        ("random_forest", RandomForestRegressor),
        ("hist_gradient_boosting", HistGradientBoostingRegressor),
        (
            "hist_gradient_boosting_gamma",
            HistGradientBoostingRegressor,
        ),
        (
            "hist_gradient_boosting_quantile",
            HistGradientBoostingRegressor,
        ),
        ("decision_tree", DecisionTreeRegressor),
        ("gradient_boosting", GradientBoostingRegressor),
    ],
)
def test_factory_creates_expected_estimator_types(
    name,
    expected_type,
):
    model = create_regression_model(
        name,
        n_jobs=1,
    )

    assert isinstance(model, expected_type)


def test_factory_creates_knn_pipeline():
    model = create_regression_model(
        "knn",
        n_jobs=1,
    )

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["scaler", "estimator"]
    assert isinstance(model.named_steps["estimator"], KNeighborsRegressor)


def test_factory_creates_svr_pipeline():
    model = create_regression_model("svr")

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["scaler", "estimator"]
    assert isinstance(model.named_steps["estimator"], SVR)


@pytest.mark.parametrize(
    ("name", "expected_loss"),
    [
        ("hist_gradient_boosting", "squared_error"),
        ("hist_gradient_boosting_gamma", "gamma"),
        ("hist_gradient_boosting_quantile", "quantile"),
    ],
)
def test_hist_gradient_boosting_uses_expected_loss(
    name,
    expected_loss,
):
    model = create_regression_model(name)

    assert model.loss == expected_loss


def test_quantile_hist_gradient_boosting_defaults_to_p90():
    model = create_regression_model("hist_gradient_boosting_quantile")

    assert model.quantile == pytest.approx(0.90)


def test_random_forest_uses_expected_default_configuration():
    model = create_regression_model(
        "random_forest",
        n_jobs=2,
        random_state=123,
    )

    assert model.n_estimators == 300
    assert model.min_samples_leaf == 2
    assert model.n_jobs == 2
    assert model.random_state == 123


@pytest.mark.parametrize(
    "name",
    [
        "hist_gradient_boosting",
        "hist_gradient_boosting_gamma",
        "hist_gradient_boosting_quantile",
    ],
)
def test_hist_gradient_boosting_uses_expected_defaults(name):
    model = create_regression_model(name)

    assert model.learning_rate == pytest.approx(0.05)
    assert model.max_iter == 300
    assert model.max_leaf_nodes == 31
    assert model.early_stopping is False


@pytest.mark.parametrize(
    "name",
    [
        "hist_gradient_boosting",
        "hist_gradient_boosting_gamma",
        "hist_gradient_boosting_quantile",
    ],
)
def test_hist_gradient_boosting_can_enable_early_stopping_explicitly(name):
    model = create_regression_model(
        name,
        model_params={"early_stopping": True},
    )

    assert model.early_stopping is True


# ---------------------------------------------------------------------------
# Sobrescrita de parâmetros
# ---------------------------------------------------------------------------


def test_factory_applies_ridge_parameter_overrides():
    model = create_regression_model(
        "ridge",
        model_params={"alpha": 2.5},
    )

    assert model.alpha == 2.5


def test_factory_applies_random_forest_parameter_overrides():
    model = create_regression_model(
        "random_forest",
        n_jobs=1,
        model_params={
            "n_estimators": 25,
            "max_depth": 8,
            "min_samples_leaf": 3,
        },
    )

    assert model.n_estimators == 25
    assert model.max_depth == 8
    assert model.min_samples_leaf == 3


def test_factory_applies_hist_gradient_boosting_overrides():
    model = create_regression_model(
        "hist_gradient_boosting",
        model_params={
            "max_iter": 50,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
        },
    )

    assert model.max_iter == 50
    assert model.learning_rate == pytest.approx(0.1)
    assert model.max_leaf_nodes == 15


def test_factory_applies_gamma_parameters():
    model = create_regression_model(
        "gamma_regressor",
        model_params={
            "alpha": 0.5,
            "max_iter": 200,
        },
    )

    assert model.alpha == 0.5
    assert model.max_iter == 200


def test_factory_applies_svr_parameters():
    model = create_regression_model(
        "svr",
        model_params={
            "C": 5.0,
            "epsilon": 0.2,
            "kernel": "linear",
        },
    )

    estimator = model.named_steps["estimator"]

    assert estimator.C == 5.0
    assert estimator.epsilon == 0.2
    assert estimator.kernel == "linear"


def test_factory_rejects_unknown_estimator_parameter():
    with pytest.raises(TypeError, match="unexpected keyword"):
        create_regression_model(
            "ridge",
            model_params={"unknown_parameter": 10},
        )


# ---------------------------------------------------------------------------
# Treinamento e previsão dos modelos principais
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "linear_regression",
        "ridge",
        "gamma_regressor",
        "random_forest",
        "hist_gradient_boosting",
        "hist_gradient_boosting_gamma",
        "decision_tree",
        "knn",
        "svr",
        "gradient_boosting",
    ],
)
def test_model_trains_and_predicts_finite_values(
    name,
    regression_train_test,
):
    X_train, X_test, y_train, _ = regression_train_test

    params = {}

    if name == "random_forest":
        params = {
            "n_estimators": 12,
            "min_samples_leaf": 2,
        }

    elif name in {
        "hist_gradient_boosting",
        "hist_gradient_boosting_gamma",
    }:
        params = {
            "max_iter": 25,
            "min_samples_leaf": 10,
        }

    elif name == "gradient_boosting":
        params = {
            "n_estimators": 20,
            "max_depth": 2,
        }

    elif name == "knn":
        params = {
            "n_neighbors": 5,
        }

    model = create_regression_model(
        name,
        n_jobs=1,
        model_params=params,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_quantile_hist_gradient_boosting_trains_and_predicts(
    regression_train_test,
):
    X_train, X_test, y_train, _ = regression_train_test

    model = create_regression_model(
        "hist_gradient_boosting_quantile",
        model_params={
            "max_iter": 30,
            "min_samples_leaf": 10,
        },
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == len(X_test)
    assert np.isfinite(predictions).all()


def test_gamma_regressor_rejects_non_positive_target():
    X = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
    y = np.array([1.0, 0.0, 3.0])

    model = create_regression_model("gamma_regressor")

    with pytest.raises(ValueError):
        model.fit(X, y)


def test_hist_gradient_boosting_gamma_rejects_non_positive_target():
    X = pd.DataFrame({"feature": [1.0, 2.0, 3.0]})
    y = np.array([1.0, -1.0, 3.0])

    model = create_regression_model(
        "hist_gradient_boosting_gamma",
        model_params={
            "max_iter": 5,
            "min_samples_leaf": 2,
        },
    )

    with pytest.raises(ValueError):
        model.fit(X, y)


# ---------------------------------------------------------------------------
# Fábrica de conjuntos
# ---------------------------------------------------------------------------


def test_default_model_suite_contains_expected_models():
    suite = create_regression_model_suite(n_jobs=1)

    assert tuple(suite) == DEFAULT_REGRESSION_MODELS
    assert len(suite) == 6


def test_default_model_suite_creates_independent_instances():
    first_suite = create_regression_model_suite(n_jobs=1)
    second_suite = create_regression_model_suite(n_jobs=1)

    for name in DEFAULT_REGRESSION_MODELS:
        assert first_suite[name] is not second_suite[name]


def test_experimental_models_can_be_added_to_suite():
    suite = create_regression_model_suite(
        n_jobs=1,
        include_experimental=True,
    )

    expected_names = DEFAULT_REGRESSION_MODELS + EXPERIMENTAL_REGRESSION_MODELS

    assert tuple(suite) == expected_names
    assert len(suite) == 10


def test_default_suite_does_not_import_optional_boosters():
    suite = create_regression_model_suite(n_jobs=1)

    assert not set(ADVANCED_REGRESSION_MODELS).intersection(suite)


@pytest.mark.parametrize(
    ("flag_name", "invalid_value"),
    [
        ("include_advanced", 1),
        ("include_advanced", "yes"),
        ("include_advanced", None),
        ("include_experimental", 1),
        ("include_experimental", "yes"),
        ("include_experimental", None),
    ],
)
def test_model_suite_rejects_non_boolean_include_flags(
    flag_name,
    invalid_value,
):
    with pytest.raises(TypeError, match=flag_name):
        create_regression_model_suite(
            n_jobs=1,
            **{flag_name: invalid_value},
        )


# ---------------------------------------------------------------------------
# Dependências opcionais
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_name", "package_name"),
    [
        ("catboost", "catboost"),
        ("lightgbm", "lightgbm"),
        ("xgboost", "xgboost"),
    ],
)
def test_optional_booster_reports_missing_dependency(
    monkeypatch,
    model_name,
    package_name,
):
    original_import = builtins.__import__

    def blocked_import(
        name,
        globals=None,
        locals=None,
        fromlist=(),
        level=0,
    ):
        if name == package_name:
            raise ImportError(f"Dependência simulada ausente: {package_name}")

        return original_import(
            name,
            globals,
            locals,
            fromlist,
            level,
        )

    monkeypatch.setattr(
        builtins,
        "__import__",
        blocked_import,
    )

    with pytest.raises(
        ImportError,
        match=f"dependência opcional '{package_name}'",
    ):
        create_regression_model(model_name)


# ---------------------------------------------------------------------------
# Validação dos argumentos da fábrica
# ---------------------------------------------------------------------------


def test_factory_rejects_unknown_model():
    with pytest.raises(ValueError, match="desconhecido"):
        create_regression_model("unknown_model")


@pytest.mark.parametrize("invalid_name", ["", " ", None])
def test_factory_rejects_invalid_model_name(invalid_name):
    with pytest.raises(ValueError, match="name"):
        create_regression_model(invalid_name)


@pytest.mark.parametrize(
    "invalid_random_state",
    [
        True,
        False,
        1.5,
        "42",
    ],
)
def test_factory_rejects_invalid_random_state(invalid_random_state):
    with pytest.raises(TypeError, match="random_state"):
        create_regression_model(
            "ridge",
            random_state=invalid_random_state,
        )


@pytest.mark.parametrize(
    "invalid_random_state",
    [
        -1,
        2**32,
    ],
)
def test_factory_rejects_random_state_out_of_range(invalid_random_state):
    with pytest.raises(ValueError, match="random_state"):
        create_regression_model(
            "ridge",
            random_state=invalid_random_state,
        )


@pytest.mark.parametrize(
    "invalid_n_jobs",
    [
        True,
        False,
        1.5,
        "2",
    ],
)
def test_factory_rejects_invalid_n_jobs_type(invalid_n_jobs):
    with pytest.raises(TypeError, match="n_jobs"):
        create_regression_model(
            "ridge",
            n_jobs=invalid_n_jobs,
        )


def test_factory_rejects_zero_jobs():
    with pytest.raises(ValueError, match="não pode ser zero"):
        create_regression_model(
            "ridge",
            n_jobs=0,
        )


@pytest.mark.parametrize(
    "invalid_model_params",
    [
        [],
        ["alpha"],
        "invalid",
        42,
    ],
)
def test_factory_rejects_non_mapping_model_params(
    invalid_model_params,
):
    with pytest.raises(TypeError, match="mapeamento"):
        create_regression_model(
            "ridge",
            model_params=invalid_model_params,
        )


def test_factory_rejects_non_string_parameter_keys():
    with pytest.raises(ValueError, match="chaves"):
        create_regression_model(
            "ridge",
            model_params={1: "invalid"},
        )


@pytest.mark.parametrize(
    "invalid_key",
    [
        "",
        " ",
        "\t",
    ],
)
def test_factory_rejects_empty_parameter_keys(invalid_key):
    with pytest.raises(ValueError, match="chaves"):
        create_regression_model(
            "ridge",
            model_params={invalid_key: 1},
        )


def test_factory_does_not_modify_supplied_parameters():
    params = {
        "alpha": 2.5,
        "solver": "auto",
    }

    original = params.copy()

    create_regression_model(
        "ridge",
        model_params=params,
    )

    assert params == original
