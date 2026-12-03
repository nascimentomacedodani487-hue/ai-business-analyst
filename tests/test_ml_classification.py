"""Testes do catálogo e da fábrica de modelos de classificação."""

import builtins
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from ai_analyst.ml.classification import (
    ADVANCED_CLASSIFICATION_MODELS,
    CLASSIFICATION_MODEL_CATALOG,
    CORE_CLASSIFICATION_MODELS,
    DEFAULT_CLASSIFICATION_MODELS,
    EXPERIMENTAL_CLASSIFICATION_MODELS,
    ClassificationModelSpec,
    create_classification_model,
    create_classification_model_suite,
    get_classification_model_catalog,
)

ADVANCED_DEPENDENCIES = {
    "catboost": "catboost",
    "lightgbm": "lightgbm",
    "xgboost": "xgboost",
}

OPTIONAL_CLASSIFIER_IMPORTS = {
    "catboost": "CatBoostClassifier",
    "lightgbm": "LGBMClassifier",
    "xgboost": "XGBClassifier",
}


def make_classification_data(
    n_samples: int = 200,
) -> tuple[pd.DataFrame, pd.Series]:
    """Gera dados numéricos binários e reproduzíveis."""

    X, y = make_classification(
        n_samples=n_samples,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        n_repeated=0,
        n_classes=2,
        weights=[0.82, 0.18],
        flip_y=0.01,
        class_sep=0.9,
        random_state=42,
    )

    feature_names = [f"feature_{index}" for index in range(X.shape[1])]

    dataframe = pd.DataFrame(X, columns=feature_names)

    target = pd.Series(
        y.astype("int8"),
        name="is_canceled",
    )

    return dataframe, target


def _install_optional_classifier_stubs(monkeypatch):
    """Instala construtores simulados para os boosters opcionais.

    Permite testar a configuração da fábrica sem instalar as três
    dependências externas no ambiente de desenvolvimento.
    """

    original_import = builtins.__import__

    stub_classes = {}
    stub_modules = {}

    for package_name, class_name in OPTIONAL_CLASSIFIER_IMPORTS.items():

        def capture_parameters(self, **parameters):
            self.parameters = parameters

        stub_class = type(
            class_name,
            (),
            {
                "__init__": capture_parameters,
            },
        )

        stub_classes[package_name] = stub_class
        stub_modules[package_name] = SimpleNamespace(**{class_name: stub_class})

    def import_with_stubs(
        name,
        globals=None,
        locals=None,
        fromlist=(),
        level=0,
    ):
        if name in stub_modules:
            return stub_modules[name]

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
        import_with_stubs,
    )

    return stub_classes


@pytest.fixture(scope="module")
def classification_data():
    """Dados sintéticos compartilhados pelos testes."""

    return make_classification_data()


@pytest.fixture(scope="module")
def classification_train_test(classification_data):
    """Separação determinística para testes de treinamento e previsão."""

    X, y = classification_data

    return (
        X.iloc[:150].copy(),
        X.iloc[150:].copy(),
        y.iloc[:150].copy(),
        y.iloc[150:].copy(),
    )


def _model_params_for_test(name: str) -> dict:
    """Retorna parâmetros reduzidos para os testes de treinamento."""

    configurations = {
        "dummy_classifier": {},
        "logistic_regression": {
            "max_iter": 500,
        },
        "random_forest": {
            "n_estimators": 20,
            "min_samples_leaf": 2,
        },
        "hist_gradient_boosting": {
            "max_iter": 30,
            "min_samples_leaf": 10,
        },
        "decision_tree": {
            "max_depth": 5,
            "min_samples_leaf": 3,
        },
        "knn": {
            "n_neighbors": 7,
        },
        "svc": {
            "C": 1.0,
        },
        "gradient_boosting": {
            "n_estimators": 25,
            "max_depth": 2,
        },
    }

    return configurations[name].copy()


# ---------------------------------------------------------------------------
# Catálogo de modelos
# ---------------------------------------------------------------------------


def test_catalog_contains_unique_model_names():
    names = [specification.name for specification in CLASSIFICATION_MODEL_CATALOG]

    assert len(names) == len(set(names))


def test_catalog_contains_eleven_models():
    assert len(CLASSIFICATION_MODEL_CATALOG) == 11


def test_catalog_contains_expected_default_models():
    names = {specification.name for specification in CLASSIFICATION_MODEL_CATALOG}

    assert set(DEFAULT_CLASSIFICATION_MODELS).issubset(names)


def test_catalog_contains_core_models():
    names = {specification.name for specification in CLASSIFICATION_MODEL_CATALOG}

    assert set(CORE_CLASSIFICATION_MODELS).issubset(names)


def test_catalog_contains_advanced_models():
    names = {specification.name for specification in CLASSIFICATION_MODEL_CATALOG}

    assert set(ADVANCED_CLASSIFICATION_MODELS).issubset(names)


def test_catalog_contains_experimental_models():
    names = {specification.name for specification in CLASSIFICATION_MODEL_CATALOG}

    assert set(EXPERIMENTAL_CLASSIFICATION_MODELS).issubset(names)


def test_catalog_has_expected_baseline_priority():
    models = get_classification_model_catalog(priority="baseline")

    assert {model.name for model in models} == {
        "dummy_classifier",
        "logistic_regression",
    }


def test_catalog_has_expected_core_priority():
    models = get_classification_model_catalog(priority="core")

    assert {model.name for model in models} == {
        "random_forest",
        "hist_gradient_boosting",
    }


def test_catalog_has_expected_advanced_priority():
    models = get_classification_model_catalog(priority="advanced")

    assert {model.name for model in models} == {
        "catboost",
        "lightgbm",
        "xgboost",
    }


def test_catalog_has_expected_experimental_priority():
    models = get_classification_model_catalog(priority="experimental")

    assert {model.name for model in models} == set(EXPERIMENTAL_CLASSIFICATION_MODELS)


def test_catalog_without_priority_returns_all_models():
    catalog = get_classification_model_catalog()

    assert catalog == CLASSIFICATION_MODEL_CATALOG
    assert len(catalog) == 11


def test_catalog_rejects_invalid_priority():
    with pytest.raises(ValueError, match="Prioridade inválida"):
        get_classification_model_catalog(priority="unknown")


@pytest.mark.parametrize("priority", ["", " "])
def test_catalog_rejects_invalid_priority_input(priority):
    with pytest.raises(ValueError, match="priority"):
        get_classification_model_catalog(priority=priority)


def test_catalog_specification_is_immutable():
    specification = CLASSIFICATION_MODEL_CATALOG[0]

    assert isinstance(specification, ClassificationModelSpec)

    with pytest.raises(FrozenInstanceError):
        specification.name = "modified"


# ---------------------------------------------------------------------------
# Fábrica de modelos tradicionais
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [
        ("dummy_classifier", DummyClassifier),
        ("logistic_regression", LogisticRegression),
        ("random_forest", RandomForestClassifier),
        ("hist_gradient_boosting", HistGradientBoostingClassifier),
        ("decision_tree", DecisionTreeClassifier),
        ("gradient_boosting", GradientBoostingClassifier),
    ],
)
def test_factory_creates_expected_estimator_types(
    name,
    expected_type,
):
    model = create_classification_model(
        name,
        n_jobs=1,
    )

    assert isinstance(model, expected_type)


def test_factory_creates_knn_pipeline():
    model = create_classification_model(
        "knn",
        n_jobs=1,
    )

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["scaler", "estimator"]
    assert isinstance(model.named_steps["estimator"], KNeighborsClassifier)


def test_factory_creates_svc_pipeline():
    model = create_classification_model("svc")

    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["scaler", "estimator"]
    assert isinstance(model.named_steps["estimator"], SVC)


# ---------------------------------------------------------------------------
# Configuração dos modelos
# ---------------------------------------------------------------------------


def test_dummy_classifier_uses_majority_baseline():
    model = create_classification_model("dummy_classifier")

    assert model.strategy == "most_frequent"


def test_logistic_regression_uses_expected_defaults():
    model = create_classification_model("logistic_regression")

    assert model.C == pytest.approx(1.0)
    assert model.solver == "lbfgs"
    assert model.max_iter == 2000
    assert model.class_weight is None


def test_random_forest_uses_expected_default_configuration():
    model = create_classification_model(
        "random_forest",
        n_jobs=2,
        random_state=123,
    )

    assert model.n_estimators == 300
    assert model.min_samples_leaf == 2
    assert model.max_features == "sqrt"
    assert model.n_jobs == 2
    assert model.random_state == 123
    assert model.class_weight is None


def test_hist_gradient_boosting_uses_expected_defaults():
    model = create_classification_model("hist_gradient_boosting")

    assert model.loss == "log_loss"
    assert model.learning_rate == pytest.approx(0.05)
    assert model.max_iter == 300
    assert model.max_leaf_nodes == 31
    assert model.min_samples_leaf == 30
    assert model.early_stopping is False


def test_knn_pipeline_uses_sparse_compatible_scaler():
    model = create_classification_model("knn")

    scaler = model.named_steps["scaler"]

    assert scaler.with_mean is False


def test_svc_uses_decision_function_without_probability_calibration(
    classification_train_test,
):
    X_train, _, y_train, _ = classification_train_test

    model = create_classification_model("svc")
    model.fit(X_train, y_train)

    assert hasattr(model, "decision_function")
    assert not hasattr(model, "predict_proba")


@pytest.mark.parametrize("probability", [True, False])
def test_svc_rejects_deprecated_probability_parameter(probability):
    with pytest.raises(ValueError, match="descontinuado"):
        create_classification_model(
            "svc",
            model_params={"probability": probability},
        )


# ---------------------------------------------------------------------------
# Sobrescrita de parâmetros
# ---------------------------------------------------------------------------


def test_factory_applies_logistic_regression_parameter_overrides():
    model = create_classification_model(
        "logistic_regression",
        model_params={
            "C": 0.5,
            "max_iter": 500,
            "class_weight": "balanced",
        },
    )

    assert model.C == pytest.approx(0.5)
    assert model.max_iter == 500
    assert model.class_weight == "balanced"


def test_factory_applies_random_forest_parameter_overrides():
    model = create_classification_model(
        "random_forest",
        n_jobs=1,
        model_params={
            "n_estimators": 25,
            "max_depth": 8,
            "min_samples_leaf": 3,
            "class_weight": "balanced",
        },
    )

    assert model.n_estimators == 25
    assert model.max_depth == 8
    assert model.min_samples_leaf == 3
    assert model.class_weight == "balanced"


def test_factory_applies_hist_gradient_boosting_overrides():
    model = create_classification_model(
        "hist_gradient_boosting",
        model_params={
            "max_iter": 50,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
            "l2_regularization": 2.0,
        },
    )

    assert model.max_iter == 50
    assert model.learning_rate == pytest.approx(0.1)
    assert model.max_leaf_nodes == 15
    assert model.l2_regularization == pytest.approx(2.0)


def test_factory_applies_decision_tree_parameters():
    model = create_classification_model(
        "decision_tree",
        model_params={
            "criterion": "entropy",
            "max_depth": 8,
            "min_samples_leaf": 5,
            "class_weight": "balanced",
        },
    )

    assert model.criterion == "entropy"
    assert model.max_depth == 8
    assert model.min_samples_leaf == 5
    assert model.class_weight == "balanced"


def test_factory_applies_knn_parameters():
    model = create_classification_model(
        "knn",
        model_params={
            "n_neighbors": 9,
            "weights": "uniform",
            "p": 1,
        },
    )

    estimator = model.named_steps["estimator"]

    assert estimator.n_neighbors == 9
    assert estimator.weights == "uniform"
    assert estimator.p == 1


def test_factory_applies_svc_parameters():
    model = create_classification_model(
        "svc",
        model_params={
            "C": 5.0,
            "kernel": "linear",
            "class_weight": "balanced",
        },
    )

    estimator = model.named_steps["estimator"]

    assert estimator.C == 5.0
    assert estimator.kernel == "linear"
    assert estimator.class_weight == "balanced"


def test_factory_applies_gradient_boosting_parameters():
    model = create_classification_model(
        "gradient_boosting",
        model_params={
            "n_estimators": 50,
            "learning_rate": 0.1,
            "max_depth": 2,
            "min_samples_leaf": 8,
        },
    )

    assert model.n_estimators == 50
    assert model.learning_rate == pytest.approx(0.1)
    assert model.max_depth == 2
    assert model.min_samples_leaf == 8


def test_factory_rejects_unknown_estimator_parameter():
    with pytest.raises(TypeError, match="unexpected keyword"):
        create_classification_model(
            "logistic_regression",
            model_params={"unknown_parameter": 10},
        )


# ---------------------------------------------------------------------------
# Treinamento e previsão dos modelos principais
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "dummy_classifier",
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "decision_tree",
        "knn",
        "svc",
        "gradient_boosting",
    ],
)
def test_model_trains_and_predicts_valid_classes(
    name,
    classification_train_test,
):
    X_train, X_test, y_train, _ = classification_train_test

    model = create_classification_model(
        name,
        n_jobs=1,
        model_params=_model_params_for_test(name),
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert isinstance(predictions, np.ndarray)
    assert len(predictions) == len(X_test)
    assert set(np.unique(predictions)).issubset({0, 1})


@pytest.mark.parametrize(
    "name",
    [
        "dummy_classifier",
        "logistic_regression",
        "random_forest",
        "hist_gradient_boosting",
        "decision_tree",
        "knn",
        "gradient_boosting",
    ],
)
def test_models_return_valid_probability_estimates(
    name,
    classification_train_test,
):
    X_train, X_test, y_train, _ = classification_train_test

    model = create_classification_model(
        name,
        n_jobs=1,
        model_params=_model_params_for_test(name),
    )

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)

    assert isinstance(probabilities, np.ndarray)
    assert probabilities.shape == (len(X_test), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_svc_returns_finite_decision_scores(
    classification_train_test,
):
    X_train, X_test, y_train, _ = classification_train_test

    model = create_classification_model(
        "svc",
        model_params={"C": 1.0},
    )

    model.fit(X_train, y_train)

    scores = model.decision_function(X_test)

    assert isinstance(scores, np.ndarray)
    assert len(scores) == len(X_test)
    assert np.isfinite(scores).all()


def test_dummy_classifier_predicts_only_majority_class(
    classification_train_test,
):
    X_train, X_test, y_train, _ = classification_train_test

    model = create_classification_model("dummy_classifier")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    majority_class = y_train.value_counts().idxmax()

    assert set(np.unique(predictions)) == {majority_class}


def test_models_support_class_weight_balanced():
    logistic = create_classification_model(
        "logistic_regression",
        model_params={"class_weight": "balanced"},
    )

    random_forest = create_classification_model(
        "random_forest",
        model_params={"class_weight": "balanced"},
    )

    decision_tree = create_classification_model(
        "decision_tree",
        model_params={"class_weight": "balanced"},
    )

    svc = create_classification_model(
        "svc",
        model_params={"class_weight": "balanced"},
    )

    assert logistic.class_weight == "balanced"
    assert random_forest.class_weight == "balanced"
    assert decision_tree.class_weight == "balanced"
    assert svc.named_steps["estimator"].class_weight == "balanced"


# ---------------------------------------------------------------------------
# Pesos de amostra e classes desbalanceadas
# ---------------------------------------------------------------------------


def test_hist_gradient_boosting_supports_class_weight_and_sample_weight(
    classification_train_test,
):
    X_train, X_test, y_train, _ = classification_train_test

    sample_weight = np.where(
        y_train.to_numpy() == 1,
        2.0,
        1.0,
    )

    model = create_classification_model(
        "hist_gradient_boosting",
        model_params={
            "max_iter": 30,
            "min_samples_leaf": 10,
            "class_weight": "balanced",
        },
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight,
    )

    predictions = model.predict(X_test)

    assert model.class_weight == "balanced"
    assert len(predictions) == len(X_test)
    assert set(np.unique(predictions)).issubset({0, 1})


def test_svc_pipeline_routes_sample_weight_to_estimator(
    classification_train_test,
):
    X_train, X_test, y_train, _ = classification_train_test

    sample_weight = np.where(
        y_train.to_numpy() == 1,
        2.0,
        1.0,
    )

    model = create_classification_model("svc")

    model.fit(
        X_train,
        y_train,
        estimator__sample_weight=sample_weight,
    )

    scores = model.decision_function(X_test)

    assert len(scores) == len(X_test)
    assert np.isfinite(scores).all()


def test_knn_pipeline_does_not_accept_sample_weight(
    classification_train_test,
):
    X_train, _, y_train, _ = classification_train_test

    sample_weight = np.ones(
        len(y_train),
        dtype=float,
    )

    model = create_classification_model("knn")

    with pytest.raises(TypeError, match="sample_weight"):
        model.fit(
            X_train,
            y_train,
            estimator__sample_weight=sample_weight,
        )


# ---------------------------------------------------------------------------
# Fábrica de conjuntos
# ---------------------------------------------------------------------------


def test_default_model_suite_contains_expected_models():
    suite = create_classification_model_suite(n_jobs=1)

    assert tuple(suite) == DEFAULT_CLASSIFICATION_MODELS
    assert len(suite) == 2
    assert not set(CORE_CLASSIFICATION_MODELS).intersection(suite)


def test_default_model_suite_creates_independent_instances():
    first_suite = create_classification_model_suite(n_jobs=1)
    second_suite = create_classification_model_suite(n_jobs=1)

    for name in DEFAULT_CLASSIFICATION_MODELS:
        assert first_suite[name] is not second_suite[name]


def test_core_models_can_be_added_to_suite():
    suite = create_classification_model_suite(
        n_jobs=1,
        include_core=True,
    )

    expected_names = DEFAULT_CLASSIFICATION_MODELS + CORE_CLASSIFICATION_MODELS

    assert tuple(suite) == expected_names
    assert len(suite) == 4
    assert not set(ADVANCED_CLASSIFICATION_MODELS).intersection(suite)
    assert not set(EXPERIMENTAL_CLASSIFICATION_MODELS).intersection(suite)


def test_experimental_models_can_be_added_to_suite():
    suite = create_classification_model_suite(
        n_jobs=1,
        include_experimental=True,
    )

    expected_names = DEFAULT_CLASSIFICATION_MODELS + EXPERIMENTAL_CLASSIFICATION_MODELS

    assert tuple(suite) == expected_names
    assert len(suite) == 6
    assert not set(CORE_CLASSIFICATION_MODELS).intersection(suite)


def test_default_suite_does_not_include_advanced_boosters():
    suite = create_classification_model_suite(n_jobs=1)

    assert not set(ADVANCED_CLASSIFICATION_MODELS).intersection(suite)


def test_default_suite_does_not_import_optional_boosters():
    suite = create_classification_model_suite(n_jobs=1)

    assert not set(ADVANCED_DEPENDENCIES).intersection(suite)


def test_default_suite_does_not_attempt_optional_imports(monkeypatch):
    original_import = builtins.__import__

    def guarded_import(
        name,
        globals=None,
        locals=None,
        fromlist=(),
        level=0,
    ):
        if name in ADVANCED_DEPENDENCIES:
            raise AssertionError(
                f"A dependência opcional '{name}' não deveria ser importada."
            )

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
        guarded_import,
    )

    suite = create_classification_model_suite(n_jobs=1)

    assert tuple(suite) == DEFAULT_CLASSIFICATION_MODELS


def test_suite_can_include_advanced_and_experimental_models(monkeypatch):
    stub_classes = _install_optional_classifier_stubs(monkeypatch)

    suite = create_classification_model_suite(
        n_jobs=1,
        include_core=True,
        include_advanced=True,
        include_experimental=True,
    )

    expected_names = (
        DEFAULT_CLASSIFICATION_MODELS
        + CORE_CLASSIFICATION_MODELS
        + ADVANCED_CLASSIFICATION_MODELS
        + EXPERIMENTAL_CLASSIFICATION_MODELS
    )

    assert tuple(suite) == expected_names
    assert len(suite) == 11

    for package_name, model_name in (
        ("catboost", "catboost"),
        ("lightgbm", "lightgbm"),
        ("xgboost", "xgboost"),
    ):
        assert isinstance(
            suite[model_name],
            stub_classes[package_name],
        )


@pytest.mark.parametrize(
    ("flag_name", "invalid_value"),
    [
        ("include_core", 1),
        ("include_core", "yes"),
        ("include_core", None),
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
        create_classification_model_suite(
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
        create_classification_model(model_name)


@pytest.mark.parametrize(
    (
        "model_name",
        "package_name",
        "class_name",
        "override_key",
        "override_value",
        "expected_defaults",
    ),
    [
        (
            "catboost",
            "catboost",
            "CatBoostClassifier",
            "iterations",
            17,
            {
                "depth": 8,
                "learning_rate": 0.05,
                "loss_function": "Logloss",
                "random_seed": 123,
                "thread_count": 2,
                "verbose": False,
                "allow_writing_files": False,
            },
        ),
        (
            "lightgbm",
            "lightgbm",
            "LGBMClassifier",
            "n_estimators",
            17,
            {
                "learning_rate": 0.05,
                "num_leaves": 31,
                "objective": "binary",
                "random_state": 123,
                "n_jobs": 2,
                "verbosity": -1,
            },
        ),
        (
            "xgboost",
            "xgboost",
            "XGBClassifier",
            "n_estimators",
            17,
            {
                "max_depth": 6,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "objective": "binary:logistic",
                "eval_metric": "logloss",
                "tree_method": "hist",
                "enable_categorical": True,
                "random_state": 123,
                "n_jobs": 2,
            },
        ),
    ],
)
def test_optional_booster_factory_uses_expected_configuration(
    monkeypatch,
    model_name,
    package_name,
    class_name,
    override_key,
    override_value,
    expected_defaults,
):
    stub_classes = _install_optional_classifier_stubs(monkeypatch)

    model = create_classification_model(
        model_name,
        random_state=123,
        n_jobs=2,
        model_params={
            override_key: override_value,
        },
    )

    assert class_name == OPTIONAL_CLASSIFIER_IMPORTS[package_name]
    assert isinstance(model, stub_classes[package_name])

    assert model.parameters[override_key] == override_value

    for parameter, expected_value in expected_defaults.items():
        assert model.parameters[parameter] == expected_value


# ---------------------------------------------------------------------------
# Validação dos argumentos da fábrica
# ---------------------------------------------------------------------------


def test_factory_rejects_unknown_model():
    with pytest.raises(ValueError, match="desconhecido"):
        create_classification_model("unknown_model")


@pytest.mark.parametrize("invalid_name", ["", " ", None])
def test_factory_rejects_invalid_model_name(invalid_name):
    with pytest.raises(ValueError, match="name"):
        create_classification_model(invalid_name)


@pytest.mark.parametrize(
    "invalid_random_state",
    [
        True,
        False,
        -1,
        1.5,
        "42",
    ],
)
def test_factory_rejects_invalid_random_state(invalid_random_state):
    with pytest.raises(ValueError, match="random_state"):
        create_classification_model(
            "logistic_regression",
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
        create_classification_model(
            "logistic_regression",
            random_state=invalid_random_state,
        )


@pytest.mark.parametrize(
    "random_state",
    [
        0,
        2**32 - 1,
    ],
)
def test_factory_accepts_random_state_within_supported_range(random_state):
    model = create_classification_model(
        "random_forest",
        random_state=random_state,
        n_jobs=1,
    )

    assert model.random_state == random_state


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
        create_classification_model(
            "logistic_regression",
            n_jobs=invalid_n_jobs,
        )


def test_factory_rejects_zero_jobs():
    with pytest.raises(ValueError, match="não pode ser zero"):
        create_classification_model(
            "logistic_regression",
            n_jobs=0,
        )


@pytest.mark.parametrize(
    "invalid_model_params",
    [
        [],
        ["C"],
        "invalid",
        42,
    ],
)
def test_factory_rejects_non_mapping_model_params(
    invalid_model_params,
):
    with pytest.raises(TypeError, match="mapeamento"):
        create_classification_model(
            "logistic_regression",
            model_params=invalid_model_params,
        )


def test_factory_rejects_non_string_parameter_keys():
    with pytest.raises(ValueError, match="chaves"):
        create_classification_model(
            "logistic_regression",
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
        create_classification_model(
            "logistic_regression",
            model_params={invalid_key: 1},
        )


def test_factory_normalizes_model_name_whitespace():
    model = create_classification_model(" logistic_regression ")

    assert isinstance(model, LogisticRegression)


def test_factory_does_not_modify_supplied_parameters():
    params = {
        "C": 0.5,
        "solver": "lbfgs",
        "class_weight": "balanced",
    }

    original = params.copy()

    create_classification_model(
        "logistic_regression",
        model_params=params,
    )

    assert params == original
