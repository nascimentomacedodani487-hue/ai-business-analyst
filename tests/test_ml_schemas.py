"""Testes dos contratos e schemas do módulo de Machine Learning."""

from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from ai_analyst.ml.schemas import (
    ExperimentStatus,
    FeatureAvailabilityMode,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    MLTaskType,
    PredictionMoment,
    validate_feature_availability,
)


def make_feature(**overrides) -> FeatureDefinition:
    """Cria uma feature válida para os testes."""

    values = {
        "name": "distance_km",
        "source": "orders.distance_km",
        "available_at": PredictionMoment.COURIER_ASSIGNED,
        "availability_mode": FeatureAvailabilityMode.CONDITIONAL,
        "description": "Distância calculada para o pedido.",
    }
    values.update(overrides)

    return FeatureDefinition(**values)


def make_config(**overrides) -> MLExperimentConfig:
    """Cria uma configuração experimental válida."""

    values = {
        "experiment_id": "test-001",
        "name": "Teste de regressão",
        "task_type": MLTaskType.REGRESSION,
        "dataset_name": "Synthetic Delivery Dataset 2025",
        "dataset_fingerprint": "sha256:example",
        "target": "delivery_minutes",
        "prediction_moment": PredictionMoment.RESTAURANT_DEPARTURE,
        "features": (make_feature(),),
        "algorithm": "LinearRegression",
        "random_seed": 42,
        "generator_version": "synthetic-v1",
        "code_version": "test-version",
        "hyperparameters": {"fit_intercept": True},
        "allow_retrospective_features": False,
    }
    values.update(overrides)

    return MLExperimentConfig(**values)


def make_result(**overrides) -> MLExperimentResult:
    """Cria um resultado experimental válido."""

    values = {
        "experiment_id": "test-001",
        "status": ExperimentStatus.COMPLETED,
        "metrics": {"mae": 2.28, "r2": 0.87},
        "artifact_path": "data/ml_models/test-001",
        "error_message": None,
    }
    values.update(overrides)

    return MLExperimentResult(**values)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


def test_task_type_values():
    assert MLTaskType.REGRESSION.value == "regression"
    assert MLTaskType.FORECASTING.value == "forecasting"
    assert MLTaskType.CLASSIFICATION.value == "classification"


def test_prediction_moment_values():
    assert PredictionMoment.FORECAST_ORIGIN.value == "forecast_origin"
    assert PredictionMoment.ORDER_CREATED.value == "order_created"
    assert PredictionMoment.COURIER_ASSIGNED.value == "courier_assigned"
    assert PredictionMoment.RESTAURANT_DEPARTURE.value == "restaurant_departure"
    assert PredictionMoment.DELIVERY_COMPLETED.value == "delivery_completed"


def test_experiment_status_values():
    assert ExperimentStatus.PENDING.value == "pending"
    assert ExperimentStatus.RUNNING.value == "running"
    assert ExperimentStatus.COMPLETED.value == "completed"
    assert ExperimentStatus.FAILED.value == "failed"
    assert ExperimentStatus.CANCELLED.value == "cancelled"


# ---------------------------------------------------------------------------
# FeatureDefinition
# ---------------------------------------------------------------------------


def test_feature_definition_normalizes_text():
    feature = make_feature(
        name="  distance_km  ",
        source="  orders.distance_km  ",
        description="  Distância do pedido.  ",
    )

    assert feature.name == "distance_km"
    assert feature.source == "orders.distance_km"
    assert feature.description == "Distância do pedido."


def test_feature_definition_accepts_string_enums():
    feature = make_feature(
        available_at="courier_assigned",
        availability_mode="conditional",
    )

    assert feature.available_at is PredictionMoment.COURIER_ASSIGNED
    assert feature.availability_mode is FeatureAvailabilityMode.CONDITIONAL


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("name", ""),
        ("name", "   "),
        ("source", ""),
        ("source", "   "),
    ],
)
def test_feature_definition_rejects_empty_required_text(field_name, value):
    with pytest.raises(ValueError):
        make_feature(**{field_name: value})


def test_feature_definition_rejects_invalid_prediction_moment():
    with pytest.raises(ValueError, match="available_at"):
        make_feature(available_at="unknown_moment")


def test_feature_definition_rejects_invalid_availability_mode():
    with pytest.raises(ValueError, match="availability_mode"):
        make_feature(availability_mode="unknown_mode")


def test_feature_definition_rejects_non_string_description():
    with pytest.raises(TypeError, match="description"):
        make_feature(description=123)


def test_feature_definition_is_immutable():
    feature = make_feature()

    with pytest.raises(FrozenInstanceError):
        setattr(feature, "name", "modified_distance")


# ---------------------------------------------------------------------------
# Disponibilidade temporal e prevenção de vazamento
# ---------------------------------------------------------------------------


def test_feature_available_before_prediction_is_accepted():
    feature = make_feature(
        available_at=PredictionMoment.COURIER_ASSIGNED,
    )

    validate_feature_availability(
        (feature,),
        PredictionMoment.RESTAURANT_DEPARTURE,
    )


def test_feature_available_at_prediction_moment_is_accepted():
    feature = make_feature(
        available_at=PredictionMoment.RESTAURANT_DEPARTURE,
    )

    validate_feature_availability(
        (feature,),
        PredictionMoment.RESTAURANT_DEPARTURE,
    )


def test_feature_available_after_prediction_is_rejected():
    feature = make_feature(
        name="customer_rating",
        source="orders.customer_rating",
        available_at=PredictionMoment.DELIVERY_COMPLETED,
    )

    with pytest.raises(ValueError, match="vazamento temporal"):
        validate_feature_availability(
            (feature,),
            PredictionMoment.RESTAURANT_DEPARTURE,
        )


def test_future_feature_is_rejected_at_order_creation():
    feature = make_feature(
        available_at=PredictionMoment.COURIER_ASSIGNED,
    )

    with pytest.raises(ValueError, match="distance_km"):
        validate_feature_availability(
            (feature,),
            PredictionMoment.ORDER_CREATED,
        )


def test_feature_available_after_forecast_origin_is_rejected():
    feature = make_feature(
        available_at=PredictionMoment.ORDER_CREATED,
    )

    with pytest.raises(ValueError, match="vazamento temporal"):
        validate_feature_availability(
            (feature,),
            PredictionMoment.FORECAST_ORIGIN,
        )


def test_retrospective_feature_is_rejected_by_default():
    feature = make_feature(
        name="is_raining",
        source="orders.is_raining",
        available_at=PredictionMoment.DELIVERY_COMPLETED,
        availability_mode=FeatureAvailabilityMode.RETROSPECTIVE,
    )

    with pytest.raises(ValueError, match="retrospectiva"):
        validate_feature_availability(
            (feature,),
            PredictionMoment.RESTAURANT_DEPARTURE,
        )


def test_retrospective_feature_requires_explicit_authorization():
    feature = make_feature(
        name="is_raining",
        source="orders.is_raining",
        available_at=PredictionMoment.DELIVERY_COMPLETED,
        availability_mode=FeatureAvailabilityMode.RETROSPECTIVE,
    )

    validate_feature_availability(
        (feature,),
        PredictionMoment.RESTAURANT_DEPARTURE,
        allow_retrospective_features=True,
    )


def test_retrospective_feature_requires_boolean_authorization():
    feature = make_feature(
        name="is_raining",
        source="orders.is_raining",
        available_at=PredictionMoment.DELIVERY_COMPLETED,
        availability_mode=FeatureAvailabilityMode.RETROSPECTIVE,
    )

    with pytest.raises(TypeError, match="booleano"):
        validate_feature_availability(
            (feature,),
            PredictionMoment.RESTAURANT_DEPARTURE,
            allow_retrospective_features="yes",
        )


def test_feature_availability_rejects_invalid_feature_objects():
    with pytest.raises(TypeError, match="FeatureDefinition"):
        validate_feature_availability(
            ("distance_km",),
            PredictionMoment.RESTAURANT_DEPARTURE,
        )


def test_feature_availability_rejects_invalid_prediction_moment():
    with pytest.raises(ValueError, match="prediction_moment"):
        validate_feature_availability(
            (),
            "unknown_moment",
        )


# ---------------------------------------------------------------------------
# MLExperimentConfig
# ---------------------------------------------------------------------------


def test_experiment_config_is_created_successfully():
    config = make_config()

    assert config.experiment_id == "test-001"
    assert config.task_type is MLTaskType.REGRESSION
    assert config.prediction_moment is PredictionMoment.RESTAURANT_DEPARTURE
    assert config.target == "delivery_minutes"
    assert config.random_seed == 42
    assert len(config.features) == 1


def test_experiment_config_accepts_string_enums():
    config = make_config(
        task_type="forecasting",
        prediction_moment="restaurant_departure",
    )

    assert config.task_type is MLTaskType.FORECASTING
    assert config.prediction_moment is PredictionMoment.RESTAURANT_DEPARTURE


@pytest.mark.parametrize(
    "field_name",
    [
        "experiment_id",
        "name",
        "dataset_name",
        "dataset_fingerprint",
        "target",
        "algorithm",
    ],
)
def test_experiment_config_rejects_empty_required_fields(field_name):
    with pytest.raises(ValueError, match=field_name):
        make_config(**{field_name: "   "})


def test_experiment_config_rejects_invalid_task_type():
    with pytest.raises(ValueError, match="task_type"):
        make_config(task_type="clustering")


@pytest.mark.parametrize("seed", [-1, 1.5, True, None])
def test_experiment_config_rejects_invalid_random_seed(seed):
    with pytest.raises(ValueError, match="random_seed"):
        make_config(random_seed=seed)


def test_experiment_config_rejects_duplicate_feature_names():
    first = make_feature(name="distance_km")
    second = make_feature(
        name="distance_km",
        source="another_source.distance_km",
    )

    with pytest.raises(ValueError, match="duplicados"):
        make_config(features=(first, second))


def test_experiment_config_rejects_target_as_feature():
    target_feature = make_feature(
        name="delivery_minutes",
        source="orders.delivery_minutes",
    )

    with pytest.raises(ValueError, match="variável-alvo"):
        make_config(features=(target_feature,))


def test_experiment_config_converts_features_to_tuple():
    feature = make_feature()

    config = make_config(features=[feature])

    assert isinstance(config.features, tuple)
    assert config.features == (feature,)


def test_experiment_config_rejects_string_as_feature_collection():
    with pytest.raises(TypeError, match="features"):
        make_config(features="distance_km")


def test_experiment_config_rejects_invalid_feature_objects():
    with pytest.raises(TypeError, match="FeatureDefinition"):
        make_config(features=("distance_km",))


def test_experiment_config_rejects_future_feature():
    future_feature = make_feature(
        name="customer_rating",
        source="orders.customer_rating",
        available_at=PredictionMoment.DELIVERY_COMPLETED,
    )

    with pytest.raises(ValueError, match="vazamento temporal"):
        make_config(
            features=(future_feature,),
            prediction_moment=PredictionMoment.RESTAURANT_DEPARTURE,
        )


def test_experiment_config_can_explicitly_allow_retrospective_feature():
    retrospective_feature = make_feature(
        name="is_raining",
        source="orders.is_raining",
        available_at=PredictionMoment.DELIVERY_COMPLETED,
        availability_mode=FeatureAvailabilityMode.RETROSPECTIVE,
    )

    config = make_config(
        features=(retrospective_feature,),
        allow_retrospective_features=True,
    )

    assert config.allow_retrospective_features is True


def test_experiment_config_rejects_non_boolean_retrospective_flag():
    with pytest.raises(TypeError, match="booleano"):
        make_config(allow_retrospective_features=1)


def test_experiment_config_rejects_non_mapping_hyperparameters():
    with pytest.raises(TypeError, match="hyperparameters"):
        make_config(hyperparameters=["fit_intercept"])


def test_experiment_config_rejects_empty_hyperparameter_key():
    with pytest.raises(ValueError, match="chaves"):
        make_config(hyperparameters={" ": True})


def test_experiment_config_normalizes_hyperparameter_keys():
    config = make_config(
        hyperparameters={
            " max_depth ": 10,
        }
    )

    assert config.hyperparameters["max_depth"] == 10
    assert " max_depth " not in config.hyperparameters


def test_experiment_config_rejects_duplicate_normalized_hyperparameter_keys():
    with pytest.raises(ValueError, match="duplicadas"):
        make_config(
            hyperparameters={
                "max_depth": 8,
                " max_depth ": 10,
            }
        )


def test_experiment_config_rejects_invalid_nested_hyperparameter_key():
    with pytest.raises(ValueError, match="chave inválida"):
        make_config(
            hyperparameters={
                "model": {
                    " ": 10,
                }
            }
        )


def test_experiment_config_rejects_non_json_hyperparameter_values():
    with pytest.raises(TypeError, match="incompatível com JSON"):
        make_config(
            hyperparameters={
                "estimator": object(),
            }
        )


def test_experiment_config_rejects_non_finite_hyperparameter_values():
    with pytest.raises(ValueError, match="não finito"):
        make_config(
            hyperparameters={
                "learning_rate": float("nan"),
            }
        )


def test_experiment_config_deeply_freezes_hyperparameters_and_copies_original():
    original = {
        "nested": {
            "values": [1, 2],
        }
    }

    config = make_config(hyperparameters=original)

    original["nested"]["values"].append(3)

    assert isinstance(config.hyperparameters, MappingProxyType)
    assert isinstance(config.hyperparameters["nested"], MappingProxyType)
    assert isinstance(config.hyperparameters["nested"]["values"], tuple)

    assert config.hyperparameters["nested"]["values"] == (1, 2)

    with pytest.raises(TypeError):
        config.hyperparameters["new_parameter"] = 10

    with pytest.raises(TypeError):
        config.hyperparameters["nested"]["new_parameter"] = 10

    with pytest.raises(TypeError):
        config.hyperparameters["nested"]["values"][0] = 99

    with pytest.raises(AttributeError):
        config.hyperparameters["nested"]["values"].append(3)


def test_experiment_config_is_immutable():
    config = make_config()

    with pytest.raises(FrozenInstanceError):
        setattr(config, "name", "Modified experiment")


# ---------------------------------------------------------------------------
# MLExperimentResult
# ---------------------------------------------------------------------------


def test_experiment_result_is_created_successfully():
    result = make_result()

    assert result.experiment_id == "test-001"
    assert result.status is ExperimentStatus.COMPLETED
    assert result.metrics["mae"] == 2.28
    assert result.metrics["r2"] == 0.87


def test_experiment_result_accepts_string_status():
    result = make_result(status="failed")

    assert result.status is ExperimentStatus.FAILED


def test_experiment_result_converts_integer_metrics_to_float():
    result = make_result(
        metrics={
            "mae": 2,
            "rmse": 3.5,
        }
    )

    assert result.metrics == {
        "mae": 2.0,
        "rmse": 3.5,
    }
    assert isinstance(result.metrics["mae"], float)


def test_experiment_result_accepts_none_metric():
    result = make_result(
        metrics={
            "mae": 2.28,
            "optional_metric": None,
        }
    )

    assert result.metrics["optional_metric"] is None


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        "2.28",
        1 + 2j,
    ],
)
def test_experiment_result_rejects_non_numeric_metrics(value):
    with pytest.raises(TypeError, match="numérica"):
        make_result(metrics={"mae": value})


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_experiment_result_rejects_non_finite_metrics(value):
    with pytest.raises(ValueError, match="finita"):
        make_result(metrics={"mae": value})


@pytest.mark.parametrize(
    "metric_name",
    [
        "",
        "   ",
        None,
    ],
)
def test_experiment_result_rejects_invalid_metric_names(metric_name):
    with pytest.raises(ValueError, match="metric_name"):
        make_result(metrics={metric_name: 2.28})


def test_experiment_result_rejects_duplicate_metric_names_after_normalization():
    with pytest.raises(ValueError, match="duplicados"):
        make_result(
            metrics={
                "accuracy": 0.90,
                " accuracy ": 0.95,
            }
        )


def test_experiment_result_rejects_non_mapping_metrics():
    with pytest.raises(TypeError, match="metrics"):
        make_result(metrics=[("mae", 2.28)])


def test_experiment_result_rejects_invalid_status():
    with pytest.raises(ValueError, match="status"):
        make_result(status="unknown_status")


def test_experiment_result_normalizes_optional_text():
    result = make_result(
        artifact_path="  data/ml_models/test-001  ",
        error_message="  Falha controlada  ",
    )

    assert result.artifact_path == "data/ml_models/test-001"
    assert result.error_message == "Falha controlada"


def test_experiment_result_accepts_none_optional_text():
    result = make_result(
        artifact_path=None,
        error_message=None,
    )

    assert result.artifact_path is None
    assert result.error_message is None


def test_experiment_result_rejects_non_string_optional_text():
    with pytest.raises(TypeError, match="artifact_path"):
        make_result(artifact_path=123)


def test_experiment_result_metrics_are_immutable_and_detached_from_source():
    original_metrics = {
        "mae": 2.28,
        "r2": 0.87,
    }

    result = make_result(metrics=original_metrics)

    original_metrics["mae"] = 99.0

    assert isinstance(result.metrics, MappingProxyType)
    assert result.metrics["mae"] == 2.28

    with pytest.raises(TypeError):
        result.metrics["mae"] = 10.0


def test_experiment_result_is_immutable():
    result = make_result()

    with pytest.raises(FrozenInstanceError):
        setattr(result, "status", ExperimentStatus.FAILED)


def test_experiment_result_rejects_empty_experiment_id():
    with pytest.raises(ValueError, match="experiment_id"):
        make_result(experiment_id="  ")
