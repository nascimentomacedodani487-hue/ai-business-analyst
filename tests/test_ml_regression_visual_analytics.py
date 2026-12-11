"""Testes da integração entre regressão temporal e Visual Analytics."""

import pandas as pd
import pytest

from ai_analyst.ml.regression_runner import (
    RegressionPrediction,
    _build_visual_analytics_report,
)
from ai_analyst.ml.report_artifacts import ReportArtifactStore
from ai_analyst.ml.schemas import (
    FeatureAvailabilityMode,
    FeatureDefinition,
    PredictionMoment,
)
from ai_analyst.ml.visual_analytics import (
    EvaluationSplit,
    VisualAnalyticsReport,
    VisualChannel,
    VisualFieldRole,
    VisualValueType,
)

FINGERPRINT = "b" * 64


@pytest.fixture
def predictions() -> tuple[RegressionPrediction, ...]:
    """Cria previsões individuais representativas de um holdout."""

    return (
        RegressionPrediction(
            order_id=1001,
            order_timestamp="2025-11-06T08:30:00",
            city="São Paulo",
            vehicle="bike",
            is_raining=False,
            observed_minutes=35.0,
            predicted_minutes=32.0,
            lower_bound_minutes=28.0,
            upper_bound_minutes=36.0,
        ),
        RegressionPrediction(
            order_id=1002,
            order_timestamp="2025-11-07T09:15:00",
            city="Campinas",
            vehicle="motorcycle",
            is_raining=True,
            observed_minutes=42.0,
            predicted_minutes=40.0,
            lower_bound_minutes=34.0,
            upper_bound_minutes=46.0,
        ),
        RegressionPrediction(
            order_id=1003,
            order_timestamp="2025-11-08T10:45:00",
            city="São Paulo",
            vehicle="car",
            is_raining=False,
            observed_minutes=50.0,
            predicted_minutes=47.0,
            lower_bound_minutes=42.0,
            upper_bound_minutes=52.0,
        ),
    )


@pytest.fixture
def holdout_features() -> pd.DataFrame:
    """Matriz HOLDOUT deliberadamente fora da ordem das previsões."""

    return pd.DataFrame(
        {
            "items_total": [5, 2, 3],
            "city": ["São Paulo", "São Paulo", "Campinas"],
            "is_weekend": [False, True, False],
            "delivery_fee": pd.array(
                [4.0, pd.NA, 2.5],
                dtype="Float64",
            ),
        },
        index=pd.Index(
            [1003, 1001, 1002],
            name="order_id",
        ),
    )


@pytest.fixture
def feature_definitions() -> tuple[FeatureDefinition, ...]:
    """Define as features e sua disponibilidade temporal no catálogo."""

    return (
        FeatureDefinition(
            name="items_total",
            source="dataset.orders.items_total",
            available_at=PredictionMoment.RESTAURANT_DEPARTURE,
            availability_mode=FeatureAvailabilityMode.OPERATIONAL,
            description="Quantidade total de itens do pedido.",
        ),
        FeatureDefinition(
            name="city",
            source="dataset.orders.city",
            available_at=PredictionMoment.RESTAURANT_DEPARTURE,
            availability_mode=FeatureAvailabilityMode.OPERATIONAL,
            description="Cidade associada ao pedido.",
        ),
        FeatureDefinition(
            name="is_weekend",
            source="dataset.orders.is_weekend",
            available_at=PredictionMoment.RESTAURANT_DEPARTURE,
            availability_mode=FeatureAvailabilityMode.OPERATIONAL,
            description="Indica se o pedido ocorreu durante o fim de semana.",
        ),
        FeatureDefinition(
            name="delivery_fee",
            source="dataset.orders.delivery_fee",
            available_at=PredictionMoment.RESTAURANT_DEPARTURE,
            availability_mode=FeatureAvailabilityMode.OPERATIONAL,
            description="Taxa de entrega registrada no pedido.",
        ),
    )


@pytest.fixture
def visual_report(
    predictions: tuple[RegressionPrediction, ...],
) -> VisualAnalyticsReport:
    """Constrói o relatório visual com proveniência válida."""

    return _build_visual_analytics_report(
        experiment_id="experiment-visual-001",
        dataset_name="delivery",
        dataset_version="v2",
        dataset_fingerprint=FINGERPRINT,
        predictions=predictions,
    )


@pytest.fixture
def visual_report_with_features(
    predictions: tuple[RegressionPrediction, ...],
    holdout_features: pd.DataFrame,
    feature_definitions: tuple[FeatureDefinition, ...],
) -> VisualAnalyticsReport:
    """Constrói o relatório com as features efetivamente usadas no HOLDOUT."""

    return _build_visual_analytics_report(
        experiment_id="experiment-visual-features-001",
        dataset_name="delivery",
        dataset_version="v2",
        dataset_fingerprint=FINGERPRINT,
        predictions=predictions,
        holdout_features=holdout_features,
        feature_definitions=feature_definitions,
    )


class TestRegressionVisualAnalyticsConstruction:
    """Testes de construção e integridade do relatório visual."""

    def test_returns_visual_analytics_report(self, visual_report):
        assert isinstance(visual_report, VisualAnalyticsReport)

    def test_preserves_experiment_and_dataset_provenance(self, visual_report):
        assert visual_report.experiment_id == "experiment-visual-001"
        assert visual_report.dataset_name == "delivery"
        assert visual_report.dataset_version == "v2"
        assert visual_report.dataset_fingerprint == FINGERPRINT

    def test_creates_one_observation_per_holdout_prediction(
        self,
        visual_report,
        predictions,
    ):
        assert len(visual_report.observations) == len(predictions)

    def test_all_observations_are_from_holdout(self, visual_report):
        assert all(
            observation.split is EvaluationSplit.HOLDOUT
            for observation in visual_report.observations
        )

    def test_preserves_original_order_ids(self, visual_report):
        order_ids = [
            observation.values["order_id"] for observation in visual_report.observations
        ]

        assert order_ids == ["1001", "1002", "1003"]

    def test_preserves_valid_order_ids_as_observation_ids(self, visual_report):
        observation_ids = [
            observation.observation_id for observation in visual_report.observations
        ]

        assert observation_ids == ["1001", "1002", "1003"]

    def test_preserves_observation_order(self, visual_report):
        observation_ids = [
            observation.observation_id for observation in visual_report.observations
        ]

        assert observation_ids == ["1001", "1002", "1003"]

    def test_preserves_observed_and_predicted_values(self, visual_report):
        first = visual_report.observations[0]

        assert first.values["observed_minutes"] == 35.0
        assert first.values["predicted_minutes"] == 32.0

    def test_calculates_residual_as_observed_minus_predicted(self, visual_report):
        residuals = [
            observation.values["residual_minutes"]
            for observation in visual_report.observations
        ]

        assert residuals == [3.0, 2.0, 3.0]

    def test_calculates_absolute_error(self, visual_report):
        absolute_errors = [
            observation.values["absolute_error_minutes"]
            for observation in visual_report.observations
        ]

        assert absolute_errors == [3.0, 2.0, 3.0]

    def test_preserves_prediction_interval_bounds(self, visual_report):
        first = visual_report.observations[0]

        assert first.values["lower_bound_minutes"] == 28.0
        assert first.values["upper_bound_minutes"] == 36.0

    def test_preserves_city_vehicle_and_realized_rain(self, visual_report):
        first = visual_report.observations[0]
        second = visual_report.observations[1]

        assert first.values["city"] == "São Paulo"
        assert first.values["vehicle"] == "bike"
        assert first.values["is_raining"] is False

        assert second.values["city"] == "Campinas"
        assert second.values["vehicle"] == "motorcycle"
        assert second.values["is_raining"] is True

    def test_preserves_original_timezone_naive_timestamp(self, visual_report):
        first = visual_report.observations[0]

        assert first.values["order_timestamp"] == "2025-11-06T08:30:00"
        assert "+" not in first.values["order_timestamp"]
        assert "Z" not in first.values["order_timestamp"]

    def test_does_not_assign_an_artificial_observation_timezone(self, visual_report):
        assert all(
            observation.timestamp is None for observation in visual_report.observations
        )

    def test_declares_timestamp_as_categorical(self, visual_report):
        fields = {field.name: field for field in visual_report.fields}

        assert fields["order_timestamp"].value_type is VisualValueType.CATEGORICAL
        assert fields["order_timestamp"].role is VisualFieldRole.METADATA

    def test_declares_order_id_as_identifier(self, visual_report):
        fields = {field.name: field for field in visual_report.fields}

        assert fields["order_id"].value_type is VisualValueType.CATEGORICAL
        assert fields["order_id"].role is VisualFieldRole.IDENTIFIER

    def test_declares_residual_as_numeric_residual(self, visual_report):
        fields = {field.name: field for field in visual_report.fields}

        assert fields["residual_minutes"].value_type is VisualValueType.NUMERIC
        assert fields["residual_minutes"].role is VisualFieldRole.RESIDUAL

    def test_declares_observed_value_as_target(self, visual_report):
        fields = {field.name: field for field in visual_report.fields}

        assert fields["observed_minutes"].role is VisualFieldRole.TARGET

    def test_declares_prediction_as_prediction_role(self, visual_report):
        fields = {field.name: field for field in visual_report.fields}

        assert fields["predicted_minutes"].role is VisualFieldRole.PREDICTION

    def test_preserves_units_in_minutes(self, visual_report):
        fields = {field.name: field for field in visual_report.fields}

        for field_name in (
            "observed_minutes",
            "predicted_minutes",
            "residual_minutes",
            "absolute_error_minutes",
            "lower_bound_minutes",
            "upper_bound_minutes",
        ):
            assert fields[field_name].unit == "minutes"


class TestRegressionVisualAnalyticsFeatureIntegration:
    """Testes de preservação das features individuais do HOLDOUT."""

    def test_includes_all_model_input_features(
        self,
        visual_report_with_features,
        feature_definitions,
    ):
        declared_fields = {field.name for field in visual_report_with_features.fields}

        assert {definition.name for definition in feature_definitions}.issubset(
            declared_fields
        )

    def test_preserves_feature_values_aligned_by_order_id(
        self,
        visual_report_with_features,
    ):
        observations = {
            observation.values["order_id"]: observation
            for observation in visual_report_with_features.observations
        }

        # A matriz de entrada foi fornecida na ordem 1003, 1001, 1002.
        # O relatório deve seguir a ordem das previsões: 1001, 1002, 1003.
        assert observations["1001"].values["items_total"] == 2
        assert observations["1002"].values["items_total"] == 3
        assert observations["1003"].values["items_total"] == 5

    def test_preserves_categorical_feature_values(
        self,
        visual_report_with_features,
    ):
        observations = {
            observation.values["order_id"]: observation
            for observation in visual_report_with_features.observations
        }

        assert observations["1001"].values["city"] == "São Paulo"
        assert observations["1002"].values["city"] == "Campinas"
        assert observations["1003"].values["city"] == "São Paulo"

    def test_preserves_boolean_feature_values(
        self,
        visual_report_with_features,
    ):
        observations = {
            observation.values["order_id"]: observation
            for observation in visual_report_with_features.observations
        }

        assert observations["1001"].values["is_weekend"] is True
        assert observations["1002"].values["is_weekend"] is False
        assert observations["1003"].values["is_weekend"] is False

    def test_preserves_missing_numeric_feature_as_none(
        self,
        visual_report_with_features,
    ):
        observations = {
            observation.values["order_id"]: observation
            for observation in visual_report_with_features.observations
        }

        assert observations["1001"].values["delivery_fee"] is None
        assert observations["1002"].values["delivery_fee"] == 2.5
        assert observations["1003"].values["delivery_fee"] == 4.0

    def test_infers_numeric_feature_type(self, visual_report_with_features):
        fields = {field.name: field for field in visual_report_with_features.fields}

        assert fields["items_total"].value_type is VisualValueType.NUMERIC
        assert fields["delivery_fee"].value_type is VisualValueType.NUMERIC

    def test_infers_categorical_feature_type(self, visual_report_with_features):
        fields = {field.name: field for field in visual_report_with_features.fields}

        assert fields["city"].value_type is VisualValueType.CATEGORICAL

    def test_infers_boolean_feature_type(self, visual_report_with_features):
        fields = {field.name: field for field in visual_report_with_features.fields}

        assert fields["is_weekend"].value_type is VisualValueType.BOOLEAN

    def test_declares_model_input_features_with_feature_role(
        self,
        visual_report_with_features,
    ):
        fields = {field.name: field for field in visual_report_with_features.fields}

        for field_name in (
            "items_total",
            "city",
            "is_weekend",
            "delivery_fee",
        ):
            assert fields[field_name].role is VisualFieldRole.FEATURE

    def test_preserves_temporal_feature_provenance(
        self,
        visual_report_with_features,
        feature_definitions,
    ):
        fields = {field.name: field for field in visual_report_with_features.fields}
        definitions = {
            definition.name: definition for definition in feature_definitions
        }

        for feature_name, definition in definitions.items():
            assert fields[feature_name].available_at is definition.available_at
            assert (
                fields[feature_name].availability_mode is definition.availability_mode
            )
            assert fields[feature_name].source == definition.source
            assert fields[feature_name].description == definition.description

    def test_does_not_duplicate_metadata_field_when_it_is_a_model_feature(
        self,
        visual_report_with_features,
    ):
        field_names = [field.name for field in visual_report_with_features.fields]

        assert field_names.count("city") == 1

        city_field = next(
            field
            for field in visual_report_with_features.fields
            if field.name == "city"
        )

        assert city_field.role is VisualFieldRole.FEATURE

    def test_preserves_existing_visual_encoding_for_overlapping_feature(
        self,
        visual_report_with_features,
    ):
        assert (
            visual_report_with_features.encoding.channels[VisualChannel.COLOR] == "city"
        )

    def test_keeps_original_prediction_order_when_features_are_reordered(
        self,
        visual_report_with_features,
    ):
        order_ids = [
            observation.values["order_id"]
            for observation in visual_report_with_features.observations
        ]

        assert order_ids == ["1001", "1002", "1003"]

    def test_rejects_feature_matrix_missing_holdout_order_id(
        self,
        predictions,
        holdout_features,
        feature_definitions,
    ):
        incomplete_features = holdout_features.drop(index=1003)

        with pytest.raises(ValueError, match="order_id"):
            _build_visual_analytics_report(
                experiment_id="experiment-missing-feature-id",
                dataset_name="delivery",
                dataset_version="v2",
                dataset_fingerprint=FINGERPRINT,
                predictions=predictions,
                holdout_features=incomplete_features,
                feature_definitions=feature_definitions,
            )

    def test_rejects_duplicate_order_ids_in_feature_matrix(
        self,
        predictions,
        holdout_features,
        feature_definitions,
    ):
        duplicated_features = pd.concat([holdout_features, holdout_features.iloc[[0]]])

        with pytest.raises(ValueError, match="order_id"):
            _build_visual_analytics_report(
                experiment_id="experiment-duplicate-feature-id",
                dataset_name="delivery",
                dataset_version="v2",
                dataset_fingerprint=FINGERPRINT,
                predictions=predictions,
                holdout_features=duplicated_features,
                feature_definitions=feature_definitions,
            )

    def test_rejects_feature_definitions_without_matching_columns(
        self,
        predictions,
        holdout_features,
        feature_definitions,
    ):
        with pytest.raises(ValueError, match="feature"):
            _build_visual_analytics_report(
                experiment_id="experiment-feature-definition-mismatch",
                dataset_name="delivery",
                dataset_version="v2",
                dataset_fingerprint=FINGERPRINT,
                predictions=predictions,
                holdout_features=holdout_features,
                feature_definitions=feature_definitions[:-1],
            )

    def test_rejects_feature_matrix_without_temporal_definitions(
        self,
        predictions,
        holdout_features,
    ):
        with pytest.raises(ValueError, match="feature"):
            _build_visual_analytics_report(
                experiment_id="experiment-missing-feature-definitions",
                dataset_name="delivery",
                dataset_version="v2",
                dataset_fingerprint=FINGERPRINT,
                predictions=predictions,
                holdout_features=holdout_features,
                feature_definitions=(),
            )


class TestRegressionVisualAnalyticsEncoding:
    """Testes dos canais multidimensionais utilizados na regressão."""

    def test_maps_x_to_observed_duration(self, visual_report):
        assert visual_report.encoding.channels[VisualChannel.X] == "observed_minutes"

    def test_maps_y_to_predicted_duration(self, visual_report):
        assert visual_report.encoding.channels[VisualChannel.Y] == "predicted_minutes"

    def test_maps_color_to_city(self, visual_report):
        assert visual_report.encoding.channels[VisualChannel.COLOR] == "city"

    def test_maps_size_to_absolute_error(self, visual_report):
        assert (
            visual_report.encoding.channels[VisualChannel.SIZE]
            == "absolute_error_minutes"
        )

    def test_maps_shape_to_vehicle(self, visual_report):
        assert visual_report.encoding.channels[VisualChannel.SHAPE] == "vehicle"

    def test_maps_time_to_order_timestamp(self, visual_report):
        assert visual_report.encoding.channels[VisualChannel.TIME] == "order_timestamp"

    def test_preserves_coordinated_views(self, visual_report):
        assert visual_report.encoding.coordinated_views == (
            "residual_minutes",
            "is_raining",
            "lower_bound_minutes",
            "upper_bound_minutes",
        )

    def test_counts_distinct_encoded_dimensions(self, visual_report):
        assert visual_report.encoding.encoded_dimensions == 10

    def test_references_only_declared_fields(self, visual_report):
        declared_fields = {field.name for field in visual_report.fields}

        assert set(visual_report.encoding.field_names).issubset(declared_fields)


class TestRegressionVisualAnalyticsMethodology:
    """Testes das limitações e decisões metodológicas do relatório."""

    def test_does_not_fabricate_spatial_projections(self, visual_report):
        assert visual_report.projections == ()

    def test_records_projection_as_not_generated(self, visual_report):
        assert visual_report.metadata["projection_status"] == "not_generated"

    def test_documents_projection_limitation(self, visual_report):
        note = visual_report.metadata["projection_note"]

        assert "PCA" in note
        assert "UMAP" in note
        assert "t-SNE" in note

    def test_records_holdout_analysis_scope(self, visual_report):
        assert (
            visual_report.metadata["analysis_scope"] == "holdout_individual_predictions"
        )
        assert (
            visual_report.metadata["evaluation_split"] == EvaluationSplit.HOLDOUT.value
        )

    def test_records_residual_convention(self, visual_report):
        assert (
            visual_report.metadata["residual_definition"]
            == "observed_minutes_minus_predicted_minutes"
        )

    def test_documents_timezone_naive_temporal_reference(self, visual_report):
        assert visual_report.metadata["temporal_reference_has_timezone"] is False
        assert (
            visual_report.metadata["temporal_reference"]
            == "order_ts_timezone_naive_partitioning_proxy"
        )

    def test_documents_retrospective_rain_semantics(self, visual_report):
        assert (
            visual_report.metadata["is_raining_semantics"]
            == "realized_weather_retrospective"
        )

    def test_documents_validation_interval_calibration(self, visual_report):
        assert (
            visual_report.metadata["interval_calibration"]
            == "pooled_temporal_validation_absolute_error_quantile"
        )

    def test_documents_nonnegative_interval_policy(self, visual_report):
        assert visual_report.metadata["interval_lower_bound_policy"] == "clip_at_zero"

    def test_does_not_include_validation_observations(self, visual_report):
        assert all(
            observation.split is EvaluationSplit.HOLDOUT
            for observation in visual_report.observations
        )


class TestRegressionVisualAnalyticsEdgeCases:
    """Testes de entradas inválidas e identificadores externos."""

    def test_rejects_empty_predictions(self):
        with pytest.raises(ValueError, match="pelo menos uma"):
            _build_visual_analytics_report(
                experiment_id="experiment-empty",
                dataset_name="delivery",
                dataset_version="v2",
                dataset_fingerprint=FINGERPRINT,
                predictions=(),
            )

    def test_preserves_original_id_when_it_needs_internal_normalization(self):
        prediction = RegressionPrediction(
            order_id="order/with/unsupported/chars",
            order_timestamp="2025-11-06T08:30:00",
            city="São Paulo",
            vehicle="bike",
            is_raining=False,
            observed_minutes=35.0,
            predicted_minutes=32.0,
            lower_bound_minutes=28.0,
            upper_bound_minutes=36.0,
        )

        report = _build_visual_analytics_report(
            experiment_id="experiment-normalized-id",
            dataset_name="delivery",
            dataset_version="v2",
            dataset_fingerprint=FINGERPRINT,
            predictions=(prediction,),
        )

        observation = report.observations[0]

        assert observation.observation_id == "observation-00000001"
        assert observation.values["order_id"] == "order/with/unsupported/chars"

    def test_rejects_non_finite_prediction_values(self):
        prediction = RegressionPrediction(
            order_id=1001,
            order_timestamp="2025-11-06T08:30:00",
            city="São Paulo",
            vehicle="bike",
            is_raining=False,
            observed_minutes=float("nan"),
            predicted_minutes=32.0,
            lower_bound_minutes=28.0,
            upper_bound_minutes=36.0,
        )

        with pytest.raises(ValueError, match="finito"):
            _build_visual_analytics_report(
                experiment_id="experiment-non-finite",
                dataset_name="delivery",
                dataset_version="v2",
                dataset_fingerprint=FINGERPRINT,
                predictions=(prediction,),
            )


class TestRegressionVisualAnalyticsPersistence:
    """Testes de integração entre o runner e o repositório JSON."""

    def test_persists_and_reconstructs_generated_visual_report(
        self,
        tmp_path,
        visual_report,
    ):
        store = ReportArtifactStore(root=tmp_path / "reports")

        metadata = store.save_visual_analytics_report(
            visual_report,
            report_id=visual_report.experiment_id,
        )

        loaded = store.load_visual_analytics_report(metadata.report_id)

        assert loaded == visual_report
        assert loaded.experiment_id == visual_report.experiment_id
        assert len(loaded.observations) == 3
        assert loaded.encoding.channels[VisualChannel.X] == "observed_minutes"

    def test_persists_and_reconstructs_feature_values(
        self,
        tmp_path,
        visual_report_with_features,
    ):
        store = ReportArtifactStore(root=tmp_path / "reports")

        metadata = store.save_visual_analytics_report(
            visual_report_with_features,
            report_id=visual_report_with_features.experiment_id,
        )

        loaded = store.load_visual_analytics_report(metadata.report_id)

        observations = {
            observation.values["order_id"]: observation
            for observation in loaded.observations
        }

        assert observations["1001"].values["items_total"] == 2
        assert observations["1001"].values["delivery_fee"] is None
        assert observations["1002"].values["delivery_fee"] == 2.5

        fields = {field.name: field for field in loaded.fields}

        assert fields["items_total"].role is VisualFieldRole.FEATURE
        assert (
            fields["items_total"].available_at is PredictionMoment.RESTAURANT_DEPARTURE
        )
        assert (
            fields["items_total"].availability_mode
            is FeatureAvailabilityMode.OPERATIONAL
        )

    def test_persisted_report_passes_sha256_verification(
        self,
        tmp_path,
        visual_report,
    ):
        store = ReportArtifactStore(root=tmp_path / "reports")

        metadata = store.save_visual_analytics_report(
            visual_report,
            report_id=visual_report.experiment_id,
        )

        verified = store.verify("visual_analytics", metadata.report_id)

        assert verified == metadata

    def test_persisted_report_can_be_rolled_back(
        self,
        tmp_path,
        visual_report,
    ):
        store = ReportArtifactStore(root=tmp_path / "reports")

        metadata = store.save_visual_analytics_report(
            visual_report,
            report_id=visual_report.experiment_id,
        )

        report_directory = store.root / "visual_analytics" / visual_report.experiment_id

        assert report_directory.is_dir()

        store.rollback_report(metadata)

        assert not report_directory.exists()
