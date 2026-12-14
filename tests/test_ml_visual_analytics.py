"""Testes dos contratos imutáveis de Visual Analytics multidimensional."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

import pytest

from ai_analyst.ml.visual_analytics import (
    EvaluationSplit,
    ProjectionMethod,
    ProjectionPoint,
    VisualAnalyticsReport,
    VisualChannel,
    VisualEncoding,
    VisualFieldDefinition,
    VisualFieldRole,
    VisualObservation,
    VisualProjection,
    VisualValueType,
)

FINGERPRINT = "a" * 64

TIMESTAMP = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)

BASE_FIELDS = (
    VisualFieldDefinition(
        name="duration",
        value_type=VisualValueType.NUMERIC,
        role=VisualFieldRole.FEATURE,
        source="dataset.orders",
        description="Duração observada da entrega",
        unit="minutes",
    ),
    VisualFieldDefinition(
        name="predicted_duration",
        value_type=VisualValueType.NUMERIC,
        role=VisualFieldRole.PREDICTION,
        source="model.predictions",
        description="Duração prevista pelo modelo",
        unit="minutes",
    ),
    VisualFieldDefinition(
        name="residual",
        value_type=VisualValueType.NUMERIC,
        role=VisualFieldRole.RESIDUAL,
        source="evaluation",
        description="Diferença entre valor observado e previsto",
        unit="minutes",
    ),
    VisualFieldDefinition(
        name="city",
        value_type=VisualValueType.CATEGORICAL,
        role=VisualFieldRole.METADATA,
        source="dataset.orders",
    ),
    VisualFieldDefinition(
        name="is_raining",
        value_type=VisualValueType.BOOLEAN,
        role=VisualFieldRole.FEATURE,
        source="dataset.weather",
    ),
    VisualFieldDefinition(
        name="observed_at",
        value_type=VisualValueType.DATETIME,
        role=VisualFieldRole.METADATA,
        source="dataset.orders",
    ),
)

BASE_VALUES = {
    "duration": 35.0,
    "predicted_duration": 32.0,
    "residual": 3.0,
    "city": "São Paulo",
    "is_raining": True,
    "observed_at": "2026-12-08T12:00:00+00:00",
}


def make_field(
    name: str = "duration",
    value_type: VisualValueType = VisualValueType.NUMERIC,
    role: VisualFieldRole = VisualFieldRole.FEATURE,
    source: str = "dataset.orders",
) -> VisualFieldDefinition:
    """Cria uma definição de variável para os testes."""

    return VisualFieldDefinition(
        name=name,
        value_type=value_type,
        role=role,
        source=source,
    )


def make_observation(
    observation_id: str = "order-001",
    values: dict | None = None,
    split: EvaluationSplit = EvaluationSplit.HOLDOUT,
    timestamp: datetime | None = TIMESTAMP,
) -> VisualObservation:
    """Cria uma observação individual para os testes."""

    return VisualObservation(
        observation_id=observation_id,
        split=split,
        values=dict(BASE_VALUES if values is None else values),
        timestamp=timestamp,
    )


def make_projection(
    name: str = "pca-2d",
    method: ProjectionMethod = ProjectionMethod.PCA,
    points: tuple[ProjectionPoint, ...] | None = None,
    explained_variance_ratio: tuple[float, ...] | None = None,
) -> VisualProjection:
    """Cria uma projeção para os testes."""

    if points is None:
        points = (
            ProjectionPoint("order-001", (1.0, 2.0)),
            ProjectionPoint("order-002", (3.0, 4.0)),
        )

    return VisualProjection(
        name=name,
        method=method,
        points=points,
        explained_variance_ratio=explained_variance_ratio,
    )


def make_report(
    *,
    experiment_id: str = "experiment-001",
    dataset_name: str = "delivery",
    dataset_version: str = "v2",
    dataset_fingerprint: str = FINGERPRINT,
    fields: tuple[VisualFieldDefinition, ...] | None = None,
    observations: tuple[VisualObservation, ...] | None = None,
    projections: tuple[VisualProjection, ...] = (),
    encoding: VisualEncoding | None = None,
    metadata: dict | None = None,
) -> VisualAnalyticsReport:
    """Cria um relatório válido para os testes."""

    if fields is None:
        fields = BASE_FIELDS

    if observations is None:
        observations = (
            make_observation("order-001"),
            make_observation(
                "order-002",
                {
                    **BASE_VALUES,
                    "duration": 42.0,
                    "predicted_duration": 40.0,
                    "residual": 2.0,
                    "city": "Campinas",
                    "is_raining": False,
                },
            ),
        )

    return VisualAnalyticsReport(
        experiment_id=experiment_id,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        dataset_fingerprint=dataset_fingerprint,
        fields=fields,
        observations=observations,
        projections=projections,
        encoding=encoding,
        metadata={} if metadata is None else metadata,
    )


class TestVisualFieldDefinition:
    """Testes da definição semântica das variáveis."""

    def test_accepts_valid_field_definition(self):
        definition = make_field()

        assert definition.name == "duration"
        assert definition.value_type is VisualValueType.NUMERIC
        assert definition.role is VisualFieldRole.FEATURE
        assert definition.source == "dataset.orders"

    def test_normalizes_text_fields(self):
        definition = VisualFieldDefinition(
            name=" duration ",
            value_type="numeric",
            role="feature",
            source=" dataset.orders ",
            description=" Descrição da variável ",
            unit=" minutes ",
        )

        assert definition.name == "duration"
        assert definition.source == "dataset.orders"
        assert definition.description == "Descrição da variável"
        assert definition.unit == "minutes"

    def test_converts_string_enums(self):
        definition = VisualFieldDefinition(
            name="duration",
            value_type="numeric",
            role="feature",
            source="dataset.orders",
        )

        assert definition.value_type is VisualValueType.NUMERIC
        assert definition.role is VisualFieldRole.FEATURE

    def test_rejects_empty_name(self):
        with pytest.raises(ValueError, match="name"):
            make_field(name=" ")

    def test_rejects_empty_source(self):
        with pytest.raises(ValueError, match="source"):
            make_field(source=" ")

    def test_rejects_invalid_value_type(self):
        with pytest.raises(ValueError, match="value_type"):
            make_field(value_type="unsupported")

    def test_rejects_invalid_role(self):
        with pytest.raises(ValueError, match="role"):
            make_field(role="unsupported")

    def test_rejects_non_string_description(self):
        with pytest.raises(TypeError, match="description"):
            VisualFieldDefinition(
                name="duration",
                value_type=VisualValueType.NUMERIC,
                role=VisualFieldRole.FEATURE,
                source="dataset.orders",
                description=123,
            )

    def test_normalizes_empty_unit_to_none(self):
        definition = VisualFieldDefinition(
            name="duration",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.FEATURE,
            source="dataset.orders",
            unit=" ",
        )

        assert definition.unit is None

    def test_rejects_non_string_unit(self):
        with pytest.raises(TypeError, match="unit"):
            VisualFieldDefinition(
                name="duration",
                value_type=VisualValueType.NUMERIC,
                role=VisualFieldRole.FEATURE,
                source="dataset.orders",
                unit=123,
            )

    def test_field_definition_is_immutable(self):
        definition = make_field()

        with pytest.raises(FrozenInstanceError):
            definition.name = "other"


class TestVisualObservation:
    """Testes das observações individuais."""

    def test_accepts_valid_observation(self):
        observation = make_observation()

        assert observation.observation_id == "order-001"
        assert observation.split is EvaluationSplit.HOLDOUT
        assert observation.timestamp == TIMESTAMP
        assert observation.values["duration"] == 35.0

    def test_converts_string_split(self):
        observation = make_observation(split="validation")

        assert observation.split is EvaluationSplit.VALIDATION

    def test_normalizes_observation_identifier(self):
        observation = make_observation(observation_id=" order-001 ")

        assert observation.observation_id == "order-001"

    def test_rejects_empty_observation_identifier(self):
        with pytest.raises(ValueError, match="observation_id"):
            make_observation(observation_id=" ")

    def test_rejects_invalid_observation_identifier(self):
        with pytest.raises(ValueError, match="observation_id"):
            make_observation(observation_id="order/001")

    def test_rejects_invalid_split(self):
        with pytest.raises(ValueError, match="split"):
            make_observation(split="production")

    def test_rejects_non_mapping_values(self):
        with pytest.raises(TypeError, match="values"):
            VisualObservation(
                observation_id="order-001",
                split=EvaluationSplit.HOLDOUT,
                values=[1, 2, 3],
            )

    def test_rejects_naive_timestamp(self):
        with pytest.raises(ValueError, match="fuso horário"):
            make_observation(timestamp=datetime(2026, 12, 8, 12, 0))

    def test_rejects_non_datetime_timestamp(self):
        with pytest.raises(TypeError, match="timestamp"):
            VisualObservation(
                observation_id="order-001",
                split=EvaluationSplit.HOLDOUT,
                values=BASE_VALUES,
                timestamp="2026-12-08T12:00:00Z",
            )

    def test_rejects_nested_observation_values(self):
        with pytest.raises(TypeError, match="escalar"):
            VisualObservation(
                observation_id="order-001",
                split=EvaluationSplit.HOLDOUT,
                values={"nested": {"value": 10}},
            )

    def test_rejects_non_finite_observation_values(self):
        with pytest.raises(ValueError):
            VisualObservation(
                observation_id="order-001",
                split=EvaluationSplit.HOLDOUT,
                values={"duration": float("nan")},
            )

    def test_observation_values_are_immutable(self):
        observation = make_observation()

        with pytest.raises(TypeError):
            observation.values["duration"] = 99.0

    def test_observation_is_immutable(self):
        observation = make_observation()

        with pytest.raises(FrozenInstanceError):
            observation.observation_id = "order-002"


class TestProjectionPoint:
    """Testes dos pontos de projeção."""

    def test_accepts_two_dimensional_coordinates(self):
        point = ProjectionPoint(
            observation_id="order-001",
            coordinates=(1, 2),
        )

        assert point.coordinates == (1.0, 2.0)

    def test_accepts_three_dimensional_coordinates(self):
        point = ProjectionPoint(
            observation_id="order-001",
            coordinates=(1, 2, 3),
        )

        assert point.coordinates == (1.0, 2.0, 3.0)

    def test_rejects_one_dimensional_coordinates(self):
        with pytest.raises(ValueError, match="2 ou 3"):
            ProjectionPoint(
                observation_id="order-001",
                coordinates=(1,),
            )

    def test_rejects_four_dimensional_coordinates(self):
        with pytest.raises(ValueError, match="2 ou 3"):
            ProjectionPoint(
                observation_id="order-001",
                coordinates=(1, 2, 3, 4),
            )

    def test_rejects_string_coordinates(self):
        with pytest.raises(TypeError, match="sequência numérica"):
            ProjectionPoint(
                observation_id="order-001",
                coordinates="12",
            )

    def test_rejects_boolean_coordinates(self):
        with pytest.raises(TypeError, match="numérico"):
            ProjectionPoint(
                observation_id="order-001",
                coordinates=(1, True),
            )

    def test_rejects_non_finite_coordinates(self):
        with pytest.raises(ValueError, match="finito"):
            ProjectionPoint(
                observation_id="order-001",
                coordinates=(1, float("inf")),
            )

    def test_rejects_invalid_identifier(self):
        with pytest.raises(ValueError, match="observation_id"):
            ProjectionPoint(
                observation_id="invalid/id",
                coordinates=(1, 2),
            )


class TestVisualProjection:
    """Testes das projeções bidimensionais e tridimensionais."""

    def test_accepts_valid_pca_projection(self):
        projection = make_projection(
            explained_variance_ratio=(0.65, 0.25),
        )

        assert projection.name == "pca-2d"
        assert projection.method is ProjectionMethod.PCA
        assert projection.dimensions == 2
        assert projection.explained_variance_ratio == (0.65, 0.25)

    def test_accepts_three_dimensional_projection(self):
        projection = make_projection(
            points=(
                ProjectionPoint("order-001", (1, 2, 3)),
                ProjectionPoint("order-002", (4, 5, 6)),
            ),
        )

        assert projection.dimensions == 3

    def test_accepts_umap_without_explained_variance(self):
        projection = make_projection(
            method=ProjectionMethod.UMAP,
        )

        assert projection.method is ProjectionMethod.UMAP
        assert projection.explained_variance_ratio is None

    def test_accepts_tsne_without_explained_variance(self):
        projection = make_projection(
            method=ProjectionMethod.TSNE,
        )

        assert projection.method is ProjectionMethod.TSNE
        assert projection.explained_variance_ratio is None

    def test_rejects_empty_projection_name(self):
        with pytest.raises(ValueError, match="name"):
            make_projection(name=" ")

    def test_rejects_invalid_projection_method(self):
        with pytest.raises(ValueError, match="method"):
            make_projection(method="unsupported")

    def test_rejects_empty_points(self):
        with pytest.raises(ValueError, match="points"):
            make_projection(points=())

    def test_rejects_invalid_point_type(self):
        with pytest.raises(TypeError, match="ProjectionPoint"):
            make_projection(points=("invalid",))

    def test_rejects_duplicate_observation_ids(self):
        with pytest.raises(ValueError, match="duplicado"):
            make_projection(
                points=(
                    ProjectionPoint("order-001", (1, 2)),
                    ProjectionPoint("order-001", (3, 4)),
                )
            )

    def test_rejects_inconsistent_dimensions(self):
        with pytest.raises(ValueError, match="mesma quantidade"):
            make_projection(
                points=(
                    ProjectionPoint("order-001", (1, 2)),
                    ProjectionPoint("order-002", (3, 4, 5)),
                )
            )

    def test_rejects_explained_variance_for_umap(self):
        with pytest.raises(ValueError, match="só é permitido para PCA"):
            make_projection(
                method=ProjectionMethod.UMAP,
                explained_variance_ratio=(0.6, 0.3),
            )

    def test_rejects_wrong_explained_variance_length(self):
        with pytest.raises(ValueError, match="mesma quantidade"):
            make_projection(
                explained_variance_ratio=(0.8,),
            )

    def test_rejects_negative_explained_variance(self):
        with pytest.raises(ValueError, match="entre 0 e 1"):
            make_projection(
                explained_variance_ratio=(-0.1, 0.5),
            )

    def test_rejects_explained_variance_above_one(self):
        with pytest.raises(ValueError, match="entre 0 e 1"):
            make_projection(
                explained_variance_ratio=(1.1, 0.0),
            )

    def test_rejects_explained_variance_sum_above_one(self):
        with pytest.raises(ValueError, match="soma"):
            make_projection(
                explained_variance_ratio=(0.7, 0.5),
            )

    def test_projection_parameters_are_immutable(self):
        projection = VisualProjection(
            name="pca-2d",
            method=ProjectionMethod.PCA,
            points=(
                ProjectionPoint("order-001", (1, 2)),
                ProjectionPoint("order-002", (3, 4)),
            ),
            parameters={"n_components": 2, "random_state": 42},
        )

        assert projection.parameters["n_components"] == 2

        with pytest.raises(TypeError):
            projection.parameters["n_components"] = 3


class TestVisualEncoding:
    """Testes dos canais de codificação visual."""

    def test_accepts_valid_visual_channels(self):
        encoding = VisualEncoding(
            channels={
                VisualChannel.X: "duration",
                VisualChannel.Y: "predicted_duration",
                VisualChannel.COLOR: "city",
                VisualChannel.SIZE: "residual",
            },
        )

        assert encoding.field_names == (
            "duration",
            "predicted_duration",
            "city",
            "residual",
        )
        assert encoding.encoded_dimensions == 4

    def test_accepts_string_channel_keys(self):
        encoding = VisualEncoding(
            channels={
                "x": "duration",
                "color": "city",
            },
        )

        assert encoding.channels[VisualChannel.X] == "duration"
        assert encoding.channels[VisualChannel.COLOR] == "city"

    def test_accepts_coordinated_views(self):
        encoding = VisualEncoding(
            channels={
                VisualChannel.X: "duration",
                VisualChannel.Y: "predicted_duration",
            },
            coordinated_views=("residual", "city"),
        )

        assert encoding.field_names == (
            "duration",
            "predicted_duration",
            "residual",
            "city",
        )
        assert encoding.encoded_dimensions == 4

    def test_does_not_duplicate_field_names(self):
        encoding = VisualEncoding(
            channels={
                VisualChannel.X: "duration",
            },
            coordinated_views=("duration", "city"),
        )

        assert encoding.field_names == ("duration", "city")
        assert encoding.encoded_dimensions == 2

    def test_rejects_non_mapping_channels(self):
        with pytest.raises(TypeError, match="channels"):
            VisualEncoding(channels=[("x", "duration")])

    def test_rejects_unknown_channel(self):
        with pytest.raises(ValueError, match="channel"):
            VisualEncoding(channels={"invalid": "duration"})

    def test_rejects_empty_channel_field(self):
        with pytest.raises(ValueError, match="channels.x"):
            VisualEncoding(channels={VisualChannel.X: " "})

    def test_rejects_duplicate_coordinated_views(self):
        with pytest.raises(ValueError, match="duplicadas"):
            VisualEncoding(
                coordinated_views=("city", "city"),
            )

    def test_rejects_string_coordinated_views(self):
        with pytest.raises(TypeError, match="coordinated_views"):
            VisualEncoding(coordinated_views="city")

    def test_channels_are_immutable(self):
        encoding = VisualEncoding(
            channels={VisualChannel.X: "duration"},
        )

        with pytest.raises(TypeError):
            encoding.channels[VisualChannel.X] = "residual"


class TestVisualAnalyticsReport:
    """Testes de integridade e proveniência do relatório visual."""

    def test_accepts_valid_report(self):
        report = make_report()

        assert report.experiment_id == "experiment-001"
        assert report.dataset_name == "delivery"
        assert report.dataset_version == "v2"
        assert report.dataset_fingerprint == FINGERPRINT
        assert len(report.fields) == len(BASE_FIELDS)
        assert len(report.observations) == 2

    @pytest.mark.parametrize("version", ["v1", "v2"])
    def test_accepts_supported_dataset_versions(self, version):
        report = make_report(dataset_version=version)

        assert report.dataset_version == version

    def test_normalizes_fingerprint_to_lowercase(self):
        report = make_report(dataset_fingerprint="A" * 64)

        assert report.dataset_fingerprint == "a" * 64

    def test_rejects_unsupported_dataset_version(self):
        with pytest.raises(ValueError, match="dataset_version"):
            make_report(dataset_version="v3")

    def test_rejects_invalid_fingerprint(self):
        with pytest.raises(ValueError, match="SHA-256"):
            make_report(dataset_fingerprint="invalid")

    def test_rejects_empty_experiment_id(self):
        with pytest.raises(ValueError, match="experiment_id"):
            make_report(experiment_id=" ")

    def test_rejects_invalid_experiment_id(self):
        with pytest.raises(ValueError, match="experiment_id"):
            make_report(experiment_id="experiment/001")

    def test_rejects_empty_dataset_name(self):
        with pytest.raises(ValueError, match="dataset_name"):
            make_report(dataset_name=" ")

    def test_rejects_empty_fields(self):
        with pytest.raises(ValueError, match="fields"):
            make_report(fields=())

    def test_rejects_empty_observations(self):
        with pytest.raises(ValueError, match="observations"):
            make_report(observations=())

    def test_rejects_duplicate_field_names(self):
        field = make_field()

        with pytest.raises(ValueError, match="nomes duplicados"):
            make_report(fields=(field, field))

    def test_rejects_duplicate_observation_ids(self):
        first = make_observation("order-001")
        second = make_observation("order-001")

        with pytest.raises(ValueError, match="observation_id duplicado"):
            make_report(observations=(first, second))

    def test_rejects_unknown_observation_fields(self):
        observation = make_observation(
            values={
                **BASE_VALUES,
                "unknown_field": 10,
            },
        )

        with pytest.raises(ValueError, match="variáveis não declaradas"):
            make_report(observations=(observation,))

    @pytest.mark.parametrize(
        ("field_name", "invalid_value", "exception_type"),
        [
            ("duration", True, TypeError),
            ("duration", "35", TypeError),
            ("predicted_duration", False, TypeError),
            ("city", 123, TypeError),
            ("is_raining", "yes", TypeError),
            ("observed_at", "2026-12-08T12:00:00", ValueError),
            ("observed_at", "invalid-date", ValueError),
        ],
    )
    def test_rejects_values_incompatible_with_field_type(
        self,
        field_name,
        invalid_value,
        exception_type,
    ):
        values = {
            **BASE_VALUES,
            field_name: invalid_value,
        }
        observation = make_observation(values=values)

        with pytest.raises(exception_type):
            make_report(observations=(observation,))

    def test_accepts_timezone_aware_datetime_string(self):
        observation = make_observation(
            values={
                **BASE_VALUES,
                "observed_at": "2026-12-08T09:00:00-03:00",
            },
        )

        report = make_report(observations=(observation,))

        assert report.observations[0].values["observed_at"] == (
            "2026-12-08T09:00:00-03:00"
        )

    def test_rejects_invalid_field_definition_type(self):
        with pytest.raises(TypeError, match="VisualFieldDefinition"):
            make_report(fields=("duration",))

    def test_rejects_invalid_observation_type(self):
        with pytest.raises(TypeError, match="VisualObservation"):
            make_report(observations=("order-001",))

    def test_rejects_invalid_projection_type(self):
        with pytest.raises(TypeError, match="VisualProjection"):
            make_report(projections=("pca-2d",))

    def test_accepts_projection_referencing_existing_observations(self):
        projection = make_projection()

        report = make_report(
            projections=(projection,),
        )

        assert len(report.projections) == 1
        assert report.projections[0].name == "pca-2d"

    def test_rejects_projection_with_unknown_observation(self):
        projection = VisualProjection(
            name="pca-2d",
            method=ProjectionMethod.PCA,
            points=(ProjectionPoint("unknown-order", (1, 2)),),
        )

        with pytest.raises(ValueError, match="observações inexistentes"):
            make_report(projections=(projection,))

    def test_rejects_duplicate_projection_names(self):
        first = make_projection(name="projection")
        second = make_projection(name="projection")

        with pytest.raises(ValueError, match="nomes duplicados"):
            make_report(projections=(first, second))

    def test_accepts_encoding_referencing_declared_fields(self):
        encoding = VisualEncoding(
            channels={
                VisualChannel.X: "duration",
                VisualChannel.Y: "predicted_duration",
                VisualChannel.COLOR: "city",
            },
            coordinated_views=("residual",),
        )

        report = make_report(encoding=encoding)

        assert report.encoding is encoding
        assert report.encoding.encoded_dimensions == 4

    def test_rejects_encoding_with_unknown_fields(self):
        encoding = VisualEncoding(
            channels={
                VisualChannel.X: "unknown_field",
            },
        )

        with pytest.raises(ValueError, match="variáveis não declaradas"):
            make_report(encoding=encoding)

    def test_rejects_invalid_encoding_type(self):
        with pytest.raises(TypeError, match="VisualEncoding"):
            make_report(encoding="invalid")

    def test_metadata_is_deeply_immutable(self):
        report = make_report(
            metadata={
                "source": "test",
                "nested": {
                    "tags": ["visual", "analytics"],
                },
            },
        )

        assert report.metadata["source"] == "test"
        assert report.metadata["nested"]["tags"] == (
            "visual",
            "analytics",
        )

        with pytest.raises(TypeError):
            report.metadata["new_key"] = "value"

        with pytest.raises(TypeError):
            report.metadata["nested"]["new_key"] = "value"

    def test_rejects_non_mapping_metadata(self):
        with pytest.raises(TypeError, match="metadata"):
            make_report(metadata=["invalid"])

    def test_report_is_immutable(self):
        report = make_report()

        with pytest.raises(FrozenInstanceError):
            report.experiment_id = "experiment-002"

    def test_report_collections_are_tuples(self):
        report = make_report()

        assert isinstance(report.fields, tuple)
        assert isinstance(report.observations, tuple)
        assert isinstance(report.projections, tuple)

    def test_report_creation_timestamp_is_timezone_aware(self):
        report = make_report()

        assert report.created_at.tzinfo is not None
        assert report.created_at.utcoffset() is not None
