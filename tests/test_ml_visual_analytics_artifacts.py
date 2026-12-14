"""Testes de persistência de relatórios de Visual Analytics."""

import hashlib
import json
from datetime import datetime, timezone

import pytest

from ai_analyst.ml.report_artifacts import (
    METADATA_FILENAME,
    REPORT_FILENAME,
    ReportArtifactAlreadyExistsError,
    ReportArtifactIntegrityError,
    ReportArtifactNotFoundError,
    ReportArtifactStore,
)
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

CREATED_AT = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def visual_report() -> VisualAnalyticsReport:
    """Cria um relatório completo e válido de Visual Analytics."""

    fields = (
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
            name="observed_at",
            value_type=VisualValueType.DATETIME,
            role=VisualFieldRole.METADATA,
            source="dataset.orders",
        ),
    )

    observations = (
        VisualObservation(
            observation_id="order-001",
            split=EvaluationSplit.HOLDOUT,
            values={
                "duration": 35.0,
                "predicted_duration": 32.0,
                "residual": 3.0,
                "city": "São Paulo",
                "observed_at": "2026-12-08T12:00:00+00:00",
            },
            timestamp=CREATED_AT,
        ),
        VisualObservation(
            observation_id="order-002",
            split=EvaluationSplit.HOLDOUT,
            values={
                "duration": 42.0,
                "predicted_duration": 40.0,
                "residual": 2.0,
                "city": "Campinas",
                "observed_at": "2026-12-08T12:15:00+00:00",
            },
            timestamp=datetime(2026, 12, 8, 12, 15, tzinfo=timezone.utc),
        ),
    )

    projection = VisualProjection(
        name="pca-2d",
        method=ProjectionMethod.PCA,
        points=(
            ProjectionPoint("order-001", (1.0, 2.0)),
            ProjectionPoint("order-002", (3.0, 4.0)),
        ),
        parameters={
            "n_components": 2,
            "random_state": 42,
        },
        explained_variance_ratio=(0.70, 0.20),
    )

    encoding = VisualEncoding(
        channels={
            VisualChannel.X: "duration",
            VisualChannel.Y: "predicted_duration",
            VisualChannel.COLOR: "city",
        },
        coordinated_views=("residual",),
    )

    return VisualAnalyticsReport(
        experiment_id="experiment-001",
        dataset_name="delivery",
        dataset_version="v2",
        dataset_fingerprint=FINGERPRINT,
        fields=fields,
        observations=observations,
        projections=(projection,),
        encoding=encoding,
        created_at=CREATED_AT,
        metadata={
            "source": "test",
            "tags": ["visual", "analytics"],
            "configuration": {
                "seed": 42,
                "method": "pca",
            },
        },
    )


@pytest.fixture
def report_store(tmp_path):
    """Cria um armazenamento isolado para cada teste."""

    return ReportArtifactStore(root=tmp_path / "reports")


def _rewrite_report_with_consistent_metadata(
    report_store: ReportArtifactStore,
    report_id: str,
    payload: dict,
) -> tuple[object, bytes]:
    """Reescreve um artefato e mantém seu SHA-256 e tamanho consistentes."""

    report_directory = report_store.root / "visual_analytics" / report_id
    report_path = report_directory / REPORT_FILENAME
    metadata_path = report_directory / METADATA_FILENAME

    report_bytes = (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")

    report_path.write_bytes(report_bytes)

    metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata_payload["report_sha256"] = hashlib.sha256(report_bytes).hexdigest()
    metadata_payload["report_size_bytes"] = len(report_bytes)

    metadata_path.write_text(
        json.dumps(
            metadata_payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return report_path, report_bytes


class TestVisualAnalyticsReportPersistence:
    """Testes de salvamento e metadados do relatório visual."""

    def test_saves_visual_analytics_report(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-report-001",
        )

        report_directory = report_store.root / "visual_analytics" / "visual-report-001"

        assert report_directory.is_dir()
        assert (report_directory / REPORT_FILENAME).is_file()
        assert (report_directory / METADATA_FILENAME).is_file()

        assert metadata.report_type == "visual_analytics"
        assert metadata.report_id == "visual-report-001"
        assert metadata.report_class == "VisualAnalyticsReport"
        assert metadata.dataset_version == "v2"
        assert metadata.dataset_fingerprint == FINGERPRINT

    def test_generates_report_id_when_not_provided(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(visual_report)

        assert metadata.report_id
        assert (report_store.root / "visual_analytics" / metadata.report_id).is_dir()

    def test_returns_valid_sha256_metadata(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-report-002",
        )

        assert len(metadata.report_sha256) == 64
        assert all(
            character in "0123456789abcdef" for character in metadata.report_sha256
        )
        assert metadata.report_size_bytes > 0

    def test_persists_runtime_environment(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-report-003",
        )

        assert metadata.environment["python"]
        assert metadata.environment["numpy"]

    def test_preserves_metadata_schema_version(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-report-004",
        )

        assert metadata.schema_version == 1

    def test_rejects_duplicate_report_id(
        self,
        report_store,
        visual_report,
    ):
        report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-report-005",
        )

        with pytest.raises(ReportArtifactAlreadyExistsError):
            report_store.save_visual_analytics_report(
                visual_report,
                report_id="visual-report-005",
            )

    def test_rejects_invalid_report_id(
        self,
        report_store,
        visual_report,
    ):
        with pytest.raises(ValueError, match="report_id"):
            report_store.save_visual_analytics_report(
                visual_report,
                report_id="../invalid",
            )

    def test_rejects_wrong_report_contract(self, report_store):
        with pytest.raises(TypeError, match="VisualAnalyticsReport"):
            report_store.save_visual_analytics_report(
                {"experiment_id": "invalid"},
                report_id="visual-report-006",
            )


class TestVisualAnalyticsReportLoading:
    """Testes de reconstrução e recuperação dos relatórios visuais."""

    def test_loads_visual_analytics_report(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-001",
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        assert isinstance(loaded, VisualAnalyticsReport)
        assert loaded == visual_report

    def test_preserves_field_definitions(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-002",
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        assert loaded.fields == visual_report.fields
        assert loaded.fields[0].name == "duration"
        assert loaded.fields[0].value_type is VisualValueType.NUMERIC
        assert loaded.fields[0].role is VisualFieldRole.FEATURE

    def test_preserves_observation_types_and_values(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-003",
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        observation = loaded.observations[0]

        assert isinstance(observation, VisualObservation)
        assert observation.observation_id == "order-001"
        assert observation.split is EvaluationSplit.HOLDOUT
        assert observation.values["duration"] == 35.0
        assert observation.values["city"] == "São Paulo"
        assert observation.timestamp == CREATED_AT

    def test_preserves_projection_contract(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-004",
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        projection = loaded.projections[0]

        assert isinstance(projection, VisualProjection)
        assert projection.name == "pca-2d"
        assert projection.method is ProjectionMethod.PCA
        assert projection.dimensions == 2
        assert projection.explained_variance_ratio == (0.70, 0.20)

        assert projection.points == (
            ProjectionPoint("order-001", (1.0, 2.0)),
            ProjectionPoint("order-002", (3.0, 4.0)),
        )

    def test_preserves_projection_parameters(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-005",
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        parameters = loaded.projections[0].parameters

        assert parameters["n_components"] == 2
        assert parameters["random_state"] == 42

    def test_preserves_visual_encoding_enum_keys(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-006",
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        assert loaded.encoding is not None
        assert loaded.encoding.channels[VisualChannel.X] == "duration"
        assert loaded.encoding.channels[VisualChannel.Y] == "predicted_duration"
        assert loaded.encoding.channels[VisualChannel.COLOR] == "city"
        assert loaded.encoding.coordinated_views == ("residual",)
        assert loaded.encoding.encoded_dimensions == 4

    def test_preserves_nested_metadata(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-007",
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        assert loaded.metadata["source"] == "test"
        assert loaded.metadata["tags"] == ("visual", "analytics")
        assert loaded.metadata["configuration"]["seed"] == 42

    def test_loaded_report_remains_immutable(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-008",
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        with pytest.raises(TypeError):
            loaded.observations[0].values["duration"] = 99.0

        with pytest.raises(TypeError):
            loaded.encoding.channels[VisualChannel.X] = "residual"

        with pytest.raises(TypeError):
            loaded.metadata["source"] = "modified"

    def test_loads_metadata_without_reconstructing_report(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-009",
        )

        loaded_metadata = report_store.load_metadata(
            "visual_analytics",
            metadata.report_id,
        )

        assert loaded_metadata == metadata
        assert loaded_metadata.report_class == "VisualAnalyticsReport"

    def test_loads_legacy_report_without_feature_availability_fields(
        self,
        report_store,
        visual_report,
    ):
        """Carrega artefatos antigos sem os campos de disponibilidade temporal."""

        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-load-legacy-001",
        )

        report_directory = report_store.root / "visual_analytics" / metadata.report_id
        original_report_path = report_directory / REPORT_FILENAME

        legacy_payload = json.loads(original_report_path.read_text(encoding="utf-8"))

        for field in legacy_payload["fields"]:
            field.pop("available_at", None)
            field.pop("availability_mode", None)

        report_path, legacy_report_bytes = _rewrite_report_with_consistent_metadata(
            report_store,
            metadata.report_id,
            legacy_payload,
        )

        loaded = report_store.load_visual_analytics_report(
            metadata.report_id,
        )

        assert isinstance(loaded, VisualAnalyticsReport)
        assert loaded == visual_report

        assert all(
            field.available_at is None and field.availability_mode is None
            for field in loaded.fields
        )

        # A migração deve ocorrer apenas em memória.
        assert report_path.read_bytes() == legacy_report_bytes

        # O artefato legado continua íntegro após o carregamento.
        verified = report_store.verify(
            "visual_analytics",
            metadata.report_id,
        )

        assert verified.report_sha256 == hashlib.sha256(legacy_report_bytes).hexdigest()
        assert verified.report_size_bytes == len(legacy_report_bytes)

    def test_rejects_loading_missing_report(self, report_store):
        with pytest.raises(ReportArtifactNotFoundError):
            report_store.load_visual_analytics_report("missing-report")


class TestVisualAnalyticsReportIntegrity:
    """Testes de integridade e verificação criptográfica."""

    def test_verifies_saved_report(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-integrity-001",
        )

        verified = report_store.verify(
            "visual_analytics",
            metadata.report_id,
        )

        assert verified == metadata

    def test_detects_report_content_tampering(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-integrity-002",
        )

        report_path = (
            report_store.root
            / "visual_analytics"
            / metadata.report_id
            / REPORT_FILENAME
        )

        original = report_path.read_bytes()
        tampered = original.replace(b"35.0", b"36.0", 1)

        assert tampered != original
        assert len(tampered) == len(original)

        report_path.write_bytes(tampered)

        with pytest.raises(ReportArtifactIntegrityError, match="SHA-256"):
            report_store.verify(
                "visual_analytics",
                metadata.report_id,
            )

    def test_detects_report_size_mismatch(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-integrity-003",
        )

        report_path = (
            report_store.root
            / "visual_analytics"
            / metadata.report_id
            / REPORT_FILENAME
        )

        with report_path.open("ab") as file:
            file.write(b" ")

        with pytest.raises(ReportArtifactIntegrityError, match="tamanho"):
            report_store.verify(
                "visual_analytics",
                metadata.report_id,
            )

    def test_rejects_unexpected_directory_entries(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-integrity-004",
        )

        report_directory = report_store.root / "visual_analytics" / metadata.report_id

        (report_directory / "unexpected.txt").write_text(
            "unexpected",
            encoding="utf-8",
        )

        with pytest.raises(ReportArtifactIntegrityError, match="inesperados"):
            report_store.verify(
                "visual_analytics",
                metadata.report_id,
            )

    def test_rejects_loading_tampered_report(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-integrity-005",
        )

        report_path = (
            report_store.root
            / "visual_analytics"
            / metadata.report_id
            / REPORT_FILENAME
        )

        report_path.write_text(
            '{"invalid": true}\n',
            encoding="utf-8",
        )

        with pytest.raises(ReportArtifactIntegrityError):
            report_store.load_visual_analytics_report(
                metadata.report_id,
            )


class TestVisualAnalyticsReportRollback:
    """Testes de remoção segura de relatórios visuais."""

    def test_rolls_back_saved_report(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-rollback-001",
        )

        report_directory = report_store.root / "visual_analytics" / metadata.report_id

        assert report_directory.is_dir()

        report_store.rollback_report(metadata)

        assert not report_directory.exists()

        with pytest.raises(ReportArtifactNotFoundError):
            report_store.verify(
                "visual_analytics",
                metadata.report_id,
            )

    def test_preserves_report_when_integrity_check_fails(
        self,
        report_store,
        visual_report,
    ):
        metadata = report_store.save_visual_analytics_report(
            visual_report,
            report_id="visual-rollback-002",
        )

        report_directory = report_store.root / "visual_analytics" / metadata.report_id

        report_path = report_directory / REPORT_FILENAME
        report_path.write_bytes(report_path.read_bytes() + b" ")

        with pytest.raises(ReportArtifactIntegrityError):
            report_store.rollback_report(metadata)

        assert report_directory.is_dir()
        assert report_path.is_file()
