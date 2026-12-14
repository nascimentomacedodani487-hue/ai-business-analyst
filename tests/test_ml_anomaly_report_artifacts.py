"""Testes de persistência de relatórios de anomalias de resíduos."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_analyst.ml.anomalies import (
    ResidualAnomalyGroupSummary,
    ResidualAnomalyMethodResult,
    ResidualAnomalyModelResult,
    ResidualAnomalyRecord,
    ResidualAnomalyReport,
)
from ai_analyst.ml.report_artifacts import (
    METADATA_FILENAME,
    REPORT_FILENAME,
    ReportArtifactAlreadyExistsError,
    ReportArtifactIntegrityError,
    ReportArtifactNotFoundError,
    ReportArtifactStore,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def anomaly_report_store(tmp_path: Path) -> ReportArtifactStore:
    """Cria um repositório isolado para relatórios de anomalias."""

    return ReportArtifactStore(root=tmp_path / "reports")


@pytest.fixture
def residual_anomaly_report() -> ResidualAnomalyReport:
    """Constrói um relatório completo com os contratos reais de anomalias."""

    method_results = (
        ResidualAnomalyMethodResult(
            method="zscore",
            center=0.0,
            scale=2.0,
            lower_threshold=-6.0,
            upper_threshold=6.0,
            detection_threshold=3.0,
            flagged_count=1,
            flagged_rate=0.50,
            degenerate_scale=False,
            note="Detecção por desvio em relação à média.",
        ),
        ResidualAnomalyMethodResult(
            method="iqr",
            center=1.0,
            scale=2.0,
            lower_threshold=-2.0,
            upper_threshold=4.0,
            detection_threshold=1.5,
            flagged_count=1,
            flagged_rate=0.50,
            degenerate_scale=False,
            note="Detecção por intervalo interquartil.",
        ),
        ResidualAnomalyMethodResult(
            method="mad",
            center=1.0,
            scale=3.0,
            lower_threshold=-9.5,
            upper_threshold=11.5,
            detection_threshold=3.5,
            flagged_count=0,
            flagged_rate=0.0,
            degenerate_scale=False,
            note="Detecção por desvio absoluto mediano.",
        ),
    )

    records = (
        ResidualAnomalyRecord(
            order_id=1001,
            order_timestamp="2026-12-01T10:00:00-03:00",
            city="São Paulo",
            vehicle="motorcycle",
            observed_minutes=22.0,
            predicted_minutes=12.0,
            residual_minutes=10.0,
            z_score=5.0,
            robust_z_score=2.0,
            detected_by=("zscore", "iqr", "isolation_forest"),
            is_anomaly=True,
            restaurant_id=101,
            restaurant_name="Restaurante A",
            restaurant_category="Brazilian",
            restaurant_city="São Paulo",
            isolation_forest_score=-0.05,
        ),
        ResidualAnomalyRecord(
            order_id=1002,
            order_timestamp="2026-12-01T11:00:00-03:00",
            city="São Paulo",
            vehicle="motorcycle",
            observed_minutes=13.0,
            predicted_minutes=12.0,
            residual_minutes=1.0,
            z_score=0.5,
            robust_z_score=0.4,
            detected_by=(),
            is_anomaly=False,
            restaurant_id=101,
            restaurant_name="Restaurante A",
            restaurant_category="Brazilian",
            restaurant_city="São Paulo",
            isolation_forest_score=0.15,
        ),
    )

    city_summary = ResidualAnomalyGroupSummary(
        dimension="city",
        group_id="São Paulo",
        group_name="São Paulo",
        city="São Paulo",
        sample_count=2,
        mean_residual_minutes=5.5,
        median_residual_minutes=5.5,
        residual_standard_deviation_minutes=6.363961030678928,
        mean_absolute_error_minutes=5.5,
        p90_absolute_error_minutes=9.1,
        positive_residual_count=2,
        negative_residual_count=0,
        zero_residual_count=0,
        positive_anomaly_count=1,
        negative_anomaly_count=0,
        zscore_flagged_count=1,
        iqr_flagged_count=1,
        mad_flagged_count=0,
        anomaly_count=1,
        anomaly_rate=0.50,
        restaurant_id=None,
        restaurant_name=None,
        restaurant_category=None,
        isolation_forest_flagged_count=1,
    )

    restaurant_summary = ResidualAnomalyGroupSummary(
        dimension="restaurant",
        group_id="101",
        group_name="Restaurante A",
        city="São Paulo",
        sample_count=2,
        mean_residual_minutes=5.5,
        median_residual_minutes=5.5,
        residual_standard_deviation_minutes=6.363961030678928,
        mean_absolute_error_minutes=5.5,
        p90_absolute_error_minutes=9.1,
        positive_residual_count=2,
        negative_residual_count=0,
        zero_residual_count=0,
        positive_anomaly_count=1,
        negative_anomaly_count=0,
        zscore_flagged_count=1,
        iqr_flagged_count=1,
        mad_flagged_count=0,
        anomaly_count=1,
        anomaly_rate=0.50,
        restaurant_id=101,
        restaurant_name="Restaurante A",
        restaurant_category="Brazilian",
        isolation_forest_flagged_count=1,
    )

    isolation_forest_result = ResidualAnomalyModelResult(
        method="isolation_forest",
        contamination=0.01,
        n_estimators=200,
        max_samples="auto",
        random_state=42,
        decision_score_threshold=0.0,
        decision_score_minimum=-0.05,
        decision_score_median=0.05,
        decision_score_mean=0.05,
        decision_score_maximum=0.15,
        sample_count=2,
        flagged_count=1,
        flagged_rate=0.50,
        note="Isolation Forest univariado aplicado aos resíduos assinados.",
    )

    return ResidualAnomalyReport(
        experiment_id="delivery-duration-v2-anomalies-test",
        dataset_version="v2",
        dataset_fingerprint="b" * 64,
        selected_model="hist_gradient_boosting_gamma",
        holdout_test_start="2026-12-01",
        holdout_test_end="2026-12-02",
        reference_distribution="holdout_test_residuals",
        residual_definition="observed_minus_predicted_minutes",
        methodology_note=(
            "Limiares estimados na distribuição de holdout. "
            "Análise retrospectiva e exploratória."
        ),
        sample_count=2,
        method_results=method_results,
        records=records,
        city_summaries=(city_summary,),
        restaurant_summaries=(restaurant_summary,),
        isolation_forest_result=isolation_forest_result,
    )


@pytest.fixture
def residual_anomaly_report_without_isolation_forest(
    residual_anomaly_report: ResidualAnomalyReport,
) -> ResidualAnomalyReport:
    """Constrói uma variação válida sem o detector opcional."""

    records = tuple(
        replace(
            record,
            detected_by=tuple(
                method for method in record.detected_by if method != "isolation_forest"
            ),
            isolation_forest_score=None,
        )
        for record in residual_anomaly_report.records
    )

    city_summaries = tuple(
        replace(summary, isolation_forest_flagged_count=0)
        for summary in residual_anomaly_report.city_summaries
    )

    restaurant_summaries = tuple(
        replace(summary, isolation_forest_flagged_count=0)
        for summary in residual_anomaly_report.restaurant_summaries
    )

    return replace(
        residual_anomaly_report,
        records=records,
        city_summaries=city_summaries,
        restaurant_summaries=restaurant_summaries,
        isolation_forest_result=None,
    )


# ---------------------------------------------------------------------------
# Persistência e estrutura
# ---------------------------------------------------------------------------


def test_save_residual_anomaly_report_creates_expected_files(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """A persistência cria JSON e metadados no diretório correto."""

    report_id = "residual-anomalies-v2-test"

    metadata = anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id=report_id,
    )

    report_directory = anomaly_report_store.root / "residual_anomalies" / report_id

    assert report_directory.is_dir()

    assert {path.name for path in report_directory.iterdir()} == {
        REPORT_FILENAME,
        METADATA_FILENAME,
    }

    assert metadata.report_id == report_id
    assert metadata.report_type == "residual_anomalies"
    assert metadata.report_class == "ResidualAnomalyReport"

    assert metadata.dataset_version == residual_anomaly_report.dataset_version

    assert metadata.dataset_fingerprint == residual_anomaly_report.dataset_fingerprint

    assert not (report_directory / "model.joblib").exists()


def test_save_residual_anomaly_report_generates_valid_json(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """O relatório e seus metadados são JSON válidos."""

    metadata = anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id="residual-anomalies-json",
    )

    report_directory = (
        anomaly_report_store.root / "residual_anomalies" / metadata.report_id
    )

    report_payload = json.loads(
        (report_directory / REPORT_FILENAME).read_text(encoding="utf-8")
    )

    metadata_payload = json.loads(
        (report_directory / METADATA_FILENAME).read_text(encoding="utf-8")
    )

    assert report_payload["experiment_id"] == (residual_anomaly_report.experiment_id)

    assert report_payload["selected_model"] == (residual_anomaly_report.selected_model)

    assert len(report_payload["records"]) == 2
    assert len(report_payload["method_results"]) == 3
    assert len(report_payload["city_summaries"]) == 1
    assert len(report_payload["restaurant_summaries"]) == 1

    assert report_payload["isolation_forest_result"]["method"] == ("isolation_forest")

    assert metadata_payload["report_id"] == metadata.report_id


# ---------------------------------------------------------------------------
# Reconstrução dos contratos
# ---------------------------------------------------------------------------


def test_residual_anomaly_report_round_trip(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """Reconstrói o relatório e todos os seus contratos aninhados."""

    report_id = "residual-anomalies-round-trip"

    anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id=report_id,
    )

    restored = anomaly_report_store.load_residual_anomaly_report(report_id)

    assert isinstance(restored, ResidualAnomalyReport)
    assert restored == residual_anomaly_report

    assert isinstance(restored.method_results, tuple)
    assert isinstance(restored.records, tuple)
    assert isinstance(restored.city_summaries, tuple)
    assert isinstance(restored.restaurant_summaries, tuple)

    assert all(
        isinstance(item, ResidualAnomalyMethodResult)
        for item in restored.method_results
    )

    assert all(isinstance(item, ResidualAnomalyRecord) for item in restored.records)

    assert all(
        isinstance(item, ResidualAnomalyGroupSummary)
        for item in restored.city_summaries
    )

    assert all(
        isinstance(item, ResidualAnomalyGroupSummary)
        for item in restored.restaurant_summaries
    )

    assert isinstance(
        restored.isolation_forest_result,
        ResidualAnomalyModelResult,
    )


def test_residual_anomaly_round_trip_preserves_record_details(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """Os detalhes individuais das anomalias são preservados."""

    report_id = "residual-anomalies-record-details"

    anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id=report_id,
    )

    restored = anomaly_report_store.load_residual_anomaly_report(report_id)

    anomalous_record = restored.records[0]
    normal_record = restored.records[1]

    assert anomalous_record.order_id == 1001
    assert anomalous_record.residual_minutes == 10.0
    assert anomalous_record.is_anomaly is True

    assert anomalous_record.detected_by == (
        "zscore",
        "iqr",
        "isolation_forest",
    )

    assert anomalous_record.restaurant_id == 101
    assert anomalous_record.restaurant_name == "Restaurante A"
    assert anomalous_record.isolation_forest_score == -0.05

    assert normal_record.order_id == 1002
    assert normal_record.is_anomaly is False
    assert normal_record.detected_by == ()
    assert normal_record.isolation_forest_score == 0.15


def test_residual_anomaly_round_trip_preserves_group_summaries(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """Os resumos por cidade e restaurante preservam suas métricas."""

    report_id = "residual-anomalies-group-summaries"

    anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id=report_id,
    )

    restored = anomaly_report_store.load_residual_anomaly_report(report_id)

    city_summary = restored.city_summaries[0]
    restaurant_summary = restored.restaurant_summaries[0]

    assert city_summary.dimension == "city"
    assert city_summary.group_name == "São Paulo"
    assert city_summary.sample_count == 2
    assert city_summary.anomaly_count == 1
    assert city_summary.anomaly_rate == 0.50
    assert city_summary.isolation_forest_flagged_count == 1

    assert restaurant_summary.dimension == "restaurant"
    assert restaurant_summary.restaurant_id == 101
    assert restaurant_summary.restaurant_name == "Restaurante A"
    assert restaurant_summary.restaurant_category == "Brazilian"
    assert restaurant_summary.sample_count == 2
    assert restaurant_summary.anomaly_count == 1


def test_residual_anomaly_round_trip_preserves_optional_isolation_forest(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report_without_isolation_forest: ResidualAnomalyReport,
) -> None:
    """O campo opcional do Isolation Forest também aceita None."""

    report_id = "residual-anomalies-without-iforest"

    anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report_without_isolation_forest,
        report_id=report_id,
    )

    restored = anomaly_report_store.load_residual_anomaly_report(report_id)

    assert isinstance(restored, ResidualAnomalyReport)
    assert restored == residual_anomaly_report_without_isolation_forest
    assert restored.isolation_forest_result is None

    assert all(record.isolation_forest_score is None for record in restored.records)

    assert all(
        summary.isolation_forest_flagged_count == 0
        for summary in restored.city_summaries
    )


# ---------------------------------------------------------------------------
# Integridade
# ---------------------------------------------------------------------------


def test_verify_residual_anomaly_report_returns_valid_metadata(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """Verifica o hash e os metadados do relatório de anomalias."""

    saved = anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id="residual-anomalies-verify",
    )

    verified = anomaly_report_store.verify(
        "residual_anomalies",
        "residual-anomalies-verify",
    )

    assert verified.to_dict() == saved.to_dict()
    assert len(verified.report_sha256) == 64
    assert verified.report_size_bytes > 0


def test_verify_detects_residual_anomaly_report_tampering(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """O SHA-256 identifica alterações de mesmo tamanho no relatório."""

    report_id = "residual-anomalies-tampering"

    anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id=report_id,
    )

    report_path = (
        anomaly_report_store.root / "residual_anomalies" / report_id / REPORT_FILENAME
    )

    original_content = report_path.read_bytes()

    original_value = b"hist_gradient_boosting_gamma"
    altered_value = b"hist_gradient_boosting_delta"

    assert len(original_value) == len(altered_value)
    assert original_value in original_content

    altered_content = original_content.replace(
        original_value,
        altered_value,
        1,
    )

    report_path.write_bytes(altered_content)

    assert report_path.stat().st_size == len(original_content)

    with pytest.raises(
        ReportArtifactIntegrityError,
        match="SHA-256",
    ):
        anomaly_report_store.verify(
            "residual_anomalies",
            report_id,
        )


# ---------------------------------------------------------------------------
# Colisões e identidade
# ---------------------------------------------------------------------------


def test_residual_anomaly_report_id_is_not_overwritten(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """Um identificador publicado não pode ser reutilizado."""

    report_id = "residual-anomalies-no-overwrite"

    first = anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id=report_id,
    )

    with pytest.raises(ReportArtifactAlreadyExistsError):
        anomaly_report_store.save_residual_anomaly_report(
            residual_anomaly_report,
            report_id=report_id,
        )

    verified = anomaly_report_store.verify(
        "residual_anomalies",
        report_id,
    )

    assert verified.to_dict() == first.to_dict()


def test_residual_anomaly_report_round_trip_preserves_metadata_identity(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """O relatório reconstruído corresponde aos metadados publicados."""

    report_id = "residual-anomalies-metadata-identity"

    saved = anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id=report_id,
    )

    restored = anomaly_report_store.load_residual_anomaly_report(report_id)

    verified = anomaly_report_store.verify(
        "residual_anomalies",
        report_id,
    )

    assert restored.dataset_version == verified.dataset_version
    assert restored.dataset_fingerprint == verified.dataset_fingerprint
    assert verified.to_dict() == saved.to_dict()


# ---------------------------------------------------------------------------
# Rollback
# ---------------------------------------------------------------------------


def test_rollback_removes_verified_residual_anomaly_report(
    anomaly_report_store: ReportArtifactStore,
    residual_anomaly_report: ResidualAnomalyReport,
) -> None:
    """O rollback remove um relatório de anomalias após validar sua integridade."""

    report_id = "residual-anomalies-rollback"

    metadata = anomaly_report_store.save_residual_anomaly_report(
        residual_anomaly_report,
        report_id=report_id,
    )

    report_directory = anomaly_report_store.root / "residual_anomalies" / report_id

    assert report_directory.is_dir()

    # Confirma que o relatório está íntegro antes do rollback.
    verified = anomaly_report_store.verify(
        "residual_anomalies",
        report_id,
    )

    assert verified.to_dict() == metadata.to_dict()

    anomaly_report_store.rollback_report(metadata)

    # O diretório publicado deve deixar de existir.
    assert not report_directory.exists()

    # O relatório removido não pode mais ser recuperado.
    with pytest.raises(ReportArtifactNotFoundError):
        anomaly_report_store.load_residual_anomaly_report(report_id)

    # A pasta da categoria deve continuar disponível.
    assert (anomaly_report_store.root / "residual_anomalies").is_dir()
