"""Testes de persistência e integridade dos relatórios de Machine Learning."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_analyst.ml.clustering import (
    CLUSTERING_FEATURE_NAMES,
    ClusteringBaselineResult,
    ClusteringCandidateResult,
    ClusteringMetrics,
    RestaurantClusterAssignment,
    RestaurantClusteringReport,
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
def report_store(tmp_path: Path) -> ReportArtifactStore:
    """Cria um repositório isolado para cada teste."""

    return ReportArtifactStore(root=tmp_path / "reports")


@pytest.fixture
def clustering_report() -> RestaurantClusteringReport:
    """Constrói um relatório pequeno e válido de clustering."""

    kmeans_metrics = ClusteringMetrics(
        adjusted_rand_index=0.25,
        silhouette_score=0.42,
        davies_bouldin_score=0.85,
        calinski_harabasz_score=12.5,
        cluster_sizes={
            0: 2,
            1: 2,
        },
    )

    agglomerative_metrics = ClusteringMetrics(
        adjusted_rand_index=0.15,
        silhouette_score=0.31,
        davies_bouldin_score=1.10,
        calinski_harabasz_score=9.5,
        cluster_sizes={
            0: 2,
            1: 2,
        },
    )

    candidate_results = (
        ClusteringCandidateResult(
            algorithm="kmeans",
            n_clusters=2,
            metrics=kmeans_metrics,
            stability_ari=0.82,
            stability_ari_std=0.06,
        ),
        ClusteringCandidateResult(
            algorithm="agglomerative_ward",
            n_clusters=2,
            metrics=agglomerative_metrics,
            stability_ari=0.71,
            stability_ari_std=0.09,
        ),
    )

    city_baseline = ClusteringBaselineResult(
        name="city",
        n_clusters=2,
        metrics=ClusteringMetrics(
            adjusted_rand_index=0.02,
            silhouette_score=0.08,
            davies_bouldin_score=2.1,
            calinski_harabasz_score=3.2,
            cluster_sizes={
                0: 2,
                1: 2,
            },
        ),
        methodology="geographic",
    )

    assignments = (
        RestaurantClusterAssignment(
            restaurant_id=101,
            city="São Paulo",
            category="Brazilian",
            cluster=0,
        ),
        RestaurantClusterAssignment(
            restaurant_id=102,
            city="São Paulo",
            category="Pizza",
            cluster=0,
        ),
        RestaurantClusterAssignment(
            restaurant_id=103,
            city="Recife",
            category="Japanese",
            cluster=1,
        ),
        RestaurantClusterAssignment(
            restaurant_id=104,
            city="Recife",
            category="Dessert",
            cluster=1,
        ),
    )

    return RestaurantClusteringReport(
        dataset_version="v2",
        dataset_fingerprint="a" * 64,
        restaurant_count=4,
        feature_names=CLUSTERING_FEATURE_NAMES,
        scaler="RobustScaler",
        random_seed=42,
        stability_method=(
            "subsample_without_replacement_vs_full_fit_adjusted_rand_index"
        ),
        stability_sample_fraction=0.80,
        stability_repeats=2,
        selection_metric="silhouette_score",
        selection_rule=("Maior Silhouette Score; desempate pelo menor Davies-Bouldin."),
        selected_algorithm="kmeans",
        selected_n_clusters=2,
        candidate_results=candidate_results,
        city_baseline=city_baseline,
        assignments=assignments,
    )


# ---------------------------------------------------------------------------
# Persistência e estrutura
# ---------------------------------------------------------------------------


def test_save_clustering_report_creates_expected_files(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """A persistência cria somente o JSON e seus metadados."""

    report_id = "clustering-v2-test-001"

    metadata = report_store.save_clustering_report(
        clustering_report,
        report_id=report_id,
    )

    report_directory = report_store.root / "restaurant_clustering" / report_id

    assert report_directory.is_dir()
    assert {path.name for path in report_directory.iterdir()} == {
        REPORT_FILENAME,
        METADATA_FILENAME,
    }

    assert metadata.report_id == report_id
    assert metadata.report_type == "restaurant_clustering"
    assert metadata.report_class == "RestaurantClusteringReport"
    assert metadata.dataset_version == clustering_report.dataset_version
    assert metadata.dataset_fingerprint == clustering_report.dataset_fingerprint

    assert not (report_directory / "model.joblib").exists()


def test_save_clustering_report_generates_valid_json(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """Os arquivos publicados contêm objetos JSON válidos."""

    metadata = report_store.save_clustering_report(
        clustering_report,
        report_id="clustering-json-test",
    )

    report_directory = report_store.root / "restaurant_clustering" / metadata.report_id

    with (report_directory / REPORT_FILENAME).open(
        "r",
        encoding="utf-8",
    ) as file:
        report_payload = json.load(file)

    with (report_directory / METADATA_FILENAME).open(
        "r",
        encoding="utf-8",
    ) as file:
        metadata_payload = json.load(file)

    assert isinstance(report_payload, dict)
    assert isinstance(metadata_payload, dict)
    assert report_payload["dataset_version"] == "v2"
    assert report_payload["selected_algorithm"] == "kmeans"
    assert metadata_payload["report_id"] == metadata.report_id


def test_save_clustering_report_generates_unique_ids_when_omitted(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """A ausência de report_id gera identificadores independentes."""

    first = report_store.save_clustering_report(clustering_report)
    second = report_store.save_clustering_report(clustering_report)

    assert first.report_id != second.report_id

    assert (report_store.root / "restaurant_clustering" / first.report_id).is_dir()

    assert (report_store.root / "restaurant_clustering" / second.report_id).is_dir()


# ---------------------------------------------------------------------------
# Reconstrução dos contratos
# ---------------------------------------------------------------------------


def test_clustering_report_round_trip(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """O relatório reconstruído preserva seus dados e contratos."""

    report_id = "clustering-round-trip"

    report_store.save_clustering_report(
        clustering_report,
        report_id=report_id,
    )

    restored = report_store.load_clustering_report(report_id)

    assert isinstance(restored, RestaurantClusteringReport)
    assert restored == clustering_report

    assert isinstance(restored.feature_names, tuple)
    assert isinstance(restored.candidate_results, tuple)
    assert isinstance(restored.assignments, tuple)

    assert restored.candidate_results[0].algorithm == "kmeans"
    assert restored.candidate_results[0].metrics.cluster_sizes == {
        0: 2,
        1: 2,
    }

    assert restored.assignments[0].restaurant_id == 101
    assert restored.assignments[0].cluster == 0


def test_clustering_report_round_trip_preserves_integer_mapping_keys(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """As chaves inteiras dos tamanhos dos clusters são reconstruídas."""

    report_id = "clustering-mapping-keys"

    report_store.save_clustering_report(
        clustering_report,
        report_id=report_id,
    )

    restored = report_store.load_clustering_report(report_id)

    cluster_sizes = restored.candidate_results[0].metrics.cluster_sizes

    assert set(cluster_sizes) == {0, 1}
    assert all(isinstance(key, int) for key in cluster_sizes)
    assert cluster_sizes[0] == 2
    assert cluster_sizes[1] == 2


def test_load_metadata_does_not_require_report_reconstruction(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """Os metadados podem ser consultados separadamente."""

    saved = report_store.save_clustering_report(
        clustering_report,
        report_id="clustering-metadata-only",
    )

    loaded = report_store.load_metadata(
        "restaurant_clustering",
        "clustering-metadata-only",
    )

    assert loaded.to_dict() == saved.to_dict()


# ---------------------------------------------------------------------------
# Integridade SHA-256
# ---------------------------------------------------------------------------


def test_verify_returns_valid_report_metadata(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """A verificação confirma os metadados e a integridade do JSON."""

    saved = report_store.save_clustering_report(
        clustering_report,
        report_id="clustering-verify",
    )

    verified = report_store.verify(
        "restaurant_clustering",
        "clustering-verify",
    )

    assert verified.to_dict() == saved.to_dict()
    assert len(verified.report_sha256) == 64
    assert verified.report_size_bytes > 0


def test_verify_detects_report_content_tampering(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """Alterações de mesmo tamanho no JSON são detectadas pelo SHA-256."""

    report_id = "clustering-tampering"

    report_store.save_clustering_report(
        clustering_report,
        report_id=report_id,
    )

    report_path = (
        report_store.root / "restaurant_clustering" / report_id / REPORT_FILENAME
    )

    payload = json.loads(report_path.read_text(encoding="utf-8"))

    # Mantém o mesmo tamanho do texto original para que a verificação
    # avance até o SHA-256, em vez de falhar primeiro no tamanho.
    payload["dataset_version"] = "x2"

    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ReportArtifactIntegrityError,
        match="SHA-256",
    ):
        report_store.verify(
            "restaurant_clustering",
            report_id,
        )


def test_verify_detects_report_size_mismatch(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """Alterações no tamanho do JSON também são detectadas."""

    report_id = "clustering-size-mismatch"

    report_store.save_clustering_report(
        clustering_report,
        report_id=report_id,
    )

    report_path = (
        report_store.root / "restaurant_clustering" / report_id / REPORT_FILENAME
    )

    with report_path.open("a", encoding="utf-8") as file:
        file.write(" ")

    with pytest.raises(
        ReportArtifactIntegrityError,
        match="tamanho",
    ):
        report_store.verify(
            "restaurant_clustering",
            report_id,
        )


def test_load_report_rejects_modified_metadata_identity(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """O diretório e os metadados precisam possuir a mesma identidade."""

    report_id = "clustering-metadata-identity"

    report_store.save_clustering_report(
        clustering_report,
        report_id=report_id,
    )

    metadata_path = (
        report_store.root / "restaurant_clustering" / report_id / METADATA_FILENAME
    )

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    payload["report_id"] = "different-report-id"

    metadata_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(
        ReportArtifactIntegrityError,
        match="identificador",
    ):
        report_store.load_metadata(
            "restaurant_clustering",
            report_id,
        )


# ---------------------------------------------------------------------------
# Validação de identificadores e tipos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "report_id",
    [
        "",
        ".",
        "..",
        "../outside",
        "folder/report",
        r"folder\report",
        "report with spaces",
    ],
)
def test_save_rejects_invalid_report_ids(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
    report_id: str,
) -> None:
    """Identificadores não podem conter traversal ou caminhos."""

    with pytest.raises(ValueError):
        report_store.save_clustering_report(
            clustering_report,
            report_id=report_id,
        )


def test_verify_rejects_unknown_report_type(
    report_store: ReportArtifactStore,
) -> None:
    """Somente os dois tipos de relatório documentados são aceitos."""

    with pytest.raises(ValueError, match="report_type"):
        report_store.verify(
            "unknown_report",
            "report-001",
        )


def test_save_rejects_wrong_report_contract(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """Um relatório de clustering não pode ser salvo como anomalia."""

    with pytest.raises(TypeError, match="ResidualAnomalyReport"):
        report_store.save_residual_anomaly_report(
            clustering_report,
            report_id="wrong-report-contract",
        )


# ---------------------------------------------------------------------------
# Colisões e publicação
# ---------------------------------------------------------------------------


def test_existing_report_id_is_not_overwritten(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """Uma publicação existente nunca é substituída."""

    report_id = "clustering-no-overwrite"

    first = report_store.save_clustering_report(
        clustering_report,
        report_id=report_id,
    )

    with pytest.raises(ReportArtifactAlreadyExistsError):
        report_store.save_clustering_report(
            clustering_report,
            report_id=report_id,
        )

    verified = report_store.verify(
        "restaurant_clustering",
        report_id,
    )

    assert verified.to_dict() == first.to_dict()


# ---------------------------------------------------------------------------
# Rollback
# ---------------------------------------------------------------------------


def test_rollback_removes_verified_report(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """O rollback remove um relatório após verificar sua identidade."""

    metadata = report_store.save_clustering_report(
        clustering_report,
        report_id="clustering-rollback",
    )

    report_directory = report_store.root / "restaurant_clustering" / metadata.report_id

    assert report_directory.is_dir()

    report_store.rollback_report(metadata)

    assert not report_directory.exists()

    with pytest.raises(ReportArtifactNotFoundError):
        report_store.load_clustering_report(metadata.report_id)


def test_rollback_rejects_metadata_from_another_identity(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """O rollback não remove um relatório com metadados divergentes."""

    metadata = report_store.save_clustering_report(
        clustering_report,
        report_id="clustering-rollback-identity",
    )

    altered_metadata = replace(
        metadata,
        dataset_version="different-version",
    )

    with pytest.raises(
        ReportArtifactIntegrityError,
        match="não correspondem",
    ):
        report_store.rollback_report(altered_metadata)

    assert (report_store.root / "restaurant_clustering" / metadata.report_id).is_dir()


def test_rollback_rejects_modified_report_content(
    report_store: ReportArtifactStore,
    clustering_report: RestaurantClusteringReport,
) -> None:
    """O rollback não remove um relatório cuja integridade foi alterada."""

    metadata = report_store.save_clustering_report(
        clustering_report,
        report_id="clustering-rollback-tampered",
    )

    report_path = (
        report_store.root
        / "restaurant_clustering"
        / metadata.report_id
        / REPORT_FILENAME
    )

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["selection_metric"] = "tampered"

    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(ReportArtifactIntegrityError):
        report_store.rollback_report(metadata)

    assert report_path.is_file()
