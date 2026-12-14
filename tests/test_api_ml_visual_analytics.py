"""Testes HTTP dos relatórios de Visual Analytics do subsistema ML."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai_analyst.api.ml import (
    get_history_store,
    get_report_store,
    router,
)
from ai_analyst.ml.history import ExperimentHistoryStore
from ai_analyst.ml.report_artifacts import (
    REPORT_FILENAME,
    ReportArtifactStore,
)
from ai_analyst.ml.schemas import (
    ExperimentStatus,
    FeatureAvailabilityMode,
    FeatureDefinition,
    MLExperimentConfig,
    MLExperimentResult,
    MLTaskType,
    PredictionMoment,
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


def _create_experiment_config(
    experiment_id: str,
    *,
    dataset_version: str = "v1",
    dataset_fingerprint: str = "a" * 64,
) -> MLExperimentConfig:
    """Cria uma configuração válida para os testes da API."""

    return MLExperimentConfig(
        experiment_id=experiment_id,
        name=f"Visual Analytics experiment {experiment_id}",
        task_type=MLTaskType.REGRESSION,
        dataset_name="Synthetic Delivery Dataset",
        dataset_version=dataset_version,
        dataset_fingerprint=dataset_fingerprint,
        target="prep_time_minutes",
        prediction_moment=PredictionMoment.ORDER_CREATED,
        features=(
            FeatureDefinition(
                name="restaurant_category",
                source="orders.restaurant_category",
                available_at=PredictionMoment.ORDER_CREATED,
            ),
        ),
        algorithm="ridge",
        random_seed=42,
        hyperparameters={"alpha": 1.0},
    )


def _seed_experiment(
    history_store: ExperimentHistoryStore,
    experiment_id: str,
    *,
    status: ExperimentStatus = ExperimentStatus.COMPLETED,
    dataset_version: str = "v1",
    dataset_fingerprint: str = "a" * 64,
) -> None:
    """Cria um experimento no histórico temporário."""

    config = _create_experiment_config(
        experiment_id,
        dataset_version=dataset_version,
        dataset_fingerprint=dataset_fingerprint,
    )

    history_store.create_experiment(config)

    if status is ExperimentStatus.PENDING:
        return

    history_store.start_experiment(experiment_id)

    if status is ExperimentStatus.RUNNING:
        return

    history_store.finish_experiment(
        MLExperimentResult(
            experiment_id=experiment_id,
            status=status,
            metrics={
                "mae": 3.15,
                "rmse": 3.96,
                "r2": 0.57,
            },
        )
    )


def _create_visual_report(
    experiment_id: str,
    *,
    dataset_version: str = "v1",
    dataset_fingerprint: str = "a" * 64,
) -> VisualAnalyticsReport:
    """Cria um relatório visual completo e determinístico para os testes."""

    fields = (
        VisualFieldDefinition(
            name="actual",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.TARGET,
            source="evaluation.actual",
            description="Valor observado.",
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="predicted",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.PREDICTION,
            source="evaluation.predicted",
            description="Valor previsto.",
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="residual",
            value_type=VisualValueType.NUMERIC,
            role=VisualFieldRole.RESIDUAL,
            source="evaluation.residual",
            description="Resíduo observado menos previsto.",
            unit="minutes",
        ),
        VisualFieldDefinition(
            name="city",
            value_type=VisualValueType.CATEGORICAL,
            role=VisualFieldRole.METADATA,
            source="orders.city",
            description="Cidade associada à observação.",
        ),
        VisualFieldDefinition(
            name="restaurant_category",
            value_type=VisualValueType.CATEGORICAL,
            role=VisualFieldRole.FEATURE,
            source="orders.restaurant_category",
            description="Categoria do restaurante disponível na criação do pedido.",
            available_at=PredictionMoment.ORDER_CREATED,
            availability_mode=FeatureAvailabilityMode.OPERATIONAL,
        ),
    )

    observations = (
        VisualObservation(
            observation_id="observation-001",
            split=EvaluationSplit.HOLDOUT,
            values={
                "actual": 20.0,
                "predicted": 18.0,
                "residual": 2.0,
                "city": "São Paulo",
                "restaurant_category": "pizza",
            },
        ),
        VisualObservation(
            observation_id="observation-002",
            split=EvaluationSplit.HOLDOUT,
            values={
                "actual": 25.0,
                "predicted": 23.0,
                "residual": 2.0,
                "city": "Osasco",
                "restaurant_category": "burger",
            },
        ),
        VisualObservation(
            observation_id="observation-003",
            split=EvaluationSplit.VALIDATION,
            values={
                "actual": 15.0,
                "predicted": 16.0,
                "residual": -1.0,
                "city": "Barueri",
                "restaurant_category": "japanese",
            },
        ),
    )

    projections = (
        VisualProjection(
            name="pca-2d",
            method=ProjectionMethod.PCA,
            points=(
                ProjectionPoint(
                    observation_id="observation-001",
                    coordinates=(0.25, 0.75),
                ),
                ProjectionPoint(
                    observation_id="observation-002",
                    coordinates=(0.50, 0.60),
                ),
                ProjectionPoint(
                    observation_id="observation-003",
                    coordinates=(0.80, 0.20),
                ),
            ),
            parameters={
                "n_components": 2,
                "random_state": 42,
            },
            explained_variance_ratio=(0.60, 0.30),
        ),
    )

    encoding = VisualEncoding(
        channels={
            VisualChannel.X: "actual",
            VisualChannel.Y: "predicted",
            VisualChannel.COLOR: "city",
        },
        coordinated_views=("residual",),
    )

    return VisualAnalyticsReport(
        experiment_id=experiment_id,
        dataset_name="Synthetic Delivery Dataset",
        dataset_version=dataset_version,
        dataset_fingerprint=dataset_fingerprint,
        fields=fields,
        observations=observations,
        projections=projections,
        encoding=encoding,
        metadata={
            "evaluation_scope": "holdout_and_validation",
            "residual_convention": "observed_minus_predicted",
        },
    )


@pytest.fixture
def history_store(tmp_path):
    """Cria um histórico ML isolado para cada teste."""

    return ExperimentHistoryStore(tmp_path / "test_ml_history.sqlite3")


@pytest.fixture
def report_store(tmp_path):
    """Cria um repositório isolado de relatórios."""

    return ReportArtifactStore(tmp_path / "reports")


@pytest.fixture
def api_app(history_store, report_store):
    """Cria uma aplicação independente com os repositórios isolados."""

    application = FastAPI()
    application.include_router(router)

    application.dependency_overrides[get_history_store] = lambda: history_store
    application.dependency_overrides[get_report_store] = lambda: report_store

    yield application

    application.dependency_overrides.clear()


@pytest.fixture
def client(api_app):
    """Disponibiliza um cliente HTTP de teste."""

    with TestClient(api_app) as test_client:
        yield test_client


def _publish_visual_report(
    history_store: ExperimentHistoryStore,
    report_store: ReportArtifactStore,
    experiment_id: str,
    *,
    report_dataset_version: str = "v1",
    report_dataset_fingerprint: str = "a" * 64,
) -> VisualAnalyticsReport:
    """Cria o histórico e publica o relatório correspondente."""

    _seed_experiment(history_store, experiment_id)

    report = _create_visual_report(
        experiment_id,
        dataset_version=report_dataset_version,
        dataset_fingerprint=report_dataset_fingerprint,
    )

    report_store.save_visual_analytics_report(
        report,
        report_id=experiment_id,
    )

    return report


def test_get_visual_analytics_returns_report_structure(
    client,
    history_store,
    report_store,
):
    """Retorna metadados, campos, codificações e resumos das projeções."""

    experiment_id = "visual-analytics-summary-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
    )

    response = client.get(f"/ml/experiments/{experiment_id}/visual-analytics")

    assert response.status_code == 200

    payload = response.json()

    assert payload["experiment_id"] == experiment_id
    assert payload["dataset"] == {
        "name": "Synthetic Delivery Dataset",
        "version": "v1",
        "fingerprint": "a" * 64,
    }

    assert payload["observation_count"] == 3

    fields_by_name = {field["name"]: field for field in payload["fields"]}

    assert set(fields_by_name) == {
        "actual",
        "predicted",
        "residual",
        "city",
        "restaurant_category",
    }

    feature_field = fields_by_name["restaurant_category"]

    assert feature_field["role"] == "feature"
    assert feature_field["available_at"] == "order_created"
    assert feature_field["availability_mode"] == "operational"
    assert feature_field["source"] == "orders.restaurant_category"
    assert (
        feature_field["description"]
        == "Categoria do restaurante disponível na criação do pedido."
    )

    # Campos que não representam features não devem receber proveniência temporal.
    for field_name in ("actual", "predicted", "residual", "city"):
        assert fields_by_name[field_name]["available_at"] is None
        assert fields_by_name[field_name]["availability_mode"] is None

    assert payload["encoding"]["channels"] == {
        "x": "actual",
        "y": "predicted",
        "color": "city",
    }

    assert payload["encoding"]["coordinated_views"] == ["residual"]
    assert payload["encoding"]["encoded_dimensions"] == 4

    assert len(payload["projections"]) == 1

    projection = payload["projections"][0]

    assert projection["name"] == "pca-2d"
    assert projection["method"] == "pca"
    assert projection["dimensions"] == 2
    assert projection["point_count"] == 3
    assert projection["explained_variance_ratio"] == [0.6, 0.3]

    artifact = payload["artifact"]

    assert artifact["report_type"] == "visual_analytics"
    assert artifact["report_id"] == experiment_id
    assert artifact["report_class"] == "VisualAnalyticsReport"
    assert len(artifact["report_sha256"]) == 64
    assert artifact["report_size_bytes"] > 0

    # As observações são obtidas pelo endpoint paginado.
    assert "observations" not in payload
    assert "report.json" not in response.text


def test_get_visual_analytics_observations_supports_pagination(
    client,
    history_store,
    report_store,
):
    """Retorna somente a página solicitada de observações."""

    experiment_id = "visual-analytics-observations-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
    )

    response = client.get(
        f"/ml/experiments/{experiment_id}/visual-analytics/observations",
        params={
            "limit": 1,
            "offset": 1,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["experiment_id"] == experiment_id
    assert len(payload["items"]) == 1

    observation = payload["items"][0]

    assert observation["observation_id"] == "observation-002"
    assert observation["split"] == "holdout"
    assert observation["values"]["actual"] == 25.0
    assert observation["values"]["predicted"] == 23.0

    assert payload["pagination"] == {
        "limit": 1,
        "offset": 1,
        "total": 3,
        "has_more": True,
    }

    assert payload["filters"]["split"] is None


def test_get_visual_analytics_observations_filters_by_split(
    client,
    history_store,
    report_store,
):
    """Filtra observações pelo conjunto de avaliação."""

    experiment_id = "visual-analytics-split-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
    )

    response = client.get(
        f"/ml/experiments/{experiment_id}/visual-analytics/observations",
        params={
            "split": "holdout",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert len(payload["items"]) == 2
    assert payload["pagination"]["total"] == 2
    assert payload["pagination"]["has_more"] is False
    assert payload["filters"]["split"] == "holdout"

    assert all(observation["split"] == "holdout" for observation in payload["items"])


def test_get_visual_analytics_observations_returns_empty_page_for_valid_offset(
    client,
    history_store,
    report_store,
):
    """Retorna uma página vazia quando o offset excede o total."""

    experiment_id = "visual-analytics-empty-page-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
    )

    response = client.get(
        f"/ml/experiments/{experiment_id}/visual-analytics/observations",
        params={
            "limit": 10,
            "offset": 100,
            "split": "test",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["items"] == []
    assert payload["pagination"] == {
        "limit": 10,
        "offset": 100,
        "total": 0,
        "has_more": False,
    }


def test_get_visual_projection_points_supports_pagination(
    client,
    history_store,
    report_store,
):
    """Retorna coordenadas projetadas mantendo a identidade da observação."""

    experiment_id = "visual-analytics-projection-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
    )

    response = client.get(
        (f"/ml/experiments/{experiment_id}/visual-analytics/projections/pca-2d/points"),
        params={
            "limit": 1,
            "offset": 1,
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["experiment_id"] == experiment_id

    assert payload["projection"] == {
        "name": "pca-2d",
        "method": "pca",
        "dimensions": 2,
        "parameters": {
            "n_components": 2,
            "random_state": 42,
        },
        "explained_variance_ratio": [0.6, 0.3],
    }

    assert payload["items"] == [
        {
            "observation_id": "observation-002",
            "coordinates": [0.5, 0.6],
        }
    ]

    assert payload["pagination"] == {
        "limit": 1,
        "offset": 1,
        "total": 3,
        "has_more": True,
    }


def test_get_visual_projection_points_returns_not_found_for_unknown_projection(
    client,
    history_store,
    report_store,
):
    """Não inventa projeções ausentes no relatório."""

    experiment_id = "visual-analytics-unknown-projection-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
    )

    response = client.get(
        (f"/ml/experiments/{experiment_id}/visual-analytics/projections/umap-2d/points")
    )

    assert response.status_code == 404
    assert response.json()["detail"] == ("Projeção não encontrada neste relatório.")


@pytest.mark.parametrize(
    "status",
    [
        ExperimentStatus.PENDING,
        ExperimentStatus.RUNNING,
        ExperimentStatus.FAILED,
    ],
)
def test_get_visual_analytics_rejects_non_completed_experiments(
    client,
    history_store,
    status,
):
    """Não disponibiliza relatórios de experimentos não concluídos."""

    experiment_id = f"visual-analytics-{status.value}-001"

    _seed_experiment(
        history_store,
        experiment_id,
        status=status,
    )

    response = client.get(f"/ml/experiments/{experiment_id}/visual-analytics")

    assert response.status_code == 409
    assert response.json()["detail"] == (
        "O relatório visual só está disponível para experimentos concluídos."
    )


def test_get_visual_analytics_returns_not_found_for_missing_experiment(client):
    """Retorna 404 quando o experimento não existe no histórico."""

    response = client.get(
        "/ml/experiments/nonexistent-visual-experiment/visual-analytics"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Experimento não encontrado."


def test_get_visual_analytics_returns_not_found_when_report_is_missing(
    client,
    history_store,
):
    """Não confunde experimento concluído com relatório visual existente."""

    experiment_id = "visual-analytics-missing-report-001"

    _seed_experiment(
        history_store,
        experiment_id,
        status=ExperimentStatus.COMPLETED,
    )

    response = client.get(f"/ml/experiments/{experiment_id}/visual-analytics")

    assert response.status_code == 404
    assert response.json()["detail"] == (
        "Relatório de Visual Analytics não encontrado para este experimento."
    )


def test_get_visual_analytics_rejects_dataset_fingerprint_mismatch(
    client,
    history_store,
    report_store,
):
    """Impede a associação de um relatório a outro fingerprint de dataset."""

    experiment_id = "visual-analytics-fingerprint-mismatch-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
        report_dataset_fingerprint="b" * 64,
    )

    response = client.get(f"/ml/experiments/{experiment_id}/visual-analytics")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "O relatório visual não corresponde à proveniência do experimento."
    )

    assert "fingerprint" not in response.text
    assert "report.json" not in response.text


def test_get_visual_analytics_rejects_dataset_version_mismatch(
    client,
    history_store,
    report_store,
):
    """Impede a associação de um relatório a outra versão do dataset."""

    experiment_id = "visual-analytics-version-mismatch-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
        report_dataset_version="v2",
    )

    response = client.get(f"/ml/experiments/{experiment_id}/visual-analytics")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "O relatório visual não corresponde à proveniência do experimento."
    )


def test_get_visual_analytics_hides_report_integrity_errors(
    client,
    history_store,
    report_store,
):
    """Não expõe detalhes internos quando o SHA-256 do relatório diverge."""

    experiment_id = "visual-analytics-integrity-001"

    _publish_visual_report(
        history_store,
        report_store,
        experiment_id,
    )

    report_path = (
        report_store.root / "visual_analytics" / experiment_id / REPORT_FILENAME
    )

    report_path.write_text(
        report_path.read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )

    response = client.get(f"/ml/experiments/{experiment_id}/visual-analytics")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Não foi possível recuperar o relatório de Visual Analytics."
    )

    assert "SHA-256" not in response.text
    assert "report.json" not in response.text
    assert str(report_store.root) not in response.text


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 10_001},
        {"offset": -1},
    ],
)
def test_get_visual_analytics_observations_rejects_invalid_pagination(
    client,
    params,
):
    """Rejeita limites e deslocamentos fora dos intervalos permitidos."""

    response = client.get(
        "/ml/experiments/visual-analytics-pagination-001/visual-analytics/observations",
        params=params,
    )

    assert response.status_code == 422


def test_get_visual_analytics_observations_rejects_invalid_split(client):
    """Rejeita conjuntos de avaliação não registrados no contrato."""

    response = client.get(
        (
            "/ml/experiments/visual-analytics-invalid-split-001/"
            "visual-analytics/observations"
        ),
        params={"split": "production"},
    )

    assert response.status_code == 422


def test_get_visual_projection_points_rejects_invalid_pagination(client):
    """Rejeita limites inválidos na consulta de pontos projetados."""

    response = client.get(
        (
            "/ml/experiments/visual-analytics-projection-pagination-001/"
            "visual-analytics/projections/pca-2d/points"
        ),
        params={"limit": 101},
    )

    assert response.status_code == 422
