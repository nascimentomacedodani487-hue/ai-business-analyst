"""Testes dos contratos de explicabilidade e rastreabilidade de ML."""

import json
from dataclasses import FrozenInstanceError
from types import MappingProxyType

import pytest

from ai_analyst.ml.explainability import (
    EXPLAINABILITY_SCHEMA_VERSION,
    DiagnosticReport,
    ExplainabilityLimitation,
    ExplainabilityProvenance,
    ExplanationEvidence,
    FeatureImportanceExplanation,
    FeatureImportanceRecord,
    MLExplainabilityReport,
    ModelCandidateScore,
    ModelSelectionExplanation,
    SelectionDirection,
)
from ai_analyst.ml.schemas import MLTaskType

FINGERPRINT = "a" * 64
ARTIFACT_SHA256 = "b" * 64


# ---------------------------------------------------------------------------
# Dados auxiliares
# ---------------------------------------------------------------------------


def make_candidate(
    model_name: str = "logistic_regression",
    *,
    score: float = 0.91,
    rank: int = 1,
    window_scores: dict | None = None,
    sample_count: int | None = 1000,
) -> ModelCandidateScore:
    """Cria um candidato de modelo válido."""

    return ModelCandidateScore(
        model_name=model_name,
        score=score,
        rank=rank,
        window_scores=(
            {"window-1": 0.90, "window-2": 0.92}
            if window_scores is None
            else window_scores
        ),
        sample_count=sample_count,
    )


def make_selection(
    *,
    candidates: tuple | list | None = None,
    selected_model: str = "logistic_regression",
    selected_score: float = 0.91,
) -> ModelSelectionExplanation:
    """Cria uma explicação de seleção de modelos."""

    normalized_candidates = (
        (
            make_candidate(),
            make_candidate(
                "random_forest",
                score=0.87,
                rank=2,
            ),
        )
        if candidates is None
        else candidates
    )

    return ModelSelectionExplanation(
        selected_model=selected_model,
        metric_name="average_precision",
        direction=SelectionDirection.MAXIMIZE,
        selection_rule="Maior Average Precision média nas janelas temporais.",
        selected_score=selected_score,
        rationale="Logistic Regression apresentou melhor desempenho médio.",
        candidates=normalized_candidates,
        window_count=2,
    )


def make_importance_record(
    feature_name: str = "items_total",
    **overrides,
) -> FeatureImportanceRecord:
    """Cria um registro de importância de variável."""

    values = {
        "feature_name": feature_name,
        "mean_importance": 0.125,
        "standard_deviation": 0.015,
        "positive_repeat_rate": 0.90,
        "positive_window_rate": 1.0,
        "mean_rank": 1.5,
        "rank_standard_deviation": 0.5,
        "window_importance": {
            "window-1": 0.12,
            "window-2": 0.13,
        },
    }
    values.update(overrides)

    return FeatureImportanceRecord(**values)


def make_importance(
    *,
    features: tuple | list | None = None,
) -> FeatureImportanceExplanation:
    """Cria uma explicação de importância de variáveis."""

    normalized_features = (
        (
            make_importance_record(),
            make_importance_record(
                "distance_km",
                mean_importance=0.075,
            ),
        )
        if features is None
        else features
    )

    return FeatureImportanceExplanation(
        method="temporal_permutation_importance",
        scoring="average_precision",
        evaluated_on="validation_windows",
        features=normalized_features,
        repeats=10,
        random_seed=42,
        interpretation="Valores positivos indicam piora da métrica após permutação.",
    )


def make_diagnostic(**overrides) -> DiagnosticReport:
    """Cria um diagnóstico estruturado."""

    values = {
        "diagnostic_id": "residual-analysis-001",
        "category": "residual_analysis",
        "summary": "Análise dos erros nas janelas de validação.",
        "metrics": {
            "mean_absolute_error": 2.5,
            "p90_absolute_error": 5.7,
            "nested": {
                "values": [1, 2],
            },
        },
        "segments": {
            "city": {
                "Franco da Rocha": {
                    "mae": 2.1,
                },
            },
        },
        "sample_count": 1000,
        "findings": (
            "Erros concentrados em pedidos de maior duração.",
            "A variabilidade aumentou na segunda janela.",
        ),
    }
    values.update(overrides)

    return DiagnosticReport(**values)


def make_evidence(**overrides) -> ExplanationEvidence:
    """Cria uma evidência explicativa."""

    values = {
        "evidence_id": "evidence-001",
        "metric_name": "average_precision",
        "value": 0.91,
        "description": "Average Precision agregada nas janelas de validação.",
        "source": "classification_runner",
        "split": "validation",
        "window": "window-1",
        "sample_count": 1000,
    }
    values.update(overrides)

    return ExplanationEvidence(**values)


def make_limitation(**overrides) -> ExplainabilityLimitation:
    """Cria uma limitação metodológica."""

    values = {
        "category": "data_coverage",
        "description": "O conjunto sintético não representa toda a variabilidade real.",
        "impact": "A generalização para dados de produção pode ser diferente.",
        "mitigation": "Validar o comportamento com dados operacionais.",
    }
    values.update(overrides)

    return ExplainabilityLimitation(**values)


def make_provenance(**overrides) -> ExplainabilityProvenance:
    """Cria metadados de proveniência."""

    values = {
        "experiment_id": "experiment-001",
        "dataset_fingerprint": FINGERPRINT,
        "code_version": "git:0123456789abcdef",
        "generator_version": "synthetic-delivery-v1",
        "dataset_version": "v2",
        "model_version": "1.2.3",
        "parent_experiment_id": None,
        "artifact_path": "data/ml/artifacts/experiment-001",
        "artifact_sha256": ARTIFACT_SHA256,
    }
    values.update(overrides)

    return ExplainabilityProvenance(**values)


def make_report(**overrides) -> MLExplainabilityReport:
    """Cria um relatório completo de explicabilidade."""

    values = {
        "experiment_id": "experiment-001",
        "task_type": MLTaskType.CLASSIFICATION,
        "summary": "O modelo selecionado apresentou melhor desempenho médio.",
        "selection": make_selection(),
        "feature_importance": make_importance(),
        "diagnostics": (make_diagnostic(),),
        "evidence": (make_evidence(),),
        "limitations": (make_limitation(),),
        "provenance": make_provenance(),
    }
    values.update(overrides)

    return MLExplainabilityReport(**values)


# ---------------------------------------------------------------------------
# Versão do contrato e enums
# ---------------------------------------------------------------------------


def test_explainability_schema_version_is_one():
    assert EXPLAINABILITY_SCHEMA_VERSION == 1


def test_selection_direction_values():
    assert SelectionDirection.MAXIMIZE.value == "maximize"
    assert SelectionDirection.MINIMIZE.value == "minimize"


def test_selection_direction_accepts_string_value():
    selection = make_selection()

    reconstructed = ModelSelectionExplanation(
        selected_model=selection.selected_model,
        metric_name=selection.metric_name,
        direction="maximize",
        selection_rule=selection.selection_rule,
        selected_score=selection.selected_score,
        rationale=selection.rationale,
    )

    assert reconstructed.direction is SelectionDirection.MAXIMIZE


def test_selection_direction_rejects_unknown_value():
    with pytest.raises(ValueError, match="direction"):
        ModelSelectionExplanation(
            selected_model="model",
            metric_name="mae",
            direction="unknown",
            selection_rule="minimum mae",
            selected_score=2.0,
            rationale="Menor erro.",
        )


# ---------------------------------------------------------------------------
# ModelCandidateScore
# ---------------------------------------------------------------------------


def test_model_candidate_score_is_created_successfully():
    candidate = make_candidate()

    assert candidate.model_name == "logistic_regression"
    assert candidate.score == 0.91
    assert candidate.rank == 1
    assert candidate.sample_count == 1000


def test_model_candidate_score_normalizes_text_and_integer_score():
    candidate = make_candidate(
        "  logistic_regression  ",
        score=1,
    )

    assert candidate.model_name == "logistic_regression"
    assert candidate.score == 1.0
    assert isinstance(candidate.score, float)


def test_model_candidate_score_freezes_window_scores():
    original = {
        "window-1": 0.90,
        "window-2": 0.92,
    }

    candidate = make_candidate(window_scores=original)

    original["window-1"] = 0.50

    assert isinstance(candidate.window_scores, MappingProxyType)
    assert candidate.window_scores["window-1"] == 0.90

    with pytest.raises(TypeError):
        candidate.window_scores["window-3"] = 0.95


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        "0.91",
        1 + 2j,
    ],
)
def test_model_candidate_score_rejects_non_numeric_score(value):
    with pytest.raises(TypeError, match="score"):
        make_candidate(score=value)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_model_candidate_score_rejects_non_finite_score(value):
    with pytest.raises(ValueError, match="finito"):
        make_candidate(score=value)


@pytest.mark.parametrize(
    "rank",
    [
        0,
        -1,
        1.5,
        True,
    ],
)
def test_model_candidate_score_rejects_invalid_rank(rank):
    with pytest.raises((TypeError, ValueError), match="rank"):
        make_candidate(rank=rank)


@pytest.mark.parametrize(
    "sample_count",
    [
        0,
        -1,
        1.5,
        True,
    ],
)
def test_model_candidate_score_rejects_invalid_sample_count(sample_count):
    with pytest.raises((TypeError, ValueError), match="sample_count"):
        make_candidate(sample_count=sample_count)


def test_model_candidate_score_accepts_none_sample_count():
    candidate = make_candidate(sample_count=None)

    assert candidate.sample_count is None


def test_model_candidate_score_rejects_invalid_window_scores():
    with pytest.raises(TypeError, match="window_scores"):
        ModelCandidateScore(
            model_name="logistic_regression",
            score=0.91,
            rank=1,
            window_scores=None,
        )


def test_model_candidate_score_rejects_non_finite_window_score():
    with pytest.raises(ValueError, match="finito"):
        make_candidate(window_scores={"window-1": float("nan")})


def test_model_candidate_score_rejects_empty_model_name():
    with pytest.raises(ValueError, match="model_name"):
        make_candidate(" ")


def test_model_candidate_score_is_immutable():
    candidate = make_candidate()

    with pytest.raises(FrozenInstanceError):
        candidate.rank = 2


def test_model_candidate_score_round_trip():
    candidate = make_candidate()

    restored = ModelCandidateScore.from_dict(candidate.to_dict())

    assert restored == candidate


def test_model_candidate_score_from_dict_rejects_unknown_fields():
    candidate = make_candidate().to_dict()
    candidate["unexpected"] = True

    with pytest.raises(ValueError, match="desconhecidos"):
        ModelCandidateScore.from_dict(candidate)


def test_model_candidate_score_from_dict_rejects_missing_fields():
    with pytest.raises(ValueError, match="obrigatórios"):
        ModelCandidateScore.from_dict({"model_name": "model"})


# ---------------------------------------------------------------------------
# ModelSelectionExplanation
# ---------------------------------------------------------------------------


def test_model_selection_explanation_is_created_successfully():
    selection = make_selection()

    assert selection.selected_model == "logistic_regression"
    assert selection.metric_name == "average_precision"
    assert selection.direction is SelectionDirection.MAXIMIZE
    assert selection.selected_score == 0.91
    assert len(selection.candidates) == 2
    assert selection.window_count == 2


def test_model_selection_converts_candidates_to_tuple():
    candidates = [
        make_candidate(),
        make_candidate("random_forest", score=0.87, rank=2),
    ]

    selection = make_selection(candidates=candidates)

    assert isinstance(selection.candidates, tuple)
    assert selection.candidates == tuple(candidates)


def test_model_selection_rejects_selected_model_not_in_candidates():
    with pytest.raises(ValueError, match="modelo selecionado"):
        make_selection(selected_model="unknown_model")


def test_model_selection_rejects_selected_score_mismatch():
    with pytest.raises(ValueError, match="selected_score"):
        make_selection(selected_score=0.95)


def test_model_selection_rejects_duplicate_candidate_names():
    candidates = (
        make_candidate(),
        make_candidate(score=0.85, rank=2),
    )

    with pytest.raises(ValueError, match="duplicados"):
        make_selection(candidates=candidates)


def test_model_selection_accepts_empty_candidate_collection():
    selection = make_selection(candidates=())

    assert selection.candidates == ()


def test_model_selection_rejects_invalid_candidate_objects():
    with pytest.raises(TypeError, match="ModelCandidateScore"):
        make_selection(candidates=("logistic_regression",))


def test_model_selection_rejects_invalid_window_count():
    with pytest.raises((TypeError, ValueError), match="window_count"):
        make_selection(window_count=0)


def test_model_selection_is_immutable():
    selection = make_selection()

    with pytest.raises(FrozenInstanceError):
        selection.selected_model = "random_forest"


def test_model_selection_round_trip():
    selection = make_selection()

    restored = ModelSelectionExplanation.from_dict(selection.to_dict())

    assert restored == selection


def test_model_selection_from_dict_rejects_unknown_fields():
    payload = make_selection().to_dict()
    payload["unknown"] = 1

    with pytest.raises(ValueError, match="desconhecidos"):
        ModelSelectionExplanation.from_dict(payload)


# ---------------------------------------------------------------------------
# FeatureImportanceRecord
# ---------------------------------------------------------------------------


def test_feature_importance_record_is_created_successfully():
    record = make_importance_record()

    assert record.feature_name == "items_total"
    assert record.mean_importance == 0.125
    assert record.standard_deviation == 0.015
    assert record.positive_repeat_rate == 0.90
    assert record.positive_window_rate == 1.0
    assert record.mean_rank == 1.5


def test_feature_importance_record_normalizes_integer_importance():
    record = make_importance_record(mean_importance=1)

    assert record.mean_importance == 1.0
    assert isinstance(record.mean_importance, float)


def test_feature_importance_record_freezes_window_importance():
    original = {
        "window-1": 0.10,
        "window-2": 0.15,
    }

    record = make_importance_record(window_importance=original)

    original["window-1"] = 0.99

    assert isinstance(record.window_importance, MappingProxyType)
    assert record.window_importance["window-1"] == 0.10

    with pytest.raises(TypeError):
        record.window_importance["window-3"] = 0.20


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("positive_repeat_rate", -0.01),
        ("positive_repeat_rate", 1.01),
        ("positive_window_rate", -0.01),
        ("positive_window_rate", 1.01),
    ],
)
def test_feature_importance_record_rejects_invalid_rates(field_name, value):
    with pytest.raises(ValueError, match=field_name):
        make_importance_record(**{field_name: value})


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("standard_deviation", -0.01),
        ("rank_standard_deviation", -0.01),
        ("mean_rank", 0.0),
    ],
)
def test_feature_importance_record_rejects_invalid_rank_and_deviation(
    field_name,
    value,
):
    with pytest.raises(ValueError, match=field_name):
        make_importance_record(**{field_name: value})


def test_feature_importance_record_rejects_non_finite_importance():
    with pytest.raises(ValueError, match="mean_importance"):
        make_importance_record(mean_importance=float("inf"))


def test_feature_importance_record_rejects_invalid_window_mapping():
    with pytest.raises(TypeError, match="window_importance"):
        make_importance_record(window_importance=[])


def test_feature_importance_record_is_immutable():
    record = make_importance_record()

    with pytest.raises(FrozenInstanceError):
        record.mean_importance = 0.5


def test_feature_importance_record_round_trip():
    record = make_importance_record()

    restored = FeatureImportanceRecord.from_dict(record.to_dict())

    assert restored == record


def test_feature_importance_record_accepts_optional_values_as_none():
    record = make_importance_record(
        standard_deviation=None,
        positive_repeat_rate=None,
        positive_window_rate=None,
        mean_rank=None,
        rank_standard_deviation=None,
    )

    assert record.standard_deviation is None
    assert record.positive_repeat_rate is None
    assert record.positive_window_rate is None
    assert record.mean_rank is None
    assert record.rank_standard_deviation is None


# ---------------------------------------------------------------------------
# FeatureImportanceExplanation
# ---------------------------------------------------------------------------


def test_feature_importance_explanation_is_created_successfully():
    explanation = make_importance()

    assert explanation.method == "temporal_permutation_importance"
    assert explanation.scoring == "average_precision"
    assert explanation.evaluated_on == "validation_windows"
    assert explanation.repeats == 10
    assert explanation.random_seed == 42
    assert len(explanation.features) == 2


def test_feature_importance_explanation_converts_features_to_tuple():
    features = [
        make_importance_record(),
    ]

    explanation = make_importance(features=features)

    assert isinstance(explanation.features, tuple)


def test_feature_importance_explanation_rejects_empty_features():
    with pytest.raises(ValueError, match="features"):
        make_importance(features=())


def test_feature_importance_explanation_rejects_duplicate_features():
    with pytest.raises(ValueError, match="duplicadas"):
        make_importance(
            features=(
                make_importance_record("items_total"),
                make_importance_record("items_total"),
            )
        )


def test_feature_importance_explanation_rejects_invalid_feature_objects():
    with pytest.raises(TypeError, match="FeatureImportanceRecord"):
        make_importance(features=("items_total",))


def test_feature_importance_explanation_rejects_invalid_repeats():
    with pytest.raises((TypeError, ValueError), match="repeats"):
        make_importance(
            repeats=0,
        )


def test_feature_importance_explanation_rejects_invalid_random_seed():
    with pytest.raises((TypeError, ValueError), match="random_seed"):
        make_importance(
            random_seed=-1,
        )


def test_feature_importance_explanation_rejects_boolean_random_seed():
    with pytest.raises(TypeError, match="random_seed"):
        make_importance(random_seed=True)


def test_feature_importance_explanation_is_immutable():
    explanation = make_importance()

    with pytest.raises(FrozenInstanceError):
        explanation.method = "shap"


def test_feature_importance_explanation_round_trip():
    explanation = make_importance()

    restored = FeatureImportanceExplanation.from_dict(explanation.to_dict())

    assert restored == explanation


# ---------------------------------------------------------------------------
# DiagnosticReport
# ---------------------------------------------------------------------------


def test_diagnostic_report_is_created_successfully():
    diagnostic = make_diagnostic()

    assert diagnostic.diagnostic_id == "residual-analysis-001"
    assert diagnostic.category == "residual_analysis"
    assert diagnostic.sample_count == 1000
    assert len(diagnostic.findings) == 2


def test_diagnostic_report_deeply_freezes_metrics_and_segments():
    original_metrics = {
        "nested": {
            "values": [1, 2],
        },
    }
    original_segments = {
        "city": {
            "city-a": {
                "mae": 2.1,
            },
        },
    }

    diagnostic = make_diagnostic(
        metrics=original_metrics,
        segments=original_segments,
    )

    original_metrics["nested"]["values"].append(3)
    original_segments["city"]["city-a"]["mae"] = 99.0

    assert isinstance(diagnostic.metrics, MappingProxyType)
    assert isinstance(diagnostic.metrics["nested"], MappingProxyType)
    assert diagnostic.metrics["nested"]["values"] == (1, 2)
    assert diagnostic.segments["city"]["city-a"]["mae"] == 2.1

    with pytest.raises(TypeError):
        diagnostic.metrics["new"] = 1

    with pytest.raises(TypeError):
        diagnostic.metrics["nested"]["new"] = 1


def test_diagnostic_report_converts_findings_to_tuple():
    diagnostic = make_diagnostic(
        findings=[
            "Primeiro achado.",
            "Segundo achado.",
        ]
    )

    assert isinstance(diagnostic.findings, tuple)


def test_diagnostic_report_normalizes_findings():
    diagnostic = make_diagnostic(findings=["  Achado identificado.  "])

    assert diagnostic.findings == ("Achado identificado.",)


def test_diagnostic_report_rejects_empty_finding():
    with pytest.raises(ValueError, match="finding"):
        make_diagnostic(findings=[" "])


def test_diagnostic_report_rejects_string_findings_collection():
    with pytest.raises(TypeError, match="findings"):
        make_diagnostic(findings="Achado")


def test_diagnostic_report_rejects_non_mapping_metrics():
    with pytest.raises(TypeError, match="metrics"):
        make_diagnostic(metrics=[])


def test_diagnostic_report_rejects_non_mapping_segments():
    with pytest.raises(TypeError, match="segments"):
        make_diagnostic(segments=[])


def test_diagnostic_report_rejects_non_json_metric_value():
    with pytest.raises(TypeError, match="incompatível com JSON"):
        make_diagnostic(metrics={"estimator": object()})


def test_diagnostic_report_rejects_non_finite_nested_value():
    with pytest.raises(ValueError, match="não finito"):
        make_diagnostic(
            metrics={
                "nested": {
                    "score": float("nan"),
                },
            }
        )


def test_diagnostic_report_rejects_non_string_mapping_key():
    with pytest.raises(TypeError, match="chave"):
        make_diagnostic(metrics={1: 2.0})


def test_diagnostic_report_rejects_empty_mapping_key():
    with pytest.raises(ValueError, match="chave vazia"):
        make_diagnostic(metrics={" ": 2.0})


def test_diagnostic_report_rejects_invalid_sample_count():
    with pytest.raises((TypeError, ValueError), match="sample_count"):
        make_diagnostic(sample_count=0)


def test_diagnostic_report_is_immutable():
    diagnostic = make_diagnostic()

    with pytest.raises(FrozenInstanceError):
        diagnostic.category = "changed"


def test_diagnostic_report_round_trip():
    diagnostic = make_diagnostic()

    restored = DiagnosticReport.from_dict(diagnostic.to_dict())

    assert restored == diagnostic


# ---------------------------------------------------------------------------
# ExplanationEvidence
# ---------------------------------------------------------------------------


def test_explanation_evidence_is_created_successfully():
    evidence = make_evidence()

    assert evidence.evidence_id == "evidence-001"
    assert evidence.metric_name == "average_precision"
    assert evidence.value == 0.91
    assert evidence.split == "validation"
    assert evidence.sample_count == 1000


def test_explanation_evidence_deeply_freezes_nested_value():
    original = {
        "aggregate": {
            "mean": 0.91,
            "windows": [0.90, 0.92],
        }
    }

    evidence = make_evidence(value=original)

    original["aggregate"]["windows"].append(0.99)

    assert isinstance(evidence.value, MappingProxyType)
    assert evidence.value["aggregate"]["windows"] == (0.90, 0.92)


def test_explanation_evidence_accepts_json_null_value():
    evidence = make_evidence(value=None)

    assert evidence.value is None


def test_explanation_evidence_rejects_non_json_value():
    with pytest.raises(TypeError, match="incompatível com JSON"):
        make_evidence(value=object())


def test_explanation_evidence_rejects_non_finite_value():
    with pytest.raises(ValueError, match="não finito"):
        make_evidence(value=float("inf"))


def test_explanation_evidence_rejects_invalid_sample_count():
    with pytest.raises((TypeError, ValueError), match="sample_count"):
        make_evidence(sample_count=-1)


def test_explanation_evidence_normalizes_optional_text():
    evidence = make_evidence(
        source="  classification_runner  ",
        split="  validation  ",
        window="  window-1  ",
    )

    assert evidence.source == "classification_runner"
    assert evidence.split == "validation"
    assert evidence.window == "window-1"


def test_explanation_evidence_accepts_none_optional_fields():
    evidence = make_evidence(
        source=None,
        split=None,
        window=None,
        sample_count=None,
    )

    assert evidence.source is None
    assert evidence.split is None
    assert evidence.window is None
    assert evidence.sample_count is None


def test_explanation_evidence_is_immutable():
    evidence = make_evidence()

    with pytest.raises(FrozenInstanceError):
        evidence.metric_name = "roc_auc"


def test_explanation_evidence_round_trip():
    evidence = make_evidence(
        value={
            "mean": 0.91,
            "window_scores": [0.90, 0.92],
        }
    )

    restored = ExplanationEvidence.from_dict(evidence.to_dict())

    assert restored == evidence


# ---------------------------------------------------------------------------
# ExplainabilityLimitation
# ---------------------------------------------------------------------------


def test_explainability_limitation_is_created_successfully():
    limitation = make_limitation()

    assert limitation.category == "data_coverage"
    assert limitation.mitigation is not None


def test_explainability_limitation_accepts_none_mitigation():
    limitation = make_limitation(mitigation=None)

    assert limitation.mitigation is None


def test_explainability_limitation_rejects_empty_required_text():
    with pytest.raises(ValueError, match="impact"):
        make_limitation(impact=" ")


def test_explainability_limitation_rejects_non_string_mitigation():
    with pytest.raises(TypeError, match="mitigation"):
        make_limitation(mitigation=123)


def test_explainability_limitation_is_immutable():
    limitation = make_limitation()

    with pytest.raises(FrozenInstanceError):
        limitation.category = "changed"


def test_explainability_limitation_round_trip():
    limitation = make_limitation()

    restored = ExplainabilityLimitation.from_dict(limitation.to_dict())

    assert restored == limitation


# ---------------------------------------------------------------------------
# ExplainabilityProvenance
# ---------------------------------------------------------------------------


def test_explainability_provenance_is_created_successfully():
    provenance = make_provenance()

    assert provenance.experiment_id == "experiment-001"
    assert provenance.dataset_fingerprint == FINGERPRINT
    assert provenance.model_version == "1.2.3"
    assert provenance.artifact_sha256 == ARTIFACT_SHA256


def test_explainability_provenance_normalizes_text():
    provenance = make_provenance(
        experiment_id="  experiment-001  ",
        code_version="  git:0123456789abcdef  ",
    )

    assert provenance.experiment_id == "experiment-001"
    assert provenance.code_version == "git:0123456789abcdef"


def test_explainability_provenance_normalizes_sha256_to_lowercase():
    provenance = make_provenance(
        artifact_sha256=ARTIFACT_SHA256.upper(),
    )

    assert provenance.artifact_sha256 == ARTIFACT_SHA256


@pytest.mark.parametrize(
    "sha256",
    [
        "",
        "abc",
        "g" * 64,
        "a" * 63,
        "a" * 65,
    ],
)
def test_explainability_provenance_rejects_invalid_artifact_sha256(sha256):
    with pytest.raises(ValueError, match="artifact_sha256"):
        make_provenance(artifact_sha256=sha256)


def test_explainability_provenance_accepts_none_artifact_sha256():
    provenance = make_provenance(artifact_sha256=None)

    assert provenance.artifact_sha256 is None


def test_explainability_provenance_accepts_legacy_missing_versions():
    provenance = make_provenance(
        code_version=None,
        generator_version=None,
        dataset_version=None,
        model_version=None,
        parent_experiment_id=None,
        artifact_path=None,
        artifact_sha256=None,
    )

    assert provenance.dataset_fingerprint == FINGERPRINT
    assert provenance.dataset_version is None
    assert provenance.model_version is None


def test_explainability_provenance_rejects_empty_required_fields():
    with pytest.raises(ValueError, match="experiment_id"):
        make_provenance(experiment_id=" ")


def test_explainability_provenance_rejects_non_string_optional_fields():
    with pytest.raises(TypeError, match="model_version"):
        make_provenance(model_version=1.2)


def test_explainability_provenance_is_immutable():
    provenance = make_provenance()

    with pytest.raises(FrozenInstanceError):
        provenance.model_version = "2.0.0"


def test_explainability_provenance_round_trip():
    provenance = make_provenance()

    restored = ExplainabilityProvenance.from_dict(provenance.to_dict())

    assert restored == provenance


# ---------------------------------------------------------------------------
# MLExplainabilityReport
# ---------------------------------------------------------------------------


def test_report_is_created_successfully():
    report = make_report()

    assert report.experiment_id == "experiment-001"
    assert report.task_type is MLTaskType.CLASSIFICATION
    assert report.schema_version == EXPLAINABILITY_SCHEMA_VERSION
    assert report.selection is not None
    assert report.feature_importance is not None
    assert len(report.diagnostics) == 1
    assert len(report.evidence) == 1
    assert len(report.limitations) == 1


def test_report_accepts_string_task_type():
    report = make_report(task_type="regression")

    assert report.task_type is MLTaskType.REGRESSION


def test_report_normalizes_diagnostic_collections_to_tuples():
    report = make_report(
        diagnostics=[make_diagnostic()],
        evidence=[make_evidence()],
        limitations=[make_limitation()],
    )

    assert isinstance(report.diagnostics, tuple)
    assert isinstance(report.evidence, tuple)
    assert isinstance(report.limitations, tuple)


def test_report_rejects_invalid_task_type():
    with pytest.raises(ValueError, match="task_type"):
        make_report(task_type="clustering")


def test_report_rejects_invalid_selection_type():
    with pytest.raises(TypeError, match="selection"):
        make_report(selection={"selected_model": "model"})


def test_report_rejects_invalid_importance_type():
    with pytest.raises(TypeError, match="feature_importance"):
        make_report(feature_importance={"method": "shap"})


def test_report_rejects_invalid_provenance_type():
    with pytest.raises(TypeError, match="provenance"):
        make_report(provenance={"experiment_id": "experiment-001"})


def test_report_rejects_provenance_for_another_experiment():
    provenance = make_provenance(experiment_id="another-experiment")

    with pytest.raises(ValueError, match="provenance.experiment_id"):
        make_report(provenance=provenance)


def test_report_rejects_invalid_diagnostic_objects():
    with pytest.raises(TypeError, match="DiagnosticReport"):
        make_report(diagnostics=("diagnostic",))


def test_report_rejects_invalid_evidence_objects():
    with pytest.raises(TypeError, match="ExplanationEvidence"):
        make_report(evidence=("evidence",))


def test_report_rejects_invalid_limitation_objects():
    with pytest.raises(TypeError, match="ExplainabilityLimitation"):
        make_report(limitations=("limitation",))


def test_report_rejects_duplicate_diagnostic_ids():
    first = make_diagnostic()
    second = make_diagnostic(
        category="calibration",
    )

    with pytest.raises(ValueError, match="identificadores duplicados"):
        make_report(diagnostics=(first, second))


def test_report_rejects_duplicate_evidence_ids():
    first = make_evidence()
    second = make_evidence(
        metric_name="roc_auc",
    )

    with pytest.raises(ValueError, match="identificadores duplicados"):
        make_report(evidence=(first, second))


def test_report_requires_at_least_one_explanatory_section():
    with pytest.raises(ValueError, match="ao menos uma seção"):
        make_report(
            selection=None,
            feature_importance=None,
            diagnostics=(),
            evidence=(),
            limitations=(),
            provenance=None,
        )


@pytest.mark.parametrize(
    "schema_version",
    [
        0,
        2,
        True,
    ],
)
def test_report_rejects_unsupported_schema_version(schema_version):
    with pytest.raises((TypeError, ValueError), match="schema_version|Versão"):
        make_report(schema_version=schema_version)


def test_report_rejects_non_string_experiment_id():
    with pytest.raises(TypeError, match="experiment_id"):
        make_report(experiment_id=123)


def test_report_is_immutable():
    report = make_report()

    with pytest.raises(FrozenInstanceError):
        report.summary = "Alterado"


# ---------------------------------------------------------------------------
# Serialização e reconstrução do relatório
# ---------------------------------------------------------------------------


def test_report_to_dict_contains_all_sections():
    payload = make_report().to_dict()

    assert payload["schema_version"] == 1
    assert payload["selection"]["selected_model"] == "logistic_regression"
    assert payload["feature_importance"]["method"] == (
        "temporal_permutation_importance"
    )
    assert len(payload["diagnostics"]) == 1
    assert len(payload["evidence"]) == 1
    assert len(payload["limitations"]) == 1
    assert payload["provenance"]["artifact_sha256"] == ARTIFACT_SHA256


def test_report_to_dict_returns_detached_data():
    report = make_report()

    payload = report.to_dict()

    payload["diagnostics"][0]["metrics"]["nested"]["values"].append(999)
    payload["selection"]["candidates"][0]["window_scores"]["window-1"] = 0.0

    assert report.diagnostics[0].metrics["nested"]["values"] == (1, 2)
    assert report.selection.candidates[0].window_scores["window-1"] == 0.90


def test_report_to_json_returns_deterministic_json():
    report = make_report()

    first = report.to_json()
    second = report.to_json()

    assert first == second
    assert isinstance(json.loads(first), dict)


def test_report_to_json_rejects_non_standard_numbers():
    report = make_report()

    payload = report.to_dict()
    payload["diagnostics"][0]["metrics"]["invalid"] = float("nan")

    with pytest.raises(ValueError):
        json.dumps(payload, allow_nan=False)


def test_report_round_trip_through_dict():
    report = make_report()

    restored = MLExplainabilityReport.from_dict(report.to_dict())

    assert restored == report


def test_report_round_trip_through_json():
    report = make_report()

    serialized = report.to_json()
    restored = MLExplainabilityReport.from_json(serialized)

    assert restored == report


def test_report_from_json_rejects_invalid_json():
    with pytest.raises(ValueError, match="JSON de explicabilidade inválido"):
        MLExplainabilityReport.from_json("{invalid json")


def test_report_from_json_rejects_empty_string():
    with pytest.raises(ValueError, match="JSON vazio"):
        MLExplainabilityReport.from_json(" ")


def test_report_from_json_rejects_non_string_input():
    with pytest.raises(TypeError, match="string JSON"):
        MLExplainabilityReport.from_json({})


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        '"text"',
        "123",
        "null",
    ],
)
def test_report_from_json_rejects_non_object_json(payload):
    with pytest.raises(ValueError, match="deve ser um objeto"):
        MLExplainabilityReport.from_json(payload)


def test_report_from_json_rejects_duplicate_keys():
    payload = """
    {
        "schema_version": 1,
        "schema_version": 1,
        "experiment_id": "experiment-001",
        "task_type": "classification",
        "summary": "Resumo",
        "selection": null,
        "feature_importance": null,
        "diagnostics": [
            {
                "diagnostic_id": "diagnostic-001",
                "category": "errors",
                "summary": "Análise de erros"
            }
        ],
        "evidence": [],
        "limitations": [],
        "provenance": null
    }
    """

    with pytest.raises(ValueError, match="chave duplicada"):
        MLExplainabilityReport.from_json(payload)


def test_report_from_json_rejects_nan():
    payload = """
    {
        "schema_version": 1,
        "experiment_id": "experiment-001",
        "task_type": "classification",
        "summary": "Resumo",
        "selection": null,
        "feature_importance": null,
        "diagnostics": [
            {
                "diagnostic_id": "diagnostic-001",
                "category": "errors",
                "summary": "Análise de erros",
                "metrics": {
                    "mae": NaN
                }
            }
        ],
        "evidence": [],
        "limitations": [],
        "provenance": null
    }
    """

    with pytest.raises(ValueError, match="constante numérica inválida"):
        MLExplainabilityReport.from_json(payload)


def test_report_from_json_rejects_infinity():
    payload = """
    {
        "schema_version": 1,
        "experiment_id": "experiment-001",
        "task_type": "classification",
        "summary": "Resumo",
        "selection": null,
        "feature_importance": null,
        "diagnostics": [
            {
                "diagnostic_id": "diagnostic-001",
                "category": "errors",
                "summary": "Análise de erros",
                "metrics": {
                    "mae": Infinity
                }
            }
        ],
        "evidence": [],
        "limitations": [],
        "provenance": null
    }
    """

    with pytest.raises(ValueError, match="constante numérica inválida"):
        MLExplainabilityReport.from_json(payload)


def test_report_from_dict_rejects_unknown_top_level_fields():
    payload = make_report().to_dict()
    payload["unexpected"] = True

    with pytest.raises(ValueError, match="desconhecidos"):
        MLExplainabilityReport.from_dict(payload)


def test_report_from_dict_rejects_missing_required_fields():
    with pytest.raises(ValueError, match="obrigatórios"):
        MLExplainabilityReport.from_dict(
            {
                "schema_version": 1,
                "experiment_id": "experiment-001",
            }
        )


def test_report_from_dict_rejects_unknown_nested_fields():
    payload = make_report().to_dict()
    payload["selection"]["unknown_selection_field"] = True

    with pytest.raises(ValueError, match="desconhecidos"):
        MLExplainabilityReport.from_dict(payload)


# ---------------------------------------------------------------------------
# Proteção contra estruturas JSON circulares
# ---------------------------------------------------------------------------


def test_diagnostic_report_rejects_circular_json_structure():
    circular = []
    circular.append(circular)

    with pytest.raises(ValueError, match="referência circular"):
        make_diagnostic(metrics={"circular": circular})


def test_explanation_evidence_rejects_circular_json_structure():
    circular = {}
    circular["self"] = circular

    with pytest.raises(ValueError, match="referência circular"):
        make_evidence(value=circular)
