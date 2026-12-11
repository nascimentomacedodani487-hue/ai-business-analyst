"""Diagnósticos quantitativos para experimentos de Machine Learning.

Responsabilidades:
- Analisar resíduos e erros de modelos de regressão.
- Identificar observações extremas com métodos robustos.
- Avaliar erros de classificação binária.
- Investigar erros de forecasting por cidade e janela temporal.
- Produzir DiagnosticReport compatíveis com a persistência de explicabilidade.

Convenções:
- Resíduo = valor real - valor previsto.
- Resíduo positivo indica subestimação.
- Resíduo negativo indica superestimação.
- Segmentações são calculadas exclusivamente sobre as observações recebidas.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite, sqrt
from typing import Any

import numpy as np

from .explainability import DiagnosticReport

# ---------------------------------------------------------------------------
# Validação de entradas numéricas
# ---------------------------------------------------------------------------


def _numeric_vector(
    values: Any,
    *,
    field_name: str,
) -> np.ndarray:
    """Valida e converte uma coleção unidimensional de valores numéricos."""

    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{field_name} deve ser uma coleção numérica.") from exc

    # Um escalar isolado não representa uma coleção numérica.
    if raw.ndim == 0:
        raise TypeError(f"{field_name} deve ser uma coleção numérica.")

    if raw.ndim != 1:
        raise ValueError(f"{field_name} deve ser unidimensional.")

    if raw.size == 0:
        raise ValueError(f"{field_name} não pode estar vazio.")

    if raw.dtype.kind == "O":
        for index, value in enumerate(raw):
            normalized = value.item() if isinstance(value, np.generic) else value

            if isinstance(normalized, bool) or not isinstance(
                normalized,
                (int, float),
            ):
                raise TypeError(f"{field_name}[{index}] deve ser numérico.")

    elif raw.dtype.kind not in {"i", "u", "f"}:
        raise TypeError(f"{field_name} deve conter somente números reais.")

    try:
        normalized = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{field_name} deve conter somente números reais.") from exc

    if not np.isfinite(normalized).all():
        raise ValueError(f"{field_name} contém valores não finitos.")

    return normalized


def _numeric_pair(
    y_true: Any,
    y_pred: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Valida valores reais e previstos com dimensões e tamanhos idênticos."""

    actual = _numeric_vector(
        y_true,
        field_name="y_true",
    )
    predicted = _numeric_vector(
        y_pred,
        field_name="y_pred",
    )

    if actual.size != predicted.size:
        raise ValueError(
            "y_true e y_pred devem possuir a mesma quantidade de observações."
        )

    return actual, predicted


def _positive_finite_number(
    value: Any,
    *,
    field_name: str,
) -> float:
    """Valida um parâmetro numérico estritamente positivo."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} deve ser numérico.")

    normalized = float(value)

    if not isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{field_name} deve ser positivo e finito.")

    return normalized


# ---------------------------------------------------------------------------
# Segmentação
# ---------------------------------------------------------------------------


def _normalize_segment_labels(
    segments: Mapping[str, Any] | None,
    *,
    sample_count: int,
) -> dict[str, np.ndarray]:
    """Valida rótulos de segmentação alinhados às observações."""

    if segments is None:
        return {}

    if not isinstance(segments, Mapping):
        raise TypeError("segments deve ser um mapeamento.")

    normalized_segments: dict[str, np.ndarray] = {}

    for dimension, values in segments.items():
        if not isinstance(dimension, str) or not dimension.strip():
            raise ValueError(
                "Os nomes das dimensões de segmentação não podem ser vazios."
            )

        normalized_dimension = dimension.strip()

        if normalized_dimension in normalized_segments:
            raise ValueError(
                f"Dimensão de segmentação duplicada: {normalized_dimension}."
            )

        try:
            labels = np.asarray(values, dtype=object)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Os rótulos da dimensão '{normalized_dimension}' são inválidos."
            ) from exc

        if labels.ndim != 1 or labels.size != sample_count:
            raise ValueError(
                f"A dimensão '{normalized_dimension}' deve possuir "
                f"exatamente {sample_count} rótulos unidimensionais."
            )

        normalized_labels: list[str] = []

        for index, label in enumerate(labels):
            if isinstance(label, np.generic):
                label = label.item()

            if not isinstance(label, str):
                raise TypeError(
                    f"O rótulo {index} da dimensão "
                    f"'{normalized_dimension}' deve ser uma string."
                )

            normalized_label = label.strip()

            if not normalized_label:
                raise ValueError(
                    f"O rótulo {index} da dimensão '{normalized_dimension}' está vazio."
                )

            normalized_labels.append(normalized_label)

        normalized_segments[normalized_dimension] = np.asarray(
            normalized_labels,
            dtype=object,
        )

    return normalized_segments


# ---------------------------------------------------------------------------
# Métricas contínuas
# ---------------------------------------------------------------------------


def _stable_rmse(errors: np.ndarray) -> float:
    """Calcula RMSE reduzindo o risco de overflow na elevação ao quadrado."""

    absolute_errors = np.abs(errors)
    maximum = float(np.max(absolute_errors))

    if maximum == 0.0:
        return 0.0

    scaled = absolute_errors / maximum
    return maximum * sqrt(float(np.mean(scaled**2)))


def _continuous_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, Any]:
    """Calcula métricas básicas de erro para uma amostra numérica."""

    errors = actual - predicted
    absolute_errors = np.abs(errors)

    denominator = float(np.sum(np.abs(actual)))
    wape = float(np.sum(absolute_errors) / denominator) if denominator > 0.0 else None

    return {
        "sample_count": int(actual.size),
        "mae": float(np.mean(absolute_errors)),
        "rmse": _stable_rmse(errors),
        "wape": wape,
        "mean_residual": float(np.mean(errors)),
        "median_residual": float(np.median(errors)),
        "p90_absolute_error": float(np.quantile(absolute_errors, 0.90)),
        "p95_absolute_error": float(np.quantile(absolute_errors, 0.95)),
        "max_absolute_error": float(np.max(absolute_errors)),
    }


def _continuous_segment_summary(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, Any]:
    """Produz um resumo compacto de erros para um segmento."""

    metrics = _continuous_metrics(actual, predicted)

    return {
        "sample_count": metrics["sample_count"],
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "wape": metrics["wape"],
        "mean_residual": metrics["mean_residual"],
        "p90_absolute_error": metrics["p90_absolute_error"],
    }


def _continuous_segment_reports(
    actual: np.ndarray,
    predicted: np.ndarray,
    segments: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Calcula métricas independentes para cada grupo de cada dimensão."""

    reports: dict[str, Any] = {}

    for dimension, labels in segments.items():
        grouped: dict[str, Any] = {}

        # dict preserva a ordem da primeira ocorrência de cada grupo.
        for label in dict.fromkeys(labels.tolist()):
            mask = labels == label

            grouped[label] = _continuous_segment_summary(
                actual[mask],
                predicted[mask],
            )

        reports[dimension] = grouped

    return reports


# ---------------------------------------------------------------------------
# Anomalias em resíduos
# ---------------------------------------------------------------------------


def _residual_anomaly_metrics(
    residuals: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Detecta resíduos extremos utilizando medidas robustas.

    Método principal:
    - Mediana absoluta dos desvios (MAD).
    - Modified Z-score com fator de normalização 0.6745.
    - Limiar padrão de 3.5.

    Fallback:
    - Quando MAD é zero, utiliza os limites de Tukey com 1.5 IQR.
    - Quando MAD e IQR são zero, sinaliza valores diferentes da mediana.

    A identificação é exploratória e não implica que um registro seja
    inválido ou que exista uma causa operacional específica.
    """

    median = float(np.median(residuals))
    absolute_deviations = np.abs(residuals - median)
    mad = float(np.median(absolute_deviations))

    if mad > 0.0:
        modified_z_scores = 0.6745 * absolute_deviations / mad
        anomaly_mask = modified_z_scores > threshold
        detection_method = "modified_z_score_mad"
        applied_threshold = threshold

    else:
        q1, q3 = np.quantile(residuals, [0.25, 0.75])
        interquartile_range = float(q3 - q1)

        if interquartile_range > 0.0:
            lower_bound = float(q1 - 1.5 * interquartile_range)
            upper_bound = float(q3 + 1.5 * interquartile_range)

            anomaly_mask = (residuals < lower_bound) | (residuals > upper_bound)
            detection_method = "tukey_iqr_fallback"
            applied_threshold = 1.5

        else:
            anomaly_mask = ~np.isclose(
                residuals,
                median,
                rtol=1e-9,
                atol=1e-12,
            )
            detection_method = "median_deviation_fallback"
            applied_threshold = 0.0

    anomaly_count = int(np.count_nonzero(anomaly_mask))

    return {
        "residual_median": median,
        "residual_mad": mad,
        "anomaly_count": anomaly_count,
        "anomaly_rate": float(anomaly_count / residuals.size),
        "anomaly_detection_method": detection_method,
        "anomaly_threshold": float(applied_threshold),
    }


# ---------------------------------------------------------------------------
# Classificação
# ---------------------------------------------------------------------------


def _normalize_label(
    value: Any,
    *,
    field_name: str,
) -> str | int | float | bool:
    """Valida um rótulo escalar de classificação."""

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, bool):
        return value

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{field_name} deve ser finito.")
        return value

    if isinstance(value, str):
        normalized = value.strip()

        if not normalized:
            raise ValueError(f"{field_name} não pode estar vazio.")

        return normalized

    raise TypeError(f"{field_name} deve ser string, inteiro, float ou booleano.")


def _label_vector(
    values: Any,
    *,
    field_name: str,
) -> list[str | int | float | bool]:
    """Valida uma coleção unidimensional de rótulos."""

    try:
        raw = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{field_name} deve ser uma coleção de rótulos.") from exc

    if raw.ndim != 1:
        raise ValueError(f"{field_name} deve ser unidimensional.")

    if raw.size == 0:
        raise ValueError(f"{field_name} não pode estar vazio.")

    return [
        _normalize_label(
            value,
            field_name=f"{field_name}[{index}]",
        )
        for index, value in enumerate(raw)
    ]


def _unique_labels(
    values: list[str | int | float | bool],
) -> list[str | int | float | bool]:
    """Retorna rótulos únicos preservando a ordem de ocorrência."""

    unique: list[str | int | float | bool] = []

    for value in values:
        if not any(value == existing for existing in unique):
            unique.append(value)

    return unique


def _binary_classification_metrics(
    actual: list[str | int | float | bool],
    predicted: list[str | int | float | bool],
    *,
    positive_label: str | int | float | bool,
) -> dict[str, Any]:
    """Calcula métricas de classificação binária."""

    actual_positive = np.fromiter(
        (value == positive_label for value in actual),
        dtype=bool,
        count=len(actual),
    )
    predicted_positive = np.fromiter(
        (value == positive_label for value in predicted),
        dtype=bool,
        count=len(predicted),
    )

    tp = int(np.count_nonzero(actual_positive & predicted_positive))
    tn = int(np.count_nonzero(~actual_positive & ~predicted_positive))
    fp = int(np.count_nonzero(~actual_positive & predicted_positive))
    fn = int(np.count_nonzero(actual_positive & ~predicted_positive))

    sample_count = len(actual)
    correct = tp + tn

    precision_denominator = tp + fp
    recall_denominator = tp + fn
    specificity_denominator = tn + fp
    f1_denominator = 2 * tp + fp + fn

    precision = float(tp / precision_denominator) if precision_denominator else None
    recall = float(tp / recall_denominator) if recall_denominator else None
    specificity = (
        float(tn / specificity_denominator) if specificity_denominator else None
    )
    f1 = float(2 * tp / f1_denominator) if f1_denominator else None
    false_positive_rate = (
        float(fp / specificity_denominator) if specificity_denominator else None
    )
    false_negative_rate = float(fn / recall_denominator) if recall_denominator else None

    return {
        "sample_count": sample_count,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": float(correct / sample_count),
        "error_rate": float((fp + fn) / sample_count),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
    }


def _classification_segment_reports(
    actual: list[str | int | float | bool],
    predicted: list[str | int | float | bool],
    segments: Mapping[str, np.ndarray],
    *,
    positive_label: str | int | float | bool,
) -> dict[str, Any]:
    """Calcula métricas de classificação para grupos independentes."""

    reports: dict[str, Any] = {}

    actual_array = np.asarray(actual, dtype=object)
    predicted_array = np.asarray(predicted, dtype=object)

    for dimension, labels in segments.items():
        grouped: dict[str, Any] = {}

        for label in dict.fromkeys(labels.tolist()):
            mask = labels == label

            grouped[label] = _binary_classification_metrics(
                actual_array[mask].tolist(),
                predicted_array[mask].tolist(),
                positive_label=positive_label,
            )

        reports[dimension] = grouped

    return reports


# ---------------------------------------------------------------------------
# Diagnóstico de regressão
# ---------------------------------------------------------------------------


def build_regression_diagnostic(
    y_true: Any,
    y_pred: Any,
    *,
    diagnostic_id: str = "regression-residual-analysis",
    segments: Mapping[str, Any] | None = None,
    anomaly_threshold: float = 3.5,
) -> DiagnosticReport:
    """Cria um diagnóstico de resíduos para uma tarefa de regressão.

    Os resíduos são definidos como valor real menos valor previsto.

    A análise apresenta:
    - MAE, RMSE e WAPE.
    - Viés médio e mediano dos resíduos.
    - Quantis dos erros absolutos.
    - Desvio padrão e MAD dos resíduos.
    - Identificação robusta de observações extremas.
    - Métricas agregadas por segmento opcional.

    Args:
        y_true: Valores observados.
        y_pred: Valores previstos pelo modelo.
        diagnostic_id: Identificador único do diagnóstico no relatório.
        segments: Rótulos opcionais por dimensão, como cidade ou janela.
        anomaly_threshold: Limiar do modified Z-score quando MAD > 0.

    Returns:
        DiagnosticReport imutável e compatível com persistência JSON.
    """

    actual, predicted = _numeric_pair(y_true, y_pred)
    normalized_threshold = _positive_finite_number(
        anomaly_threshold,
        field_name="anomaly_threshold",
    )

    residuals = actual - predicted

    metrics = _continuous_metrics(actual, predicted)
    metrics.update(
        {
            "mean_absolute_residual": float(np.mean(np.abs(residuals))),
            "residual_std": float(np.std(residuals)),
            "residual_definition": "actual_minus_predicted",
            "positive_residual_interpretation": "underprediction",
        }
    )
    metrics.update(
        _residual_anomaly_metrics(
            residuals,
            threshold=normalized_threshold,
        )
    )

    normalized_segments = _normalize_segment_labels(
        segments,
        sample_count=actual.size,
    )

    segment_reports = _continuous_segment_reports(
        actual,
        predicted,
        normalized_segments,
    )

    findings = [
        "Resíduos são calculados como valor real menos valor previsto.",
        "Resíduos positivos indicam subestimação; resíduos negativos indicam superestimação.",
    ]

    mean_residual = metrics["mean_residual"]

    if mean_residual > 0:
        findings.append(
            "O viés médio indica tendência de subestimação nas observações avaliadas."
        )
    elif mean_residual < 0:
        findings.append(
            "O viés médio indica tendência de superestimação nas observações avaliadas."
        )
    else:
        findings.append("O viés médio dos resíduos é aproximadamente zero.")

    anomaly_count = metrics["anomaly_count"]

    if anomaly_count:
        findings.append(
            f"Foram identificadas {anomaly_count} observações extremas "
            "pelo método robusto informado nas métricas."
        )
    else:
        findings.append(
            "O método robusto selecionado não identificou observações extremas."
        )

    return DiagnosticReport(
        diagnostic_id=diagnostic_id,
        category="regression_residual_analysis",
        summary=(
            "Análise quantitativa dos resíduos, magnitude dos erros, "
            "viés e observações extremas."
        ),
        metrics=metrics,
        segments=segment_reports,
        sample_count=int(actual.size),
        findings=tuple(findings),
    )


# ---------------------------------------------------------------------------
# Diagnóstico de classificação binária
# ---------------------------------------------------------------------------


def build_classification_diagnostic(
    y_true: Any,
    y_pred: Any,
    *,
    positive_label: str | int | float | bool = 1,
    diagnostic_id: str = "classification-error-analysis",
    segments: Mapping[str, Any] | None = None,
) -> DiagnosticReport:
    """Cria um diagnóstico de erros para classificação binária.

    A matriz de confusão é calculada a partir dos rótulos reais e previstos.

    Não utiliza probabilidades ou recalibra limiares. Essas análises
    permanecem independentes e podem ser acrescentadas como diagnósticos
    específicos de calibração.

    Args:
        y_true: Rótulos reais.
        y_pred: Rótulos previstos.
        positive_label: Rótulo que representa a classe positiva.
        diagnostic_id: Identificador único do diagnóstico.
        segments: Rótulos opcionais, como cidade ou janela de validação.

    Returns:
        DiagnosticReport com matriz de confusão e taxas de erro.
    """

    actual = _label_vector(
        y_true,
        field_name="y_true",
    )
    predicted = _label_vector(
        y_pred,
        field_name="y_pred",
    )

    if len(actual) != len(predicted):
        raise ValueError(
            "y_true e y_pred devem possuir a mesma quantidade de observações."
        )

    normalized_positive = _normalize_label(
        positive_label,
        field_name="positive_label",
    )

    classes = _unique_labels(actual + predicted)

    if len(classes) != 2:
        raise ValueError(
            "A classificação deve possuir exatamente duas classes distintas."
        )

    if not any(normalized_positive == label for label in classes):
        raise ValueError("positive_label deve estar presente em y_true ou y_pred.")

    negative_label = next(label for label in classes if label != normalized_positive)

    metrics = _binary_classification_metrics(
        actual,
        predicted,
        positive_label=normalized_positive,
    )

    metrics["positive_label"] = str(normalized_positive)
    metrics["negative_label"] = str(negative_label)

    normalized_segments = _normalize_segment_labels(
        segments,
        sample_count=len(actual),
    )

    segment_reports = _classification_segment_reports(
        actual,
        predicted,
        normalized_segments,
        positive_label=normalized_positive,
    )

    findings = [
        "O diagnóstico utiliza exclusivamente os rótulos reais e previstos.",
        (
            f"A classe positiva é '{normalized_positive}' e "
            f"a classe negativa é '{negative_label}'."
        ),
    ]

    false_positives = metrics["false_positive"]
    false_negatives = metrics["false_negative"]

    if false_positives > false_negatives:
        findings.append(
            "Foram observados mais falsos positivos do que falsos negativos."
        )
    elif false_negatives > false_positives:
        findings.append(
            "Foram observados mais falsos negativos do que falsos positivos."
        )
    else:
        findings.append(
            "As quantidades de falsos positivos e falsos negativos são iguais."
        )

    return DiagnosticReport(
        diagnostic_id=diagnostic_id,
        category="classification_error_analysis",
        summary=(
            "Análise da matriz de confusão, taxas de erro e comportamento por segmento."
        ),
        metrics=metrics,
        segments=segment_reports,
        sample_count=len(actual),
        findings=tuple(findings),
    )


# ---------------------------------------------------------------------------
# Diagnóstico de forecasting
# ---------------------------------------------------------------------------


def build_forecasting_diagnostic(
    y_true: Any,
    y_pred: Any,
    *,
    city_labels: Any | None = None,
    validation_window_labels: Any | None = None,
    diagnostic_id: str = "forecasting-error-analysis",
) -> DiagnosticReport:
    """Cria um diagnóstico de erros de forecasting por cidade e janela.

    A análise utiliza as observações previstas nos períodos recebidos.
    Não reordena dados nem realiza novas previsões.

    Além das métricas globais, permite comparar:
    - Erros por cidade.
    - Erros por janela temporal de validação.
    - Dispersão de MAE entre janelas.
    - Variação do viés médio entre janelas.

    Os rótulos de janela devem preservar a ordem temporal fornecida
    pelo chamador na primeira ocorrência de cada janela.

    Args:
        y_true: Valores reais observados.
        y_pred: Valores previstos.
        city_labels: Cidade correspondente a cada observação.
        validation_window_labels: Janela temporal de validação.
        diagnostic_id: Identificador único do diagnóstico.

    Returns:
        DiagnosticReport com erros globais, por cidade e por janela.
    """

    actual, predicted = _numeric_pair(y_true, y_pred)

    segments: dict[str, Any] = {}

    if city_labels is not None:
        segments["city"] = city_labels

    if validation_window_labels is not None:
        segments["validation_window"] = validation_window_labels

    normalized_segments = _normalize_segment_labels(
        segments,
        sample_count=actual.size,
    )

    metrics = _continuous_metrics(actual, predicted)

    residuals = actual - predicted

    city_labels_array = normalized_segments.get("city")
    window_labels_array = normalized_segments.get("validation_window")

    metrics.update(
        {
            "mean_absolute_residual": float(np.mean(np.abs(residuals))),
            "residual_std": float(np.std(residuals)),
            "residual_definition": "actual_minus_predicted",
            "positive_residual_interpretation": "underforecast",
            "city_count": (
                len(dict.fromkeys(city_labels_array.tolist()))
                if city_labels_array is not None
                else 0
            ),
            "validation_window_count": (
                len(dict.fromkeys(window_labels_array.tolist()))
                if window_labels_array is not None
                else 0
            ),
        }
    )

    segment_reports = _continuous_segment_reports(
        actual,
        predicted,
        normalized_segments,
    )

    window_reports = segment_reports.get(
        "validation_window",
        {},
    )

    if len(window_reports) > 0:
        window_maes = np.asarray(
            [report["mae"] for report in window_reports.values()],
            dtype=np.float64,
        )

        window_biases = np.asarray(
            [report["mean_residual"] for report in window_reports.values()],
            dtype=np.float64,
        )

        metrics["validation_window_mae_mean"] = float(np.mean(window_maes))
        metrics["validation_window_mae_std"] = float(np.std(window_maes))
        metrics["validation_window_mae_range"] = float(
            np.max(window_maes) - np.min(window_maes)
        )
        metrics["validation_window_bias_range"] = float(
            np.max(window_biases) - np.min(window_biases)
        )

    else:
        metrics["validation_window_mae_mean"] = None
        metrics["validation_window_mae_std"] = None
        metrics["validation_window_mae_range"] = None
        metrics["validation_window_bias_range"] = None

    findings = [
        "Resíduos são calculados como valor real menos valor previsto.",
        "Resíduos positivos indicam subestimação da demanda ou do valor previsto.",
        "As métricas por segmento utilizam somente as observações recebidas.",
    ]

    if window_reports:
        findings.append(
            "A dispersão de MAE entre janelas permite observar "
            "a estabilidade temporal do erro."
        )

        window_range = metrics["validation_window_mae_range"]

        findings.append(
            f"A amplitude do MAE entre as janelas avaliadas foi {window_range:.6f}."
        )

    if "city" in segment_reports:
        findings.append("O diagnóstico apresenta métricas independentes por cidade.")

    return DiagnosticReport(
        diagnostic_id=diagnostic_id,
        category="forecasting_error_analysis",
        summary=(
            "Análise de erros de previsão, viés e estabilidade "
            "entre janelas temporais e cidades."
        ),
        metrics=metrics,
        segments=segment_reports,
        sample_count=int(actual.size),
        findings=tuple(findings),
    )


__all__ = [
    "build_classification_diagnostic",
    "build_forecasting_diagnostic",
    "build_regression_diagnostic",
]
