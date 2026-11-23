"""Métricas de avaliação para experimentos de Machine Learning.

Responsabilidades:
- Calcular métricas para problemas de classificação binária.
- Avaliar modelos com classes desbalanceadas.
- Calcular métricas baseadas em previsões e scores.
- Avaliar probabilidades quando disponíveis.
- Converter probabilidades em classes com limiar configurável.

Métricas implementadas:
- Accuracy.
- Balanced Accuracy.
- Precision.
- Recall.
- F1-score.
- Specificity.
- Negative Predictive Value.
- Matthews Correlation Coefficient.
- ROC-AUC.
- Average Precision.
- Brier Score.
- Log Loss.

Average Precision é utilizada como resumo da curva Precision-Recall.
Ela não deve ser confundida com a integração trapezoidal da curva.

Este módulo não realiza treinamento, pré-processamento ou acesso ao banco.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Validação dos vetores
# ---------------------------------------------------------------------------


def _as_1d_array(values: Any, field_name: str) -> np.ndarray:
    """Converte uma entrada em vetor NumPy unidimensional válido."""

    if isinstance(values, pd.Series):
        array = values.to_numpy()
    else:
        try:
            array = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"'{field_name}' deve ser uma sequência unidimensional."
            ) from exc

    if array.ndim != 1:
        raise ValueError(f"'{field_name}' deve ser unidimensional.")

    if array.size == 0:
        raise ValueError(f"'{field_name}' não pode estar vazio.")

    if pd.isna(array).any():
        raise ValueError(f"'{field_name}' não pode conter valores ausentes.")

    return array


def _as_float_vector(values: Any, field_name: str) -> np.ndarray:
    """Converte scores ou probabilidades em vetor float finito."""

    array = _as_1d_array(values, field_name)

    try:
        normalized = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"'{field_name}' deve conter valores numéricos.") from exc

    if not np.isfinite(normalized).all():
        raise ValueError(f"'{field_name}' deve conter somente valores finitos.")

    return normalized


def _validate_binary_labels(
    positive_label: Any,
    negative_label: Any,
) -> None:
    """Verifica se os rótulos positivo e negativo são distintos."""

    try:
        are_equal = bool(positive_label == negative_label)
    except (TypeError, ValueError) as exc:
        raise TypeError("Os rótulos devem ser valores escalares comparáveis.") from exc

    if are_equal:
        raise ValueError("'positive_label' e 'negative_label' devem ser distintos.")


def _validate_label_membership(
    labels: np.ndarray,
    *,
    field_name: str,
    positive_label: Any,
    negative_label: Any,
) -> None:
    """Garante que todos os rótulos pertençam às duas classes esperadas."""

    valid = np.fromiter(
        (value == positive_label or value == negative_label for value in labels),
        dtype=bool,
        count=len(labels),
    )

    if not valid.all():
        invalid_values = pd.unique(labels[~valid])[:5].tolist()

        raise ValueError(
            f"'{field_name}' contém classes diferentes de "
            f"{negative_label!r} e {positive_label!r}: {invalid_values}."
        )


# ---------------------------------------------------------------------------
# Métricas de classificação binária
# ---------------------------------------------------------------------------


def calculate_classification_metrics(
    y_true: Any,
    y_pred: Any,
    *,
    y_score: Any | None = None,
    y_probability: Any | None = None,
    positive_label: Any = 1,
    negative_label: Any = 0,
) -> dict[str, float | int | None]:
    """Calcula métricas para um experimento de classificação binária.

    Args:
        y_true: Classes verdadeiras.
        y_pred: Classes previstas pelo modelo ou por um limiar escolhido.
        y_score: Scores contínuos associados à classe positiva.
            Pode receber decision_function() ou probabilidades.
            Utilizado para ROC-AUC e Average Precision.
        y_probability: Probabilidades estimadas da classe positiva,
            obrigatoriamente no intervalo [0, 1].
            Utilizadas para Brier Score e Log Loss.
        positive_label: Identificador da classe positiva. Padrão: 1.
        negative_label: Identificador da classe negativa. Padrão: 0.

    Returns:
        Dicionário contendo métricas, contagens da matriz de confusão
        e suporte de cada classe.

        ROC-AUC, Average Precision e Balanced Accuracy retornam None
        quando não existem observações das duas classes na partição.

        Recall e Specificity retornam None quando não há observações
        da respectiva classe.

        Brier Score e Log Loss retornam None quando probabilidades
        não são fornecidas.

    Raises:
        TypeError: Quando os dados ou scores possuem tipos inválidos.
        ValueError: Quando os vetores são incompatíveis, contêm ausências
            ou apresentam classes diferentes das esperadas.
    """

    _validate_binary_labels(positive_label, negative_label)

    actual = _as_1d_array(y_true, "y_true")
    predicted = _as_1d_array(y_pred, "y_pred")

    if len(actual) != len(predicted):
        raise ValueError("'y_true' e 'y_pred' devem possuir o mesmo tamanho.")

    _validate_label_membership(
        actual,
        field_name="y_true",
        positive_label=positive_label,
        negative_label=negative_label,
    )

    _validate_label_membership(
        predicted,
        field_name="y_pred",
        positive_label=positive_label,
        negative_label=negative_label,
    )

    actual_binary = np.equal(actual, positive_label).astype(np.int8)
    predicted_binary = np.equal(predicted, positive_label).astype(np.int8)

    scores = None

    if y_score is not None:
        scores = _as_float_vector(y_score, "y_score")

        if len(scores) != len(actual):
            raise ValueError("'y_score' deve possuir o mesmo tamanho de 'y_true'.")

    probabilities = None

    if y_probability is not None:
        probabilities = _as_float_vector(
            y_probability,
            "y_probability",
        )

        if len(probabilities) != len(actual):
            raise ValueError(
                "'y_probability' deve possuir o mesmo tamanho de 'y_true'."
            )

        if np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError("'y_probability' deve estar no intervalo [0, 1].")

        if scores is None:
            scores = probabilities

    # Matriz de confusão com ordem fixa:
    # [[TN, FP], [FN, TP]].
    true_negative = int(np.sum((actual_binary == 0) & (predicted_binary == 0)))
    false_positive = int(np.sum((actual_binary == 0) & (predicted_binary == 1)))
    false_negative = int(np.sum((actual_binary == 1) & (predicted_binary == 0)))
    true_positive = int(np.sum((actual_binary == 1) & (predicted_binary == 1)))

    sample_count = len(actual)

    negative_support = true_negative + false_positive
    positive_support = false_negative + true_positive

    predicted_positive = true_positive + false_positive
    predicted_negative = true_negative + false_negative

    accuracy = float(np.mean(actual_binary == predicted_binary))

    precision = true_positive / predicted_positive if predicted_positive > 0 else 0.0

    recall = true_positive / positive_support if positive_support > 0 else None

    specificity = true_negative / negative_support if negative_support > 0 else None

    negative_predictive_value = (
        true_negative / predicted_negative if predicted_negative > 0 else 0.0
    )

    f1_denominator = 2 * true_positive + false_positive + false_negative

    f1 = 2 * true_positive / f1_denominator if f1_denominator > 0 else 0.0

    balanced_accuracy = (
        (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None
    )

    matthews = float(
        matthews_corrcoef(
            actual_binary,
            predicted_binary,
        )
    )

    # Scores contínuos permitem comparar a ordenação das previsões
    # independentemente do limiar de decisão.
    roc_auc = None
    average_precision = None

    if scores is not None and positive_support > 0 and negative_support > 0:
        roc_auc = float(
            roc_auc_score(
                actual_binary,
                scores,
            )
        )

        average_precision = float(
            average_precision_score(
                actual_binary,
                scores,
            )
        )

    # Métricas probabilísticas exigem probabilidades entre zero e um.
    brier = None
    probabilistic_log_loss = None

    if probabilities is not None:
        brier = float(
            brier_score_loss(
                actual_binary,
                probabilities,
            )
        )

        probability_matrix = np.column_stack(
            (
                1.0 - probabilities,
                probabilities,
            )
        )

        probabilistic_log_loss = float(
            log_loss(
                actual_binary,
                probability_matrix,
                labels=[0, 1],
            )
        )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": (
            float(balanced_accuracy) if balanced_accuracy is not None else None
        ),
        "precision": float(precision),
        "recall": (float(recall) if recall is not None else None),
        "specificity": (float(specificity) if specificity is not None else None),
        "negative_predictive_value": float(negative_predictive_value),
        "f1": float(f1),
        "matthews_corrcoef": matthews,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "brier_score": brier,
        "log_loss": probabilistic_log_loss,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "negative_support": negative_support,
        "positive_support": positive_support,
        "sample_count": sample_count,
        "positive_rate": positive_support / sample_count,
    }


# ---------------------------------------------------------------------------
# Limiar de decisão
# ---------------------------------------------------------------------------


def predict_labels_from_probabilities(
    probabilities: Any,
    *,
    threshold: float = 0.5,
    positive_label: Any = 1,
    negative_label: Any = 0,
) -> np.ndarray:
    """Converte probabilidades em classes usando um limiar configurável.

    Valores iguais ou superiores ao limiar são classificados como positivos.

    Args:
        probabilities: Probabilidades estimadas da classe positiva.
        threshold: Limiar de decisão no intervalo [0, 1].
        positive_label: Rótulo da classe positiva.
        negative_label: Rótulo da classe negativa.

    Returns:
        Array NumPy de classes previstas.

    Raises:
        TypeError: Se o limiar não for numérico.
        ValueError: Se o limiar ou as probabilidades forem inválidos.
    """

    if isinstance(threshold, (bool, np.bool_)) or not isinstance(
        threshold,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError("'threshold' deve ser um número.")

    normalized_threshold = float(threshold)

    if not np.isfinite(normalized_threshold):
        raise ValueError("'threshold' deve ser finito.")

    if not 0.0 <= normalized_threshold <= 1.0:
        raise ValueError("'threshold' deve estar no intervalo [0, 1].")

    _validate_binary_labels(positive_label, negative_label)

    normalized_probabilities = _as_float_vector(
        probabilities,
        "probabilities",
    )

    if np.any((normalized_probabilities < 0.0) | (normalized_probabilities > 1.0)):
        raise ValueError("'probabilities' deve estar no intervalo [0, 1].")

    positive_mask = normalized_probabilities >= normalized_threshold

    predictions = np.empty(
        len(normalized_probabilities),
        dtype=object,
    )

    predictions[positive_mask] = positive_label
    predictions[~positive_mask] = negative_label

    return predictions


__all__ = [
    "calculate_classification_metrics",
    "predict_labels_from_probabilities",
]
