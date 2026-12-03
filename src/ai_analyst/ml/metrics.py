"""Métricas de avaliação para experimentos de Machine Learning.

Responsabilidades:
- Calcular métricas para problemas de classificação binária.
- Avaliar modelos com classes desbalanceadas.
- Calcular métricas baseadas em previsões e scores.
- Avaliar probabilidades quando disponíveis.
- Diagnosticar a calibração das probabilidades.
- Converter probabilidades em classes com limiar configurável.
- Avaliar modelos de regressão com métricas de erro e capacidade explicativa.

Métricas de classificação:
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
- Expected Calibration Error (ECE).
- Maximum Calibration Error (MCE).

Métricas de regressão:
- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Median Absolute Error (MedAE).
- R².
- Weighted Absolute Percentage Error (WAPE).

Average Precision é utilizada como resumo da curva Precision-Recall.
Ela não deve ser confundida com a integração trapezoidal da curva.

Brier Score e Log Loss avaliam probabilidades.
ECE e MCE complementam essas métricas com um diagnóstico por faixas
de probabilidade. A curva de calibração permite inspecionar cada faixa.

A calibração utiliza intervalos uniformes no domínio [0, 1].
As faixas são fechadas à esquerda e abertas à direita, exceto a última,
que também inclui a probabilidade 1.0.

ECE é a média ponderada dos desvios absolutos entre probabilidade média
prevista e frequência positiva observada em cada faixa não vazia.
MCE é o maior desses desvios.

ECE e MCE dependem da quantidade e da estratégia de discretização.
Devem ser interpretadas como diagnósticos complementares, não como
medidas isoladas e definitivas da qualidade probabilística.

R² é retornado como None quando existe somente uma observação ou quando
o target é constante. WAPE é retornado como None quando a soma dos
valores absolutos reais é zero.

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
    """Converte scores ou probabilidades em vetor float finito.

    Rejeita valores complexos para impedir que a conversão para float64
    descarte silenciosamente a parte imaginária.
    """

    array = _as_1d_array(values, field_name)

    contains_complex = np.iscomplexobj(array)

    if array.dtype == object and not contains_complex:
        contains_complex = any(
            isinstance(value, (complex, np.complexfloating)) for value in array
        )

    if contains_complex:
        raise TypeError(f"'{field_name}' deve conter valores reais, não complexos.")

    try:
        normalized = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"'{field_name}' deve conter valores numéricos.") from exc

    if not np.isfinite(normalized).all():
        raise ValueError(f"'{field_name}' deve conter somente valores finitos.")

    return normalized


def _as_regression_float_vector(
    values: Any,
    field_name: str,
) -> np.ndarray:
    """Converte valores de regressão em vetor float64 finito.

    Rejeita valores complexos, pois métricas de regressão deste módulo
    operam exclusivamente sobre valores reais.
    """

    array = _as_1d_array(values, field_name)

    contains_complex = np.iscomplexobj(array)

    if array.dtype == object and not contains_complex:
        contains_complex = any(
            isinstance(value, (complex, np.complexfloating)) for value in array
        )

    if contains_complex:
        raise TypeError(f"'{field_name}' deve conter valores reais, não complexos.")

    try:
        normalized = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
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


def _validate_calibration_bins(n_bins: int) -> int:
    """Valida a quantidade de faixas utilizada no diagnóstico de calibração."""

    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(
        n_bins,
        (int, np.integer),
    ):
        raise TypeError("'n_bins' deve ser um inteiro.")

    normalized = int(n_bins)

    if normalized < 1:
        raise ValueError("'n_bins' deve ser maior ou igual a 1.")

    return normalized


# ---------------------------------------------------------------------------
# Diagnóstico de calibração
# ---------------------------------------------------------------------------


def _calculate_calibration_diagnostics(
    actual_binary: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bins: int,
) -> tuple[
    dict[str, tuple[float | int | None, ...]],
    float,
    float,
]:
    """Calcula a curva de calibração, ECE e MCE.

    Recebe vetores já validados e com o target convertido para 0 e 1.
    """

    bin_indices = np.floor(probabilities * n_bins).astype(np.int64)

    # A probabilidade 1.0 pertence à última faixa.
    np.minimum(bin_indices, n_bins - 1, out=bin_indices)

    sample_counts = np.bincount(
        bin_indices,
        minlength=n_bins,
    )

    probability_sums = np.bincount(
        bin_indices,
        weights=probabilities,
        minlength=n_bins,
    )

    positive_sums = np.bincount(
        bin_indices,
        weights=actual_binary,
        minlength=n_bins,
    )

    non_empty = sample_counts > 0

    mean_probabilities: list[float | None] = []
    observed_rates: list[float | None] = []

    for index, count in enumerate(sample_counts):
        if count == 0:
            mean_probabilities.append(None)
            observed_rates.append(None)
            continue

        mean_probabilities.append(float(probability_sums[index] / count))

        observed_rates.append(float(positive_sums[index] / count))

    gaps = np.abs(
        np.asarray(
            [
                observed_rates[index] - mean_probabilities[index]
                for index in range(n_bins)
                if non_empty[index]
            ],
            dtype=np.float64,
        )
    )

    counts_non_empty = sample_counts[non_empty]

    expected_calibration_error = float(
        np.sum(gaps * counts_non_empty) / len(probabilities)
    )

    maximum_calibration_error = float(np.max(gaps))

    lower_bounds = tuple(float(index / n_bins) for index in range(n_bins))

    upper_bounds = tuple(float((index + 1) / n_bins) for index in range(n_bins))

    curve = {
        "bin_lower_bounds": lower_bounds,
        "bin_upper_bounds": upper_bounds,
        "mean_predicted_probability": tuple(mean_probabilities),
        "observed_positive_rate": tuple(observed_rates),
        "sample_count": tuple(int(value) for value in sample_counts),
    }

    return (
        curve,
        expected_calibration_error,
        maximum_calibration_error,
    )


def calculate_calibration_curve(
    y_true: Any,
    y_probability: Any,
    *,
    n_bins: int = 10,
    positive_label: Any = 1,
    negative_label: Any = 0,
) -> dict[str, tuple[float | int | None, ...]]:
    """Calcula os dados de uma curva de calibração probabilística.

    As probabilidades são agrupadas em intervalos uniformes no domínio
    [0, 1]. Cada faixa informa:
    - Limite inferior.
    - Limite superior.
    - Probabilidade média prevista.
    - Frequência positiva observada.
    - Quantidade de observações.

    Faixas sem observações são preservadas no resultado, com valores
    None nas médias e frequência observada e contagem igual a zero.

    Os intervalos são fechados à esquerda e abertos à direita,
    exceto o último intervalo, que inclui o valor 1.0.

    Args:
        y_true: Classes verdadeiras.
        y_probability: Probabilidades da classe positiva.
        n_bins: Quantidade de intervalos uniformes. Padrão: 10.
        positive_label: Identificador da classe positiva.
        negative_label: Identificador da classe negativa.

    Returns:
        Dicionário com limites, probabilidades médias, frequências
        observadas e contagens por faixa.

    Raises:
        TypeError: Quando a quantidade de faixas ou os vetores
            possuem tipos incompatíveis.
        ValueError: Quando as classes, probabilidades ou dimensões
            dos vetores são inválidas.
    """

    normalized_bins = _validate_calibration_bins(n_bins)

    _validate_binary_labels(
        positive_label,
        negative_label,
    )

    actual = _as_1d_array(y_true, "y_true")
    _validate_label_membership(
        actual,
        field_name="y_true",
        positive_label=positive_label,
        negative_label=negative_label,
    )

    actual_binary = np.equal(actual, positive_label).astype(np.int8)

    probabilities = _as_float_vector(
        y_probability,
        "y_probability",
    )

    if len(probabilities) != len(actual_binary):
        raise ValueError("'y_probability' deve possuir o mesmo tamanho de 'y_true'.")

    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("'y_probability' deve estar no intervalo [0, 1].")

    curve, _, _ = _calculate_calibration_diagnostics(
        actual_binary,
        probabilities,
        n_bins=normalized_bins,
    )

    return curve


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
    calibration_n_bins: int = 10,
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
            Utilizadas para Brier Score, Log Loss, ECE e MCE.
        positive_label: Identificador da classe positiva. Padrão: 1.
        negative_label: Identificador da classe negativa. Padrão: 0.
        calibration_n_bins: Quantidade de faixas uniformes utilizadas
            nos diagnósticos ECE e MCE. Padrão: 10.

    Returns:
        Dicionário contendo métricas, contagens da matriz de confusão
        e suporte de cada classe.

        ROC-AUC, Average Precision e Balanced Accuracy retornam None
        quando não existem observações das duas classes na partição.

        Recall e Specificity retornam None quando não há observações
        da respectiva classe.

        Brier Score, Log Loss, ECE e MCE retornam None quando
        probabilidades não são fornecidas.

    Raises:
        TypeError: Quando os dados ou scores possuem tipos inválidos.
        ValueError: Quando os vetores são incompatíveis, contêm ausências
            ou apresentam classes diferentes das esperadas.
    """

    normalized_calibration_bins = _validate_calibration_bins(calibration_n_bins)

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
    expected_calibration_error = None
    maximum_calibration_error = None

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

        (
            _,
            expected_calibration_error,
            maximum_calibration_error,
        ) = _calculate_calibration_diagnostics(
            actual_binary,
            probabilities,
            n_bins=normalized_calibration_bins,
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
        "expected_calibration_error": expected_calibration_error,
        "maximum_calibration_error": maximum_calibration_error,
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
# Métricas de regressão
# ---------------------------------------------------------------------------


def calculate_regression_metrics(
    y_true: Any,
    y_pred: Any,
) -> dict[str, float | int | None]:
    """Calcula métricas de avaliação para experimentos de regressão.

    Métricas retornadas:
    - mae: erro absoluto médio.
    - rmse: raiz do erro quadrático médio.
    - medae: mediana dos erros absolutos.
    - r2: coeficiente de determinação.
    - wape: erro percentual absoluto ponderado, expresso em percentual.
    - sample_count: quantidade de observações avaliadas.

    R² é retornado como None quando:
    - Existe somente uma observação.
    - O target real é constante.

    WAPE é retornado como None quando a soma dos valores absolutos
    reais é zero, pois o denominador não permite calcular a métrica.

    Valores reais negativos são aceitos. Este comportamento permite
    reutilizar as métricas em diferentes problemas de regressão.
    A validação de targets positivos pertence ao contrato específico
    do experimento, não à função genérica de avaliação.

    Args:
        y_true: Valores reais do target.
        y_pred: Valores previstos pelo modelo.

    Returns:
        Dicionário com métricas de regressão e quantidade de amostras.

    Raises:
        TypeError: Quando os vetores contêm valores não numéricos
            ou valores complexos.
        ValueError: Quando os vetores estão vazios, não são
            unidimensionais, possuem comprimentos diferentes,
            apresentam valores ausentes ou infinitos, ou quando
            o cálculo produz resultados numéricos não finitos.
    """

    actual = _as_regression_float_vector(y_true, "y_true")
    predicted = _as_regression_float_vector(y_pred, "y_pred")

    if len(actual) != len(predicted):
        raise ValueError("'y_true' e 'y_pred' devem possuir o mesmo tamanho.")

    sample_count = len(actual)

    # O controle de overflow evita retornar métricas infinitas ou NaN
    # quando valores de entrada finitos produzem operações fora da
    # capacidade numérica de float64.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        residuals = predicted - actual
        absolute_errors = np.abs(residuals)

        mae = float(np.mean(absolute_errors))
        rmse = float(np.sqrt(np.mean(np.square(residuals))))
        medae = float(np.median(absolute_errors))

        absolute_actual = np.abs(actual)
        actual_absolute_sum = float(np.sum(absolute_actual))
        absolute_error_sum = float(np.sum(absolute_errors))

        wape = (
            float((absolute_error_sum / actual_absolute_sum) * 100.0)
            if actual_absolute_sum > 0.0
            else None
        )

        r2 = None

        # R² não possui definição útil para uma única observação ou
        # para um target constante.
        has_target_variation = not np.all(actual == actual[0])

        if sample_count >= 2 and has_target_variation:
            centered_actual = actual - np.mean(actual)

            total_sum_of_squares = float(np.sum(np.square(centered_actual)))

            residual_sum_of_squares = float(np.sum(np.square(residuals)))

            if total_sum_of_squares > 0.0:
                r2 = float(1.0 - (residual_sum_of_squares / total_sum_of_squares))

    computed_metrics = {
        "mae": mae,
        "rmse": rmse,
        "medae": medae,
        "r2": r2,
        "wape": wape,
        "actual_absolute_sum": actual_absolute_sum,
        "absolute_error_sum": absolute_error_sum,
    }

    non_finite_metrics = [
        name
        for name, value in computed_metrics.items()
        if value is not None and not np.isfinite(value)
    ]

    if non_finite_metrics:
        raise ValueError(
            "O cálculo das métricas de regressão produziu valores "
            "numéricos não finitos: "
            + ", ".join(non_finite_metrics)
            + ". Verifique a magnitude dos valores de entrada."
        )

    return {
        "mae": mae,
        "rmse": rmse,
        "medae": medae,
        "r2": r2,
        "wape": wape,
        "sample_count": sample_count,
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
    "calculate_calibration_curve",
    "calculate_classification_metrics",
    "calculate_regression_metrics",
    "predict_labels_from_probabilities",
]
