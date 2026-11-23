"""Pré-processamento de atributos para experimentos de Machine Learning.

Responsabilidades:
- Identificar features numéricas e categóricas em DataFrames.
- Imputar valores ausentes.
- Codificar atributos categóricos com One-Hot Encoding.
- Permitir padronização opcional das features numéricas.
- Gerar uma transformação compatível com pipelines do scikit-learn.

O pré-processador deve ser ajustado exclusivamente com os dados de treino.
As medianas, escalas e categorias aprendidas durante fit() não devem utilizar
informações das partições de validação ou teste.

Este módulo não realiza treinamento ou avaliação de modelos.
Não acessa diretamente o banco de dados.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Inferência e validação das colunas
# ---------------------------------------------------------------------------


def _validate_feature_dataframe(dataframe: pd.DataFrame) -> None:
    """Valida a estrutura básica do DataFrame de features."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("'dataframe' deve ser um pandas.DataFrame.")

    if dataframe.empty:
        raise ValueError("'dataframe' não pode estar vazio.")

    if not dataframe.columns.is_unique:
        raise ValueError("'dataframe' não pode possuir nomes de colunas duplicados.")

    if len(dataframe.columns) == 0:
        raise ValueError("'dataframe' deve possuir pelo menos uma feature.")

    invalid_columns = [
        column
        for column in dataframe.columns
        if not isinstance(column, str) or not column.strip()
    ]

    if invalid_columns:
        raise ValueError("Todos os nomes de colunas devem ser textos não vazios.")


def infer_feature_columns(
    dataframe: pd.DataFrame,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Identifica as colunas numéricas e categóricas do DataFrame.

    Features booleanas são classificadas como numéricas.

    Tipos suportados:
    - Numéricos: inteiros, floats e booleanos.
    - Categóricos: object, string e pandas.CategoricalDtype.

    Args:
        dataframe: DataFrame contendo exclusivamente features preditoras.

    Returns:
        Tupla contendo:
        - Primeiro elemento: nomes das features numéricas.
        - Segundo elemento: nomes das features categóricas.

    Raises:
        TypeError: Se o argumento não for um DataFrame ou possuir
            tipos de coluna não suportados.
        ValueError: Se o DataFrame estiver vazio ou apresentar
            nomes de colunas inválidos.
    """

    _validate_feature_dataframe(dataframe)

    numeric_features: list[str] = []
    categorical_features: list[str] = []
    unsupported_features: list[str] = []

    for column in dataframe.columns:
        dtype = dataframe[column].dtype

        if pd.api.types.is_complex_dtype(dtype):
            unsupported_features.append(f"{column} ({dtype})")
            continue

        if pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            numeric_features.append(column)
            continue

        if (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            categorical_features.append(column)
            continue

        unsupported_features.append(f"{column} ({dtype})")

    if unsupported_features:
        raise TypeError(
            "Existem features com tipos de dados não suportados: "
            + ", ".join(unsupported_features)
            + ". Converta essas colunas antes do pré-processamento."
        )

    if not numeric_features and not categorical_features:
        raise ValueError("Nenhuma feature numérica ou categórica foi encontrada.")

    return tuple(numeric_features), tuple(categorical_features)


# ---------------------------------------------------------------------------
# Construção dos pipelines individuais
# ---------------------------------------------------------------------------


def _create_numeric_pipeline(
    *,
    scale_numeric: bool,
) -> Pipeline:
    """Cria o pipeline de imputação e transformação numérica."""

    steps: list[tuple[str, Any]] = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
    ]

    if scale_numeric:
        steps.append(
            (
                "scaler",
                StandardScaler(),
            )
        )

    return Pipeline(steps)


def _create_categorical_pipeline() -> Pipeline:
    """Cria o pipeline de imputação e codificação categórica."""

    return Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__ML_MISSING__",
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Fábrica principal
# ---------------------------------------------------------------------------


def create_preprocessor(
    dataframe: pd.DataFrame,
    *,
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Cria um pré-processador para features numéricas e categóricas.

    A estrutura das colunas é identificada a partir do DataFrame informado.
    Nenhuma estatística é calculada nesta etapa.

    Os valores de imputação, escalas e categorias são aprendidos somente
    quando o ColumnTransformer recebe fit().

    Args:
        dataframe: DataFrame de referência para identificação dos tipos
            de features. Recomenda-se informar exclusivamente X_train.
        scale_numeric: Quando True, aplica StandardScaler após a imputação
            numérica. Quando False, preserva a escala original.

    Returns:
        ColumnTransformer compatível com Pipeline do scikit-learn.
        A saída é densa, permitindo utilização com estimadores como
        HistGradientBoostingClassifier.

    Raises:
        TypeError: Se dataframe não for um DataFrame ou scale_numeric
            não for booleano.
        ValueError: Se o DataFrame não possuir estrutura válida.
    """

    if not isinstance(scale_numeric, bool):
        raise TypeError("'scale_numeric' deve ser booleano.")

    numeric_features, categorical_features = infer_feature_columns(dataframe)

    transformers: list[tuple[str, Any, tuple[str, ...]]] = []

    if numeric_features:
        transformers.append(
            (
                "numeric",
                _create_numeric_pipeline(scale_numeric=scale_numeric),
                numeric_features,
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                _create_categorical_pipeline(),
                categorical_features,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=False,
    )


__all__ = [
    "create_preprocessor",
    "infer_feature_columns",
]
