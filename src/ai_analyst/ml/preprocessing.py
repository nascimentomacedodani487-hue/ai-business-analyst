"""Pré-processamento de atributos para experimentos de Machine Learning.

Responsabilidades:
- Identificar features numéricas e categóricas em DataFrames.
- Imputar valores ausentes.
- Codificar atributos categóricos com One-Hot Encoding.
- Permitir padronização opcional das features numéricas.
- Gerar uma transformação compatível com pipelines do scikit-learn.
- Validar valores numéricos infinitos durante fit() e transform().
- Normalizar categorias e valores ausentes do pandas.
- Preservar a consistência dos tipos categóricos entre fit() e transform().

O pré-processador deve ser ajustado exclusivamente com os dados de treino.
As medianas, escalas e categorias aprendidas durante fit() não devem utilizar
informações das partições de validação ou teste.

Este módulo não realiza treinamento ou avaliação de modelos.
Não acessa diretamente o banco de dados.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Number
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

# ---------------------------------------------------------------------------
# Constantes internas
# ---------------------------------------------------------------------------

# Reservado exclusivamente para representar valores ausentes.
# Categorias reais com esse conteúdo são rejeitadas para evitar colisões.
_MISSING_CATEGORY_TOKEN = "__ML_MISSING__"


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


def _validate_categorical_dataframe(dataframe: pd.DataFrame) -> None:
    """Valida a estrutura de um DataFrame exclusivamente categórico.

    Permite DataFrames sem linhas durante transform(), pois a estrutura
    das colunas continua sendo verificável.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("As features categóricas devem ser um pandas.DataFrame.")

    if len(dataframe.columns) == 0:
        raise ValueError("O DataFrame categórico deve possuir pelo menos uma coluna.")

    if not dataframe.columns.is_unique:
        raise ValueError("O DataFrame categórico não pode possuir colunas duplicadas.")

    invalid_columns = [
        column
        for column in dataframe.columns
        if not isinstance(column, str) or not column.strip()
    ]

    if invalid_columns:
        raise ValueError(
            "Todos os nomes das features categóricas devem ser textos não vazios."
        )


def _infer_categorical_value_kind(
    dataframe: pd.DataFrame,
    column: str,
) -> str | None:
    """Identifica e valida o tipo dos valores de uma feature categórica.

    Tipos aceitos:
    - texto;
    - valores numéricos finitos;
    - valores booleanos.

    Valores ausentes são ignorados.

    Retorna None quando a coluna possui somente valores ausentes.
    """

    values = dataframe[column].dropna().tolist()

    if not values:
        return None

    all_strings = all(isinstance(value, str) for value in values)

    if all_strings:
        return "texto"

    all_booleans = all(isinstance(value, (bool, np.bool_)) for value in values)

    if all_booleans:
        return "booleano"

    all_numeric = all(
        isinstance(value, (Number, np.number))
        and not isinstance(
            value,
            (bool, np.bool_, complex, np.complexfloating),
        )
        for value in values
    )

    if all_numeric:
        try:
            numeric_values = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"A feature categórica '{column}' contém valores numéricos "
                "que não podem ser representados como float64."
            ) from exc

        if not np.isfinite(numeric_values).all():
            raise ValueError(
                f"A feature categórica '{column}' contém valores numéricos "
                "infinitos ou não finitos. Utilize somente valores finitos."
            )

        return "numérico"

    observed_types = ", ".join(sorted({type(value).__name__ for value in values}))

    raise TypeError(
        f"A feature categórica '{column}' contém tipos mistos "
        f"ou incompatíveis: {observed_types}. "
        "Utilize valores homogêneos de texto, numéricos ou booleanos."
    )


def _validate_categorical_value_types(
    dataframe: pd.DataFrame,
    column: str,
) -> None:
    """Valida os tipos de valores presentes em uma feature categórica.

    Valores ausentes são ignorados porque serão tratados pelo pipeline
    de imputação.
    """

    _infer_categorical_value_kind(dataframe, column)


def infer_feature_columns(
    dataframe: pd.DataFrame,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Identifica as colunas numéricas e categóricas do DataFrame.

    Features booleanas com dtype nativo do pandas são classificadas
    como numéricas.

    Tipos suportados:
    - Numéricos: inteiros e floats.
    - Booleanos: classificados como numéricos quando possuem dtype nativo.
    - Categóricos: object, string e pandas.CategoricalDtype.

    Colunas categóricas devem possuir valores homogêneos de texto,
    numéricos finitos ou booleanos. Combinações incompatíveis são
    rejeitadas antes da construção do pipeline.

    Args:
        dataframe: DataFrame contendo exclusivamente features preditoras.

    Returns:
        Tupla contendo:
        - Primeiro elemento: nomes das features numéricas.
        - Segundo elemento: nomes das features categóricas.

    Raises:
        TypeError: Se o argumento não for um DataFrame ou possuir
            tipos de coluna ou categorias não suportados.
        ValueError: Se o DataFrame estiver vazio, apresentar nomes
            inválidos ou possuir valores numéricos categóricos não finitos.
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
            _validate_categorical_value_types(dataframe, column)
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
# Validação e normalização dos valores
# ---------------------------------------------------------------------------


def _normalize_numeric_category(value: Any) -> str:
    """Gera uma representação canônica para uma categoria numérica.

    Inteiros e floats que representam o mesmo valor recebem a mesma
    representação textual.

    Inteiros nativos são preservados sem conversão prévia para float,
    evitando perda desnecessária de precisão em valores inteiros grandes.

    Zeros positivos e negativos são normalizados para a mesma categoria.
    """

    if isinstance(value, (int, np.integer)) and not isinstance(
        value,
        (bool, np.bool_),
    ):
        return str(int(value))

    try:
        numeric_value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Uma categoria numérica não pôde ser normalizada.") from exc

    if not np.isfinite(numeric_value):
        raise ValueError("Não é possível normalizar uma categoria numérica não finita.")

    if numeric_value == 0.0:
        return "0"

    if numeric_value.is_integer():
        return str(int(numeric_value))

    return repr(numeric_value)


def _normalize_categorical_value(
    value: Any,
    *,
    kind: str,
) -> str:
    """Normaliza um valor categórico de acordo com sua família de tipos."""

    if kind == "numérico":
        return _normalize_numeric_category(value)

    return str(value)


def _validate_finite_numeric_values(dataframe: pd.DataFrame) -> np.ndarray:
    """Converte os valores numéricos e rejeita infinitos.

    Valores ausentes continuam representados por NaN para que a etapa
    de imputação possa tratá-los normalmente.

    A validação ocorre tanto durante fit() quanto durante transform(),
    impedindo que valores infinitos entrem nos estimadores.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("As features numéricas devem ser um pandas.DataFrame.")

    try:
        values = dataframe.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "As features numéricas devem conter valores numéricos válidos."
        ) from exc

    if np.isinf(values).any():
        raise ValueError(
            "As features numéricas não podem conter valores infinitos (inf ou -inf)."
        )

    return values


def _normalize_categorical_values(
    dataframe: pd.DataFrame,
    *,
    expected_kinds: Mapping[str, str | None] | None = None,
) -> np.ndarray:
    """Converte categorias para texto e normaliza valores ausentes.

    A normalização:
    - Converte valores categóricos observados para texto.
    - Normaliza categorias numéricas equivalentes de forma canônica.
    - Converte None, NaN, pd.NA e outros ausentes para np.nan.
    - Preserva os nomes originais das categorias no OneHotEncoder.
    - Impede que uma categoria real colida com o marcador de ausência.
    - Valida a consistência dos tipos entre fit() e transform().

    O SimpleImputer substitui os valores ausentes pelo marcador reservado.
    O codificador garante que esse marcador exista entre as categorias
    aprendidas durante fit(), mesmo que não haja ausências no treinamento.

    Os valores aprendidos pelo OneHotEncoder continuam restritos
    exclusivamente aos dados recebidos durante fit(), exceto pelo
    marcador reservado de ausência.
    """

    _validate_categorical_dataframe(dataframe)

    normalized = np.empty(dataframe.shape, dtype=object)

    for column_index, column in enumerate(dataframe.columns):
        observed_kind = _infer_categorical_value_kind(dataframe, column)

        if expected_kinds is not None:
            expected_kind = expected_kinds[column]

            if (
                expected_kind is not None
                and observed_kind is not None
                and observed_kind != expected_kind
            ):
                raise TypeError(
                    f"A feature categórica '{column}' foi ajustada com valores "
                    f"do tipo '{expected_kind}', mas recebeu valores do tipo "
                    f"'{observed_kind}' durante transform(). "
                    "Mantenha o mesmo tipo categórico utilizado no treino."
                )

        values = dataframe[column]
        missing_mask = values.isna().to_numpy(dtype=bool)

        normalized[missing_mask, column_index] = np.nan

        observed_values = values.iloc[np.flatnonzero(~missing_mask)].tolist()

        if observed_kind is None:
            string_values: list[str] = []
        else:
            string_values = [
                _normalize_categorical_value(
                    value,
                    kind=observed_kind,
                )
                for value in observed_values
            ]

        if _MISSING_CATEGORY_TOKEN in string_values:
            raise ValueError(
                f"A feature categórica '{column}' contém o valor reservado "
                f"'{_MISSING_CATEGORY_TOKEN}'. Escolha outro valor para "
                "preservar a distinção entre categorias reais e valores ausentes."
            )

        normalized[~missing_mask, column_index] = string_values

    return normalized


# ---------------------------------------------------------------------------
# Transformer categórico com validação de consistência
# ---------------------------------------------------------------------------


class _CategoricalNormalizer(BaseEstimator, TransformerMixin):
    """Normaliza categorias e preserva o tipo aprendido durante fit().

    O transformer armazena a família de valores observada em cada coluna
    durante fit(). Em transform(), rejeita mudanças incompatíveis de tipo.

    Colunas inteiramente ausentes durante fit() não possuem uma família
    observada. Nesse caso, valores homogêneos de qualquer família aceita
    podem ser recebidos em transform(); categorias que não foram aprendidas
    continuam sujeitas ao comportamento handle_unknown do OneHotEncoder.
    """

    def fit(
        self,
        dataframe: pd.DataFrame,
        y: Any = None,
    ) -> _CategoricalNormalizer:
        """Aprende os tipos categóricos exclusivamente com os dados recebidos."""

        _validate_categorical_dataframe(dataframe)

        if dataframe.empty:
            raise ValueError(
                "O DataFrame categórico não pode estar vazio durante fit()."
            )

        self.feature_names_in_ = np.asarray(dataframe.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)

        self.category_kinds_ = {
            column: _infer_categorical_value_kind(dataframe, column)
            for column in dataframe.columns
        }

        return self

    def transform(self, dataframe: pd.DataFrame) -> np.ndarray:
        """Normaliza os dados após validar a consistência dos tipos."""

        check_is_fitted(
            self,
            attributes=["feature_names_in_", "category_kinds_"],
        )

        _validate_categorical_dataframe(dataframe)

        expected_columns = tuple(self.feature_names_in_.tolist())
        received_columns = tuple(dataframe.columns)

        if received_columns != expected_columns:
            raise ValueError(
                "As features categóricas recebidas em transform() devem "
                "possuir exatamente as mesmas colunas e a mesma ordem "
                "utilizadas durante fit()."
            )

        return _normalize_categorical_values(
            dataframe,
            expected_kinds=self.category_kinds_,
        )

    def get_feature_names_out(
        self,
        input_features: Any = None,
    ) -> np.ndarray:
        """Retorna os nomes originais das features categóricas."""

        check_is_fitted(
            self,
            attributes=["feature_names_in_", "category_kinds_"],
        )

        if input_features is not None:
            received_features = tuple(input_features)
            expected_features = tuple(self.feature_names_in_.tolist())

            if received_features != expected_features:
                raise ValueError(
                    "Os nomes de input_features não correspondem "
                    "às features utilizadas durante fit()."
                )

        return self.feature_names_in_.copy()


# ---------------------------------------------------------------------------
# Codificador categórico com suporte permanente a valores ausentes
# ---------------------------------------------------------------------------


class _MissingAwareOneHotEncoder(OneHotEncoder):
    """OneHotEncoder que reserva uma categoria para valores ausentes.

    Durante fit(), acrescenta internamente uma linha contendo somente
    o marcador reservado. Essa linha permite que cada feature categórica
    tenha uma categoria própria para ausências, mesmo quando nenhuma
    ausência aparece no treinamento.

    A linha artificial é utilizada exclusivamente para aprender a
    estrutura do codificador. Ela não é retornada por fit_transform()
    nem participa dos dados recebidos pelos modelos.

    As demais categorias continuam sendo aprendidas exclusivamente
    com os dados reais de treinamento.
    """

    def fit(
        self,
        X: Any,
        y: Any = None,
    ) -> _MissingAwareOneHotEncoder:
        """Aprende categorias observadas e reserva a categoria de ausência."""

        values = np.asarray(X, dtype=object)

        if values.ndim != 2:
            raise ValueError(
                "O codificador categórico espera uma matriz bidimensional."
            )

        if values.shape[1] == 0:
            raise ValueError(
                "O codificador categórico precisa receber pelo menos uma feature."
            )

        missing_category_row = np.full(
            (1, values.shape[1]),
            _MISSING_CATEGORY_TOKEN,
            dtype=object,
        )

        augmented_values = np.concatenate(
            (values, missing_category_row),
            axis=0,
        )

        # OneHotEncoder não utiliza y. A linha artificial não deve ser
        # associada ao target original, cuja quantidade de amostras difere.
        return super().fit(augmented_values, y=None)


# ---------------------------------------------------------------------------
# Construção dos pipelines individuais
# ---------------------------------------------------------------------------


def _create_numeric_pipeline(
    *,
    scale_numeric: bool,
) -> Pipeline:
    """Cria o pipeline de validação, imputação e transformação numérica."""

    steps: list[tuple[str, Any]] = [
        (
            "finite_validator",
            FunctionTransformer(
                _validate_finite_numeric_values,
                feature_names_out="one-to-one",
                validate=False,
            ),
        ),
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
    """Cria o pipeline de normalização, imputação e codificação categórica."""

    return Pipeline(
        [
            (
                "normalizer",
                _CategoricalNormalizer(),
            ),
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=_MISSING_CATEGORY_TOKEN,
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                _MissingAwareOneHotEncoder(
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

    A validação de infinitos é executada durante fit() e transform().
    Categorias são normalizadas antes da imputação e seus tipos são
    verificados tanto durante fit() quanto durante transform().

    O codificador reserva uma categoria para valores ausentes, ainda que
    eles não estejam presentes nos dados de treinamento. Categorias reais
    desconhecidas continuam sendo ignoradas durante transform().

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
        ValueError: Se o DataFrame não possuir estrutura válida ou
            apresentar valores numéricos infinitos durante fit/transform.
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
