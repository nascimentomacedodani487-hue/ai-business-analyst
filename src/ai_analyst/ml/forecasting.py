"""Agregação e modelos estatísticos para previsão de demanda.

Responsabilidades:
- Agregar pedidos por cidade e dia.
- Preservar dias sem pedidos com contagem igual a zero, a partir da
  primeira data observada para cada cidade.
- Construir atributos temporais e interações entre cidade e dia da semana.
- Representar sazonalidade anual por componentes cíclicos.
- Diagnosticar sobredispersão em variáveis de contagem.
- Treinar modelos estatísticos Poisson e Negative Binomial.
- Produzir previsões futuras sem utilizar valores reais do horizonte.

A demanda representa pedidos criados na plataforma, incluindo pedidos
entregues e cancelados.

O módulo não realiza avaliação comparativa ou persistência de experimentos.
Essas responsabilidades pertencem aos componentes correspondentes.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Validação compartilhada
# ---------------------------------------------------------------------------


def _validate_dataframe(
    dataframe: pd.DataFrame,
    required_columns: tuple[str, ...],
    context: str,
) -> None:
    """Valida um DataFrame e as colunas obrigatórias."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(f"'{context}' deve ser um pandas.DataFrame.")

    if dataframe.empty:
        raise ValueError(f"'{context}' não pode estar vazio.")

    if not dataframe.columns.is_unique:
        raise ValueError(f"'{context}' não pode possuir colunas duplicadas.")

    missing = set(required_columns) - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"'{context}' não contém as colunas obrigatórias: "
            f"{', '.join(sorted(missing))}."
        )


def _contains_boolean_values(values: Any) -> bool:
    """Identifica valores booleanos antes de qualquer conversão numérica.

    Booleanos são rejeitados como contagens porque Python e NumPy permitem
    convertê-los implicitamente para 0 e 1.

    A verificação contempla:
    - bool e numpy.bool_ escalares;
    - listas e tuplas;
    - arrays NumPy;
    - Series e Index do pandas;
    - valores booleanos armazenados em estruturas com dtype object;
    - tipos booleanos anuláveis do pandas.
    """

    if isinstance(values, (bool, np.bool_)):
        return True

    if isinstance(values, (pd.Series, pd.Index)):
        if pd.api.types.is_bool_dtype(values.dtype):
            return True

        candidates = values.to_numpy(
            dtype=object,
            copy=False,
        )
    else:
        try:
            candidates = np.asarray(
                values,
                dtype=object,
            )
        except (TypeError, ValueError):
            return False

    return any(isinstance(value, (bool, np.bool_)) for value in candidates.flat)


def _validate_datetime_input(
    values: pd.Series,
    date_column: str,
    context: str,
) -> None:
    """Rejeita números e tipos incompatíveis antes da conversão para datetime.

    O pandas pode interpretar inteiros e floats como nanossegundos desde
    a época Unix. Para colunas temporais, esse comportamento é ambíguo
    e poderia transformar números em timestamps de 1970.

    Strings explícitas, objetos date/datetime e valores numpy.datetime64
    são aceitos. Valores ausentes são tratados posteriormente pela
    validação do resultado convertido.
    """

    if pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise ValueError(
            f"A coluna temporal '{date_column}' de '{context}' não pode conter "
            "valores numéricos ou booleanos. Utilize datas ou timestamps explícitos."
        )

    if (
        pd.api.types.is_object_dtype(values.dtype)
        or pd.api.types.is_string_dtype(values.dtype)
        or isinstance(values.dtype, pd.CategoricalDtype)
    ):
        allowed_types = (
            str,
            date,
            datetime,
            pd.Timestamp,
            np.datetime64,
        )

        invalid_values = [
            value
            for value in values.dropna().tolist()
            if not isinstance(value, allowed_types)
        ]

        if invalid_values:
            observed_types = ", ".join(
                sorted({type(value).__name__ for value in invalid_values})
            )
            raise ValueError(
                f"A coluna temporal '{date_column}' de '{context}' contém valores "
                f"que não representam datas explícitas: {observed_types}. "
                "Utilize strings de data ou objetos date/datetime."
            )

    elif not pd.api.types.is_datetime64_any_dtype(values.dtype):
        raise ValueError(
            f"A coluna temporal '{date_column}' de '{context}' possui "
            f"um tipo não suportado: {values.dtype}. "
            "Utilize datas ou timestamps explícitos."
        )


def _normalize_dates(
    dataframe: pd.DataFrame,
    date_column: str,
    context: str,
) -> pd.Series:
    """Converte uma coluna temporal para timestamps normalizados."""

    if not isinstance(date_column, str) or not date_column.strip():
        raise ValueError("'date_column' deve ser um texto não vazio.")

    if date_column not in dataframe.columns:
        raise ValueError(f"A coluna temporal '{date_column}' não foi encontrada.")

    values = dataframe[date_column]

    _validate_datetime_input(
        values,
        date_column,
        context,
    )

    try:
        dates = pd.to_datetime(
            values,
            errors="raise",
            format="mixed",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"A coluna temporal '{date_column}' de '{context}' "
            "contém valores inválidos."
        ) from exc

    if not isinstance(dates, pd.Series):
        dates = pd.Series(
            dates,
            index=dataframe.index,
            name=date_column,
        )

    if not pd.api.types.is_datetime64_any_dtype(dates.dtype):
        raise ValueError(
            f"A coluna temporal '{date_column}' deve possuir "
            "um formato datetime consistente."
        )

    if dates.isna().any():
        raise ValueError(f"A coluna temporal '{date_column}' contém valores nulos.")

    return dates.dt.normalize()


def _normalize_cities(
    dataframe: pd.DataFrame,
    city_column: str,
    context: str,
) -> pd.Series:
    """Valida identificadores de cidade."""

    if not isinstance(city_column, str) or not city_column.strip():
        raise ValueError("'city_column' deve ser um texto não vazio.")

    if city_column not in dataframe.columns:
        raise ValueError(f"A coluna de cidade '{city_column}' não foi encontrada.")

    cities = dataframe[city_column]

    for value in cities:
        if not isinstance(value, Hashable):
            raise TypeError(
                f"A coluna '{city_column}' de '{context}' "
                "contém identificadores não hashable."
            )

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"A coluna '{city_column}' de '{context}' "
                "deve conter nomes de cidade não vazios."
            )

    return cities


def _validate_unique_city_dates(
    cities: pd.Series,
    dates: pd.Series,
    context: str,
) -> None:
    """Garante uma observação por cidade e data."""

    keys = pd.MultiIndex.from_arrays(
        [
            cities.to_numpy(),
            dates.to_numpy(),
        ],
    )

    if keys.has_duplicates:
        raise ValueError(
            f"'{context}' deve possuir somente uma observação "
            "por combinação de cidade e data."
        )


def _normalize_count_target(
    dataframe: pd.DataFrame,
    target_column: str,
    context: str,
) -> np.ndarray:
    """Valida uma variável-alvo de contagem não negativa."""

    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("'target_column' deve ser um texto não vazio.")

    if target_column not in dataframe.columns:
        raise ValueError(f"A variável-alvo '{target_column}' não foi encontrada.")

    target_values = dataframe[target_column]

    if _contains_boolean_values(target_values):
        raise ValueError(
            f"A variável-alvo '{target_column}' de '{context}' "
            "não pode conter valores booleanos (boolean). "
            "Utilize contagens numéricas inteiras."
        )

    try:
        target = pd.to_numeric(
            target_values,
            errors="raise",
        ).to_numpy(dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"A variável-alvo '{target_column}' de '{context}' "
            "deve conter valores numéricos."
        ) from exc

    if not np.isfinite(target).all():
        raise ValueError(
            f"A variável-alvo '{target_column}' de '{context}' "
            "deve conter valores finitos."
        )

    if np.any(target < 0):
        raise ValueError(f"A variável-alvo '{target_column}' deve ser não negativa.")

    if not np.allclose(target, np.round(target), rtol=0, atol=1e-8):
        raise ValueError(
            f"A variável-alvo '{target_column}' deve conter contagens inteiras."
        )

    return target


def _load_statsmodels():
    """Importa somente os componentes GLM necessários sob demanda."""

    try:
        from statsmodels.genmod.families import NegativeBinomial, Poisson
        from statsmodels.genmod.families.links import Log
        from statsmodels.genmod.generalized_linear_model import GLM
    except ImportError as exc:
        raise ImportError(
            "Os modelos de forecasting estatístico requerem "
            "a dependência opcional 'statsmodels'. "
            "Instale o grupo ML do projeto."
        ) from exc

    return GLM, Poisson, NegativeBinomial, Log


# ---------------------------------------------------------------------------
# Agregação da demanda
# ---------------------------------------------------------------------------


def aggregate_daily_demand(
    orders: pd.DataFrame,
    *,
    date_column: str = "order_ts",
    city_column: str = "city",
    order_id_column: str = "order_id",
    target_column: str = "orders",
) -> pd.DataFrame:
    """Agrega pedidos criados por cidade e dia.

    A quantidade representa todos os pedidos registrados na plataforma,
    independentemente de terem sido entregues ou cancelados.

    Dias sem pedidos são preservados com valor igual a zero, a partir
    da primeira data observada para cada cidade. O calendário de cada
    cidade segue até a última data disponível na tabela de pedidos.

    Essa regra evita criar registros artificiais anteriores à primeira
    observação de uma cidade, o que poderia introduzir categorias futuras
    artificialmente no período de treinamento após uma divisão temporal.

    Args:
        orders: Tabela de pedidos.
        date_column: Coluna que contém a data e hora de criação.
        city_column: Coluna que identifica a cidade.
        order_id_column: Identificador único do pedido, quando disponível.
        target_column: Nome da coluna de contagem gerada.

    Returns:
        DataFrame com as colunas date, city e a variável de contagem.

    Raises:
        TypeError: Para tipos de entrada incompatíveis.
        ValueError: Para datas, cidades ou identificadores inválidos.
    """

    _validate_dataframe(
        orders,
        (date_column, city_column),
        "orders",
    )

    if (
        not isinstance(target_column, str)
        or not target_column.strip()
        or target_column in {"date", "city"}
    ):
        raise ValueError("'target_column' deve ser um nome válido e exclusivo.")

    if order_id_column in orders.columns:
        identifiers = orders[order_id_column]

        if identifiers.isna().any():
            raise ValueError(
                f"A coluna '{order_id_column}' contém identificadores nulos."
            )

        if identifiers.duplicated().any():
            raise ValueError(
                f"A coluna '{order_id_column}' contém identificadores duplicados."
            )

    dates = _normalize_dates(
        orders,
        date_column,
        "orders",
    )

    cities = _normalize_cities(
        orders,
        city_column,
        "orders",
    )

    observations = pd.DataFrame(
        {
            "date": dates.to_numpy(),
            "city": cities.to_numpy(),
        }
    )

    daily_counts = (
        observations.groupby(
            ["city", "date"],
            observed=True,
            sort=True,
        )
        .size()
        .astype("int64")
    )

    city_levels = sorted(
        cities.unique().tolist(),
        key=str,
    )

    city_first_dates = observations.groupby(
        "city",
        observed=True,
        sort=True,
    )["date"].min()

    calendar_end = dates.max()

    complete_city_counts = []

    for city in city_levels:
        city_calendar = pd.date_range(
            start=city_first_dates.loc[city],
            end=calendar_end,
            freq="D",
        )

        city_index = pd.MultiIndex.from_product(
            [[city], city_calendar],
            names=["city", "date"],
        )

        city_counts = daily_counts.reindex(
            city_index,
            fill_value=0,
        )

        complete_city_counts.append(city_counts)

    complete_counts = pd.concat(complete_city_counts)

    result = (
        complete_counts.rename(target_column)
        .reset_index()
        .sort_values(
            ["date", "city"],
            kind="stable",
        )
        .reset_index(drop=True)
    )

    result[target_column] = result[target_column].astype("int64")

    return result


# ---------------------------------------------------------------------------
# Diagnóstico de dispersão
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CountDispersionReport:
    """Resumo do diagnóstico de dispersão de uma variável de contagem."""

    n_observations: int
    mean: float
    variance: float
    variance_to_mean: float
    dispersion_ratio: float
    threshold: float
    is_overdispersed: bool
    pearson_chi2: float | None = None
    residual_degrees_of_freedom: int | None = None


def assess_count_dispersion(
    actual: Any,
    *,
    expected: Any | None = None,
    model_degrees_of_freedom: int = 0,
    threshold: float = 1.5,
) -> CountDispersionReport:
    """Avalia a dispersão de uma variável de contagem.

    Sem expected:
        Utiliza a razão entre variância amostral e média observada.

    Com expected:
        Utiliza a dispersão de Pearson, calculada como:

            Pearson Chi-square / graus de liberdade residuais

    A dispersão de Pearson é a avaliação preferencial após ajustar
    um modelo Poisson.

    Args:
        actual: Contagens observadas.
        expected: Médias esperadas pelo modelo, quando disponíveis.
        model_degrees_of_freedom: Quantidade de parâmetros estimados.
        threshold: Limite acima do qual a dispersão é sinalizada.

    Returns:
        CountDispersionReport com estatísticas de dispersão.

    Raises:
        ValueError: Para contagens ou configurações inválidas.
    """

    if _contains_boolean_values(actual):
        raise ValueError(
            "'actual' não pode conter valores booleanos (boolean). "
            "Utilize contagens numéricas inteiras."
        )

    try:
        values = np.asarray(actual, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("'actual' deve conter contagens numéricas.") from exc

    if values.ndim != 1 or values.size == 0:
        raise ValueError("'actual' deve ser um vetor não vazio.")

    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("'actual' deve conter valores finitos e não negativos.")

    if not np.allclose(values, np.round(values), rtol=0, atol=1e-8):
        raise ValueError("'actual' deve conter contagens inteiras.")

    if (
        isinstance(model_degrees_of_freedom, bool)
        or not isinstance(model_degrees_of_freedom, int)
        or model_degrees_of_freedom < 0
    ):
        raise ValueError("'model_degrees_of_freedom' deve ser um inteiro não negativo.")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError("'threshold' deve ser um número positivo e finito.")

    mean = float(values.mean())
    variance = float(values.var(ddof=1)) if len(values) > 1 else 0.0

    if mean > 0:
        variance_to_mean = variance / mean
    elif variance == 0:
        variance_to_mean = 0.0
    else:
        variance_to_mean = float("inf")

    pearson_chi2 = None
    residual_df = None

    if expected is None:
        dispersion_ratio = variance_to_mean

    else:
        if _contains_boolean_values(expected):
            raise ValueError(
                "'expected' não pode conter valores booleanos (boolean). "
                "Utilize médias numéricas positivas."
            )

        try:
            expected_values = np.asarray(expected, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("'expected' deve conter médias numéricas.") from exc

        if expected_values.ndim != 1 or len(expected_values) != len(values):
            raise ValueError(
                "'expected' deve possuir o mesmo número de observações de actual."
            )

        if not np.isfinite(expected_values).all() or np.any(expected_values <= 0):
            raise ValueError("'expected' deve conter médias positivas e finitas.")

        residual_df = len(values) - model_degrees_of_freedom

        if residual_df <= 0:
            raise ValueError("Os graus de liberdade residuais devem ser positivos.")

        pearson_chi2 = float(
            np.sum(np.square(values - expected_values) / expected_values)
        )

        dispersion_ratio = pearson_chi2 / residual_df

    return CountDispersionReport(
        n_observations=len(values),
        mean=mean,
        variance=variance,
        variance_to_mean=float(variance_to_mean),
        dispersion_ratio=float(dispersion_ratio),
        threshold=float(threshold),
        is_overdispersed=bool(dispersion_ratio > threshold),
        pearson_chi2=pearson_chi2,
        residual_degrees_of_freedom=residual_df,
    )


# ---------------------------------------------------------------------------
# Engenharia de atributos para demanda
# ---------------------------------------------------------------------------


class _DemandDesignEncoder:
    """Constrói uma matriz de atributos temporais com categorias ajustadas.

    A sazonalidade anual é representada por seno e cosseno do dia do ano.
    Essa representação permite produzir atributos para meses futuros,
    inclusive para meses ainda não observados no treinamento.

    A codificação categórica de cidade e dia da semana usa categorias
    de referência para evitar colinearidade estrutural.
    """

    def __init__(
        self,
        date_column: str,
        city_column: str,
    ) -> None:
        self.date_column = date_column
        self.city_column = city_column

        self.city_levels_: tuple[str, ...] | None = None
        self.origin_date_: pd.Timestamp | None = None
        self.training_max_date_: pd.Timestamp | None = None
        self.training_timezone_: Any = None
        self.feature_names_: tuple[str, ...] = ()

    def fit(
        self,
        dataframe: pd.DataFrame,
    ) -> _DemandDesignEncoder:
        """Aprende cidades e origem temporal somente no treinamento."""

        _validate_dataframe(
            dataframe,
            (self.date_column, self.city_column),
            "treinamento",
        )

        dates = _normalize_dates(
            dataframe,
            self.date_column,
            "treinamento",
        )

        cities = _normalize_cities(
            dataframe,
            self.city_column,
            "treinamento",
        )

        _validate_unique_city_dates(
            cities,
            dates,
            "treinamento",
        )

        self.city_levels_ = tuple(sorted(cities.unique().tolist(), key=str))

        self.origin_date_ = pd.Timestamp(dates.min())
        self.training_max_date_ = pd.Timestamp(dates.max())
        self.training_timezone_ = dates.dt.tz

        names = [
            "intercept",
            "trend_years",
            "annual_sin",
            "annual_cos",
        ]

        names.extend(f"weekday_{weekday}" for weekday in range(1, 7))

        names.extend(
            f"city_{city_index}" for city_index in range(1, len(self.city_levels_))
        )

        names.extend(
            f"city_{city_index}_weekday_{weekday}"
            for city_index in range(1, len(self.city_levels_))
            for weekday in range(1, 7)
        )

        self.feature_names_ = tuple(names)

        return self

    def transform(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Transforma datas e cidades em atributos numéricos."""

        if (
            self.city_levels_ is None
            or self.origin_date_ is None
            or self.training_max_date_ is None
        ):
            raise RuntimeError(
                "O encoder ainda não foi ajustado. Execute fit() primeiro."
            )

        _validate_dataframe(
            dataframe,
            (self.date_column, self.city_column),
            "previsão",
        )

        dates = _normalize_dates(
            dataframe,
            self.date_column,
            "previsão",
        )

        cities = _normalize_cities(
            dataframe,
            self.city_column,
            "previsão",
        )

        _validate_timezone_compatibility(
            dates,
            self.training_timezone_,
        )

        _validate_unique_city_dates(
            cities,
            dates,
            "previsão",
        )

        unknown_cities = set(cities.unique()) - set(self.city_levels_)

        if unknown_cities:
            raise ValueError(
                "Existem cidades sem histórico no treinamento: "
                f"{', '.join(sorted(unknown_cities))}."
            )

        weekdays = dates.dt.day_of_week.to_numpy(dtype=int)
        days_of_year = dates.dt.day_of_year.to_numpy(dtype=float)

        days_in_year = np.where(
            dates.dt.is_leap_year.to_numpy(),
            366.0,
            365.0,
        )

        annual_phase = 2.0 * np.pi * (days_of_year - 1.0) / days_in_year

        if dates.dt.tz is None:
            calendar_dates = dates
            calendar_origin = self.origin_date_
        else:
            calendar_dates = dates.dt.tz_localize(None)
            calendar_origin = self.origin_date_.tz_localize(None)

        calendar_days = (calendar_dates - calendar_origin).dt.days.to_numpy(dtype=float)

        trend_years = calendar_days / 365.25

        city_values = cities.to_numpy()

        columns: dict[str, np.ndarray] = {
            "intercept": np.ones(len(dataframe), dtype=float),
            "trend_years": trend_years.astype(float),
            "annual_sin": np.sin(annual_phase),
            "annual_cos": np.cos(annual_phase),
        }

        for weekday in range(1, 7):
            columns[f"weekday_{weekday}"] = (weekdays == weekday).astype(float)

        for city_index, city in enumerate(
            self.city_levels_[1:],
            start=1,
        ):
            city_indicator = (city_values == city).astype(float)

            columns[f"city_{city_index}"] = city_indicator

            for weekday in range(1, 7):
                columns[f"city_{city_index}_weekday_{weekday}"] = city_indicator * (
                    weekdays == weekday
                ).astype(float)

        return (
            pd.DataFrame(
                columns,
                index=dataframe.index,
            )
            .loc[:, self.feature_names_]
            .astype(float)
        )


def _validate_design_matrix(
    design: pd.DataFrame,
    context: str,
) -> None:
    """Verifica finitude e posto completo da matriz de atributos."""

    values = design.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"A matriz de atributos de '{context}' contém valores não finitos."
        )

    rank = int(np.linalg.matrix_rank(values))
    feature_count = values.shape[1]

    if rank < feature_count:
        raise ValueError(
            f"A matriz de atributos de '{context}' não possui posto completo: "
            f"posto {rank} para {feature_count} colunas. "
            "Revise a engenharia de atributos e as categorias observadas."
        )


# ---------------------------------------------------------------------------
# Configuração dos modelos estatísticos
# ---------------------------------------------------------------------------


def _validate_glm_configuration(
    max_iter: int,
    tolerance: float,
) -> None:
    """Valida configurações comuns dos modelos GLM."""

    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("'max_iter' deve ser um inteiro positivo.")

    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("'tolerance' deve ser positivo e finito.")


def _validate_timezone_compatibility(
    dates: pd.Series,
    training_timezone: Any,
) -> None:
    """Garante compatibilidade de fuso entre treino e previsão."""

    prediction_timezone = str(dates.dt.tz) if dates.dt.tz is not None else None

    expected_timezone = (
        str(training_timezone) if training_timezone is not None else None
    )

    if prediction_timezone != expected_timezone:
        raise ValueError("Treinamento e previsão devem utilizar o mesmo fuso horário.")


def _validate_prediction_horizon(
    dates: pd.Series,
    training_max_date: pd.Timestamp,
) -> None:
    """Garante que a previsão esteja fora do período de treinamento."""

    if (dates <= training_max_date).any():
        raise ValueError(
            "As datas de previsão devem ser posteriores à última data do treinamento."
        )


# ---------------------------------------------------------------------------
# Regressão de Poisson
# ---------------------------------------------------------------------------


class PoissonDemandRegressor:
    """Modelo GLM Poisson para previsão de quantidade de pedidos.

    Utiliza:
    - Tendência temporal.
    - Sazonalidade anual cíclica.
    - Efeitos de dia da semana.
    - Efeitos de cidade.
    - Interações entre cidade e dia da semana.

    O alvo deve representar contagens inteiras não negativas.
    """

    def __init__(
        self,
        date_column: str = "date",
        city_column: str = "city",
        target_column: str = "orders",
        max_iter: int = 100,
        tolerance: float = 1e-8,
    ) -> None:
        _validate_glm_configuration(max_iter, tolerance)

        self.date_column = date_column
        self.city_column = city_column
        self.target_column = target_column
        self.max_iter = max_iter
        self.tolerance = float(tolerance)

        self.encoder_: _DemandDesignEncoder | None = None
        self.model_: Any = None
        self.results_: Any = None
        self.dispersion_report_: CountDispersionReport | None = None
        self.n_samples_seen_: int = 0

    def fit(
        self,
        dataframe: pd.DataFrame,
    ) -> PoissonDemandRegressor:
        """Ajusta o GLM Poisson com os dados históricos."""

        _validate_dataframe(
            dataframe,
            (
                self.date_column,
                self.city_column,
                self.target_column,
            ),
            "treinamento",
        )

        target = _normalize_count_target(
            dataframe,
            self.target_column,
            "treinamento",
        )

        if not np.any(target > 0):
            raise ValueError(
                "O treinamento deve possuir pelo menos um pedido positivo."
            )

        encoder = _DemandDesignEncoder(
            self.date_column,
            self.city_column,
        ).fit(dataframe)

        design = encoder.transform(dataframe)
        _validate_design_matrix(design, "treinamento Poisson")

        GLM, Poisson, _, Log = _load_statsmodels()

        model = GLM(
            endog=target,
            exog=design,
            family=Poisson(link=Log()),
        )

        results = model.fit(
            maxiter=self.max_iter,
            tol=self.tolerance,
        )

        if not results.converged:
            raise RuntimeError(
                "O modelo Poisson não convergiu. "
                "Revise os atributos ou aumente max_iter."
            )

        expected = np.asarray(
            results.fittedvalues,
            dtype=float,
        )

        if not np.isfinite(expected).all() or np.any(expected <= 0):
            raise RuntimeError("O modelo Poisson produziu médias ajustadas inválidas.")

        dispersion = assess_count_dispersion(
            target,
            expected=expected,
            model_degrees_of_freedom=design.shape[1],
        )

        self.encoder_ = encoder
        self.model_ = model
        self.results_ = results
        self.dispersion_report_ = dispersion
        self.n_samples_seen_ = len(target)

        return self

    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.Series:
        """Prevê quantidades de pedidos para datas futuras."""

        if self.encoder_ is None or self.results_ is None:
            raise RuntimeError(
                "O modelo ainda não foi ajustado. Execute fit() primeiro."
            )

        _validate_dataframe(
            dataframe,
            (
                self.date_column,
                self.city_column,
            ),
            "previsão",
        )

        dates = _normalize_dates(
            dataframe,
            self.date_column,
            "previsão",
        )

        _validate_timezone_compatibility(
            dates,
            self.encoder_.training_timezone_,
        )

        _validate_prediction_horizon(
            dates,
            self.encoder_.training_max_date_,
        )

        design = self.encoder_.transform(dataframe)

        predictions = np.asarray(
            self.results_.predict(exog=design),
            dtype=float,
        )

        if not np.isfinite(predictions).all() or np.any(predictions < 0):
            raise RuntimeError("O modelo Poisson produziu previsões inválidas.")

        return pd.Series(
            predictions,
            index=dataframe.index,
            name="prediction",
            dtype=float,
        )


# ---------------------------------------------------------------------------
# Regressão binomial negativa
# ---------------------------------------------------------------------------


class NegativeBinomialDemandRegressor:
    """Modelo GLM Negative Binomial para previsão de contagens.

    Utiliza a distribuição NB2 do statsmodels.

    O parâmetro alpha é fixo. Ele deve ser selecionado por experimentação
    e validação temporal, preferencialmente após identificar sobredispersão
    no modelo Poisson.

    O modelo utiliza a mesma engenharia temporal de PoissonDemandRegressor.
    """

    def __init__(
        self,
        date_column: str = "date",
        city_column: str = "city",
        target_column: str = "orders",
        alpha: float = 1.0,
        max_iter: int = 100,
        tolerance: float = 1e-8,
    ) -> None:
        _validate_glm_configuration(max_iter, tolerance)

        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not np.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError("'alpha' deve ser positivo e finito.")

        self.date_column = date_column
        self.city_column = city_column
        self.target_column = target_column
        self.alpha = float(alpha)
        self.max_iter = max_iter
        self.tolerance = float(tolerance)

        self.encoder_: _DemandDesignEncoder | None = None
        self.model_: Any = None
        self.results_: Any = None
        self.n_samples_seen_: int = 0

    def fit(
        self,
        dataframe: pd.DataFrame,
    ) -> NegativeBinomialDemandRegressor:
        """Ajusta o modelo Negative Binomial NB2."""

        _validate_dataframe(
            dataframe,
            (
                self.date_column,
                self.city_column,
                self.target_column,
            ),
            "treinamento",
        )

        target = _normalize_count_target(
            dataframe,
            self.target_column,
            "treinamento",
        )

        if not np.any(target > 0):
            raise ValueError(
                "O treinamento deve possuir pelo menos um pedido positivo."
            )

        encoder = _DemandDesignEncoder(
            self.date_column,
            self.city_column,
        ).fit(dataframe)

        design = encoder.transform(dataframe)
        _validate_design_matrix(design, "treinamento Negative Binomial")

        GLM, _, NegativeBinomial, Log = _load_statsmodels()

        model = GLM(
            endog=target,
            exog=design,
            family=NegativeBinomial(
                alpha=self.alpha,
                link=Log(),
            ),
        )

        results = model.fit(
            maxiter=self.max_iter,
            tol=self.tolerance,
        )

        if not results.converged:
            raise RuntimeError(
                "O modelo Negative Binomial não convergiu. "
                "Revise alpha, os atributos ou max_iter."
            )

        fitted = np.asarray(
            results.fittedvalues,
            dtype=float,
        )

        if not np.isfinite(fitted).all() or np.any(fitted <= 0):
            raise RuntimeError(
                "O modelo Negative Binomial produziu médias ajustadas inválidas."
            )

        self.encoder_ = encoder
        self.model_ = model
        self.results_ = results
        self.n_samples_seen_ = len(target)

        return self

    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.Series:
        """Prevê quantidades de pedidos para datas futuras."""

        if self.encoder_ is None or self.results_ is None:
            raise RuntimeError(
                "O modelo ainda não foi ajustado. Execute fit() primeiro."
            )

        _validate_dataframe(
            dataframe,
            (
                self.date_column,
                self.city_column,
            ),
            "previsão",
        )

        dates = _normalize_dates(
            dataframe,
            self.date_column,
            "previsão",
        )

        _validate_timezone_compatibility(
            dates,
            self.encoder_.training_timezone_,
        )

        _validate_prediction_horizon(
            dates,
            self.encoder_.training_max_date_,
        )

        design = self.encoder_.transform(dataframe)

        predictions = np.asarray(
            self.results_.predict(exog=design),
            dtype=float,
        )

        if not np.isfinite(predictions).all() or np.any(predictions < 0):
            raise RuntimeError(
                "O modelo Negative Binomial produziu previsões inválidas."
            )

        return pd.Series(
            predictions,
            index=dataframe.index,
            name="prediction",
            dtype=float,
        )


__all__ = [
    "CountDispersionReport",
    "NegativeBinomialDemandRegressor",
    "PoissonDemandRegressor",
    "aggregate_daily_demand",
    "assess_count_dispersion",
]
