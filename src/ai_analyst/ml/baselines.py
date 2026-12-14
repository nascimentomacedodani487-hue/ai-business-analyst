"""Modelos de referência para experimentos de Machine Learning.

Baselines disponíveis:
- MeanRegressor: previsão pela média do alvo de treinamento.
- MedianRegressor: previsão pela mediana do alvo de treinamento.
- CityWeekdayMeanBaseline: média histórica por cidade e dia da semana.
- SeasonalNaiveBaseline: previsão sazonal usando o mesmo dia da semana
  da semana anterior.

Os modelos de previsão de demanda utilizam dados organizados por cidade
e dia. O treinamento é separado da previsão para evitar vazamento
de informações do conjunto de teste.

O módulo não depende de scikit-learn ou statsmodels.
"""

from __future__ import annotations

from collections.abc import Hashable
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
    """Valida o DataFrame e a presença das colunas obrigatórias."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(f"'{context}' deve ser um pandas.DataFrame.")

    if dataframe.empty:
        raise ValueError(f"'{context}' não pode estar vazio.")

    if not dataframe.columns.is_unique:
        raise ValueError(f"'{context}' não pode possuir colunas duplicadas.")

    missing_columns = set(required_columns) - set(dataframe.columns)

    if missing_columns:
        names = ", ".join(sorted(missing_columns))
        raise ValueError(f"'{context}' não contém as colunas obrigatórias: {names}.")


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
    """Converte a coluna temporal para datas normalizadas."""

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


def _normalize_city_values(
    dataframe: pd.DataFrame,
    city_column: str,
    context: str,
) -> pd.Series:
    """Valida os identificadores de cidade."""

    if not isinstance(city_column, str) or not city_column.strip():
        raise ValueError("'city_column' deve ser um texto não vazio.")

    if city_column not in dataframe.columns:
        raise ValueError(f"A coluna de cidade '{city_column}' não foi encontrada.")

    cities = dataframe[city_column]

    for value in cities:
        if not isinstance(value, Hashable):
            raise TypeError(
                f"A coluna '{city_column}' de '{context}' "
                "contém identificadores de cidade não hashable."
            )

        if pd.isna(value):
            raise ValueError(
                f"A coluna '{city_column}' de '{context}' contém valores nulos."
            )

    return cities


def _normalize_target(
    dataframe: pd.DataFrame,
    target_column: str,
    context: str,
) -> np.ndarray:
    """Converte o alvo para valores numéricos finitos."""

    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("'target_column' deve ser um texto não vazio.")

    if target_column not in dataframe.columns:
        raise ValueError(f"A variável-alvo '{target_column}' não foi encontrada.")

    try:
        target = pd.to_numeric(
            dataframe[target_column],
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
            "deve conter valores finitos e não nulos."
        )

    return target


def _validate_unique_city_dates(
    cities: pd.Series,
    dates: pd.Series,
    context: str,
) -> None:
    """Garante uma única observação por cidade e data."""

    keys = list(
        zip(
            cities.tolist(),
            dates.tolist(),
            strict=True,
        )
    )

    if len(keys) != len(set(keys)):
        raise ValueError(
            f"'{context}' deve possuir somente uma observação "
            "por combinação de cidade e data."
        )


def _validate_timezone_match(
    training_timezone: Any,
    prediction_dates: pd.Series,
) -> None:
    """Verifica a compatibilidade entre os fusos de treino e previsão.

    Exige que treinamento e previsão utilizem o mesmo padrão de fuso
    horário. Isso impede que datas sejam interpretadas em calendários
    locais diferentes durante a previsão.
    """

    prediction_timezone = prediction_dates.dt.tz

    if (training_timezone is None) != (prediction_timezone is None):
        raise ValueError(
            "Treinamento e previsão devem utilizar o mesmo padrão de fuso horário."
        )

    if training_timezone is not None and str(training_timezone) != str(
        prediction_timezone
    ):
        raise ValueError("Treinamento e previsão devem utilizar o mesmo fuso horário.")


# ---------------------------------------------------------------------------
# Regressão: média constante
# ---------------------------------------------------------------------------


class MeanRegressor:
    """Regressor que prevê a média do alvo observado no treinamento.

    Compatível com o fluxo básico de estimadores: fit(X, y) e predict(X).

    O parâmetro X é utilizado para determinar a quantidade de previsões,
    mas não influencia o valor previsto.
    """

    def __init__(self) -> None:
        self.mean_: float | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int = 0

    def fit(
        self,
        X: Any,
        y: Any,
    ) -> MeanRegressor:
        """Ajusta o baseline utilizando somente o alvo de treinamento."""

        try:
            sample_count = len(X)
        except TypeError as exc:
            raise TypeError("'X' deve ser uma coleção com número de linhas.") from exc

        target = np.asarray(y)

        if target.ndim != 1:
            raise ValueError("'y' deve ser unidimensional.")

        if sample_count != len(target):
            raise ValueError("'X' e 'y' devem possuir o mesmo número de linhas.")

        if len(target) == 0:
            raise ValueError("'y' não pode estar vazio.")

        if np.issubdtype(target.dtype, np.bool_):
            raise TypeError("'y' não pode conter valores booleanos.")

        try:
            numeric_target = pd.to_numeric(
                pd.Series(target),
                errors="raise",
            ).to_numpy(dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("'y' deve conter valores numéricos.") from exc

        if not np.isfinite(numeric_target).all():
            raise ValueError("'y' deve conter valores finitos e não nulos.")

        if isinstance(X, pd.DataFrame):
            self.n_features_in_ = X.shape[1]
        elif isinstance(X, pd.Series):
            self.n_features_in_ = 1
        else:
            features = np.asarray(X)

            if features.ndim == 1:
                self.n_features_in_ = 1
            elif features.ndim == 2:
                self.n_features_in_ = features.shape[1]
            else:
                raise ValueError("'X' deve ser unidimensional ou bidimensional.")

        self.mean_ = float(numeric_target.mean())
        self.n_samples_seen_ = len(numeric_target)

        return self

    def predict(self, X: Any) -> np.ndarray:
        """Gera previsões constantes para as observações informadas."""

        if self.mean_ is None:
            raise RuntimeError(
                "O modelo ainda não foi ajustado. Execute fit(X, y) primeiro."
            )

        try:
            sample_count = len(X)
        except TypeError as exc:
            raise TypeError("'X' deve ser uma coleção com número de linhas.") from exc

        return np.full(
            sample_count,
            self.mean_,
            dtype=float,
        )


# ---------------------------------------------------------------------------
# Regressão: mediana constante
# ---------------------------------------------------------------------------


class MedianRegressor:
    """Regressor que prevê a mediana do alvo observado no treinamento.

    Compatível com o fluxo básico de estimadores: fit(X, y) e predict(X).

    O parâmetro X é utilizado para determinar a quantidade de previsões,
    mas não influencia o valor previsto.

    A mediana é menos sensível a valores extremos do que a média,
    oferecendo uma referência robusta para métricas como MAE.
    """

    def __init__(self) -> None:
        self.median_: float | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int = 0

    def fit(
        self,
        X: Any,
        y: Any,
    ) -> MedianRegressor:
        """Ajusta o baseline utilizando somente o target de treinamento."""

        try:
            sample_count = len(X)
        except TypeError as exc:
            raise TypeError("'X' deve ser uma coleção com número de linhas.") from exc

        target = np.asarray(y)

        if target.ndim != 1:
            raise ValueError("'y' deve ser unidimensional.")

        if sample_count != len(target):
            raise ValueError("'X' e 'y' devem possuir o mesmo número de linhas.")

        if len(target) == 0:
            raise ValueError("'y' não pode estar vazio.")

        if np.issubdtype(target.dtype, np.bool_):
            raise TypeError("'y' não pode conter valores booleanos.")

        try:
            numeric_target = pd.to_numeric(
                pd.Series(target),
                errors="raise",
            ).to_numpy(dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("'y' deve conter valores numéricos.") from exc

        if not np.isfinite(numeric_target).all():
            raise ValueError("'y' deve conter valores finitos e não nulos.")

        if isinstance(X, pd.DataFrame):
            self.n_features_in_ = X.shape[1]
        elif isinstance(X, pd.Series):
            self.n_features_in_ = 1
        else:
            features = np.asarray(X)

            if features.ndim == 1:
                self.n_features_in_ = 1
            elif features.ndim == 2:
                self.n_features_in_ = features.shape[1]
            else:
                raise ValueError("'X' deve ser unidimensional ou bidimensional.")

        self.median_ = float(np.median(numeric_target))
        self.n_samples_seen_ = len(numeric_target)

        return self

    def predict(self, X: Any) -> np.ndarray:
        """Gera previsões constantes para as observações informadas."""

        if self.median_ is None:
            raise RuntimeError(
                "O modelo ainda não foi ajustado. Execute fit(X, y) primeiro."
            )

        try:
            sample_count = len(X)
        except TypeError as exc:
            raise TypeError("'X' deve ser uma coleção com número de linhas.") from exc

        return np.full(
            sample_count,
            self.median_,
            dtype=float,
        )


# ---------------------------------------------------------------------------
# Forecasting: média por cidade e dia da semana
# ---------------------------------------------------------------------------


class CityWeekdayMeanBaseline:
    """Prevê a média histórica por cidade e dia da semana.

    O treinamento calcula a média do alvo para cada combinação:

        (cidade, dia da semana)

    A previsão utiliza somente as médias calculadas no treinamento.

    Para combinações ainda não observadas, utiliza a média global
    do alvo de treinamento.
    """

    def __init__(
        self,
        date_column: str = "date",
        city_column: str = "city",
        target_column: str = "orders",
    ) -> None:
        self.date_column = date_column
        self.city_column = city_column
        self.target_column = target_column

        self.group_means_: dict[tuple[Hashable, int], float] | None = None
        self.global_mean_: float | None = None
        self.training_timezone_: Any = None
        self.n_samples_seen_: int = 0

    def fit(
        self,
        dataframe: pd.DataFrame,
    ) -> CityWeekdayMeanBaseline:
        """Calcula as médias históricas utilizando os dados de treinamento."""

        required_columns = (
            self.date_column,
            self.city_column,
            self.target_column,
        )

        _validate_dataframe(
            dataframe,
            required_columns,
            "dataframe",
        )

        dates = _normalize_dates(
            dataframe,
            self.date_column,
            "treinamento",
        )

        cities = _normalize_city_values(
            dataframe,
            self.city_column,
            "treinamento",
        )

        target = _normalize_target(
            dataframe,
            self.target_column,
            "treinamento",
        )

        _validate_unique_city_dates(
            cities,
            dates,
            "treinamento",
        )

        training_data = pd.DataFrame(
            {
                "city": cities.to_numpy(),
                "weekday": dates.dt.day_of_week.to_numpy(),
                "target": target,
            }
        )

        grouped_means = training_data.groupby(
            ["city", "weekday"],
            sort=False,
            observed=True,
        )["target"].mean()

        self.group_means_ = {
            (city, int(weekday)): float(mean)
            for (city, weekday), mean in grouped_means.items()
        }

        self.global_mean_ = float(target.mean())
        self.training_timezone_ = dates.dt.tz
        self.n_samples_seen_ = len(target)

        return self

    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.Series:
        """Prevê utilizando as médias aprendidas no treinamento."""

        if self.group_means_ is None or self.global_mean_ is None:
            raise RuntimeError(
                "O modelo ainda não foi ajustado. Execute fit() primeiro."
            )

        required_columns = (
            self.date_column,
            self.city_column,
        )

        _validate_dataframe(
            dataframe,
            required_columns,
            "dataframe",
        )

        dates = _normalize_dates(
            dataframe,
            self.date_column,
            "previsão",
        )

        cities = _normalize_city_values(
            dataframe,
            self.city_column,
            "previsão",
        )

        _validate_timezone_match(
            self.training_timezone_,
            dates,
        )

        _validate_unique_city_dates(
            cities,
            dates,
            "previsão",
        )

        weekdays = dates.dt.day_of_week.to_numpy()

        predictions = [
            self.group_means_.get(
                (city, int(weekday)),
                self.global_mean_,
            )
            for city, weekday in zip(
                cities.tolist(),
                weekdays,
                strict=True,
            )
        ]

        return pd.Series(
            predictions,
            index=dataframe.index,
            name="prediction",
            dtype=float,
        )


# ---------------------------------------------------------------------------
# Forecasting: sazonal ingênuo
# ---------------------------------------------------------------------------


class SeasonalNaiveBaseline:
    """Prevê utilizando o valor da mesma cidade na semana anterior.

    Para uma observação na data t, utiliza o valor da data:

        t - season_length_days

    A previsão é realizada com origem fixa:

    - Valores do conjunto de treinamento podem ser utilizados.
    - Para datas posteriores dentro do horizonte, utiliza previsões
      anteriores, nunca valores reais do conjunto de teste.
    - Não realiza atualização com valores observados durante o teste.

    Cada combinação de cidade e data deve possuir somente uma observação.
    """

    def __init__(
        self,
        date_column: str = "date",
        city_column: str = "city",
        target_column: str = "orders",
        season_length_days: int = 7,
    ) -> None:
        if (
            isinstance(season_length_days, bool)
            or not isinstance(season_length_days, int)
            or season_length_days <= 0
        ):
            raise ValueError("'season_length_days' deve ser um inteiro positivo.")

        self.date_column = date_column
        self.city_column = city_column
        self.target_column = target_column
        self.season_length_days = season_length_days

        self.history_: dict[tuple[Hashable, pd.Timestamp], float] | None = None
        self.training_max_date_: pd.Timestamp | None = None
        self.training_timezone_: Any = None
        self.n_samples_seen_: int = 0

    def fit(
        self,
        dataframe: pd.DataFrame,
    ) -> SeasonalNaiveBaseline:
        """Armazena o histórico observado no conjunto de treinamento."""

        required_columns = (
            self.date_column,
            self.city_column,
            self.target_column,
        )

        _validate_dataframe(
            dataframe,
            required_columns,
            "dataframe",
        )

        dates = _normalize_dates(
            dataframe,
            self.date_column,
            "treinamento",
        )

        cities = _normalize_city_values(
            dataframe,
            self.city_column,
            "treinamento",
        )

        target = _normalize_target(
            dataframe,
            self.target_column,
            "treinamento",
        )

        _validate_unique_city_dates(
            cities,
            dates,
            "treinamento",
        )

        self.history_ = {
            (city, timestamp): float(value)
            for city, timestamp, value in zip(
                cities.tolist(),
                dates.tolist(),
                target.tolist(),
                strict=True,
            )
        }

        self.training_max_date_ = pd.Timestamp(dates.max())
        self.training_timezone_ = dates.dt.tz
        self.n_samples_seen_ = len(target)

        return self

    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.Series:
        """Gera previsões sazonais sem utilizar o alvo real do horizonte."""

        if self.history_ is None or self.training_max_date_ is None:
            raise RuntimeError(
                "O modelo ainda não foi ajustado. Execute fit() primeiro."
            )

        required_columns = (
            self.date_column,
            self.city_column,
        )

        _validate_dataframe(
            dataframe,
            required_columns,
            "dataframe",
        )

        dates = _normalize_dates(
            dataframe,
            self.date_column,
            "previsão",
        )

        cities = _normalize_city_values(
            dataframe,
            self.city_column,
            "previsão",
        )

        _validate_timezone_match(
            self.training_timezone_,
            dates,
        )

        if (dates <= self.training_max_date_).any():
            raise ValueError(
                "As datas de previsão devem ser posteriores "
                "à última data do treinamento."
            )

        _validate_unique_city_dates(
            cities,
            dates,
            "previsão",
        )

        # As previsões anteriores ficam disponíveis para construir
        # um horizonte fixo recursivo sem consultar os alvos reais do teste.
        predicted_history: dict[
            tuple[Hashable, pd.Timestamp],
            float,
        ] = {}

        predictions = np.empty(
            len(dataframe),
            dtype=float,
        )

        ordered_positions = sorted(
            range(len(dataframe)),
            key=lambda position: dates.iloc[position],
        )

        city_values = cities.tolist()

        for position in ordered_positions:
            city = city_values[position]
            current_date = pd.Timestamp(dates.iloc[position])

            # DateOffset preserva o dia do calendário e o horário local,
            # inclusive quando há transição de horário de verão.
            previous_date = current_date - pd.DateOffset(
                days=self.season_length_days,
            )

            previous_key = (city, previous_date)
            current_key = (city, current_date)

            if previous_key in self.history_:
                prediction = self.history_[previous_key]

            elif previous_key in predicted_history:
                prediction = predicted_history[previous_key]

            else:
                raise ValueError(
                    "Não existe observação histórica nem previsão anterior "
                    f"para a cidade '{city}' na data de referência "
                    f"{previous_date.date()}."
                )

            predictions[position] = prediction
            predicted_history[current_key] = prediction

        return pd.Series(
            predictions,
            index=dataframe.index,
            name="prediction",
            dtype=float,
        )


__all__ = [
    "CityWeekdayMeanBaseline",
    "MeanRegressor",
    "MedianRegressor",
    "SeasonalNaiveBaseline",
]
