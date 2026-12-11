"""Baselines sazonais para experimentos de previsão de demanda.

Responsabilidades:
- Repetir o padrão semanal mais recente por cidade.
- Calcular médias históricas por cidade e dia da semana.
- Impedir utilização de informações do período previsto.
- Preservar o índice das observações durante a previsão.
- Validar calendários diários e contagens de pedidos.

As baselines recebem dados diários agregados no formato:
    date | city | orders

Este módulo não realiza treinamento estatístico ou persistência.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_DATE_COLUMN = "date"
DEFAULT_CITY_COLUMN = "city"
DEFAULT_TARGET_COLUMN = "orders"

SEASONAL_NAIVE_MODEL_NAME = "seasonal_naive_last_week"
CITY_WEEKDAY_MEAN_MODEL_NAME = "city_weekday_mean"

_ACCEPTED_DATETIME_TYPES = (
    str,
    date,
    datetime,
    pd.Timestamp,
    np.datetime64,
)


# ---------------------------------------------------------------------------
# Validação dos dados
# ---------------------------------------------------------------------------


def _validate_column_name(value: Any, field_name: str) -> str:
    """Valida um nome de coluna obrigatório."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' deve ser um texto não vazio.")

    return value.strip()


def _normalize_dates(
    values: pd.Series,
    field_name: str,
) -> pd.Series:
    """Converte datas explícitas em timestamps normalizados."""

    if pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise ValueError(
            f"'{field_name}' não pode conter valores numéricos ou booleanos."
        )

    non_null = values.dropna()

    invalid_types = non_null.map(
        lambda value: not isinstance(value, _ACCEPTED_DATETIME_TYPES)
    )

    if invalid_types.any():
        examples = non_null.loc[invalid_types].head(5).tolist()

        raise ValueError(
            f"'{field_name}' contém tipos de data incompatíveis. Exemplos: {examples}."
        )

    try:
        timestamps = pd.to_datetime(
            values,
            errors="raise",
            format="mixed",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"'{field_name}' contém valores de data inválidos.") from exc

    if not isinstance(timestamps, pd.Series):
        timestamps = pd.Series(
            timestamps,
            index=values.index,
            name=values.name,
        )

    if not pd.api.types.is_datetime64_any_dtype(timestamps.dtype):
        raise ValueError(f"'{field_name}' não possui um formato datetime consistente.")

    if timestamps.isna().any():
        raise ValueError(f"'{field_name}' contém datas ausentes.")

    return timestamps.dt.normalize()


def _normalize_cities(values: pd.Series) -> pd.Series:
    """Valida nomes de cidades e remove espaços externos."""

    invalid = values.isna() | ~values.map(
        lambda value: isinstance(value, str) and bool(value.strip())
    )

    if invalid.any():
        examples = values.loc[invalid].head(5).tolist()

        raise ValueError(
            "A coluna de cidades deve conter somente nomes textuais não vazios. "
            f"Exemplos inválidos: {examples}."
        )

    return values.map(str.strip)


def _normalize_count_target(values: pd.Series) -> pd.Series:
    """Valida contagens inteiras, finitas e não negativas."""

    contains_boolean = pd.api.types.is_bool_dtype(values.dtype)

    if not contains_boolean:
        contains_boolean = values.map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).any()

    if contains_boolean:
        raise ValueError("O target de demanda não pode conter valores booleanos.")

    try:
        numeric = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "O target de demanda deve conter contagens numéricas."
        ) from exc

    raw_values = numeric.to_numpy()

    if np.iscomplexobj(raw_values):
        raise ValueError("O target de demanda deve conter valores reais.")

    normalized_values: list[int] = []
    maximum_integer = np.iinfo(np.int64).max

    for value in numeric.tolist():
        if pd.isna(value):
            raise ValueError("O target de demanda contém valores ausentes.")

        if isinstance(value, (bool, np.bool_, complex, np.complexfloating)):
            raise ValueError("O target de demanda deve conter contagens reais.")

        if isinstance(value, (int, np.integer)):
            integer_value = int(value)
        else:
            try:
                numeric_value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "O target de demanda deve conter contagens numéricas."
                ) from exc

            if not np.isfinite(numeric_value):
                raise ValueError("O target de demanda deve conter valores finitos.")

            if not numeric_value.is_integer():
                raise ValueError("O target de demanda deve conter contagens inteiras.")

            integer_value = int(numeric_value)

        if integer_value < 0:
            raise ValueError("O target de demanda não pode conter contagens negativas.")

        if integer_value > maximum_integer:
            raise ValueError("O target de demanda excede o limite de int64.")

        normalized_values.append(integer_value)

    return pd.Series(
        normalized_values,
        index=values.index,
        name=values.name,
        dtype=np.int64,
    )


def _validate_unique_city_dates(
    dataframe: pd.DataFrame,
    *,
    city_column: str,
    date_column: str,
) -> None:
    """Rejeita mais de uma observação por cidade e data."""

    duplicated = dataframe.duplicated(
        subset=[city_column, date_column],
        keep=False,
    )

    if duplicated.any():
        examples = dataframe.loc[
            duplicated,
            [city_column, date_column],
        ].head(5)

        raise ValueError(
            "Deve existir somente uma observação por cidade e data. "
            f"Exemplos duplicados: {examples.to_dict(orient='records')}."
        )


def _validate_complete_daily_calendar(
    dataframe: pd.DataFrame,
    *,
    city_column: str,
    date_column: str,
    minimum_days: int = 7,
) -> None:
    """Exige calendário diário contínuo para cada cidade."""

    for city, group in dataframe.groupby(
        city_column,
        sort=False,
    ):
        dates = pd.DatetimeIndex(group[date_column].sort_values())

        if len(dates) < minimum_days:
            raise ValueError(
                f"A cidade '{city}' precisa possuir pelo menos "
                f"{minimum_days} dias de histórico."
            )

        expected_dates = pd.date_range(
            start=dates.min(),
            end=dates.max(),
            freq="D",
        )

        if not dates.equals(expected_dates):
            raise ValueError(
                f"O calendário diário da cidade '{city}' possui lacunas. "
                "Utilize dados agregados com os dias sem pedidos preenchidos."
            )


def _prepare_daily_frame(
    dataframe: pd.DataFrame,
    *,
    date_column: str,
    city_column: str,
    target_column: str | None,
) -> pd.DataFrame:
    """Valida e normaliza uma tabela diária sem modificar a entrada."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("'dataframe' deve ser um pandas.DataFrame.")

    if dataframe.empty:
        raise ValueError("'dataframe' não pode estar vazio.")

    if not dataframe.columns.is_unique:
        raise ValueError("'dataframe' não pode possuir colunas duplicadas.")

    required_columns = [
        date_column,
        city_column,
    ]

    if target_column is not None:
        required_columns.append(target_column)

    missing = [column for column in required_columns if column not in dataframe.columns]

    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes no DataFrame: {missing}.")

    normalized = dataframe.copy(deep=True)

    normalized[date_column] = _normalize_dates(
        normalized[date_column],
        date_column,
    )

    normalized[city_column] = _normalize_cities(
        normalized[city_column],
    )

    _validate_unique_city_dates(
        normalized,
        city_column=city_column,
        date_column=date_column,
    )

    if target_column is not None:
        normalized[target_column] = _normalize_count_target(normalized[target_column])

    return normalized.sort_values(
        [date_column, city_column],
        kind="stable",
    )


# ---------------------------------------------------------------------------
# Comportamento compartilhado das baselines
# ---------------------------------------------------------------------------


class _DemandBaselineBase:
    """Valida histórico, cidades conhecidas e horizonte futuro."""

    def __init__(
        self,
        *,
        date_column: str = DEFAULT_DATE_COLUMN,
        city_column: str = DEFAULT_CITY_COLUMN,
        target_column: str = DEFAULT_TARGET_COLUMN,
    ) -> None:
        self.date_column = _validate_column_name(
            date_column,
            "date_column",
        )

        self.city_column = _validate_column_name(
            city_column,
            "city_column",
        )

        self.target_column = _validate_column_name(
            target_column,
            "target_column",
        )

        if (
            len(
                {
                    self.date_column,
                    self.city_column,
                    self.target_column,
                }
            )
            != 3
        ):
            raise ValueError(
                "date_column, city_column e target_column devem ser distintos."
            )

    def _prepare_training_data(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Valida o histórico e inicializa atributos temporais comuns."""

        training = _prepare_daily_frame(
            dataframe,
            date_column=self.date_column,
            city_column=self.city_column,
            target_column=self.target_column,
        )

        _validate_complete_daily_calendar(
            training,
            city_column=self.city_column,
            date_column=self.date_column,
        )

        city_max_dates = (
            training.groupby(self.city_column)[self.date_column].max().to_dict()
        )

        self.city_levels_ = tuple(sorted(city_max_dates, key=str))

        self.training_max_date_by_city_ = city_max_dates
        self.training_max_date_ = max(city_max_dates.values())
        self.training_timezone_ = training[self.date_column].dt.tz
        self.n_samples_seen_ = len(training)

        return training

    def _prepare_future_data(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """Valida previsão exclusivamente para cidades e datas futuras."""

        if not getattr(self, "is_fitted_", False):
            raise RuntimeError(
                "A baseline ainda não foi ajustada. Execute fit() antes de predict()."
            )

        future = _prepare_daily_frame(
            dataframe,
            date_column=self.date_column,
            city_column=self.city_column,
            target_column=None,
        )

        known_cities = set(self.city_levels_)

        requested_cities = set(future[self.city_column].unique())

        unknown_cities = requested_cities.difference(known_cities)

        if unknown_cities:
            raise ValueError(
                "A previsão contém cidades sem histórico: "
                f"{sorted(unknown_cities, key=str)}."
            )

        prediction_timezone = future[self.date_column].dt.tz

        training_timezone_name = (
            str(self.training_timezone_)
            if self.training_timezone_ is not None
            else None
        )

        prediction_timezone_name = (
            str(prediction_timezone) if prediction_timezone is not None else None
        )

        if training_timezone_name != prediction_timezone_name:
            raise ValueError(
                "O histórico e as datas futuras devem utilizar o mesmo fuso horário."
            )

        for city, group in future.groupby(
            self.city_column,
            sort=False,
        ):
            maximum_training_date = self.training_max_date_by_city_[city]

            if not (group[self.date_column] > maximum_training_date).all():
                raise ValueError(
                    f"Todas as datas previstas para '{city}' devem ser "
                    "posteriores ao último dia do treinamento."
                )

        return future


# ---------------------------------------------------------------------------
# Baseline sazonal ingênua
# ---------------------------------------------------------------------------


class SeasonalNaiveDemandBaseline(_DemandBaselineBase):
    """Repete o padrão dos últimos sete dias para cada cidade.

    Para horizontes superiores a sete dias, o padrão semanal é repetido.
    Nenhum valor real do período previsto é consultado.
    """

    def fit(
        self,
        dataframe: pd.DataFrame,
    ) -> SeasonalNaiveDemandBaseline:
        """Ajusta a baseline utilizando exclusivamente o histórico."""

        self.is_fitted_ = False

        training = self._prepare_training_data(dataframe)

        last_week_values: dict[tuple[str, int], float] = {}

        for city, group in training.groupby(
            self.city_column,
            sort=False,
        ):
            city_max_date = self.training_max_date_by_city_[city]

            first_weekday_date = city_max_date - pd.DateOffset(days=6)

            last_week = group.loc[
                group[self.date_column].between(
                    first_weekday_date,
                    city_max_date,
                    inclusive="both",
                )
            ].sort_values(
                self.date_column,
                kind="stable",
            )

            expected_dates = pd.date_range(
                start=first_weekday_date,
                periods=7,
                freq="D",
            )

            observed_dates = pd.DatetimeIndex(last_week[self.date_column])

            if not observed_dates.equals(expected_dates):
                raise ValueError(
                    f"A cidade '{city}' não possui uma última semana "
                    "completa para a baseline sazonal."
                )

            for _, row in last_week.iterrows():
                weekday = int(row[self.date_column].day_of_week)

                last_week_values[(city, weekday)] = float(row[self.target_column])

        self.last_week_values_ = last_week_values
        self.is_fitted_ = True

        return self

    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.Series:
        """Prevê pedidos repetindo a última semana completa por cidade."""

        future = self._prepare_future_data(dataframe)

        predictions: list[float] = []

        for _, row in future.iterrows():
            city = row[self.city_column]
            weekday = int(row[self.date_column].day_of_week)

            key = (city, weekday)

            if key not in self.last_week_values_:
                raise ValueError(
                    f"Não existe padrão semanal de treinamento para '{city}'."
                )

            predictions.append(self.last_week_values_[key])

        return pd.Series(
            predictions,
            index=future.index,
            name="prediction",
            dtype=np.float64,
        )


# ---------------------------------------------------------------------------
# Média histórica por cidade e dia da semana
# ---------------------------------------------------------------------------


class CityWeekdayMeanDemandBaseline(_DemandBaselineBase):
    """Utiliza a média histórica por cidade e dia da semana."""

    def fit(
        self,
        dataframe: pd.DataFrame,
    ) -> CityWeekdayMeanDemandBaseline:
        """Ajusta as médias semanais com dados de treinamento."""

        self.is_fitted_ = False

        training = self._prepare_training_data(dataframe)

        training["__weekday__"] = training[self.date_column].dt.day_of_week

        grouped = training.groupby(
            [
                self.city_column,
                "__weekday__",
            ],
            sort=False,
        )[self.target_column].mean()

        self.city_weekday_means_ = {
            (city, int(weekday)): float(mean)
            for (city, weekday), mean in grouped.items()
        }

        self.is_fitted_ = True

        return self

    def predict(
        self,
        dataframe: pd.DataFrame,
    ) -> pd.Series:
        """Prevê pedidos usando a média histórica da cidade e dia da semana."""

        future = self._prepare_future_data(dataframe)

        predictions: list[float] = []

        for _, row in future.iterrows():
            city = row[self.city_column]
            weekday = int(row[self.date_column].day_of_week)

            key = (city, weekday)

            if key not in self.city_weekday_means_:
                raise ValueError(
                    "Não existe histórico para a combinação "
                    f"cidade/dia da semana: {city!r}, {weekday}."
                )

            predictions.append(self.city_weekday_means_[key])

        return pd.Series(
            predictions,
            index=future.index,
            name="prediction",
            dtype=np.float64,
        )


__all__ = [
    "CITY_WEEKDAY_MEAN_MODEL_NAME",
    "DEFAULT_CITY_COLUMN",
    "DEFAULT_DATE_COLUMN",
    "DEFAULT_TARGET_COLUMN",
    "SEASONAL_NAIVE_MODEL_NAME",
    "CityWeekdayMeanDemandBaseline",
    "SeasonalNaiveDemandBaseline",
]
