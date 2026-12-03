"""Divisões temporais reproduzíveis para experimentos de Machine Learning.

Responsabilidades:
- Separar dados de treino e teste respeitando a ordem temporal.
- Criar janelas de validação temporal expansiva.
- Impedir sobreposição temporal entre treino e teste.
- Preservar os registros que pertencem à mesma data na mesma partição.

Este módulo não realiza treinamento ou avaliação de modelos.
Não utiliza divisões aleatórias.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np
import pandas as pd

TemporalValue = str | date | datetime | pd.Timestamp


# ---------------------------------------------------------------------------
# Contrato de saída
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TemporalSplit:
    """Resultado de uma divisão temporal entre treino e teste.

    Attributes:
        train: Observações utilizadas no treinamento.
        test: Observações utilizadas na avaliação.
        time_column: Coluna utilizada para ordenar e separar os dados.
        train_start: Primeiro timestamp efetivo da partição de treino.
        train_end: Último timestamp efetivo da partição de treino.
        test_start: Primeiro timestamp efetivo da partição de teste.
        test_end: Último timestamp efetivo da partição de teste.

    Os DataFrames são armazenados como cópias independentes dos dados
    recebidos. Eles podem ser manipulados pelo consumidor sem modificar
    o DataFrame original.

    Uma mesma data do calendário não pode aparecer simultaneamente
    nas partições de treino e teste, mesmo quando os timestamps são
    diferentes dentro daquele dia.

    As duas partições devem possuir exatamente as mesmas colunas
    e na mesma ordem.
    """

    train: pd.DataFrame = field(repr=False, compare=False)
    test: pd.DataFrame = field(repr=False, compare=False)
    time_column: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def __post_init__(self) -> None:
        if not isinstance(self.train, pd.DataFrame):
            raise TypeError("'train' deve ser um pandas.DataFrame.")

        if not isinstance(self.test, pd.DataFrame):
            raise TypeError("'test' deve ser um pandas.DataFrame.")

        # A validação de partições vazias precede a comparação de schemas.
        # Assim, preservamos os erros específicos para treino e teste vazios.
        if self.train.empty:
            raise ValueError("A partição de treino não pode estar vazia.")

        if self.test.empty:
            raise ValueError("A partição de teste não pode estar vazia.")

        if tuple(self.train.columns) != tuple(self.test.columns):
            raise ValueError(
                "'train' e 'test' devem possuir exatamente "
                "as mesmas colunas e na mesma ordem."
            )

        if not isinstance(self.time_column, str) or not self.time_column.strip():
            raise ValueError("'time_column' deve ser um texto não vazio.")

        train = self.train.copy(deep=True)
        test = self.test.copy(deep=True)

        train_timestamps = _normalize_time_column(train, self.time_column)
        test_timestamps = _normalize_time_column(test, self.time_column)

        # A compatibilidade deve ser verificada entre as próprias partições
        # antes de comparar seus limites temporais.
        _validate_timezone_compatibility(
            train_timestamps,
            pd.Timestamp(test_timestamps.min()),
            "test_start",
        )

        actual_bounds = {
            "train_start": pd.Timestamp(train_timestamps.min()),
            "train_end": pd.Timestamp(train_timestamps.max()),
            "test_start": pd.Timestamp(test_timestamps.min()),
            "test_end": pd.Timestamp(test_timestamps.max()),
        }

        for field_name, actual_value in actual_bounds.items():
            supplied_value = _coerce_timestamp(
                getattr(self, field_name),
                field_name,
            )

            relevant_timestamps = (
                train_timestamps if field_name.startswith("train") else test_timestamps
            )

            _validate_timezone_compatibility(
                relevant_timestamps,
                supplied_value,
                field_name,
            )

            if supplied_value != actual_value:
                raise ValueError(
                    f"'{field_name}' não corresponde ao intervalo temporal "
                    "real dos dados."
                )

            object.__setattr__(self, field_name, supplied_value)

        if actual_bounds["train_end"] >= actual_bounds["test_start"]:
            raise ValueError(
                "As partições possuem sobreposição temporal: "
                "o treino deve terminar antes do teste."
            )

        _validate_disjoint_calendar_dates(
            train_timestamps,
            test_timestamps,
        )

        object.__setattr__(self, "train", train)
        object.__setattr__(self, "test", test)

    @property
    def train_size(self) -> int:
        """Quantidade de observações utilizadas no treinamento."""

        return len(self.train)

    @property
    def test_size(self) -> int:
        """Quantidade de observações utilizadas na avaliação."""

        return len(self.test)


# ---------------------------------------------------------------------------
# Normalização e validação temporal
# ---------------------------------------------------------------------------


def _is_date_only(value: TemporalValue) -> bool:
    """Identifica valores que representam uma data sem horário."""

    if isinstance(value, date) and not isinstance(value, datetime):
        return True

    if isinstance(value, str):
        return re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()) is not None

    return False


def _coerce_timestamp(
    value: TemporalValue,
    field_name: str,
    *,
    inclusive_end: bool = False,
) -> pd.Timestamp:
    """Converte um limite temporal para pandas.Timestamp.

    Datas sem horário utilizadas como limite final são interpretadas
    como o último instante daquele dia, evitando excluir registros
    posteriores à meia-noite.
    """

    if isinstance(value, bool):
        raise TypeError(f"'{field_name}' não pode ser booleano.")

    if not isinstance(value, (str, date, datetime, pd.Timestamp)):
        raise TypeError(
            f"'{field_name}' deve ser uma string, date, datetime ou pandas.Timestamp."
        )

    date_only = _is_date_only(value)

    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"'{field_name}' deve representar uma data ou timestamp válido."
        ) from exc

    if pd.isna(timestamp):
        raise ValueError(f"'{field_name}' não pode ser uma data nula.")

    if inclusive_end and date_only:
        timestamp = timestamp + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)

    return timestamp


def _normalize_time_column(
    dataframe: pd.DataFrame,
    time_column: str,
) -> pd.Series:
    """Valida e converte a coluna temporal para datetime.

    Valores numéricos e booleanos são rejeitados explicitamente.
    O pandas interpreta inteiros e floats como offsets temporais
    (por padrão, nanossegundos desde a época Unix), o que não é
    apropriado para uma coluna que deveria conter datas ou timestamps.

    A validação também verifica valores individuais em colunas object,
    impedindo que números misturados com strings sejam convertidos
    silenciosamente em timestamps.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("'dataframe' deve ser um pandas.DataFrame.")

    if dataframe.empty:
        raise ValueError("'dataframe' não pode estar vazio.")

    if not dataframe.columns.is_unique:
        raise ValueError("'dataframe' não pode possuir nomes de colunas duplicados.")

    if not isinstance(time_column, str) or not time_column.strip():
        raise ValueError("'time_column' deve ser um texto não vazio.")

    if time_column not in dataframe.columns:
        raise ValueError(
            f"A coluna temporal '{time_column}' não foi encontrada no DataFrame."
        )

    values = dataframe[time_column]

    if pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise ValueError(
            f"A coluna temporal '{time_column}' não pode conter "
            "valores numéricos ou booleanos. "
            "Utilize datas ou timestamps explícitos."
        )

    non_null_values = values.dropna()

    accepted_types = (
        str,
        date,
        datetime,
        pd.Timestamp,
        np.datetime64,
    )

    invalid_types = non_null_values.map(
        lambda value: not isinstance(value, accepted_types)
    )

    if invalid_types.any():
        invalid_examples = non_null_values.loc[invalid_types].head(5).tolist()

        raise ValueError(
            f"A coluna temporal '{time_column}' possui tipos de valores "
            "incompatíveis. São aceitas strings de datas, date, datetime "
            f"e pandas.Timestamp. Exemplos inválidos: {invalid_examples}."
        )

    try:
        timestamps = pd.to_datetime(
            values,
            errors="raise",
            format="mixed",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"A coluna temporal '{time_column}' contém valores inválidos."
        ) from exc

    if not isinstance(timestamps, pd.Series):
        timestamps = pd.Series(
            timestamps,
            index=dataframe.index,
            name=time_column,
        )

    if not pd.api.types.is_datetime64_any_dtype(timestamps.dtype):
        raise ValueError(
            f"A coluna temporal '{time_column}' não possui "
            "um formato datetime consistente."
        )

    if timestamps.isna().any():
        raise ValueError(f"A coluna temporal '{time_column}' contém valores nulos.")

    return timestamps


def _validate_timezone_compatibility(
    timestamps: pd.Series,
    boundary: pd.Timestamp,
    field_name: str,
) -> None:
    """Impede comparações entre datas com e sem fuso horário."""

    series_timezone = timestamps.dt.tz
    boundary_timezone = boundary.tzinfo

    if (series_timezone is None) != (boundary_timezone is None):
        raise ValueError(
            f"'{field_name}' e a coluna temporal devem utilizar "
            "o mesmo padrão de fuso horário: ambos com fuso ou ambos sem fuso."
        )


def _validate_disjoint_calendar_dates(
    train_timestamps: pd.Series,
    test_timestamps: pd.Series,
) -> None:
    """Impede que uma mesma data apareça no treino e no teste.

    A comparação utiliza a data do calendário representada por cada
    timestamp, respeitando o fuso horário presente na própria série.

    Horários diferentes não permitem dividir registros do mesmo dia
    entre as duas partições.
    """

    train_dates = set(train_timestamps.dt.date)
    test_dates = set(test_timestamps.dt.date)

    shared_dates = sorted(train_dates.intersection(test_dates))

    if shared_dates:
        examples = ", ".join(
            calendar_date.isoformat() for calendar_date in shared_dates[:5]
        )

        raise ValueError(
            "Uma mesma data não pode aparecer simultaneamente "
            "nas partições de treino e teste. "
            f"Datas compartilhadas: {examples}."
        )


# ---------------------------------------------------------------------------
# Construção das partições
# ---------------------------------------------------------------------------


def _ordered_partition(
    dataframe: pd.DataFrame,
    timestamps: pd.Series,
    positions: np.ndarray,
) -> pd.DataFrame:
    """Retorna uma partição ordenada cronologicamente.

    Os índices utilizados para ordenar são relativos ao subconjunto.
    Por isso, precisam ser convertidos novamente para posições do
    DataFrame original antes da seleção com iloc.
    """

    positions = np.asarray(positions, dtype=np.intp)

    selected_timestamps = timestamps.iloc[positions].reset_index(drop=True)

    relative_order = selected_timestamps.sort_values(
        kind="stable",
    ).index.to_numpy(dtype=np.intp)

    ordered_positions = positions[relative_order]

    return dataframe.iloc[ordered_positions].copy(deep=True)


def _build_temporal_split(
    dataframe: pd.DataFrame,
    timestamps: pd.Series,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    time_column: str,
) -> TemporalSplit:
    """Constrói e valida o resultado de uma divisão temporal."""

    train_positions = np.flatnonzero(train_mask)
    test_positions = np.flatnonzero(test_mask)

    if len(train_positions) == 0:
        raise ValueError("A divisão temporal não produziu observações de treinamento.")

    if len(test_positions) == 0:
        raise ValueError("A divisão temporal não produziu observações de teste.")

    train_timestamps = timestamps.iloc[train_positions]
    test_timestamps = timestamps.iloc[test_positions]

    train_start = pd.Timestamp(train_timestamps.min())
    train_end = pd.Timestamp(train_timestamps.max())

    test_start = pd.Timestamp(test_timestamps.min())
    test_end = pd.Timestamp(test_timestamps.max())

    if train_end >= test_start:
        raise ValueError("A divisão temporal gerou sobreposição entre treino e teste.")

    train = _ordered_partition(
        dataframe,
        timestamps,
        train_positions,
    )

    test = _ordered_partition(
        dataframe,
        timestamps,
        test_positions,
    )

    return TemporalSplit(
        train=train,
        test=test,
        time_column=time_column,
        train_start=train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
    )


# ---------------------------------------------------------------------------
# Holdout temporal
# ---------------------------------------------------------------------------


def temporal_train_test_split(
    dataframe: pd.DataFrame,
    *,
    time_column: str,
    train_end: TemporalValue,
    test_start: TemporalValue,
    test_end: TemporalValue | None = None,
) -> TemporalSplit:
    """Separa um DataFrame em treino e teste respeitando datas de corte.

    Os limites são inclusivos.

    Quando uma data é informada sem horário:
    - train_end representa o último instante daquele dia;
    - test_start representa a meia-noite do dia informado;
    - test_end representa o último instante daquele dia.

    Registros entre train_end e test_start não entram em nenhuma
    partição. Isso permite manter um intervalo temporal de separação.

    Uma mesma data do calendário não pode ser compartilhada entre
    treino e teste, mesmo quando os limites são timestamps intradiários.

    Args:
        dataframe: Dados que serão divididos.
        time_column: Coluna utilizada como referência temporal.
        train_end: Última data permitida para o treinamento.
        test_start: Primeira data permitida para o teste.
        test_end: Última data permitida para o teste.
            Quando None, utiliza o último timestamp disponível.

    Returns:
        TemporalSplit com os DataFrames de treino e teste ordenados.

    Raises:
        TypeError: Se os tipos de entrada forem incompatíveis.
        ValueError: Se as datas ou os dados forem inválidos ou
            produzirem partições vazias ou compartilhamento de datas.
    """

    timestamps = _normalize_time_column(dataframe, time_column)

    normalized_train_end = _coerce_timestamp(
        train_end,
        "train_end",
        inclusive_end=True,
    )

    normalized_test_start = _coerce_timestamp(
        test_start,
        "test_start",
    )

    normalized_test_end = (
        pd.Timestamp(timestamps.max())
        if test_end is None
        else _coerce_timestamp(
            test_end,
            "test_end",
            inclusive_end=True,
        )
    )

    _validate_timezone_compatibility(
        timestamps,
        normalized_train_end,
        "train_end",
    )

    _validate_timezone_compatibility(
        timestamps,
        normalized_test_start,
        "test_start",
    )

    _validate_timezone_compatibility(
        timestamps,
        normalized_test_end,
        "test_end",
    )

    if normalized_train_end >= normalized_test_start:
        raise ValueError(
            "'train_end' deve ser anterior a 'test_start'. "
            "A divisão não pode apresentar sobreposição temporal."
        )

    if normalized_test_end < normalized_test_start:
        raise ValueError("'test_end' não pode ser anterior a 'test_start'.")

    train_mask = (timestamps <= normalized_train_end).to_numpy(dtype=bool)

    test_mask = (
        (timestamps >= normalized_test_start) & (timestamps <= normalized_test_end)
    ).to_numpy(dtype=bool)

    return _build_temporal_split(
        dataframe,
        timestamps,
        train_mask,
        test_mask,
        time_column,
    )


# ---------------------------------------------------------------------------
# Validação temporal expansiva
# ---------------------------------------------------------------------------


def expanding_window_splits(
    dataframe: pd.DataFrame,
    *,
    time_column: str,
    test_windows: Sequence[tuple[TemporalValue, TemporalValue]],
) -> tuple[TemporalSplit, ...]:
    """Cria divisões de validação temporal com treino progressivamente maior.

    Em cada janela:
    - O treinamento utiliza todas as observações anteriores ao início
      do período de teste.
    - O teste utiliza somente as observações dentro dos limites da janela.
    - Observações de janelas de teste anteriores passam a integrar
      o treinamento das janelas seguintes.

    Os períodos de teste devem ser informados em ordem cronológica
    e não podem se sobrepor.

    Uma mesma data do calendário não pode ser dividida entre o
    treinamento e o teste de nenhuma janela.

    Args:
        dataframe: Dados que serão divididos.
        time_column: Coluna utilizada como referência temporal.
        test_windows: Sequência de pares (início, fim) dos períodos
            de avaliação.

    Returns:
        Tupla de TemporalSplit, uma para cada janela de teste.

    Raises:
        TypeError: Se test_windows não for uma sequência válida.
        ValueError: Se os intervalos forem inválidos, estiverem
            desordenados, sobrepostos ou produzirem partições vazias
            ou compartilhamento de datas.
    """

    if isinstance(test_windows, (str, bytes)) or not isinstance(
        test_windows,
        Sequence,
    ):
        raise TypeError("'test_windows' deve ser uma sequência de intervalos.")

    if not test_windows:
        raise ValueError("'test_windows' deve conter pelo menos uma janela.")

    timestamps = _normalize_time_column(dataframe, time_column)

    normalized_windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    for index, window in enumerate(test_windows):
        if (
            isinstance(window, (str, bytes))
            or not isinstance(window, Sequence)
            or len(window) != 2
        ):
            raise ValueError(
                f"A janela de índice {index} deve conter exatamente "
                "duas datas: início e fim."
            )

        window_start = _coerce_timestamp(
            window[0],
            f"test_windows[{index}].start",
        )

        window_end = _coerce_timestamp(
            window[1],
            f"test_windows[{index}].end",
            inclusive_end=True,
        )

        _validate_timezone_compatibility(
            timestamps,
            window_start,
            f"test_windows[{index}].start",
        )

        _validate_timezone_compatibility(
            timestamps,
            window_end,
            f"test_windows[{index}].end",
        )

        if window_end < window_start:
            raise ValueError(f"A janela de índice {index} termina antes de começar.")

        if normalized_windows:
            previous_end = normalized_windows[-1][1]

            if window_start <= previous_end:
                raise ValueError(
                    "As janelas de teste devem estar em ordem cronológica "
                    "e não podem se sobrepor."
                )

        normalized_windows.append((window_start, window_end))

    splits: list[TemporalSplit] = []

    for window_start, window_end in normalized_windows:
        # Todo registro anterior à janela atual pode ser utilizado
        # no treinamento, inclusive os testes das janelas anteriores.
        train_mask = (timestamps < window_start).to_numpy(dtype=bool)

        test_mask = (
            (timestamps >= window_start) & (timestamps <= window_end)
        ).to_numpy(dtype=bool)

        split = _build_temporal_split(
            dataframe,
            timestamps,
            train_mask,
            test_mask,
            time_column,
        )

        splits.append(split)

    return tuple(splits)


__all__ = [
    "TemporalSplit",
    "expanding_window_splits",
    "temporal_train_test_split",
]
