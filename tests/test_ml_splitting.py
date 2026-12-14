"""Testes de divisões temporais do módulo de Machine Learning."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ai_analyst.ml.splitting import (
    TemporalSplit,
    expanding_window_splits,
    temporal_train_test_split,
)

CITIES = (
    "São Paulo",
    "Rio de Janeiro",
    "Belo Horizonte",
    "Curitiba",
    "Recife",
)

EXPANDING_WINDOWS = [
    ("2025-09-01", "2025-09-30"),
    ("2025-10-01", "2025-10-31"),
    ("2025-11-01", "2025-11-30"),
    ("2025-12-01", "2025-12-31"),
]


def make_daily_data(
    start: str = "2025-01-01",
    end: str = "2025-12-31",
    cities: tuple[str, ...] = CITIES,
) -> pd.DataFrame:
    """Cria dados diários com múltiplas cidades por data."""

    dates = pd.date_range(start, end, freq="D")

    return pd.DataFrame(
        [
            {
                "date": day,
                "city": city,
                "orders": 10,
                "record_id": f"{day.date()}-{city}",
            }
            for day in dates
            for city in cities
        ]
    )


@pytest.fixture(scope="module")
def daily_city_data() -> pd.DataFrame:
    """Dataset diário reproduzível com cinco cidades."""

    return make_daily_data()


@pytest.fixture
def valid_split() -> TemporalSplit:
    """Divisão temporal válida para testes do contrato."""

    dataframe = make_daily_data(
        start="2025-01-01",
        end="2025-01-10",
    )

    return temporal_train_test_split(
        dataframe,
        time_column="date",
        train_end="2025-01-05",
        test_start="2025-01-06",
    )


# ---------------------------------------------------------------------------
# Holdout temporal
# ---------------------------------------------------------------------------


def test_holdout_matches_experiment_specification(daily_city_data):
    split = temporal_train_test_split(
        daily_city_data,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
        test_end="2025-12-31",
    )

    assert split.train_size == 1545
    assert split.test_size == 280

    assert split.train_start == pd.Timestamp("2025-01-01")
    assert split.train_end == pd.Timestamp("2025-11-05")

    assert split.test_start == pd.Timestamp("2025-11-06")
    assert split.test_end == pd.Timestamp("2025-12-31")


def test_holdout_contains_correct_records(daily_city_data):
    split = temporal_train_test_split(
        daily_city_data,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
        test_end="2025-12-31",
    )

    expected_train = daily_city_data.loc[
        daily_city_data["date"] <= pd.Timestamp("2025-11-05")
    ]

    expected_test = daily_city_data.loc[
        (daily_city_data["date"] >= pd.Timestamp("2025-11-06"))
        & (daily_city_data["date"] <= pd.Timestamp("2025-12-31"))
    ]

    assert_frame_equal(split.train, expected_train)
    assert_frame_equal(split.test, expected_test)


def test_holdout_returns_correct_temporal_ranges(daily_city_data):
    split = temporal_train_test_split(
        daily_city_data,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
        test_end="2025-12-31",
    )

    assert split.train["date"].min() == pd.Timestamp("2025-01-01")
    assert split.train["date"].max() == pd.Timestamp("2025-11-05")

    assert split.test["date"].min() == pd.Timestamp("2025-11-06")
    assert split.test["date"].max() == pd.Timestamp("2025-12-31")


def test_holdout_has_no_temporal_overlap(daily_city_data):
    split = temporal_train_test_split(
        daily_city_data,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
    )

    assert split.train_end < split.test_start
    assert set(split.train["record_id"]).isdisjoint(set(split.test["record_id"]))


def test_holdout_keeps_same_day_records_together(daily_city_data):
    split = temporal_train_test_split(
        daily_city_data,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
    )

    train_dates = set(split.train["date"])
    test_dates = set(split.test["date"])

    assert train_dates.isdisjoint(test_dates)

    for dataframe in (split.train, split.test):
        counts = dataframe.groupby("date")["city"].nunique()

        assert counts.eq(len(CITIES)).all()


def test_holdout_sorts_partitions_stably(daily_city_data):
    shuffled = daily_city_data.sample(
        frac=1,
        random_state=42,
    )

    split = temporal_train_test_split(
        shuffled,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
    )

    expected_train = shuffled.loc[
        shuffled["date"] <= pd.Timestamp("2025-11-05")
    ].sort_values("date", kind="stable")

    expected_test = shuffled.loc[
        shuffled["date"] >= pd.Timestamp("2025-11-06")
    ].sort_values("date", kind="stable")

    assert_frame_equal(split.train, expected_train)
    assert_frame_equal(split.test, expected_test)


def test_holdout_preserves_original_indices(daily_city_data):
    shuffled = daily_city_data.sample(
        frac=1,
        random_state=42,
    )

    split = temporal_train_test_split(
        shuffled,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
    )

    assert set(split.train.index).issubset(set(shuffled.index))
    assert set(split.test.index).issubset(set(shuffled.index))

    assert set(split.train.index).isdisjoint(set(split.test.index))


def test_holdout_is_independent_of_input_dataframe(daily_city_data):
    original = daily_city_data.copy(deep=True)

    temporal_train_test_split(
        daily_city_data,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
    )

    assert_frame_equal(daily_city_data, original)


def test_holdout_preserves_input_columns(daily_city_data):
    split = temporal_train_test_split(
        daily_city_data,
        time_column="date",
        train_end="2025-11-05",
        test_start="2025-11-06",
    )

    assert list(split.train.columns) == list(daily_city_data.columns)
    assert list(split.test.columns) == list(daily_city_data.columns)


def test_holdout_uses_last_available_timestamp_when_test_end_is_none():
    dataframe = make_daily_data(
        start="2025-12-25",
        end="2025-12-31",
    )

    split = temporal_train_test_split(
        dataframe,
        time_column="date",
        train_end="2025-12-27",
        test_start="2025-12-28",
    )

    assert split.test_end == pd.Timestamp("2025-12-31")
    assert split.test["date"].max() == pd.Timestamp("2025-12-31")


def test_holdout_excludes_records_between_train_and_test():
    dataframe = make_daily_data(
        start="2025-01-01",
        end="2025-01-10",
        cities=("A",),
    )

    split = temporal_train_test_split(
        dataframe,
        time_column="date",
        train_end="2025-01-05",
        test_start="2025-01-08",
        test_end="2025-01-10",
    )

    assert split.train_size == 5
    assert split.test_size == 3

    excluded_ids = set(dataframe["record_id"]) - (
        set(split.train["record_id"]) | set(split.test["record_id"])
    )

    assert excluded_ids == {
        "2025-01-06-A",
        "2025-01-07-A",
    }


def test_date_boundaries_include_entire_days():
    dataframe = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2025-11-05 15:00:00",
                    "2025-11-06 00:00:00",
                    "2025-12-31 23:59:59",
                    "2026-01-01 00:00:00",
                ]
            )
        }
    )

    split = temporal_train_test_split(
        dataframe,
        time_column="timestamp",
        train_end="2025-11-05",
        test_start="2025-11-06",
        test_end="2025-12-31",
    )

    assert len(split.train) == 1
    assert len(split.test) == 2

    assert split.train["timestamp"].iloc[0] == pd.Timestamp("2025-11-05 15:00:00")

    assert split.test["timestamp"].max() == pd.Timestamp("2025-12-31 23:59:59")


# ---------------------------------------------------------------------------
# Validação da entrada do holdout
# ---------------------------------------------------------------------------


def test_holdout_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        temporal_train_test_split(
            None,
            time_column="date",
            train_end="2025-01-05",
            test_start="2025-01-06",
        )


def test_holdout_rejects_empty_dataframe():
    dataframe = pd.DataFrame({"date": pd.to_datetime([])})

    with pytest.raises(ValueError, match="não pode estar vazio"):
        temporal_train_test_split(
            dataframe,
            time_column="date",
            train_end="2025-01-05",
            test_start="2025-01-06",
        )


def test_holdout_rejects_duplicate_columns():
    dataframe = pd.DataFrame(
        [[pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")]],
        columns=["date", "date"],
    )

    with pytest.raises(ValueError, match="colunas duplicad"):
        temporal_train_test_split(
            dataframe,
            time_column="date",
            train_end="2025-01-05",
            test_start="2025-01-06",
        )


@pytest.mark.parametrize("time_column", ["", " ", None])
def test_holdout_rejects_invalid_time_column(
    daily_city_data,
    time_column,
):
    with pytest.raises(ValueError, match="time_column"):
        temporal_train_test_split(
            daily_city_data,
            time_column=time_column,
            train_end="2025-11-05",
            test_start="2025-11-06",
        )


def test_holdout_rejects_missing_time_column(daily_city_data):
    with pytest.raises(ValueError, match="não foi encontrada"):
        temporal_train_test_split(
            daily_city_data,
            time_column="missing_date",
            train_end="2025-11-05",
            test_start="2025-11-06",
        )


def test_holdout_rejects_invalid_datetime_values():
    dataframe = pd.DataFrame(
        {
            "date": [
                "2025-01-01",
                "not-a-date",
            ]
        }
    )

    with pytest.raises(ValueError, match="valores inválidos"):
        temporal_train_test_split(
            dataframe,
            time_column="date",
            train_end="2025-01-01",
            test_start="2025-01-02",
        )


def test_holdout_rejects_null_timestamps():
    dataframe = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-01",
                    None,
                ]
            )
        }
    )

    with pytest.raises(ValueError, match="valores nulos"):
        temporal_train_test_split(
            dataframe,
            time_column="date",
            train_end="2025-01-01",
            test_start="2025-01-02",
        )


@pytest.mark.parametrize(
    "values",
    [
        [1, 2, 3],
        [1.0, 2.0, 3.0],
        [True, False, True],
    ],
)
def test_holdout_rejects_numeric_and_boolean_time_columns(values):
    """Colunas numéricas e booleanas não representam timestamps válidos."""

    dataframe = pd.DataFrame({"date": values})

    with pytest.raises(
        ValueError,
        match="valores numéricos ou booleanos",
    ):
        temporal_train_test_split(
            dataframe,
            time_column="date",
            train_end="1970-01-01",
            test_start="1970-01-02",
        )


@pytest.mark.parametrize(
    "values",
    [
        [1, 2, 3],
        [1.0, 2.0, 3.0],
        ["2025-01-01", 2, "2025-01-03"],
        [True, False, True],
    ],
)
def test_holdout_rejects_numeric_values_hidden_in_object_columns(values):
    """Números em colunas object não devem ser convertidos em nanossegundos."""

    dataframe = pd.DataFrame(
        {
            "date": pd.Series(values, dtype=object),
        }
    )

    with pytest.raises(
        ValueError,
        match="tipos de valores incompatíveis",
    ):
        temporal_train_test_split(
            dataframe,
            time_column="date",
            train_end="2025-01-01",
            test_start="2025-01-02",
        )


def test_holdout_accepts_explicit_date_strings_in_object_column():
    """Strings de datas válidas são aceitas e preservadas nas partições."""

    dataframe = pd.DataFrame(
        {
            "date": pd.Series(
                [
                    "2025-01-01",
                    "2025-01-02",
                    "2025-01-03",
                ],
                dtype=object,
            )
        }
    )

    split = temporal_train_test_split(
        dataframe,
        time_column="date",
        train_end="2025-01-01",
        test_start="2025-01-02",
    )

    assert split.train_size == 1
    assert split.test_size == 2

    assert split.train["date"].tolist() == ["2025-01-01"]
    assert split.test["date"].tolist() == ["2025-01-02", "2025-01-03"]

    assert split.train["date"].dtype == object
    assert split.test["date"].dtype == object


def test_holdout_rejects_overlapping_boundaries(daily_city_data):
    with pytest.raises(ValueError, match="train_end"):
        temporal_train_test_split(
            daily_city_data,
            time_column="date",
            train_end="2025-11-06",
            test_start="2025-11-06",
        )


def test_holdout_rejects_test_end_before_test_start(daily_city_data):
    with pytest.raises(ValueError, match="test_end"):
        temporal_train_test_split(
            daily_city_data,
            time_column="date",
            train_end="2025-10-31",
            test_start="2025-11-06",
            test_end="2025-11-01",
        )


def test_holdout_rejects_invalid_boundary_type(daily_city_data):
    with pytest.raises(TypeError, match="não pode ser booleano"):
        temporal_train_test_split(
            daily_city_data,
            time_column="date",
            train_end=True,
            test_start="2025-11-06",
        )


def test_holdout_rejects_invalid_boundary_value(daily_city_data):
    with pytest.raises(ValueError, match="data ou timestamp válido"):
        temporal_train_test_split(
            daily_city_data,
            time_column="date",
            train_end="invalid-date",
            test_start="2025-11-06",
        )


def test_holdout_rejects_empty_training_partition(daily_city_data):
    with pytest.raises(ValueError, match="treinamento"):
        temporal_train_test_split(
            daily_city_data,
            time_column="date",
            train_end="2024-12-31",
            test_start="2025-01-01",
        )


def test_holdout_rejects_empty_test_partition(daily_city_data):
    with pytest.raises(ValueError, match="teste"):
        temporal_train_test_split(
            daily_city_data,
            time_column="date",
            train_end="2025-12-30",
            test_start="2026-01-01",
            test_end="2026-01-02",
        )


# ---------------------------------------------------------------------------
# Fusos horários
# ---------------------------------------------------------------------------


def test_holdout_rejects_timezone_mismatch():
    dataframe = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                periods=5,
                freq="D",
                tz="UTC",
            )
        }
    )

    with pytest.raises(ValueError, match="fuso horário"):
        temporal_train_test_split(
            dataframe,
            time_column="date",
            train_end="2025-01-02",
            test_start="2025-01-03",
        )


def test_holdout_supports_timezone_aware_timestamps():
    dataframe = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                periods=5,
                freq="D",
                tz="UTC",
            )
        }
    )

    split = temporal_train_test_split(
        dataframe,
        time_column="date",
        train_end="2025-01-02T23:59:59+00:00",
        test_start="2025-01-03T00:00:00+00:00",
        test_end="2025-01-05T00:00:00+00:00",
    )

    assert split.train_size == 2
    assert split.test_size == 3
    assert split.train_end.tzinfo is not None
    assert split.test_start.tzinfo is not None


# ---------------------------------------------------------------------------
# Contrato TemporalSplit
# ---------------------------------------------------------------------------


def test_temporal_split_has_expected_sizes(valid_split):
    assert valid_split.train_size == len(valid_split.train)
    assert valid_split.test_size == len(valid_split.test)


def test_temporal_split_rejects_non_dataframe_training_data(valid_split):
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        TemporalSplit(
            train=None,
            test=valid_split.test,
            time_column="date",
            train_start=valid_split.train_start,
            train_end=valid_split.train_end,
            test_start=valid_split.test_start,
            test_end=valid_split.test_end,
        )


def test_temporal_split_rejects_non_dataframe_test_data(valid_split):
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        TemporalSplit(
            train=valid_split.train,
            test=None,
            time_column="date",
            train_start=valid_split.train_start,
            train_end=valid_split.train_end,
            test_start=valid_split.test_start,
            test_end=valid_split.test_end,
        )


def test_temporal_split_rejects_empty_training_data(valid_split):
    with pytest.raises(ValueError, match="treino"):
        TemporalSplit(
            train=pd.DataFrame(),
            test=valid_split.test,
            time_column="date",
            train_start=valid_split.train_start,
            train_end=valid_split.train_end,
            test_start=valid_split.test_start,
            test_end=valid_split.test_end,
        )


def test_temporal_split_rejects_empty_test_data(valid_split):
    with pytest.raises(ValueError, match="teste"):
        TemporalSplit(
            train=valid_split.train,
            test=pd.DataFrame(),
            time_column="date",
            train_start=valid_split.train_start,
            train_end=valid_split.train_end,
            test_start=valid_split.test_start,
            test_end=valid_split.test_end,
        )


def test_temporal_split_rejects_inconsistent_train_bounds(valid_split):
    with pytest.raises(ValueError, match="não corresponde"):
        TemporalSplit(
            train=valid_split.train,
            test=valid_split.test,
            time_column="date",
            train_start=pd.Timestamp("2024-12-31"),
            train_end=valid_split.train_end,
            test_start=valid_split.test_start,
            test_end=valid_split.test_end,
        )


def test_temporal_split_rejects_inconsistent_test_bounds(valid_split):
    with pytest.raises(ValueError, match="não corresponde"):
        TemporalSplit(
            train=valid_split.train,
            test=valid_split.test,
            time_column="date",
            train_start=valid_split.train_start,
            train_end=valid_split.train_end,
            test_start=valid_split.test_start,
            test_end=pd.Timestamp("2025-01-09"),
        )


def test_temporal_split_rejects_overlapping_data(valid_split):
    dataframe = make_daily_data(
        start="2025-01-01",
        end="2025-01-03",
        cities=("A",),
    )

    with pytest.raises(ValueError, match="sobreposição temporal"):
        TemporalSplit(
            train=dataframe.iloc[:2],
            test=dataframe.iloc[1:],
            time_column="date",
            train_start=pd.Timestamp("2025-01-01"),
            train_end=pd.Timestamp("2025-01-02"),
            test_start=pd.Timestamp("2025-01-02"),
            test_end=pd.Timestamp("2025-01-03"),
        )


def test_temporal_split_copies_input_dataframes(valid_split):
    original_train = valid_split.train.copy(deep=True)
    original_test = valid_split.test.copy(deep=True)

    split = TemporalSplit(
        train=valid_split.train,
        test=valid_split.test,
        time_column="date",
        train_start=valid_split.train_start,
        train_end=valid_split.train_end,
        test_start=valid_split.test_start,
        test_end=valid_split.test_end,
    )

    valid_split.train.loc[
        valid_split.train.index[0],
        "orders",
    ] = -999

    valid_split.test.loc[
        valid_split.test.index[0],
        "orders",
    ] = -999

    assert_frame_equal(split.train, original_train)
    assert_frame_equal(split.test, original_test)


# ---------------------------------------------------------------------------
# Validação temporal expansiva
# ---------------------------------------------------------------------------


def test_expanding_windows_match_expected_sizes(daily_city_data):
    splits = expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    assert len(splits) == 4

    assert [split.train_size for split in splits] == [
        1215,
        1365,
        1520,
        1670,
    ]

    assert [split.test_size for split in splits] == [
        150,
        155,
        150,
        155,
    ]


def test_expanding_windows_return_correct_test_ranges(daily_city_data):
    splits = expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    for split, (window_start, window_end) in zip(
        splits,
        EXPANDING_WINDOWS,
        strict=True,
    ):
        assert split.test["date"].min() == pd.Timestamp(window_start)
        assert split.test["date"].max() == pd.Timestamp(window_end)

        assert split.test_start == pd.Timestamp(window_start)
        assert split.test_end == pd.Timestamp(window_end)


def test_expanding_training_grows_at_every_window(daily_city_data):
    splits = expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    train_sizes = [split.train_size for split in splits]

    assert train_sizes == sorted(train_sizes)
    assert len(set(train_sizes)) == len(train_sizes)


def test_expanding_training_ends_before_each_test_window(daily_city_data):
    splits = expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    for split in splits:
        assert split.train_end < split.test_start
        assert split.train["date"].max() < split.test["date"].min()


def test_expanding_training_includes_previous_test_windows(daily_city_data):
    splits = expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    for previous_split, current_split in zip(
        splits,
        splits[1:],
        strict=False,
    ):
        previous_test_ids = set(previous_split.test["record_id"])
        current_train_ids = set(current_split.train["record_id"])

        assert previous_test_ids.issubset(current_train_ids)


def test_expanding_test_windows_do_not_overlap(daily_city_data):
    splits = expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    for index, first_split in enumerate(splits):
        first_test_ids = set(first_split.test["record_id"])

        for second_split in splits[index + 1 :]:
            second_test_ids = set(second_split.test["record_id"])

            assert first_test_ids.isdisjoint(second_test_ids)


def test_expanding_keeps_same_day_records_together(daily_city_data):
    splits = expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    for split in splits:
        counts = split.test.groupby("date")["city"].nunique()

        assert counts.eq(len(CITIES)).all()


def test_expanding_returns_chronologically_sorted_partitions(daily_city_data):
    shuffled = daily_city_data.sample(
        frac=1,
        random_state=42,
    )

    splits = expanding_window_splits(
        shuffled,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    for split in splits:
        assert split.train["date"].is_monotonic_increasing
        assert split.test["date"].is_monotonic_increasing


def test_expanding_supports_single_window(daily_city_data):
    splits = expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=[
            ("2025-12-01", "2025-12-31"),
        ],
    )

    assert len(splits) == 1
    assert splits[0].test_size == 31 * len(CITIES)


def test_expanding_is_independent_of_input_dataframe(daily_city_data):
    original = daily_city_data.copy(deep=True)

    expanding_window_splits(
        daily_city_data,
        time_column="date",
        test_windows=EXPANDING_WINDOWS,
    )

    assert_frame_equal(daily_city_data, original)


def test_expanding_rejects_non_sequence_windows(daily_city_data):
    with pytest.raises(TypeError, match="sequência"):
        expanding_window_splits(
            daily_city_data,
            time_column="date",
            test_windows="2025-09-01",
        )


def test_expanding_rejects_empty_windows(daily_city_data):
    with pytest.raises(ValueError, match="pelo menos uma janela"):
        expanding_window_splits(
            daily_city_data,
            time_column="date",
            test_windows=[],
        )


def test_expanding_rejects_window_with_invalid_length(daily_city_data):
    with pytest.raises(ValueError, match="exatamente"):
        expanding_window_splits(
            daily_city_data,
            time_column="date",
            test_windows=[
                ("2025-09-01",),
            ],
        )


def test_expanding_rejects_reversed_window(daily_city_data):
    with pytest.raises(ValueError, match="termina antes de começar"):
        expanding_window_splits(
            daily_city_data,
            time_column="date",
            test_windows=[
                ("2025-09-30", "2025-09-01"),
            ],
        )


def test_expanding_rejects_overlapping_windows(daily_city_data):
    with pytest.raises(ValueError, match="não podem se sobrepor"):
        expanding_window_splits(
            daily_city_data,
            time_column="date",
            test_windows=[
                ("2025-09-01", "2025-09-30"),
                ("2025-09-30", "2025-10-15"),
            ],
        )


def test_expanding_rejects_out_of_order_windows(daily_city_data):
    with pytest.raises(ValueError, match="ordem cronológica"):
        expanding_window_splits(
            daily_city_data,
            time_column="date",
            test_windows=[
                ("2025-10-01", "2025-10-31"),
                ("2025-09-01", "2025-09-30"),
            ],
        )


def test_expanding_rejects_empty_training_window(daily_city_data):
    with pytest.raises(ValueError, match="treinamento"):
        expanding_window_splits(
            daily_city_data,
            time_column="date",
            test_windows=[
                ("2024-12-01", "2024-12-31"),
            ],
        )


def test_expanding_rejects_empty_test_window(daily_city_data):
    with pytest.raises(ValueError, match="teste"):
        expanding_window_splits(
            daily_city_data,
            time_column="date",
            test_windows=[
                ("2026-01-01", "2026-01-31"),
            ],
        )


def test_expanding_rejects_timezone_mismatch():
    dataframe = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                periods=10,
                freq="D",
                tz="UTC",
            )
        }
    )

    with pytest.raises(ValueError, match="fuso horário"):
        expanding_window_splits(
            dataframe,
            time_column="date",
            test_windows=[
                ("2025-01-03", "2025-01-05"),
            ],
        )


# ---------------------------------------------------------------------------
# Integridade diária entre partições
# ---------------------------------------------------------------------------


def test_holdout_rejects_splitting_records_from_same_day():
    """Um corte intradiário não pode separar a mesma data entre treino e teste."""

    dataframe = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2025-01-01 09:00:00",
                    "2025-01-01 14:00:00",
                    "2025-01-02 09:00:00",
                ]
            ),
            "value": [1, 2, 3],
        }
    )

    with pytest.raises(ValueError, match="mesma data"):
        temporal_train_test_split(
            dataframe,
            time_column="timestamp",
            train_end="2025-01-01 12:00:00",
            test_start="2025-01-01 13:00:00",
            test_end="2025-01-02",
        )


def test_temporal_split_rejects_same_day_across_partitions():
    """O contrato público também protege partições construídas diretamente."""

    train = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01 09:00:00"]),
            "value": [1],
        }
    )
    test = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-01-01 14:00:00"]),
            "value": [2],
        }
    )

    with pytest.raises(ValueError, match="mesma data"):
        TemporalSplit(
            train=train,
            test=test,
            time_column="timestamp",
            train_start=pd.Timestamp("2025-01-01 09:00:00"),
            train_end=pd.Timestamp("2025-01-01 09:00:00"),
            test_start=pd.Timestamp("2025-01-01 14:00:00"),
            test_end=pd.Timestamp("2025-01-01 14:00:00"),
        )


def test_expanding_windows_reject_splitting_same_day_across_folds():
    """Uma data não pode migrar do teste de uma janela para o treino da próxima."""

    dataframe = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-12-31 09:00:00",
                    "2025-01-01 10:00:00",
                    "2025-01-01 14:00:00",
                    "2025-01-02 09:00:00",
                ]
            ),
            "value": [0, 1, 2, 3],
        }
    )

    with pytest.raises(ValueError, match="mesma data"):
        expanding_window_splits(
            dataframe,
            time_column="timestamp",
            test_windows=[
                ("2025-01-01 09:00:00", "2025-01-01 12:00:00"),
                ("2025-01-01 13:00:00", "2025-01-01 17:00:00"),
            ],
        )
