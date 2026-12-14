"""Testes complementares de contrato para divisões temporais."""

import pandas as pd
import pytest

from ai_analyst.ml.splitting import (
    TemporalSplit,
    temporal_train_test_split,
)


def test_temporal_split_rejects_timezone_mismatch_between_partitions():
    """Treino e teste não podem misturar timestamps com e sem fuso."""

    train = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-01",
                periods=2,
                freq="D",
                tz="UTC",
            ),
            "value": [10, 20],
        }
    )

    test = pd.DataFrame(
        {
            "date": pd.date_range(
                "2025-01-03",
                periods=2,
                freq="D",
            ),
            "value": [30, 40],
        }
    )

    with pytest.raises(ValueError, match="fuso horário"):
        TemporalSplit(
            train=train,
            test=test,
            time_column="date",
            train_start=pd.Timestamp("2025-01-01", tz="UTC"),
            train_end=pd.Timestamp("2025-01-02", tz="UTC"),
            test_start=pd.Timestamp("2025-01-03"),
            test_end=pd.Timestamp("2025-01-04"),
        )


def test_temporal_split_rejects_different_partition_schemas():
    """Treino e teste devem possuir as mesmas colunas na mesma ordem."""

    train = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "value": [10, 20],
        }
    )

    test = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-03", "2025-01-04"]),
            "other_value": [30, 40],
        }
    )

    with pytest.raises(ValueError, match="mesmas colunas"):
        TemporalSplit(
            train=train,
            test=test,
            time_column="date",
            train_start=pd.Timestamp("2025-01-01"),
            train_end=pd.Timestamp("2025-01-02"),
            test_start=pd.Timestamp("2025-01-03"),
            test_end=pd.Timestamp("2025-01-04"),
        )


def test_temporal_split_preserves_stable_order_for_repeated_timestamps():
    """Timestamps iguais preservam a ordem relativa dos registros originais."""

    dataframe = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2025-01-02 08:00:00",
                    "2025-01-03 10:00:00",
                    "2025-01-01 09:00:00",
                    "2025-01-04 12:00:00",
                    "2025-01-01 09:00:00",
                    "2025-01-03 10:00:00",
                ]
            ),
            "record": [
                "train-later",
                "test-b",
                "train-a",
                "test-last",
                "train-b",
                "test-a",
            ],
        },
        index=[90, 3, 40, 100, 10, 7],
    )

    split = temporal_train_test_split(
        dataframe,
        time_column="date",
        train_end="2025-01-02",
        test_start="2025-01-03",
        test_end="2025-01-04",
    )

    assert split.train.index.tolist() == [40, 10, 90]
    assert split.test.index.tolist() == [3, 7, 100]

    assert split.train["record"].tolist() == [
        "train-a",
        "train-b",
        "train-later",
    ]

    assert split.test["record"].tolist() == [
        "test-b",
        "test-a",
        "test-last",
    ]
