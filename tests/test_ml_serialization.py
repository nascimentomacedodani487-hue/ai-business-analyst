"""Testes dos utilitários compartilhados de serialização do módulo ML."""

from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from ai_analyst.ml.serialization import (
    freeze_json_value,
    json_safe,
)

# ---------------------------------------------------------------------------
# json_safe: valores básicos e estruturas
# ---------------------------------------------------------------------------


def test_json_safe_preserves_json_primitive_values():
    values = [
        None,
        True,
        False,
        "text",
        42,
        3.14,
    ]

    normalized = [json_safe(value) for value in values]

    assert normalized == values


def test_json_safe_normalizes_nested_mappings_and_sequences():
    payload = {
        "name": "experiment",
        "parameters": {
            "depth": 5,
            "features": ("city", "items_total"),
        },
        "values": [
            1,
            2,
            {
                "enabled": True,
            },
        ],
    }

    normalized = json_safe(payload)

    assert normalized == {
        "name": "experiment",
        "parameters": {
            "depth": 5,
            "features": ["city", "items_total"],
        },
        "values": [
            1,
            2,
            {
                "enabled": True,
            },
        ],
    }

    assert isinstance(normalized, dict)
    assert isinstance(normalized["parameters"], dict)
    assert isinstance(normalized["parameters"]["features"], list)


def test_json_safe_accepts_mapping_proxy():
    payload = MappingProxyType(
        {
            "parameters": MappingProxyType(
                {
                    "max_depth": 8,
                }
            )
        }
    )

    normalized = json_safe(payload)

    assert normalized == {
        "parameters": {
            "max_depth": 8,
        }
    }

    assert isinstance(normalized, dict)


def test_json_safe_creates_detached_structures():
    original = {
        "nested": {
            "values": [1, 2],
        }
    }

    normalized = json_safe(original)

    original["nested"]["values"].append(3)

    assert normalized["nested"]["values"] == [1, 2]


# ---------------------------------------------------------------------------
# json_safe: NumPy
# ---------------------------------------------------------------------------


def test_json_safe_normalizes_numpy_integer():
    normalized = json_safe(np.int64(42))

    assert normalized == 42
    assert type(normalized) is int


def test_json_safe_normalizes_numpy_float():
    normalized = json_safe(np.float64(3.14))

    assert normalized == pytest.approx(3.14)
    assert type(normalized) is float


def test_json_safe_normalizes_numpy_boolean():
    normalized = json_safe(np.bool_(True))

    assert normalized is True
    assert type(normalized) is bool


def test_json_safe_normalizes_numpy_array():
    values = np.array(
        [
            [1, 2],
            [3, 4],
        ],
        dtype=np.int64,
    )

    normalized = json_safe(values)

    assert normalized == [
        [1, 2],
        [3, 4],
    ]

    assert isinstance(normalized, list)
    assert isinstance(normalized[0], list)


def test_json_safe_rejects_non_finite_numpy_values():
    with pytest.raises(ValueError, match="não finito"):
        json_safe(np.float64(np.nan))


def test_json_safe_handles_numpy_longdouble_without_recursion():
    value = np.longdouble("1.25")

    if isinstance(value.item(), np.generic):
        with pytest.raises(TypeError, match="incompatível com JSON"):
            json_safe(value)
    else:
        normalized = json_safe(value)

        assert type(normalized) is float
        assert normalized == float(value)


@pytest.mark.parametrize(
    "value",
    [
        np.complex64(1 + 0j),
        np.complex128(1 + 0j),
        np.clongdouble(1 + 0j),
    ],
)
def test_json_safe_rejects_numpy_complex_values(value):
    with pytest.raises(TypeError, match="incompatível com JSON"):
        json_safe(value)


# ---------------------------------------------------------------------------
# json_safe: tipos especiais
# ---------------------------------------------------------------------------


def test_json_safe_normalizes_decimal():
    normalized = json_safe(Decimal("0.50"))

    assert normalized == "0.50"
    assert isinstance(normalized, str)


@pytest.mark.parametrize(
    "value",
    [
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_json_safe_rejects_non_finite_decimal(value):
    with pytest.raises(ValueError, match="Decimal não finito"):
        json_safe(value)


def test_json_safe_normalizes_date():
    normalized = json_safe(date(2026, 11, 24))

    assert normalized == "2026-11-24"


def test_json_safe_normalizes_datetime_with_timezone():
    value = datetime(
        2026,
        11,
        24,
        15,
        30,
        tzinfo=timezone.utc,
    )

    normalized = json_safe(value)

    assert normalized == "2026-11-24T15:30:00+00:00"


def test_json_safe_normalizes_path():
    path = Path("data/ml/artifacts")

    assert json_safe(path) == str(path)


# ---------------------------------------------------------------------------
# json_safe: valores inválidos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_json_safe_rejects_non_finite_float(value):
    with pytest.raises(ValueError, match="não finito"):
        json_safe(value)


@pytest.mark.parametrize(
    "key",
    [
        "",
        " ",
        "   ",
        None,
        123,
    ],
)
def test_json_safe_rejects_invalid_mapping_keys(key):
    with pytest.raises(ValueError, match="chave inválida"):
        json_safe({key: "value"})


@pytest.mark.parametrize(
    "value",
    [
        object(),
        {1, 2, 3},
        b"binary",
        bytearray(b"binary"),
        memoryview(b"binary"),
    ],
)
def test_json_safe_rejects_unsupported_types(value):
    with pytest.raises(TypeError, match="incompatível com JSON"):
        json_safe(value)


def test_json_safe_includes_field_context_in_validation_errors():
    with pytest.raises(ValueError, match="hyperparameters.learning_rate"):
        json_safe(
            {
                "learning_rate": float("nan"),
            },
            "hyperparameters",
        )


# ---------------------------------------------------------------------------
# freeze_json_value: imutabilidade profunda
# ---------------------------------------------------------------------------


def test_freeze_json_value_freezes_nested_mappings():
    normalized = json_safe(
        {
            "model": {
                "parameters": {
                    "max_depth": 8,
                }
            }
        }
    )

    frozen = freeze_json_value(normalized)

    assert isinstance(frozen, MappingProxyType)
    assert isinstance(frozen["model"], MappingProxyType)
    assert isinstance(frozen["model"]["parameters"], MappingProxyType)

    with pytest.raises(TypeError):
        frozen["new_key"] = "value"

    with pytest.raises(TypeError):
        frozen["model"]["new_key"] = "value"

    with pytest.raises(TypeError):
        frozen["model"]["parameters"]["max_depth"] = 10


def test_freeze_json_value_converts_nested_sequences_to_tuples():
    normalized = json_safe(
        {
            "features": [
                "city",
                "items_total",
            ],
            "nested": [
                [
                    1,
                    2,
                ],
                [
                    3,
                    4,
                ],
            ],
        }
    )

    frozen = freeze_json_value(normalized)

    assert isinstance(frozen["features"], tuple)
    assert isinstance(frozen["nested"], tuple)
    assert isinstance(frozen["nested"][0], tuple)

    assert frozen["features"] == (
        "city",
        "items_total",
    )

    with pytest.raises(TypeError):
        frozen["features"][0] = "distance_km"

    with pytest.raises(AttributeError):
        frozen["features"].append("distance_km")


def test_freeze_json_value_does_not_mutate_original_structure():
    original = {
        "nested": {
            "values": [1, 2],
        }
    }

    normalized = json_safe(original)
    freeze_json_value(normalized)

    assert isinstance(original, dict)
    assert isinstance(original["nested"], dict)
    assert isinstance(original["nested"]["values"], list)

    assert original["nested"]["values"] == [1, 2]


def test_freeze_json_value_accepts_already_immutable_values():
    original = MappingProxyType(
        {
            "values": (1, 2, 3),
        }
    )

    frozen = freeze_json_value(original)

    assert isinstance(frozen, MappingProxyType)
    assert frozen["values"] == (1, 2, 3)
    assert isinstance(frozen["values"], tuple)


def test_freeze_json_value_preserves_scalar_values():
    values = [
        None,
        True,
        False,
        "text",
        42,
        3.14,
    ]

    frozen = [freeze_json_value(value) for value in values]

    assert frozen == values
