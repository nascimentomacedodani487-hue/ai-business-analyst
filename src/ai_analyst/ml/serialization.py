"""Utilitários compartilhados de serialização e imutabilidade para ML.

Responsabilidades:
- Normalizar estruturas Python para valores compatíveis com JSON.
- Validar recursivamente os valores serializáveis.
- Rejeitar números não finitos e estruturas incompatíveis.
- Congelar recursivamente estruturas normalizadas.

Este módulo não depende de outros módulos internos de Machine Learning.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np


def json_safe(value: Any, field_name: str = "value") -> Any:
    """Converte recursivamente valores para estruturas compatíveis com JSON.

    Tipos especiais são normalizados da seguinte forma:
    - Tipos NumPy: convertidos para tipos nativos do Python quando possível.
    - Decimal: convertido para string, preservando sua representação.
    - date e datetime: convertidos para ISO 8601.
    - Path: convertido para string.
    - Mapping: convertido para dict.
    - Sequence: convertida para list.

    Escalares NumPy cuja conversão não produza um tipo nativo são rejeitados
    para evitar recursão infinita ou perda silenciosa de precisão.

    Args:
        value: Valor ou estrutura a ser normalizada.
        field_name: Nome utilizado para contextualizar erros.

    Returns:
        Estrutura composta exclusivamente por valores compatíveis com JSON.

    Raises:
        ValueError: Quando uma chave é inválida ou um número não é finito.
        TypeError: Quando um valor possui tipo incompatível com JSON.
    """

    if value is None or isinstance(value, (str, bool)):
        return value

    if isinstance(value, np.generic):
        normalized = value.item()

        if isinstance(normalized, np.generic):
            raise TypeError(
                f"'{field_name}' contém um tipo incompatível com JSON: "
                f"{type(value).__name__}."
            )

        return json_safe(normalized, field_name)

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist(), field_name)

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"'{field_name}' contém um número não finito.")

        return value

    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"'{field_name}' contém um valor Decimal não finito.")

        return str(value)

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}

        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"'{field_name}' contém uma chave inválida.")

            normalized[key] = json_safe(
                item,
                f"{field_name}.{key}",
            )

        return normalized

    if isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray, memoryview),
    ):
        return [json_safe(item, f"{field_name}[]") for item in value]

    raise TypeError(
        f"'{field_name}' contém um tipo incompatível com JSON: {type(value).__name__}."
    )


def freeze_json_value(value: Any) -> Any:
    """Congela recursivamente uma estrutura previamente normalizada.

    Mapeamentos são convertidos em MappingProxyType e sequências em tuplas.
    Os valores escalares permanecem inalterados.

    A função deve receber preferencialmente o resultado de json_safe(),
    garantindo que os elementos internos sejam tipos compatíveis com JSON.

    Args:
        value: Estrutura previamente normalizada.

    Returns:
        Estrutura recursivamente imutável.
    """

    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: freeze_json_value(item) for key, item in value.items()}
        )

    if isinstance(value, (list, tuple)):
        return tuple(freeze_json_value(item) for item in value)

    return value


__all__ = [
    "freeze_json_value",
    "json_safe",
]
