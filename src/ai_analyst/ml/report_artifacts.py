"""Persistência e verificação de relatórios de Machine Learning.

Responsabilidades:
- Persistir relatórios de clustering, detecção de anomalias e Visual Analytics.
- Registrar metadados de rastreabilidade e reprodutibilidade.
- Calcular SHA-256 dos relatórios persistidos.
- Verificar integridade antes de reconstruir os contratos originais.
- Publicar diretórios completos por renomeação.
- Remover relatórios somente após validar sua identidade e integridade.

Os relatórios são armazenados separadamente dos modelos:

    data/ml/reports/
        restaurant_clustering/
            report-id/
                report.json
                metadata.json
        residual_anomalies/
            report-id/
                report.json
                metadata.json
        visual_analytics/
            report-id/
                report.json
                metadata.json

Este módulo não utiliza Joblib nem carrega objetos por pickle.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import tempfile
import types
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import numpy as np

DEFAULT_REPORTS_DIR = Path("data") / "ml" / "reports"

REPORT_METADATA_VERSION = 1

REPORT_FILENAME = "report.json"
METADATA_FILENAME = "metadata.json"

_REPORT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")

_REPORT_CLASSES = {
    "restaurant_clustering": "RestaurantClusteringReport",
    "residual_anomalies": "ResidualAnomalyReport",
    "visual_analytics": "VisualAnalyticsReport",
}

_REPORT_TYPES = frozenset(_REPORT_CLASSES)

_NONE_TYPE = type(None)


# ---------------------------------------------------------------------------
# Exceções
# ---------------------------------------------------------------------------


class ReportArtifactError(RuntimeError):
    """Erro geral na persistência ou recuperação de relatórios."""


class ReportArtifactIntegrityError(ReportArtifactError):
    """O relatório ou seus metadados apresentam inconsistências."""


class ReportArtifactNotFoundError(FileNotFoundError):
    """O relatório solicitado não foi encontrado."""


class ReportArtifactAlreadyExistsError(FileExistsError):
    """O identificador já possui um relatório salvo."""


class ReportArtifactSecurityError(PermissionError):
    """Operação bloqueada por motivos de segurança."""


# ---------------------------------------------------------------------------
# Validação
# ---------------------------------------------------------------------------


def _required_text(value: Any, field_name: str) -> str:
    """Valida e normaliza um texto obrigatório."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' deve ser um texto não vazio.")

    return value.strip()


def _validate_report_id(value: str) -> str:
    """Valida um identificador utilizado como nome de diretório."""

    identifier = _required_text(value, "report_id")

    if not _REPORT_ID_PATTERN.fullmatch(identifier):
        raise ValueError(
            "'report_id' deve conter apenas letras, números, "
            "pontos, hífens e underscores, com até 128 caracteres."
        )

    if identifier in {".", ".."}:
        raise ValueError("'report_id' inválido.")

    return identifier


def _validate_report_type(value: str) -> str:
    """Valida o tipo de relatório suportado."""

    normalized = _required_text(value, "report_type")

    if normalized not in _REPORT_TYPES:
        raise ValueError(
            "'report_type' inválido. Valores permitidos: "
            f"{', '.join(sorted(_REPORT_TYPES))}."
        )

    return normalized


def _validate_sha256(value: Any, field_name: str) -> str:
    """Valida um hash hexadecimal SHA-256."""

    if not isinstance(value, str) or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(
            f"'{field_name}' deve conter um hash hexadecimal SHA-256 válido."
        )

    return value.lower()


def _validate_timestamp(value: str) -> str:
    """Valida uma data ISO 8601 com fuso horário."""

    normalized = _required_text(value, "created_at")

    try:
        timestamp = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError("'created_at' deve ser uma data ISO válida.") from exc

    if timestamp.tzinfo is None:
        raise ValueError("'created_at' deve possuir fuso horário.")

    return normalized


# ---------------------------------------------------------------------------
# Conversão JSON
# ---------------------------------------------------------------------------


def _mapping_key_to_json(value: Any, field_name: str) -> str:
    """Converte chaves de mapeamentos para chaves JSON."""

    if isinstance(value, Enum):
        value = value.value

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, bool):
        return str(value).lower()

    if isinstance(value, (str, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError(f"'{field_name}' contém uma chave numérica não finita.")

        return str(value)

    raise TypeError(
        f"'{field_name}' contém uma chave incompatível com objetos JSON: "
        f"{type(value).__name__}."
    )


def _to_json_compatible(value: Any, field_name: str = "report") -> Any:
    """Converte contratos e valores NumPy em estruturas JSON seguras.

    A conversão não modifica os objetos originais.
    """

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, Enum):
        return _to_json_compatible(value.value, field_name)

    if isinstance(value, np.generic):
        return _to_json_compatible(value.item(), field_name)

    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"'{field_name}' contém um valor numérico não finito.")

        return value

    if isinstance(value, np.ndarray):
        return _to_json_compatible(value.tolist(), field_name)

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _to_json_compatible(
                getattr(value, item.name),
                f"{field_name}.{item.name}",
            )
            for item in fields(value)
        }

    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}

        for key, item in value.items():
            json_key = _mapping_key_to_json(key, field_name)

            if json_key in normalized:
                raise ValueError(
                    f"'{field_name}' possui chaves duplicadas após "
                    "a conversão para JSON."
                )

            normalized[json_key] = _to_json_compatible(
                item,
                f"{field_name}.{json_key}",
            )

        return normalized

    if isinstance(value, (list, tuple)):
        return [
            _to_json_compatible(item, f"{field_name}[{index}]")
            for index, item in enumerate(value)
        ]

    if isinstance(value, (set, frozenset)):
        raise TypeError(
            f"'{field_name}' contém um conjunto sem ordenação explícita. "
            "Converta-o para uma sequência ordenada antes da persistência."
        )

    raise TypeError(
        f"'{field_name}' contém um tipo não suportado para JSON: "
        f"{type(value).__name__}."
    )


def _reject_json_constant(value: str) -> None:
    """Rejeita NaN e Infinity durante a leitura de JSON."""

    raise ValueError(f"Constante JSON não permitida: {value}.")


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    """Rejeita chaves duplicadas em objetos JSON."""

    result: dict[str, Any] = {}

    for key, value in pairs:
        if key in result:
            raise ValueError(f"Chave JSON duplicada: {key!r}.")

        result[key] = value

    return result


def _read_json(path: Path) -> Any:
    """Lê JSON rejeitando constantes não padronizadas e chaves duplicadas."""

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(
                file,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_json_keys,
            )

    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ReportArtifactIntegrityError(
            f"Não foi possível ler um JSON válido em '{path.name}'."
        ) from exc


def _write_json_atomically(
    path: Path,
    payload: Mapping[str, Any],
) -> None:
    """Grava JSON com flush e sincronização do arquivo."""

    try:
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )

        with path.open("x", encoding="utf-8") as file:
            file.write(serialized)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())

    except (OSError, TypeError, ValueError) as exc:
        raise ReportArtifactError(f"Não foi possível gravar '{path.name}'.") from exc


# ---------------------------------------------------------------------------
# Reconstrução tipada
# ---------------------------------------------------------------------------


def _decode_mapping_key(value: str, annotation: Any) -> Any:
    """Reconstrói uma chave de mapeamento de acordo com sua anotação."""

    if annotation in (Any, str, None):
        return value

    if annotation is int:
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(
                f"A chave {value!r} não pode ser convertida para inteiro."
            ) from exc

    if annotation is float:
        try:
            result = float(value)
        except ValueError as exc:
            raise ValueError(
                f"A chave {value!r} não pode ser convertida para float."
            ) from exc

        if not np.isfinite(result):
            raise ValueError("Uma chave numérica reconstruída não é finita.")

        return result

    if isinstance(annotation, type) and issubclass(annotation, Enum):
        try:
            return annotation(value)
        except ValueError as exc:
            raise ValueError(
                f"A chave {value!r} não pertence ao enum {annotation.__name__}."
            ) from exc

    return value


def _decode_value(value: Any, annotation: Any, field_name: str) -> Any:
    """Reconstrói um valor JSON de acordo com a anotação do contrato.

    Suporta:
    - dataclasses aninhadas;
    - Optional e outras uniões;
    - tuplas, listas e sequências;
    - mapeamentos com chaves tipadas;
    - enums;
    - NumPy arrays e escalares;
    - tipos primitivos.
    """

    if annotation in (Any, object):
        return value

    if annotation is None:
        return value

    origin = get_origin(annotation)
    arguments = get_args(annotation)

    # Optional[T], T | None e outras uniões.
    if origin in (Union, types.UnionType):
        if value is None and _NONE_TYPE in arguments:
            return None

        errors: list[Exception] = []

        for candidate in arguments:
            if candidate is _NONE_TYPE:
                continue

            try:
                return _decode_value(value, candidate, field_name)
            except (TypeError, ValueError, ReportArtifactIntegrityError) as exc:
                errors.append(exc)

        raise ValueError(
            f"'{field_name}' não corresponde a nenhum tipo permitido "
            "pela união declarada."
        ) from (errors[-1] if errors else None)

    # Literal.
    if origin is Literal:
        if value not in arguments:
            raise ValueError(
                f"'{field_name}' possui valor incompatível com seu Literal."
            )

        return value

    # Dataclasses, inclusive contratos aninhados.
    if isinstance(annotation, type) and is_dataclass(annotation):
        if not isinstance(value, Mapping):
            raise TypeError(
                f"'{field_name}' deve ser um objeto JSON para {annotation.__name__}."
            )

        return _decode_dataclass(value, annotation, field_name)

    # Enum.
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        try:
            return annotation(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"'{field_name}' possui valor inválido para {annotation.__name__}."
            ) from exc

    # NumPy array.
    if annotation is np.ndarray:
        try:
            return np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"'{field_name}' não pode ser reconstruído como NumPy array."
            ) from exc

    # Datetime e date.
    if annotation is datetime:
        if not isinstance(value, str):
            raise TypeError(f"'{field_name}' deve ser um texto ISO.")

        try:
            return datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"'{field_name}' contém uma data inválida.") from exc

    if annotation is date:
        if not isinstance(value, str):
            raise TypeError(f"'{field_name}' deve ser um texto ISO.")

        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"'{field_name}' contém uma data inválida.") from exc

    if annotation is Path:
        if not isinstance(value, str):
            raise TypeError(f"'{field_name}' deve ser um caminho em texto.")

        return Path(value)

    # Mapeamentos.
    if (
        origin in (dict, Mapping)
        or origin is not None
        and (origin.__name__ in {"Mapping", "MutableMapping"})
    ):
        if not isinstance(value, Mapping):
            raise TypeError(f"'{field_name}' deve ser um objeto JSON.")

        key_type, value_type = arguments if len(arguments) == 2 else (str, Any)

        return {
            _decode_mapping_key(key, key_type): _decode_value(
                item,
                value_type,
                f"{field_name}.{key}",
            )
            for key, item in value.items()
        }

    # Tuplas.
    if origin is tuple:
        if not isinstance(value, list):
            raise TypeError(f"'{field_name}' deve ser uma lista JSON.")

        if not arguments:
            return tuple(value)

        if len(arguments) == 2 and arguments[1] is Ellipsis:
            return tuple(
                _decode_value(item, arguments[0], f"{field_name}[{index}]")
                for index, item in enumerate(value)
            )

        if len(value) != len(arguments):
            raise ValueError(
                f"'{field_name}' possui quantidade de elementos "
                "incompatível com a tupla declarada."
            )

        return tuple(
            _decode_value(item, item_type, f"{field_name}[{index}]")
            for index, (item, item_type) in enumerate(
                zip(value, arguments, strict=True)
            )
        )

    # Listas e sequências.
    if (
        origin in (list, Sequence)
        or origin is not None
        and (origin.__name__ in {"Sequence", "MutableSequence"})
    ):
        if not isinstance(value, list):
            raise TypeError(f"'{field_name}' deve ser uma lista JSON.")

        item_type = arguments[0] if arguments else Any

        decoded = [
            _decode_value(item, item_type, f"{field_name}[{index}]")
            for index, item in enumerate(value)
        ]

        return decoded if origin is list else tuple(decoded)

    # Conjuntos explicitamente tipados.
    if origin in (set, frozenset):
        if not isinstance(value, list):
            raise TypeError(f"'{field_name}' deve ser uma lista JSON.")

        item_type = arguments[0] if arguments else Any
        decoded = {_decode_value(item, item_type, f"{field_name}[]") for item in value}

        return frozenset(decoded) if origin is frozenset else decoded

    # Tipos primitivos.
    if annotation is str:
        if not isinstance(value, str):
            raise TypeError(f"'{field_name}' deve ser texto.")

        return value

    if annotation is bool:
        if not isinstance(value, bool):
            raise TypeError(f"'{field_name}' deve ser booleano.")

        return value

    if annotation is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"'{field_name}' deve ser inteiro.")

        return value

    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"'{field_name}' deve ser numérico.")

        result = float(value)

        if not np.isfinite(result):
            raise ValueError(f"'{field_name}' deve ser finito.")

        return result

    if annotation is np.integer:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"'{field_name}' deve ser inteiro.")

        return np.int64(value)

    if annotation is np.floating:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"'{field_name}' deve ser numérico.")

        result = float(value)

        if not np.isfinite(result):
            raise ValueError(f"'{field_name}' deve ser finito.")

        return np.float64(result)

    # Para anotações especiais que não exigem transformação.
    if isinstance(annotation, type):
        if not isinstance(value, annotation):
            raise TypeError(
                f"'{field_name}' possui tipo incompatível: "
                f"esperado {annotation.__name__}."
            )

    return value


def _decode_dataclass(
    payload: Mapping[str, Any],
    contract: type,
    field_name: str,
) -> Any:
    """Reconstrói uma dataclass com validação estrita de seus campos."""

    try:
        contract_fields = fields(contract)
        type_hints = get_type_hints(contract)
    except (TypeError, NameError) as exc:
        raise ReportArtifactIntegrityError(
            f"Não foi possível inspecionar o contrato '{contract.__name__}'."
        ) from exc

    expected = {item.name for item in contract_fields}
    observed = set(payload)

    missing = expected.difference(observed)
    unexpected = observed.difference(expected)

    if missing or unexpected:
        raise ReportArtifactIntegrityError(
            f"Estrutura incompatível em '{field_name}'. "
            f"Campos ausentes: {sorted(missing)}. "
            f"Campos inesperados: {sorted(unexpected)}."
        )

    values: dict[str, Any] = {}

    for item in contract_fields:
        annotation = type_hints.get(item.name, item.type)

        values[item.name] = _decode_value(
            payload[item.name],
            annotation,
            f"{field_name}.{item.name}",
        )

    try:
        return contract(**values)
    except (TypeError, ValueError) as exc:
        raise ReportArtifactIntegrityError(
            f"Os dados não satisfazem o contrato '{contract.__name__}'."
        ) from exc


def _migrate_visual_analytics_payload(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Adiciona defaults temporais aos campos visuais de artefatos antigos.

    Antes da inclusão de available_at e availability_mode, os relatórios
    de Visual Analytics persistiam VisualFieldDefinition sem esses campos.

    A migração:
    - atua exclusivamente sobre os campos de VisualAnalyticsReport;
    - preenche somente os dois metadados temporais ausentes;
    - utiliza None para representar disponibilidade desconhecida;
    - preserva valores já persistidos;
    - não altera o payload original;
    - não aceita nem remove propriedades inesperadas.

    A validação estrutural estrita continua sendo executada posteriormente
    por _decode_dataclass().
    """

    migrated_payload = dict(payload)
    raw_fields = migrated_payload.get("fields")

    # Deixa a validação estrutural de fields para _decode_dataclass().
    if not isinstance(raw_fields, list):
        return migrated_payload

    migrated_fields: list[Any] = []

    for raw_field in raw_fields:
        if not isinstance(raw_field, Mapping):
            migrated_fields.append(raw_field)
            continue

        migrated_field = dict(raw_field)
        migrated_field.setdefault("available_at", None)
        migrated_field.setdefault("availability_mode", None)
        migrated_fields.append(migrated_field)

    migrated_payload["fields"] = migrated_fields

    return migrated_payload


# ---------------------------------------------------------------------------
# Contrato dos metadados
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReportArtifactMetadata:
    """Metadados de rastreabilidade de um relatório persistido."""

    schema_version: int
    report_type: str
    report_id: str
    report_class: str
    dataset_version: str
    dataset_fingerprint: str
    report_filename: str
    report_sha256: str
    report_size_bytes: int
    created_at: str
    environment: Mapping[str, str]

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != REPORT_METADATA_VERSION
        ):
            raise ValueError("'schema_version' incompatível.")

        report_type = _validate_report_type(self.report_type)
        object.__setattr__(self, "report_type", report_type)

        object.__setattr__(
            self,
            "report_id",
            _validate_report_id(self.report_id),
        )

        expected_class = _REPORT_CLASSES[report_type]

        if self.report_class != expected_class:
            raise ValueError(f"'report_class' incompatível com '{report_type}'.")

        for field_name in ("dataset_version", "report_class"):
            object.__setattr__(
                self,
                field_name,
                _required_text(getattr(self, field_name), field_name),
            )

        object.__setattr__(
            self,
            "dataset_fingerprint",
            _validate_sha256(
                self.dataset_fingerprint,
                "dataset_fingerprint",
            ),
        )

        if self.report_filename != REPORT_FILENAME:
            raise ValueError("'report_filename' incompatível.")

        object.__setattr__(
            self,
            "report_sha256",
            _validate_sha256(self.report_sha256, "report_sha256"),
        )

        if (
            isinstance(self.report_size_bytes, bool)
            or not isinstance(self.report_size_bytes, int)
            or self.report_size_bytes <= 0
        ):
            raise ValueError("'report_size_bytes' deve ser positivo.")

        object.__setattr__(
            self,
            "created_at",
            _validate_timestamp(self.created_at),
        )

        if not isinstance(self.environment, Mapping):
            raise TypeError("'environment' deve ser um mapeamento.")

        normalized_environment: dict[str, str] = {}

        for key, value in self.environment.items():
            normalized_key = _required_text(key, "environment_key")
            normalized_value = _required_text(value, "environment_value")

            if normalized_key in normalized_environment:
                raise ValueError("Chaves duplicadas em 'environment'.")

            normalized_environment[normalized_key] = normalized_value

        object.__setattr__(
            self,
            "environment",
            MappingProxyType(normalized_environment),
        )

    def to_dict(self) -> dict[str, Any]:
        """Converte os metadados para JSON."""

        return {
            "schema_version": self.schema_version,
            "report_type": self.report_type,
            "report_id": self.report_id,
            "report_class": self.report_class,
            "dataset_version": self.dataset_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "report_filename": self.report_filename,
            "report_sha256": self.report_sha256,
            "report_size_bytes": self.report_size_bytes,
            "created_at": self.created_at,
            "environment": dict(self.environment),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> ReportArtifactMetadata:
        """Reconstrói e valida os metadados."""

        if not isinstance(data, Mapping):
            raise ReportArtifactIntegrityError(
                "Os metadados devem possuir uma estrutura JSON de objeto."
            )

        expected_fields = {
            "schema_version",
            "report_type",
            "report_id",
            "report_class",
            "dataset_version",
            "dataset_fingerprint",
            "report_filename",
            "report_sha256",
            "report_size_bytes",
            "created_at",
            "environment",
        }

        missing = expected_fields.difference(data)
        unexpected = set(data).difference(expected_fields)

        if missing or unexpected:
            raise ReportArtifactIntegrityError(
                "Estrutura de metadados incompatível. "
                f"Ausentes: {sorted(missing)}. "
                f"Inesperados: {sorted(unexpected)}."
            )

        try:
            return cls(**dict(data))
        except (TypeError, ValueError) as exc:
            raise ReportArtifactIntegrityError(
                "Os metadados do relatório são inválidos."
            ) from exc


# ---------------------------------------------------------------------------
# Utilitários de integridade
# ---------------------------------------------------------------------------


def _calculate_file_sha256(path: Path) -> str:
    """Calcula SHA-256 sem carregar o arquivo inteiro na memória."""

    digest = hashlib.sha256()

    try:
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)

    except OSError as exc:
        raise ReportArtifactError(
            f"Não foi possível calcular o SHA-256 de '{path.name}'."
        ) from exc

    return digest.hexdigest()


def _runtime_environment() -> dict[str, str]:
    """Registra versões relevantes para rastreabilidade."""

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def _validate_directory_contents(directory: Path) -> None:
    """Rejeita arquivos inesperados e entradas que não sejam regulares."""

    expected_names = {
        REPORT_FILENAME,
        METADATA_FILENAME,
    }

    try:
        entries = tuple(directory.iterdir())
    except OSError as exc:
        raise ReportArtifactError(
            "Não foi possível inspecionar o diretório do relatório."
        ) from exc

    observed_names = {entry.name for entry in entries}

    if observed_names != expected_names:
        raise ReportArtifactIntegrityError(
            "O diretório do relatório contém arquivos inesperados "
            "ou possui arquivos obrigatórios ausentes."
        )

    for entry in entries:
        if entry.is_symlink() or not entry.is_file():
            raise ReportArtifactIntegrityError(
                "O diretório contém entradas que não são arquivos regulares."
            )


# ---------------------------------------------------------------------------
# Repositório de relatórios
# ---------------------------------------------------------------------------


class ReportArtifactStore:
    """Repositório local de relatórios de Machine Learning.

    O armazenamento é separado do ArtifactStore, que persiste modelos
    Joblib. Este repositório persiste exclusivamente contratos JSON.

    Os diretórios de relatórios são independentes:

        reports/
            restaurant_clustering/
            residual_anomalies/
            visual_analytics/

    Um identificador existente nunca deve ser sobrescrito.
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_REPORTS_DIR,
    ) -> None:
        if not isinstance(root, (str, Path)):
            raise TypeError("'root' deve ser uma string ou pathlib.Path.")

        if isinstance(root, str) and not root.strip():
            raise ValueError("'root' não pode estar vazio.")

        self._root = Path(root).expanduser().resolve()

    @property
    def root(self) -> Path:
        """Retorna o diretório raiz dos relatórios."""

        return self._root

    def _type_directory(
        self,
        report_type: str,
        *,
        create: bool,
    ) -> Path:
        """Resolve e valida o diretório correspondente ao tipo de relatório."""

        normalized_type = _validate_report_type(report_type)

        if create:
            self._root.mkdir(parents=True, exist_ok=True)

        if self._root.exists() and (self._root.is_symlink() or not self._root.is_dir()):
            raise ReportArtifactSecurityError(
                "A raiz dos relatórios não é um diretório regular."
            )

        directory = self._root / normalized_type

        if directory.is_symlink():
            raise ReportArtifactSecurityError(
                "O diretório de relatórios não pode ser um link simbólico."
            )

        if create:
            directory.mkdir(parents=True, exist_ok=True)

        if directory.exists() and not directory.is_dir():
            raise ReportArtifactSecurityError(
                "O caminho do tipo de relatório não é um diretório."
            )

        return directory

    def _report_directory(
        self,
        report_type: str,
        report_id: str,
    ) -> Path:
        """Resolve um diretório sem aceitar traversal."""

        normalized_type = _validate_report_type(report_type)
        normalized_id = _validate_report_id(report_id)

        return self._root / normalized_type / normalized_id

    @staticmethod
    def _report_contract(report_type: str) -> type:
        """Obtém o contrato permitido para o tipo de relatório."""

        if report_type == "restaurant_clustering":
            from .clustering import RestaurantClusteringReport

            return RestaurantClusteringReport

        if report_type == "residual_anomalies":
            from .anomalies import ResidualAnomalyReport

            return ResidualAnomalyReport

        if report_type == "visual_analytics":
            from .visual_analytics import VisualAnalyticsReport

            return VisualAnalyticsReport

        raise ValueError(f"Tipo de relatório não suportado: {report_type!r}.")

    def _read_metadata_from_directory(
        self,
        directory: Path,
        report_type: str,
        report_id: str,
    ) -> ReportArtifactMetadata:
        """Carrega metadados e valida sua identidade."""

        normalized_type = _validate_report_type(report_type)
        normalized_id = _validate_report_id(report_id)

        if directory.is_symlink() or not directory.is_dir():
            raise ReportArtifactNotFoundError(
                f"Relatório '{normalized_id}' não encontrado."
            )

        metadata_path = directory / METADATA_FILENAME

        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise ReportArtifactNotFoundError(
                f"Metadados do relatório '{normalized_id}' não encontrados."
            )

        data = _read_json(metadata_path)
        metadata = ReportArtifactMetadata.from_dict(data)

        if metadata.report_type != normalized_type:
            raise ReportArtifactIntegrityError(
                "O tipo nos metadados não corresponde ao diretório."
            )

        if metadata.report_id != normalized_id:
            raise ReportArtifactIntegrityError(
                "O identificador nos metadados não corresponde ao diretório."
            )

        if metadata.report_class != _REPORT_CLASSES[normalized_type]:
            raise ReportArtifactIntegrityError(
                "A classe registrada nos metadados é incompatível."
            )

        return metadata

    def _verify_directory(
        self,
        directory: Path,
        metadata: ReportArtifactMetadata,
    ) -> None:
        """Valida estrutura, tamanho e SHA-256 do relatório."""

        _validate_directory_contents(directory)

        report_path = directory / metadata.report_filename

        if report_path.is_symlink() or not report_path.is_file():
            raise ReportArtifactIntegrityError(
                "O JSON do relatório não existe ou não é um arquivo regular."
            )

        try:
            actual_size = report_path.stat().st_size
        except OSError as exc:
            raise ReportArtifactError(
                "Não foi possível consultar o tamanho do relatório."
            ) from exc

        if actual_size != metadata.report_size_bytes:
            raise ReportArtifactIntegrityError(
                "O tamanho do relatório não corresponde aos metadados."
            )

        actual_hash = _calculate_file_sha256(report_path)

        if actual_hash != metadata.report_sha256:
            raise ReportArtifactIntegrityError(
                "O SHA-256 do relatório não corresponde aos metadados."
            )

    def _save_report(
        self,
        report_type: str,
        report: Any,
        *,
        report_id: str | None,
    ) -> ReportArtifactMetadata:
        """Persiste um relatório validado em um diretório independente."""

        normalized_type = _validate_report_type(report_type)
        contract = self._report_contract(normalized_type)

        if not isinstance(report, contract):
            raise TypeError(f"'report' deve ser uma instância de {contract.__name__}.")

        normalized_id = (
            uuid.uuid4().hex if report_id is None else _validate_report_id(report_id)
        )

        dataset_version = _required_text(
            getattr(report, "dataset_version", None),
            "dataset_version",
        )

        dataset_fingerprint = _validate_sha256(
            getattr(report, "dataset_fingerprint", None),
            "dataset_fingerprint",
        )

        report_payload = _to_json_compatible(report)

        if not isinstance(report_payload, dict):
            raise TypeError("O relatório precisa ser serializado como objeto JSON.")

        report_directory = self._type_directory(
            normalized_type,
            create=True,
        )

        target_directory = report_directory / normalized_id

        if target_directory.exists() or target_directory.is_symlink():
            raise ReportArtifactAlreadyExistsError(
                f"O relatório '{normalized_id}' já existe em '{normalized_type}'."
            )

        staging_directory = Path(
            tempfile.mkdtemp(
                prefix=f".{normalized_id}.tmp-",
                dir=report_directory,
            )
        )

        try:
            report_path = staging_directory / REPORT_FILENAME

            _write_json_atomically(
                report_path,
                report_payload,
            )

            report_hash = _calculate_file_sha256(report_path)
            report_size = report_path.stat().st_size

            metadata = ReportArtifactMetadata(
                schema_version=REPORT_METADATA_VERSION,
                report_type=normalized_type,
                report_id=normalized_id,
                report_class=contract.__name__,
                dataset_version=dataset_version,
                dataset_fingerprint=dataset_fingerprint,
                report_filename=REPORT_FILENAME,
                report_sha256=report_hash,
                report_size_bytes=report_size,
                created_at=datetime.now(timezone.utc).isoformat(),
                environment=_runtime_environment(),
            )

            metadata_path = staging_directory / METADATA_FILENAME

            _write_json_atomically(
                metadata_path,
                metadata.to_dict(),
            )

            # Publica somente depois de concluir os dois arquivos.
            os.rename(
                staging_directory,
                target_directory,
            )

            return metadata

        except FileExistsError as exc:
            raise ReportArtifactAlreadyExistsError(
                f"O relatório '{normalized_id}' já existe em '{normalized_type}'."
            ) from exc

        finally:
            if staging_directory.exists():
                shutil.rmtree(
                    staging_directory,
                    ignore_errors=True,
                )

    def save_clustering_report(
        self,
        report: Any,
        *,
        report_id: str | None = None,
    ) -> ReportArtifactMetadata:
        """Persiste um RestaurantClusteringReport."""

        return self._save_report(
            "restaurant_clustering",
            report,
            report_id=report_id,
        )

    def save_residual_anomaly_report(
        self,
        report: Any,
        *,
        report_id: str | None = None,
    ) -> ReportArtifactMetadata:
        """Persiste um ResidualAnomalyReport."""

        return self._save_report(
            "residual_anomalies",
            report,
            report_id=report_id,
        )

    def save_visual_analytics_report(
        self,
        report: Any,
        *,
        report_id: str | None = None,
    ) -> ReportArtifactMetadata:
        """Persiste um VisualAnalyticsReport."""

        return self._save_report(
            "visual_analytics",
            report,
            report_id=report_id,
        )

    def load_metadata(
        self,
        report_type: str,
        report_id: str,
    ) -> ReportArtifactMetadata:
        """Carrega metadados sem reconstruir o relatório."""

        normalized_type = _validate_report_type(report_type)
        normalized_id = _validate_report_id(report_id)

        directory = self._report_directory(
            normalized_type,
            normalized_id,
        )

        return self._read_metadata_from_directory(
            directory,
            normalized_type,
            normalized_id,
        )

    def verify(
        self,
        report_type: str,
        report_id: str,
    ) -> ReportArtifactMetadata:
        """Verifica existência, estrutura, tamanho e SHA-256."""

        normalized_type = _validate_report_type(report_type)
        normalized_id = _validate_report_id(report_id)

        directory = self._report_directory(
            normalized_type,
            normalized_id,
        )

        metadata = self._read_metadata_from_directory(
            directory,
            normalized_type,
            normalized_id,
        )

        self._verify_directory(
            directory,
            metadata,
        )

        return metadata

    def _load_report(
        self,
        report_type: str,
        report_id: str,
    ) -> Any:
        """Valida e reconstrói um relatório com seu contrato original."""

        normalized_type = _validate_report_type(report_type)
        normalized_id = _validate_report_id(report_id)

        metadata = self.verify(
            normalized_type,
            normalized_id,
        )

        directory = self._report_directory(
            normalized_type,
            normalized_id,
        )

        report_path = directory / REPORT_FILENAME
        payload = _read_json(report_path)

        if not isinstance(payload, Mapping):
            raise ReportArtifactIntegrityError(
                "O JSON do relatório deve possuir uma estrutura de objeto."
            )

        contract = self._report_contract(normalized_type)

        # Compatibilidade aditiva restrita ao contrato de Visual Analytics.
        # O SHA-256 já foi verificado sobre os bytes originais do artefato.
        # A migração atua somente na representação em memória e não altera
        # o arquivo persistido nem a verificação de integridade.
        if normalized_type == "visual_analytics":
            payload = _migrate_visual_analytics_payload(payload)

        try:
            report = _decode_dataclass(
                payload,
                contract,
                "report",
            )
        except ReportArtifactIntegrityError:
            raise
        except (TypeError, ValueError, OverflowError) as exc:
            raise ReportArtifactIntegrityError(
                "Não foi possível reconstruir o relatório."
            ) from exc

        if report.dataset_version != metadata.dataset_version:
            raise ReportArtifactIntegrityError(
                "A versão do dataset no relatório diverge dos metadados."
            )

        if report.dataset_fingerprint != metadata.dataset_fingerprint:
            raise ReportArtifactIntegrityError(
                "O fingerprint do dataset no relatório diverge dos metadados."
            )

        return report

    def load_clustering_report(self, report_id: str) -> Any:
        """Carrega e reconstrói um RestaurantClusteringReport."""

        return self._load_report(
            "restaurant_clustering",
            report_id,
        )

    def load_residual_anomaly_report(self, report_id: str) -> Any:
        """Carrega e reconstrói um ResidualAnomalyReport."""

        return self._load_report(
            "residual_anomalies",
            report_id,
        )

    def load_visual_analytics_report(self, report_id: str) -> Any:
        """Carrega e reconstrói um VisualAnalyticsReport."""

        return self._load_report(
            "visual_analytics",
            report_id,
        )

    def rollback_report(
        self,
        metadata: ReportArtifactMetadata,
    ) -> None:
        """Despublica e remove um relatório criado por uma execução.

        A operação exige os metadados devolvidos pelo método de persistência.

        Antes de remover:
        - valida o contrato recebido;
        - verifica a identidade completa dos metadados;
        - verifica o tamanho e o SHA-256 do JSON;
        - rejeita entradas inesperadas;
        - renomeia o diretório para uma área temporária;
        - repete as verificações depois da renomeação.

        Se a segunda verificação falhar, o método tenta restaurar o
        diretório original. Em caso de conflito, preserva o conteúdo
        em quarentena para inspeção.
        """

        if not isinstance(metadata, ReportArtifactMetadata):
            raise TypeError("'metadata' deve ser ReportArtifactMetadata.")

        report_type = _validate_report_type(metadata.report_type)
        report_id = _validate_report_id(metadata.report_id)

        current_metadata = self.verify(
            report_type,
            report_id,
        )

        if current_metadata.to_dict() != metadata.to_dict():
            raise ReportArtifactIntegrityError(
                "Os metadados fornecidos não correspondem ao relatório publicado."
            )

        report_directory = self._type_directory(
            report_type,
            create=False,
        )

        target_directory = report_directory / report_id

        self._verify_directory(
            target_directory,
            current_metadata,
        )

        quarantine_directory = (
            report_directory / f".{report_id}.rollback-{uuid.uuid4().hex}"
        )

        try:
            os.rename(
                target_directory,
                quarantine_directory,
            )

        except FileNotFoundError as exc:
            raise ReportArtifactNotFoundError(
                f"O relatório '{report_id}' não está mais disponível."
            ) from exc

        except OSError as exc:
            raise ReportArtifactError(
                f"Não foi possível despublicar o relatório '{report_id}'."
            ) from exc

        try:
            moved_metadata = self._read_metadata_from_directory(
                quarantine_directory,
                report_type,
                report_id,
            )

            if moved_metadata.to_dict() != metadata.to_dict():
                raise ReportArtifactIntegrityError(
                    "Os metadados do diretório movido não correspondem "
                    "ao relatório solicitado para rollback."
                )

            self._verify_directory(
                quarantine_directory,
                moved_metadata,
            )

        except Exception as verification_error:
            if quarantine_directory.exists():
                if target_directory.exists() or target_directory.is_symlink():
                    raise ReportArtifactError(
                        "A verificação do relatório movido falhou e o caminho "
                        "original já foi ocupado. O diretório foi preservado "
                        f"em quarentena: {quarantine_directory}."
                    ) from verification_error

                try:
                    os.rename(
                        quarantine_directory,
                        target_directory,
                    )

                except OSError as restore_error:
                    raise ReportArtifactError(
                        "A verificação do relatório movido falhou e não foi "
                        "possível restaurar o diretório original. O conteúdo "
                        f"foi preservado em: {quarantine_directory}."
                    ) from restore_error

            raise

        try:
            shutil.rmtree(quarantine_directory)

        except OSError as exc:
            raise ReportArtifactError(
                "O relatório foi despublicado, mas não foi possível concluir "
                f"a limpeza do diretório temporário: {quarantine_directory}."
            ) from exc


__all__ = [
    "DEFAULT_REPORTS_DIR",
    "METADATA_FILENAME",
    "REPORT_FILENAME",
    "REPORT_METADATA_VERSION",
    "ReportArtifactAlreadyExistsError",
    "ReportArtifactError",
    "ReportArtifactIntegrityError",
    "ReportArtifactMetadata",
    "ReportArtifactNotFoundError",
    "ReportArtifactSecurityError",
    "ReportArtifactStore",
]
