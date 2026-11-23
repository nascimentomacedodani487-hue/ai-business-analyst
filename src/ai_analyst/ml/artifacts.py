"""Persistência e verificação de artefatos de Machine Learning.

Responsabilidades:
- Salvar pipelines e estimadores treinados com Joblib.
- Registrar metadados reproduzíveis em JSON.
- Calcular SHA-256 dos artefatos persistidos.
- Verificar integridade antes de carregar modelos.
- Publicar diretórios de experimentos por renomeação atômica.

Os artefatos são armazenados fora do DuckDB original.

ATENÇÃO:
Joblib utiliza desserialização baseada em pickle. Carregar artefatos
de origem não confiável pode executar código arbitrário. Por isso,
load_model() exige confirmação explícita de confiança.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

import joblib
import numpy as np
import sklearn

from .schemas import MLTaskType

DEFAULT_ARTIFACTS_DIR = Path("data") / "ml" / "artifacts"

ARTIFACT_METADATA_VERSION = 1

ARTIFACT_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"

_HASH_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


# ---------------------------------------------------------------------------
# Exceções
# ---------------------------------------------------------------------------


class ArtifactError(RuntimeError):
    """Erro geral na persistência ou recuperação de artefatos."""


class ArtifactIntegrityError(ArtifactError):
    """O artefato ou seus metadados apresentam inconsistências."""


class ArtifactNotFoundError(FileNotFoundError):
    """O artefato solicitado não foi encontrado."""


class ArtifactAlreadyExistsError(FileExistsError):
    """O identificador do experimento já possui um artefato salvo."""


class ArtifactSecurityError(PermissionError):
    """Operação bloqueada por motivos de segurança."""


# ---------------------------------------------------------------------------
# Validação e normalização
# ---------------------------------------------------------------------------


def _required_text(value: Any, field_name: str) -> str:
    """Valida e normaliza um texto obrigatório."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' deve ser um texto não vazio.")

    return value.strip()


def _validate_experiment_id(value: str) -> str:
    """Valida o identificador utilizado como nome de diretório."""

    identifier = _required_text(value, "experiment_id")

    if not _IDENTIFIER_PATTERN.fullmatch(identifier):
        raise ValueError(
            "'experiment_id' deve conter apenas letras, números, "
            "pontos, hífens e underscores, com até 128 caracteres."
        )

    if identifier in {".", ".."}:
        raise ValueError("'experiment_id' inválido.")

    return identifier


def _validate_sha256(value: Any, field_name: str) -> str:
    """Valida um hash hexadecimal SHA-256."""

    if not isinstance(value, str) or not _HASH_PATTERN.fullmatch(value):
        raise ValueError(
            f"'{field_name}' deve conter um hash hexadecimal SHA-256 válido."
        )

    return value.lower()


def _json_safe(value: Any, field_name: str = "metadata") -> Any:
    """Converte valores para estruturas compatíveis com JSON."""

    if value is None or isinstance(value, (str, bool)):
        return value

    if isinstance(value, np.generic):
        return _json_safe(value.item(), field_name)

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), field_name)

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"'{field_name}' contém um número não finito.")

        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}

        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"'{field_name}' contém uma chave inválida.")

            normalized[key] = _json_safe(
                item,
                f"{field_name}.{key}",
            )

        return normalized

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_safe(item, f"{field_name}[]") for item in value]

    raise TypeError(
        f"'{field_name}' contém um tipo incompatível com JSON: {type(value).__name__}."
    )


def _runtime_environment() -> dict[str, str]:
    """Registra versões relevantes do ambiente de execução."""

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


# ---------------------------------------------------------------------------
# Contrato dos metadados
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArtifactMetadata:
    """Metadados de rastreabilidade de um modelo persistido."""

    schema_version: int
    experiment_id: str
    model_name: str
    task_type: str
    dataset_name: str
    dataset_version: str
    dataset_fingerprint: str
    artifact_filename: str
    artifact_sha256: str
    artifact_size_bytes: int
    created_at: str
    feature_names: tuple[str, ...]
    hyperparameters: Mapping[str, Any]
    random_seed: int | None
    environment: Mapping[str, str]

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != ARTIFACT_METADATA_VERSION
        ):
            raise ValueError("'schema_version' incompatível.")

        object.__setattr__(
            self,
            "experiment_id",
            _validate_experiment_id(self.experiment_id),
        )

        for field_name in (
            "model_name",
            "dataset_name",
            "dataset_version",
        ):
            object.__setattr__(
                self,
                field_name,
                _required_text(
                    getattr(self, field_name),
                    field_name,
                ),
            )

        try:
            normalized_task = MLTaskType(self.task_type).value
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'task_type' inválido: {self.task_type!r}.") from exc

        object.__setattr__(
            self,
            "task_type",
            normalized_task,
        )

        object.__setattr__(
            self,
            "dataset_fingerprint",
            _validate_sha256(
                self.dataset_fingerprint,
                "dataset_fingerprint",
            ),
        )

        if self.artifact_filename != ARTIFACT_FILENAME:
            raise ValueError("'artifact_filename' incompatível.")

        object.__setattr__(
            self,
            "artifact_sha256",
            _validate_sha256(
                self.artifact_sha256,
                "artifact_sha256",
            ),
        )

        if (
            isinstance(self.artifact_size_bytes, bool)
            or not isinstance(self.artifact_size_bytes, int)
            or self.artifact_size_bytes <= 0
        ):
            raise ValueError("'artifact_size_bytes' deve ser um inteiro positivo.")

        object.__setattr__(
            self,
            "created_at",
            _required_text(self.created_at, "created_at"),
        )

        try:
            timestamp = datetime.fromisoformat(self.created_at)
        except ValueError as exc:
            raise ValueError("'created_at' deve ser uma data ISO válida.") from exc

        if timestamp.tzinfo is None:
            raise ValueError("'created_at' deve possuir fuso horário.")

        if isinstance(self.feature_names, (str, bytes)):
            raise TypeError("'feature_names' deve ser uma sequência de textos.")

        normalized_features = tuple(
            _required_text(name, "feature_name") for name in self.feature_names
        )

        if len(normalized_features) != len(set(normalized_features)):
            raise ValueError("'feature_names' não pode possuir duplicatas.")

        object.__setattr__(
            self,
            "feature_names",
            normalized_features,
        )

        if not isinstance(self.hyperparameters, Mapping):
            raise TypeError("'hyperparameters' deve ser um mapeamento.")

        normalized_hyperparameters = _json_safe(
            self.hyperparameters,
            "hyperparameters",
        )

        object.__setattr__(
            self,
            "hyperparameters",
            MappingProxyType(normalized_hyperparameters),
        )

        if self.random_seed is not None and (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, int)
            or self.random_seed < 0
        ):
            raise ValueError("'random_seed' deve ser um inteiro não negativo ou None.")

        if not isinstance(self.environment, Mapping):
            raise TypeError("'environment' deve ser um mapeamento.")

        normalized_environment = {
            _required_text(key, "environment_key"): _required_text(
                value,
                "environment_value",
            )
            for key, value in self.environment.items()
        }

        object.__setattr__(
            self,
            "environment",
            MappingProxyType(normalized_environment),
        )

    def to_dict(self) -> dict[str, Any]:
        """Converte os metadados para um dicionário serializável em JSON."""

        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "model_name": self.model_name,
            "task_type": self.task_type,
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "dataset_fingerprint": self.dataset_fingerprint,
            "artifact_filename": self.artifact_filename,
            "artifact_sha256": self.artifact_sha256,
            "artifact_size_bytes": self.artifact_size_bytes,
            "created_at": self.created_at,
            "feature_names": list(self.feature_names),
            "hyperparameters": _json_safe(dict(self.hyperparameters)),
            "random_seed": self.random_seed,
            "environment": dict(self.environment),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArtifactMetadata:
        """Reconstrói o contrato a partir dos metadados JSON."""

        if not isinstance(data, Mapping):
            raise ArtifactIntegrityError(
                "Os metadados devem possuir uma estrutura JSON de objeto."
            )

        expected_fields = {
            "schema_version",
            "experiment_id",
            "model_name",
            "task_type",
            "dataset_name",
            "dataset_version",
            "dataset_fingerprint",
            "artifact_filename",
            "artifact_sha256",
            "artifact_size_bytes",
            "created_at",
            "feature_names",
            "hyperparameters",
            "random_seed",
            "environment",
        }

        missing = expected_fields.difference(data)
        unexpected = set(data).difference(expected_fields)

        if missing or unexpected:
            raise ArtifactIntegrityError(
                "Estrutura de metadados incompatível. "
                f"Ausentes: {sorted(missing)}. "
                f"Inesperados: {sorted(unexpected)}."
            )

        try:
            return cls(**dict(data))
        except (TypeError, ValueError) as exc:
            raise ArtifactIntegrityError(
                "Os metadados do artefato são inválidos."
            ) from exc


# ---------------------------------------------------------------------------
# Utilitários de persistência
# ---------------------------------------------------------------------------


def _calculate_file_sha256(path: Path) -> str:
    """Calcula SHA-256 de um arquivo sem carregá-lo inteiro na memória."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _write_json_atomically(
    path: Path,
    payload: Mapping[str, Any],
) -> None:
    """Grava JSON com flush e sincronização do arquivo."""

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


# ---------------------------------------------------------------------------
# Repositório de artefatos
# ---------------------------------------------------------------------------


class ArtifactStore:
    """Repositório local de modelos e respectivos metadados.

    Cada experimento possui um diretório independente:

        data/ml/artifacts/
            experiment-id/
                model.joblib
                metadata.json

    A publicação ocorre por renomeação atômica de um diretório temporário.
    Identificadores existentes não são sobrescritos.
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_ARTIFACTS_DIR,
    ) -> None:
        if not isinstance(root, (str, Path)):
            raise TypeError("'root' deve ser uma string ou pathlib.Path.")

        if isinstance(root, str) and not root.strip():
            raise ValueError("'root' não pode estar vazio.")

        self._root = Path(root).expanduser().resolve()

    @property
    def root(self) -> Path:
        """Retorna o diretório raiz dos artefatos."""

        return self._root

    def _experiment_directory(self, experiment_id: str) -> Path:
        """Resolve o diretório de um experimento sem aceitar traversal."""

        normalized_id = _validate_experiment_id(experiment_id)
        return self._root / normalized_id

    def save_model(
        self,
        model: Any,
        *,
        experiment_id: str,
        model_name: str,
        task_type: str,
        dataset_name: str,
        dataset_version: str,
        dataset_fingerprint: str,
        feature_names: Sequence[str] = (),
        hyperparameters: Mapping[str, Any] | None = None,
        random_seed: int | None = 42,
    ) -> ArtifactMetadata:
        """Persiste um modelo treinado com metadados de rastreabilidade.

        O identificador de experimento precisa ser único.
        Nenhum artefato existente é sobrescrito.

        Args:
            model: Pipeline ou estimador treinado com fit().
            experiment_id: Identificador único do experimento.
            model_name: Nome do algoritmo utilizado.
            task_type: Tipo de problema: regression, forecasting ou
                classification.
            dataset_name: Nome do dataset.
            dataset_version: Versão do dataset.
            dataset_fingerprint: SHA-256 do conteúdo do dataset.
            feature_names: Features originais utilizadas no treinamento.
            hyperparameters: Parâmetros relevantes do modelo.
            random_seed: Semente utilizada no experimento.

        Returns:
            ArtifactMetadata com os metadados persistidos.

        Raises:
            TypeError: Se os argumentos possuírem tipos incompatíveis.
            ValueError: Se os metadados forem inválidos.
            ArtifactAlreadyExistsError: Se o experimento já existir.
        """

        if not callable(getattr(model, "fit", None)):
            raise TypeError("'model' deve implementar fit().")

        if not callable(getattr(model, "predict", None)):
            raise TypeError("'model' deve implementar predict().")

        normalized_id = _validate_experiment_id(experiment_id)

        normalized_features = tuple(feature_names)

        if isinstance(feature_names, (str, bytes)):
            raise TypeError("'feature_names' deve ser uma sequência de textos.")

        normalized_hyperparameters = {} if hyperparameters is None else hyperparameters

        if not isinstance(normalized_hyperparameters, Mapping):
            raise TypeError("'hyperparameters' deve ser um mapeamento.")

        if isinstance(random_seed, bool) or (
            random_seed is not None
            and (not isinstance(random_seed, int) or random_seed < 0)
        ):
            raise ValueError("'random_seed' deve ser um inteiro não negativo ou None.")

        # Valida os metadados antes de iniciar a gravação do modelo.
        _required_text(model_name, "model_name")
        _required_text(dataset_name, "dataset_name")
        _required_text(dataset_version, "dataset_version")
        _validate_sha256(dataset_fingerprint, "dataset_fingerprint")
        _json_safe(normalized_hyperparameters, "hyperparameters")

        try:
            MLTaskType(task_type)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'task_type' inválido: {task_type!r}.") from exc

        for feature_name in normalized_features:
            _required_text(feature_name, "feature_name")

        self._root.mkdir(
            parents=True,
            exist_ok=True,
        )

        target_directory = self._root / normalized_id

        if target_directory.exists() or target_directory.is_symlink():
            raise ArtifactAlreadyExistsError(
                f"O experimento '{normalized_id}' já possui um artefato."
            )

        staging_directory = Path(
            tempfile.mkdtemp(
                prefix=f".{normalized_id}.tmp-",
                dir=self._root,
            )
        )

        try:
            model_path = staging_directory / ARTIFACT_FILENAME

            # A compressão garante um arquivo único de artefato.
            joblib.dump(
                model,
                model_path,
                compress=3,
                protocol=5,
            )

            if not model_path.is_file():
                raise ArtifactError("O arquivo do modelo não foi gerado corretamente.")

            artifact_hash = _calculate_file_sha256(model_path)
            artifact_size = model_path.stat().st_size

            metadata = ArtifactMetadata(
                schema_version=ARTIFACT_METADATA_VERSION,
                experiment_id=normalized_id,
                model_name=model_name,
                task_type=task_type,
                dataset_name=dataset_name,
                dataset_version=dataset_version,
                dataset_fingerprint=dataset_fingerprint,
                artifact_filename=ARTIFACT_FILENAME,
                artifact_sha256=artifact_hash,
                artifact_size_bytes=artifact_size,
                created_at=datetime.now(timezone.utc).isoformat(),
                feature_names=normalized_features,
                hyperparameters=normalized_hyperparameters,
                random_seed=random_seed,
                environment=_runtime_environment(),
            )

            metadata_path = staging_directory / METADATA_FILENAME

            _write_json_atomically(
                metadata_path,
                metadata.to_dict(),
            )

            # O diretório completo só passa a ser visível depois
            # que modelo e metadados estiverem inteiramente gravados.
            os.rename(
                staging_directory,
                target_directory,
            )

            return metadata

        except FileExistsError as exc:
            raise ArtifactAlreadyExistsError(
                f"O experimento '{normalized_id}' já possui um artefato."
            ) from exc

        finally:
            if staging_directory.exists():
                shutil.rmtree(
                    staging_directory,
                    ignore_errors=True,
                )

    def load_metadata(
        self,
        experiment_id: str,
    ) -> ArtifactMetadata:
        """Carrega e valida os metadados de um experimento."""

        directory = self._experiment_directory(experiment_id)

        if directory.is_symlink() or not directory.is_dir():
            raise ArtifactNotFoundError(
                f"Artefato do experimento '{experiment_id}' não encontrado."
            )

        metadata_path = directory / METADATA_FILENAME

        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise ArtifactNotFoundError(
                f"Metadados do experimento '{experiment_id}' não encontrados."
            )

        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError(
                f"Não foi possível ler os metadados do experimento '{experiment_id}'."
            ) from exc

        metadata = ArtifactMetadata.from_dict(data)

        if metadata.experiment_id != experiment_id:
            raise ArtifactIntegrityError(
                "O identificador dos metadados não corresponde "
                "ao diretório do experimento."
            )

        return metadata

    def verify(
        self,
        experiment_id: str,
    ) -> ArtifactMetadata:
        """Verifica existência, tamanho e SHA-256 de um artefato."""

        metadata = self.load_metadata(experiment_id)

        directory = self._experiment_directory(experiment_id)
        artifact_path = directory / metadata.artifact_filename

        if artifact_path.is_symlink() or not artifact_path.is_file():
            raise ArtifactIntegrityError(
                "O arquivo do modelo não existe ou não é um arquivo regular."
            )

        actual_size = artifact_path.stat().st_size

        if actual_size != metadata.artifact_size_bytes:
            raise ArtifactIntegrityError(
                "O tamanho do artefato não corresponde aos metadados."
            )

        actual_hash = _calculate_file_sha256(artifact_path)

        if actual_hash != metadata.artifact_sha256:
            raise ArtifactIntegrityError(
                "O SHA-256 do artefato não corresponde aos metadados."
            )

        return metadata

    def load_model(
        self,
        experiment_id: str,
        *,
        trusted: bool = False,
    ) -> Any:
        """Carrega um modelo após verificar sua integridade.

        Como Joblib utiliza pickle, o carregamento exige trusted=True.
        Essa confirmação deve ser utilizada somente para artefatos
        produzidos pelo próprio projeto ou por uma origem confiável.

        A verificação SHA-256 detecta alterações no arquivo, mas não
        garante que a origem do artefato seja confiável.
        """

        if not isinstance(trusted, bool):
            raise TypeError("'trusted' deve ser booleano.")

        if not trusted:
            raise ArtifactSecurityError(
                "O carregamento de artefatos Joblib exige confirmação explícita. "
                "Utilize trusted=True somente para artefatos de origem confiável."
            )

        self.verify(experiment_id)

        directory = self._experiment_directory(experiment_id)
        artifact_path = directory / ARTIFACT_FILENAME

        try:
            return joblib.load(artifact_path)
        except Exception as exc:
            raise ArtifactError(
                f"Falha ao carregar o modelo do experimento '{experiment_id}'."
            ) from exc


__all__ = [
    "ARTIFACT_FILENAME",
    "ARTIFACT_METADATA_VERSION",
    "DEFAULT_ARTIFACTS_DIR",
    "METADATA_FILENAME",
    "ArtifactAlreadyExistsError",
    "ArtifactError",
    "ArtifactIntegrityError",
    "ArtifactMetadata",
    "ArtifactNotFoundError",
    "ArtifactSecurityError",
    "ArtifactStore",
]
