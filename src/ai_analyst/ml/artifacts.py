"""Persistência e verificação de artefatos de Machine Learning.

Responsabilidades:
- Salvar pipelines e estimadores treinados com Joblib.
- Registrar metadados reproduzíveis em JSON.
- Calcular SHA-256 dos artefatos persistidos.
- Verificar integridade antes de carregar modelos.
- Publicar diretórios de experimentos por renomeação atômica.
- Remover artefatos publicados somente após validar sua identidade.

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
import uuid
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
from .serialization import freeze_json_value, json_safe

DEFAULT_ARTIFACTS_DIR = Path("data") / "ml" / "artifacts"

ARTIFACT_METADATA_VERSION = 1

ARTIFACT_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"

_HASH_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")

_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_RANDOM_SEED_MAX = 2**32 - 1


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


def _validate_random_seed(value: Any) -> int | None:
    """Valida uma semente compatível com os contratos dos modelos."""

    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("'random_seed' deve ser um inteiro não negativo ou None.")

    if not 0 <= value <= _RANDOM_SEED_MAX:
        raise ValueError("'random_seed' deve estar entre 0 e 4294967295 ou ser None.")

    return value


def _validate_sha256(value: Any, field_name: str) -> str:
    """Valida um hash hexadecimal SHA-256."""

    if not isinstance(value, str) or not _HASH_PATTERN.fullmatch(value):
        raise ValueError(
            f"'{field_name}' deve conter um hash hexadecimal SHA-256 válido."
        )

    return value.lower()


def _json_safe(value: Any, field_name: str = "metadata") -> Any:
    """Preserva a interface interna e delega a normalização compartilhada."""

    return json_safe(value, field_name)


def _freeze_json_value(value: Any) -> Any:
    """Preserva a interface interna e delega o congelamento compartilhado."""

    return freeze_json_value(value)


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

        if isinstance(self.feature_names, (str, bytes, Mapping)):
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
            _freeze_json_value(normalized_hyperparameters),
        )

        object.__setattr__(
            self,
            "random_seed",
            _validate_random_seed(self.random_seed),
        )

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

    def _load_metadata_from_directory(
        self,
        directory: Path,
        experiment_id: str,
    ) -> ArtifactMetadata:
        """Carrega metadados de um diretório de experimento específico."""

        normalized_id = _validate_experiment_id(experiment_id)

        if directory.is_symlink() or not directory.is_dir():
            raise ArtifactNotFoundError(
                f"Artefato do experimento '{normalized_id}' não encontrado."
            )

        metadata_path = directory / METADATA_FILENAME

        if metadata_path.is_symlink() or not metadata_path.is_file():
            raise ArtifactNotFoundError(
                f"Metadados do experimento '{normalized_id}' não encontrados."
            )

        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

        except (OSError, json.JSONDecodeError) as exc:
            raise ArtifactIntegrityError(
                f"Não foi possível ler os metadados do experimento '{normalized_id}'."
            ) from exc

        metadata = ArtifactMetadata.from_dict(data)

        if metadata.experiment_id != normalized_id:
            raise ArtifactIntegrityError(
                "O identificador dos metadados não corresponde "
                "ao diretório do experimento."
            )

        return metadata

    def _verify_directory(
        self,
        directory: Path,
        metadata: ArtifactMetadata,
    ) -> None:
        """Verifica tamanho e SHA-256 em um diretório específico."""

        artifact_path = directory / metadata.artifact_filename

        if artifact_path.is_symlink() or not artifact_path.is_file():
            raise ArtifactIntegrityError(
                "O arquivo do modelo não existe ou não é um arquivo regular."
            )

        try:
            actual_size = artifact_path.stat().st_size

            if actual_size != metadata.artifact_size_bytes:
                raise ArtifactIntegrityError(
                    "O tamanho do artefato não corresponde aos metadados."
                )

            actual_hash = _calculate_file_sha256(artifact_path)

        except ArtifactIntegrityError:
            raise

        except OSError as exc:
            raise ArtifactError(
                "Não foi possível verificar o arquivo do modelo."
            ) from exc

        if actual_hash != metadata.artifact_sha256:
            raise ArtifactIntegrityError(
                "O SHA-256 do artefato não corresponde aos metadados."
            )

    def _validate_rollback_directory_contents(
        self,
        directory: Path,
    ) -> None:
        """Evita remover arquivos ou diretórios inesperados durante rollback."""

        expected_names = {
            ARTIFACT_FILENAME,
            METADATA_FILENAME,
        }

        try:
            entries = tuple(directory.iterdir())

        except OSError as exc:
            raise ArtifactError(
                "Não foi possível inspecionar o diretório do artefato."
            ) from exc

        observed_names = {entry.name for entry in entries}

        if observed_names != expected_names:
            raise ArtifactIntegrityError(
                "O diretório do artefato contém arquivos inesperados "
                "ou possui arquivos obrigatórios ausentes."
            )

        for entry in entries:
            if entry.is_symlink() or not entry.is_file():
                raise ArtifactIntegrityError(
                    "O diretório do artefato contém entradas que não "
                    "são arquivos regulares."
                )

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

        if isinstance(feature_names, (str, bytes, Mapping)):
            raise TypeError("'feature_names' deve ser uma sequência de textos.")

        try:
            normalized_features = tuple(feature_names)
        except TypeError as exc:
            raise TypeError(
                "'feature_names' deve ser uma sequência de textos."
            ) from exc

        normalized_hyperparameters = {} if hyperparameters is None else hyperparameters

        if not isinstance(normalized_hyperparameters, Mapping):
            raise TypeError("'hyperparameters' deve ser um mapeamento.")

        normalized_random_seed = _validate_random_seed(random_seed)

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

        normalized_features = tuple(
            _required_text(name, "feature_name") for name in normalized_features
        )

        if len(normalized_features) != len(set(normalized_features)):
            raise ValueError("'feature_names' não pode possuir duplicatas.")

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
                random_seed=normalized_random_seed,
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

    def rollback_model(
        self,
        metadata: ArtifactMetadata,
    ) -> None:
        """Despublica e remove um artefato criado por uma execução.

        A operação exige os metadados devolvidos por save_model().

        Antes de remover o diretório:
        - Confirma o tipo do contrato recebido.
        - Verifica a identidade completa dos metadados.
        - Verifica o tamanho e o SHA-256 do modelo.
        - Rejeita entradas inesperadas no diretório.
        - Renomeia o diretório para uma área temporária dentro da raiz.
        - Repete as verificações após a renomeação.

        A renomeação retira atomicamente o diretório do caminho público
        do experimento antes da limpeza física.

        Se a verificação posterior à renomeação falhar, a operação tenta
        restaurar o diretório original. Se houver conflito durante a
        restauração, preserva o diretório em quarentena para inspeção.

        Args:
            metadata: Metadados exatos retornados por save_model().

        Raises:
            TypeError: Se metadata não for ArtifactMetadata.
            ArtifactNotFoundError: Se o artefato não existir.
            ArtifactIntegrityError: Se identidade ou integridade divergirem.
            ArtifactError: Se não for possível despublicar ou limpar
                o diretório com segurança.
        """

        if not isinstance(metadata, ArtifactMetadata):
            raise TypeError("'metadata' deve ser ArtifactMetadata.")

        normalized_id = _validate_experiment_id(metadata.experiment_id)

        # Primeira verificação: o artefato público precisa corresponder
        # integralmente aos metadados recebidos.
        current_metadata = self.verify(normalized_id)

        if current_metadata.to_dict() != metadata.to_dict():
            raise ArtifactIntegrityError(
                "Os metadados fornecidos não correspondem ao artefato publicado."
            )

        target_directory = self._experiment_directory(normalized_id)

        self._validate_rollback_directory_contents(target_directory)

        # A quarentena permanece na mesma raiz, garantindo que a
        # renomeação ocorra dentro do mesmo sistema de arquivos.
        quarantine_directory = (
            self._root / f".{normalized_id}.rollback-{uuid.uuid4().hex}"
        )

        try:
            os.rename(
                target_directory,
                quarantine_directory,
            )

        except FileNotFoundError as exc:
            raise ArtifactNotFoundError(
                f"O artefato do experimento '{normalized_id}' não está mais disponível."
            ) from exc

        except OSError as exc:
            raise ArtifactError(
                f"Não foi possível despublicar o artefato '{normalized_id}'."
            ) from exc

        # Após a renomeação, o conteúdo movido é verificado novamente.
        # Isso evita remover uma publicação que tenha sido substituída
        # ou alterada entre a primeira verificação e a retirada do diretório.
        try:
            moved_metadata = self._load_metadata_from_directory(
                quarantine_directory,
                normalized_id,
            )

            if moved_metadata.to_dict() != metadata.to_dict():
                raise ArtifactIntegrityError(
                    "Os metadados do diretório movido não correspondem "
                    "ao artefato solicitado para rollback."
                )

            self._validate_rollback_directory_contents(quarantine_directory)

            self._verify_directory(
                quarantine_directory,
                moved_metadata,
            )

        except Exception as verification_error:
            if quarantine_directory.exists():
                if target_directory.exists() or target_directory.is_symlink():
                    raise ArtifactError(
                        "A verificação do artefato movido falhou e o caminho "
                        "original já foi ocupado. O diretório foi preservado "
                        f"em quarentena: {quarantine_directory}."
                    ) from verification_error

                try:
                    os.rename(
                        quarantine_directory,
                        target_directory,
                    )

                except OSError as restore_error:
                    raise ArtifactError(
                        "A verificação do artefato movido falhou e não foi "
                        "possível restaurar o diretório original. O conteúdo "
                        f"foi preservado em: {quarantine_directory}."
                    ) from restore_error

            raise

        # O diretório já não está publicado pelo identificador do experimento.
        # A limpeza física ocorre somente após as verificações anteriores.
        try:
            shutil.rmtree(quarantine_directory)

        except OSError as exc:
            raise ArtifactError(
                "O artefato foi despublicado, mas não foi possível concluir "
                f"a limpeza do diretório temporário: {quarantine_directory}."
            ) from exc

    def load_metadata(
        self,
        experiment_id: str,
    ) -> ArtifactMetadata:
        """Carrega e valida os metadados de um experimento."""

        normalized_id = _validate_experiment_id(experiment_id)
        directory = self._experiment_directory(normalized_id)

        return self._load_metadata_from_directory(
            directory,
            normalized_id,
        )

    def verify(
        self,
        experiment_id: str,
    ) -> ArtifactMetadata:
        """Verifica existência, tamanho e SHA-256 de um artefato."""

        metadata = self.load_metadata(experiment_id)

        directory = self._experiment_directory(experiment_id)

        self._verify_directory(
            directory,
            metadata,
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
