"""Catálogo e construção de modelos de classificação para experimentos de ML.

Modelos de referência:
- DummyClassifier: baseline da classe majoritária.
- LogisticRegression: referência linear interpretável.

Modelos core:
- RandomForestClassifier: ensemble baseado em árvores.
- HistGradientBoostingClassifier: boosting eficiente por histogramas.

Modelos avançados:
- CatBoostClassifier.
- LGBMClassifier.
- XGBClassifier.

Modelos experimentais:
- DecisionTreeClassifier.
- KNeighborsClassifier.
- SVC.
- GradientBoostingClassifier tradicional.

Este módulo somente constrói estimadores.
Treinamento, pré-processamento, validação, calibração e avaliação
pertencem aos componentes responsáveis por experimentos.

Os estimadores não recebem automaticamente pesos de classe.
Quando aplicável, class_weight pode ser configurado em model_params.
Estimadores que oferecem suporte podem receber sample_weight durante fit().
Essa compatibilidade deve ser verificada individualmente.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Catálogo de modelos
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ClassificationModelSpec:
    """Metadados de um modelo disponível para experimentos de classificação."""

    name: str
    family: str
    priority: str
    dependency: str
    description: str
    notes: str = ""


CLASSIFICATION_MODEL_CATALOG: tuple[ClassificationModelSpec, ...] = (
    ClassificationModelSpec(
        name="dummy_classifier",
        family="baseline",
        priority="baseline",
        dependency="scikit-learn",
        description="Classificador de referência baseado na estratégia mais frequente.",
        notes=(
            "Referência mínima para verificar se os modelos aprendem "
            "algo além da classe majoritária."
        ),
    ),
    ClassificationModelSpec(
        name="logistic_regression",
        family="linear",
        priority="baseline",
        dependency="scikit-learn",
        description="Classificação linear por regressão logística.",
        notes=(
            "Modelo interpretável com probabilidades. Suporta class_weight='balanced'."
        ),
    ),
    ClassificationModelSpec(
        name="random_forest",
        family="bagging",
        priority="core",
        dependency="scikit-learn",
        description="Ensemble de árvores com agregação por votação.",
        notes=(
            "Suporta class_weight='balanced' e 'balanced_subsample'. "
            "Oferece probabilidades por árvore."
        ),
    ),
    ClassificationModelSpec(
        name="hist_gradient_boosting",
        family="gradient_boosting",
        priority="core",
        dependency="scikit-learn",
        description="Gradient Boosting baseado em histogramas.",
        notes=(
            "Indicado para conjuntos tabulares maiores. "
            "O early stopping interno é desabilitado para preservar "
            "a estratégia de validação temporal externa."
        ),
    ),
    ClassificationModelSpec(
        name="catboost",
        family="gradient_boosting",
        priority="advanced",
        dependency="catboost",
        description="Gradient Boosting com suporte nativo a variáveis categóricas.",
        notes=(
            "Aceita cat_features durante fit(). "
            "Suporta auto_class_weights para classes desbalanceadas."
        ),
    ),
    ClassificationModelSpec(
        name="lightgbm",
        family="gradient_boosting",
        priority="advanced",
        dependency="lightgbm",
        description="Gradient Boosting eficiente baseado em histogramas.",
        notes=(
            "Suporta variáveis categóricas preparadas como category "
            "e class_weight='balanced'."
        ),
    ),
    ClassificationModelSpec(
        name="xgboost",
        family="gradient_boosting",
        priority="advanced",
        dependency="xgboost",
        description="Gradient Boosting com árvores e regularização.",
        notes=(
            "Utiliza objetivo binary:logistic e pode receber "
            "scale_pos_weight calculado exclusivamente no treino."
        ),
    ),
    ClassificationModelSpec(
        name="decision_tree",
        family="decision_tree",
        priority="experimental",
        dependency="scikit-learn",
        description="Árvore de decisão para classificação.",
        notes=(
            "Referência interpretável para investigar divisões. "
            "Suporta class_weight='balanced'."
        ),
    ),
    ClassificationModelSpec(
        name="knn",
        family="instance_based",
        priority="experimental",
        dependency="scikit-learn",
        description="Classificação por k vizinhos mais próximos.",
        notes=(
            "Inclui padronização compatível com matrizes densas e esparsas. "
            "Pode apresentar custo elevado de predição."
        ),
    ),
    ClassificationModelSpec(
        name="svc",
        family="support_vector_machine",
        priority="experimental",
        dependency="scikit-learn",
        description="Support Vector Classifier com kernel RBF.",
        notes=(
            "Inclui padronização e utiliza decision_function. "
            "A calibração interna de probabilidades não é utilizada. "
            "A calibração externa deverá respeitar a validação temporal."
        ),
    ),
    ClassificationModelSpec(
        name="gradient_boosting",
        family="gradient_boosting",
        priority="experimental",
        dependency="scikit-learn",
        description="Gradient Boosting tradicional para classificação.",
        notes=("Mantido para comparação com a versão baseada em histogramas."),
    ),
)


# A primeira comparação utiliza somente as referências necessárias.
DEFAULT_CLASSIFICATION_MODELS: tuple[str, ...] = (
    "dummy_classifier",
    "logistic_regression",
)

# Modelos adicionais que exigem justificativa experimental antes da inclusão.
CORE_CLASSIFICATION_MODELS: tuple[str, ...] = (
    "random_forest",
    "hist_gradient_boosting",
)

ADVANCED_CLASSIFICATION_MODELS: tuple[str, ...] = (
    "catboost",
    "lightgbm",
    "xgboost",
)

EXPERIMENTAL_CLASSIFICATION_MODELS: tuple[str, ...] = (
    "decision_tree",
    "knn",
    "svc",
    "gradient_boosting",
)


# ---------------------------------------------------------------------------
# Validação dos parâmetros
# ---------------------------------------------------------------------------


def _validate_factory_arguments(
    name: str,
    random_state: int | None,
    n_jobs: int,
    model_params: Mapping[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    """Valida os parâmetros comuns da fábrica de modelos."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("'name' deve ser um texto não vazio.")

    normalized_name = name.strip()

    if random_state is not None:
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise ValueError("'random_state' deve ser um inteiro ou None.")

        if not 0 <= random_state < 2**32:
            raise ValueError(
                "'random_state' deve estar entre 0 e 4294967295 ou ser None."
            )

    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
        raise TypeError("'n_jobs' deve ser um inteiro.")

    if n_jobs == 0:
        raise ValueError("'n_jobs' não pode ser zero.")

    if model_params is None:
        return normalized_name, {}

    if not isinstance(model_params, Mapping):
        raise TypeError("'model_params' deve ser um mapeamento.")

    if any(not isinstance(key, str) or not key.strip() for key in model_params):
        raise ValueError("As chaves de 'model_params' devem ser textos não vazios.")

    return normalized_name, dict(model_params)


def _merge_params(
    defaults: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Combina parâmetros padrão com configurações explícitas."""

    return defaults | overrides


# ---------------------------------------------------------------------------
# Fábrica individual
# ---------------------------------------------------------------------------


def create_classification_model(
    name: str,
    *,
    random_state: int | None = 42,
    n_jobs: int = -1,
    model_params: Mapping[str, Any] | None = None,
) -> Any:
    """Cria um estimador de classificação pelo nome registrado no catálogo.

    Args:
        name: Identificador do modelo.
        random_state: Semente para algoritmos estocásticos.
        n_jobs: Quantidade de processos ou threads. -1 utiliza os
            recursos disponíveis conforme o estimador.
        model_params: Parâmetros específicos que sobrescrevem os padrões.

    Returns:
        Estimador compatível com a interface fit()/predict() do scikit-learn.

        A maioria dos modelos também oferece predict_proba(). O SVC utiliza
        decision_function por padrão, sem calibração interna de probabilidades.

    Raises:
        ValueError: Se o nome do modelo não existir ou algum parâmetro
            comum for inválido.
        ImportError: Se um modelo avançado depender de uma biblioteca
            opcional que ainda não esteja instalada.
    """

    normalized_name, params = _validate_factory_arguments(
        name,
        random_state,
        n_jobs,
        model_params,
    )

    if normalized_name == "dummy_classifier":
        defaults = {
            "strategy": "most_frequent",
        }

        return DummyClassifier(**_merge_params(defaults, params))

    if normalized_name == "logistic_regression":
        defaults = {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 2000,
            "class_weight": None,
            "random_state": random_state,
        }

        return LogisticRegression(**_merge_params(defaults, params))

    if normalized_name == "random_forest":
        defaults = {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": None,
            "n_jobs": n_jobs,
            "random_state": random_state,
        }

        return RandomForestClassifier(**_merge_params(defaults, params))

    if normalized_name == "hist_gradient_boosting":
        defaults = {
            "loss": "log_loss",
            "learning_rate": 0.05,
            "max_iter": 300,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 30,
            "l2_regularization": 1.0,
            "early_stopping": False,
            "random_state": random_state,
        }

        return HistGradientBoostingClassifier(**_merge_params(defaults, params))

    if normalized_name == "catboost":
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise ImportError(
                "O modelo CatBoost requer a dependência opcional "
                "'catboost'. Instale-a antes de utilizá-lo."
            ) from exc

        defaults = {
            "iterations": 500,
            "depth": 8,
            "learning_rate": 0.05,
            "loss_function": "Logloss",
            "random_seed": random_state,
            "thread_count": n_jobs,
            "verbose": False,
            "allow_writing_files": False,
        }

        return CatBoostClassifier(**_merge_params(defaults, params))

    if normalized_name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError(
                "O modelo LightGBM requer a dependência opcional "
                "'lightgbm'. Instale-a antes de utilizá-lo."
            ) from exc

        defaults = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "objective": "binary",
            "random_state": random_state,
            "n_jobs": n_jobs,
            "verbosity": -1,
        }

        return LGBMClassifier(**_merge_params(defaults, params))

    if normalized_name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "O modelo XGBoost requer a dependência opcional "
                "'xgboost'. Instale-a antes de utilizá-lo."
            ) from exc

        defaults = {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }

        return XGBClassifier(**_merge_params(defaults, params))

    if normalized_name == "decision_tree":
        defaults = {
            "criterion": "gini",
            "max_depth": 12,
            "min_samples_leaf": 10,
            "class_weight": None,
            "random_state": random_state,
        }

        return DecisionTreeClassifier(**_merge_params(defaults, params))

    if normalized_name == "knn":
        defaults = {
            "n_neighbors": 15,
            "weights": "distance",
            "n_jobs": n_jobs,
        }

        estimator = KNeighborsClassifier(**_merge_params(defaults, params))

        return Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("estimator", estimator),
            ]
        )

    if normalized_name == "svc":
        if "probability" in params:
            raise ValueError(
                "O parâmetro 'probability' do SVC foi descontinuado "
                "no scikit-learn 1.9. Utilize decision_function. "
                "Se precisar de probabilidades calibradas, implemente "
                "calibração externa com validação temporal."
            )

        defaults = {
            "kernel": "rbf",
            "C": 1.0,
            "class_weight": None,
            "random_state": random_state,
            "cache_size": 1000,
        }

        estimator = SVC(**_merge_params(defaults, params))

        return Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                ("estimator", estimator),
            ]
        )

    if normalized_name == "gradient_boosting":
        defaults = {
            "loss": "log_loss",
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 3,
            "min_samples_leaf": 5,
            "random_state": random_state,
        }

        return GradientBoostingClassifier(**_merge_params(defaults, params))

    available_names = tuple(
        specification.name for specification in CLASSIFICATION_MODEL_CATALOG
    )

    raise ValueError(
        f"Modelo de classificação desconhecido: '{normalized_name}'. "
        f"Modelos disponíveis: {', '.join(available_names)}."
    )


# ---------------------------------------------------------------------------
# Construção de conjuntos de modelos
# ---------------------------------------------------------------------------


def create_classification_model_suite(
    *,
    random_state: int | None = 42,
    n_jobs: int = -1,
    include_core: bool = False,
    include_advanced: bool = False,
    include_experimental: bool = False,
) -> dict[str, Any]:
    """Cria um conjunto de modelos de classificação para comparação.

    Por padrão, retorna somente as referências iniciais:
    DummyClassifier e LogisticRegression.

    Os modelos Random Forest e HistGradientBoosting são adicionados
    quando include_core=True.

    Os modelos CatBoost, LightGBM e XGBoost são adicionados quando
    include_advanced=True. Eles dependem de bibliotecas opcionais.

    Decision Tree, KNN, SVC e Gradient Boosting tradicional são
    adicionados quando include_experimental=True.

    Args:
        random_state: Semente utilizada pelos modelos estocásticos.
        n_jobs: Quantidade de processos ou threads.
        include_core: Adiciona Random Forest e HistGradientBoosting
            para comparações justificadas.
        include_advanced: Adiciona os boosters que dependem de pacotes opcionais.
        include_experimental: Adiciona os modelos experimentais.

    Returns:
        Dicionário com o nome de cada modelo e seu estimador independente.

    Raises:
        TypeError: Se algum indicador de inclusão não for booleano.
        ValueError: Se os parâmetros comuns da fábrica forem inválidos.
        ImportError: Se um booster avançado depender de pacote não instalado.

    Notes:
        Os modelos são construídos sem ponderação automática de classes.
        Para comparar uma configuração balanceada, utilize model_params
        na fábrica individual ou sample_weight durante fit(), quando
        houver suporte no estimador.
    """

    if not isinstance(include_core, bool):
        raise TypeError("'include_core' deve ser booleano.")

    if not isinstance(include_advanced, bool):
        raise TypeError("'include_advanced' deve ser booleano.")

    if not isinstance(include_experimental, bool):
        raise TypeError("'include_experimental' deve ser booleano.")

    model_names = list(DEFAULT_CLASSIFICATION_MODELS)

    if include_core:
        model_names.extend(CORE_CLASSIFICATION_MODELS)

    if include_advanced:
        model_names.extend(ADVANCED_CLASSIFICATION_MODELS)

    if include_experimental:
        model_names.extend(EXPERIMENTAL_CLASSIFICATION_MODELS)

    return {
        name: create_classification_model(
            name,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        for name in model_names
    }


# ---------------------------------------------------------------------------
# Consulta ao catálogo
# ---------------------------------------------------------------------------


def get_classification_model_catalog(
    priority: str | None = None,
) -> tuple[ClassificationModelSpec, ...]:
    """Retorna o catálogo completo ou filtra por prioridade.

    Prioridades disponíveis:
    - baseline
    - core
    - advanced
    - experimental
    """

    if priority is None:
        return CLASSIFICATION_MODEL_CATALOG

    if not isinstance(priority, str) or not priority.strip():
        raise ValueError("'priority' deve ser um texto não vazio ou None.")

    normalized_priority = priority.strip()

    valid_priorities = {
        specification.priority for specification in CLASSIFICATION_MODEL_CATALOG
    }

    if normalized_priority not in valid_priorities:
        raise ValueError(
            f"Prioridade inválida: '{normalized_priority}'. "
            f"Valores disponíveis: {', '.join(sorted(valid_priorities))}."
        )

    return tuple(
        specification
        for specification in CLASSIFICATION_MODEL_CATALOG
        if specification.priority == normalized_priority
    )


__all__ = [
    "ADVANCED_CLASSIFICATION_MODELS",
    "CLASSIFICATION_MODEL_CATALOG",
    "CORE_CLASSIFICATION_MODELS",
    "DEFAULT_CLASSIFICATION_MODELS",
    "EXPERIMENTAL_CLASSIFICATION_MODELS",
    "ClassificationModelSpec",
    "create_classification_model",
    "create_classification_model_suite",
    "get_classification_model_catalog",
]
