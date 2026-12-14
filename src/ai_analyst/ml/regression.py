"""Catálogo e construção de modelos de regressão para experimentos de ML.

Modelos principais:
- LinearRegression e Ridge: referências interpretáveis.
- GammaRegressor: regressão para alvos estritamente positivos.
- RandomForestRegressor: ensemble baseado em árvores.
- HistGradientBoostingRegressor: boosting eficiente por histogramas.
- CatBoostRegressor, LGBMRegressor e XGBRegressor: boosters avançados.

Modelos experimentais:
- DecisionTreeRegressor.
- KNeighborsRegressor.
- SVR.
- GradientBoostingRegressor tradicional.

Este módulo somente constrói estimadores.
Treinamento, pré-processamento, validação e avaliação pertencem
aos componentes responsáveis por experimentos.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import GammaRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------------------
# Catálogo de modelos
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RegressionModelSpec:
    """Metadados de um modelo disponível para experimentos de regressão."""

    name: str
    family: str
    priority: str
    dependency: str
    description: str
    notes: str = ""


REGRESSION_MODEL_CATALOG: tuple[RegressionModelSpec, ...] = (
    RegressionModelSpec(
        name="linear_regression",
        family="linear",
        priority="baseline",
        dependency="scikit-learn",
        description="Regressão linear por mínimos quadrados ordinários.",
        notes="Referência interpretável para relações aproximadamente lineares.",
    ),
    RegressionModelSpec(
        name="ridge",
        family="linear_regularized",
        priority="baseline",
        dependency="scikit-learn",
        description="Regressão linear com regularização L2.",
        notes="Ajuda a controlar coeficientes em presença de multicolinearidade.",
    ),
    RegressionModelSpec(
        name="gamma_regressor",
        family="generalized_linear_model",
        priority="core",
        dependency="scikit-learn",
        description="Modelo Gamma com função de ligação log.",
        notes="Requer variável-alvo estritamente positiva.",
    ),
    RegressionModelSpec(
        name="random_forest",
        family="bagging",
        priority="core",
        dependency="scikit-learn",
        description="Ensemble de árvores com agregação por média.",
    ),
    RegressionModelSpec(
        name="hist_gradient_boosting",
        family="gradient_boosting",
        priority="core",
        dependency="scikit-learn",
        description="Gradient Boosting baseado em histogramas.",
        notes="Indicado para conjuntos tabulares maiores.",
    ),
    RegressionModelSpec(
        name="hist_gradient_boosting_gamma",
        family="gradient_boosting",
        priority="core",
        dependency="scikit-learn",
        description="HistGradientBoosting com perda Gamma.",
        notes="Requer variável-alvo estritamente positiva.",
    ),
    RegressionModelSpec(
        name="hist_gradient_boosting_quantile",
        family="gradient_boosting",
        priority="advanced",
        dependency="scikit-learn",
        description="HistGradientBoosting com perda quantílica.",
        notes="Permite investigar previsões de quantis, por exemplo P90.",
    ),
    RegressionModelSpec(
        name="catboost",
        family="gradient_boosting",
        priority="advanced",
        dependency="catboost",
        description="Gradient Boosting com suporte nativo a categorias.",
        notes="Pode receber cat_features durante fit().",
    ),
    RegressionModelSpec(
        name="lightgbm",
        family="gradient_boosting",
        priority="advanced",
        dependency="lightgbm",
        description="Gradient Boosting eficiente baseado em histogramas.",
        notes="Variáveis categóricas devem ser preparadas com dtype category.",
    ),
    RegressionModelSpec(
        name="xgboost",
        family="gradient_boosting",
        priority="advanced",
        dependency="xgboost",
        description="Gradient Boosting com método de árvore hist.",
        notes="Pode utilizar variáveis categóricas com enable_categorical.",
    ),
    RegressionModelSpec(
        name="decision_tree",
        family="decision_tree",
        priority="experimental",
        dependency="scikit-learn",
        description="Árvore de decisão para regressão.",
        notes="Útil como referência simples e para interpretar divisões.",
    ),
    RegressionModelSpec(
        name="knn",
        family="instance_based",
        priority="experimental",
        dependency="scikit-learn",
        description="Regressão por k vizinhos mais próximos.",
        notes="Inclui padronização das variáveis de entrada.",
    ),
    RegressionModelSpec(
        name="svr",
        family="support_vector_machine",
        priority="experimental",
        dependency="scikit-learn",
        description="Support Vector Regression com kernel RBF.",
        notes="Pode ter custo elevado em conjuntos grandes.",
    ),
    RegressionModelSpec(
        name="gradient_boosting",
        family="gradient_boosting",
        priority="experimental",
        dependency="scikit-learn",
        description="Gradient Boosting tradicional para regressão.",
        notes="Mantido para comparação com a versão baseada em histogramas.",
    ),
)


DEFAULT_REGRESSION_MODELS: tuple[str, ...] = (
    "linear_regression",
    "ridge",
    "gamma_regressor",
    "random_forest",
    "hist_gradient_boosting",
    "hist_gradient_boosting_gamma",
)

ADVANCED_REGRESSION_MODELS: tuple[str, ...] = (
    "catboost",
    "lightgbm",
    "xgboost",
)

EXPERIMENTAL_REGRESSION_MODELS: tuple[str, ...] = (
    "decision_tree",
    "knn",
    "svr",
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
) -> dict[str, Any]:
    """Valida os parâmetros comuns da fábrica de modelos."""

    if not isinstance(name, str) or not name.strip():
        raise ValueError("'name' deve ser um texto não vazio.")

    if random_state is not None:
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise TypeError("'random_state' deve ser um inteiro ou None.")

        if not 0 <= random_state < 2**32:
            raise ValueError(
                "'random_state' deve estar entre 0 e 4294967295 ou ser None."
            )

    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int):
        raise TypeError("'n_jobs' deve ser um inteiro.")

    if n_jobs == 0:
        raise ValueError("'n_jobs' não pode ser zero.")

    if model_params is None:
        return {}

    if not isinstance(model_params, Mapping):
        raise TypeError("'model_params' deve ser um mapeamento.")

    if any(not isinstance(key, str) or not key.strip() for key in model_params):
        raise ValueError("As chaves de 'model_params' devem ser textos não vazios.")

    return dict(model_params)


def _merge_params(
    defaults: dict[str, Any],
    overrides: dict[str, Any],
) -> dict[str, Any]:
    """Combina parâmetros padrão com configurações explícitas."""

    return defaults | overrides


# ---------------------------------------------------------------------------
# Fábrica individual
# ---------------------------------------------------------------------------


def create_regression_model(
    name: str,
    *,
    random_state: int | None = 42,
    n_jobs: int = -1,
    model_params: Mapping[str, Any] | None = None,
) -> Any:
    """Cria um estimador de regressão pelo nome registrado no catálogo.

    Args:
        name: Identificador do modelo.
        random_state: Semente para algoritmos estocásticos.
        n_jobs: Quantidade de processos ou threads. -1 utiliza os
            recursos disponíveis conforme o estimador.
        model_params: Parâmetros específicos que sobrescrevem os padrões.

    Returns:
        Estimador compatível com a interface fit()/predict() do scikit-learn.

    Raises:
        ValueError: Se o nome do modelo não existir ou algum parâmetro
            comum for inválido.
        ImportError: Se um modelo avançado depender de uma biblioteca
            opcional que ainda não esteja instalada.
    """

    params = _validate_factory_arguments(
        name,
        random_state,
        n_jobs,
        model_params,
    )

    if name == "linear_regression":
        from sklearn.linear_model import LinearRegression

        return LinearRegression(**params)

    if name == "ridge":
        defaults = {
            "alpha": 1.0,
            "solver": "auto",
        }

        return Ridge(**_merge_params(defaults, params))

    if name == "gamma_regressor":
        defaults = {
            "alpha": 1.0,
            "max_iter": 1000,
            "tol": 1e-7,
        }

        return GammaRegressor(**_merge_params(defaults, params))

    if name == "random_forest":
        defaults = {
            "n_estimators": 300,
            "min_samples_leaf": 2,
            "max_features": 1.0,
            "n_jobs": n_jobs,
            "random_state": random_state,
        }

        return RandomForestRegressor(**_merge_params(defaults, params))

    if name in {
        "hist_gradient_boosting",
        "hist_gradient_boosting_gamma",
        "hist_gradient_boosting_quantile",
    }:
        loss = {
            "hist_gradient_boosting": "squared_error",
            "hist_gradient_boosting_gamma": "gamma",
            "hist_gradient_boosting_quantile": "quantile",
        }[name]

        defaults = {
            "loss": loss,
            "learning_rate": 0.05,
            "max_iter": 300,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            # Evita uma validação interna aleatória incompatível com
            # a estratégia de avaliação temporal do subsistema.
            "early_stopping": False,
            "random_state": random_state,
        }

        if name == "hist_gradient_boosting_quantile":
            defaults["quantile"] = 0.90

        return HistGradientBoostingRegressor(**_merge_params(defaults, params))

    if name == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError(
                "O modelo CatBoost requer a dependência opcional "
                "'catboost'. Instale-a antes de utilizá-lo."
            ) from exc

        defaults = {
            "iterations": 500,
            "depth": 8,
            "learning_rate": 0.05,
            "loss_function": "RMSE",
            "random_seed": random_state,
            "thread_count": n_jobs,
            "verbose": False,
            "allow_writing_files": False,
        }

        return CatBoostRegressor(**_merge_params(defaults, params))

    if name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError(
                "O modelo LightGBM requer a dependência opcional "
                "'lightgbm'. Instale-a antes de utilizá-lo."
            ) from exc

        defaults = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "random_state": random_state,
            "n_jobs": n_jobs,
            "verbosity": -1,
        }

        return LGBMRegressor(**_merge_params(defaults, params))

    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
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
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": random_state,
            "n_jobs": n_jobs,
        }

        return XGBRegressor(**_merge_params(defaults, params))

    if name == "decision_tree":
        defaults = {
            "max_depth": 12,
            "min_samples_leaf": 10,
            "random_state": random_state,
        }

        return DecisionTreeRegressor(**_merge_params(defaults, params))

    if name == "knn":
        defaults = {
            "n_neighbors": 15,
            "weights": "distance",
            "n_jobs": n_jobs,
        }

        estimator = KNeighborsRegressor(**_merge_params(defaults, params))

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("estimator", estimator),
            ]
        )

    if name == "svr":
        defaults = {
            "kernel": "rbf",
            "C": 10.0,
            "epsilon": 0.1,
        }

        estimator = SVR(**_merge_params(defaults, params))

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("estimator", estimator),
            ]
        )

    if name == "gradient_boosting":
        defaults = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 3,
            "min_samples_leaf": 5,
            "loss": "squared_error",
            "random_state": random_state,
        }

        return GradientBoostingRegressor(**_merge_params(defaults, params))

    available_names = tuple(
        specification.name for specification in REGRESSION_MODEL_CATALOG
    )

    raise ValueError(
        f"Modelo de regressão desconhecido: '{name}'. "
        f"Modelos disponíveis: {', '.join(available_names)}."
    )


# ---------------------------------------------------------------------------
# Construção de conjuntos de modelos
# ---------------------------------------------------------------------------


def create_regression_model_suite(
    *,
    random_state: int | None = 42,
    n_jobs: int = -1,
    include_advanced: bool = False,
    include_experimental: bool = False,
) -> dict[str, Any]:
    """Cria um conjunto de modelos de regressão para comparação.

    Por padrão, retorna os modelos principais que dependem apenas
    do scikit-learn.

    Os modelos CatBoost, LightGBM e XGBoost são adicionados quando
    include_advanced=True. Eles dependem de bibliotecas opcionais.

    KNN, SVR, Decision Tree e Gradient Boosting tradicional são
    adicionados quando include_experimental=True.

    Args:
        random_state: Semente utilizada pelos modelos estocásticos.
        n_jobs: Quantidade de processos ou threads.
        include_advanced: Adiciona os boosters que dependem de pacotes opcionais.
        include_experimental: Adiciona os modelos experimentais.

    Returns:
        Dicionário com o nome de cada modelo e seu estimador independente.

    Raises:
        TypeError: Se algum indicador de inclusão não for booleano.
        ValueError: Se os parâmetros comuns da fábrica forem inválidos.
        ImportError: Se um booster avançado depender de pacote não instalado.
    """

    if not isinstance(include_advanced, bool):
        raise TypeError("'include_advanced' deve ser booleano.")

    if not isinstance(include_experimental, bool):
        raise TypeError("'include_experimental' deve ser booleano.")

    model_names = list(DEFAULT_REGRESSION_MODELS)

    if include_advanced:
        model_names.extend(ADVANCED_REGRESSION_MODELS)

    if include_experimental:
        model_names.extend(EXPERIMENTAL_REGRESSION_MODELS)

    return {
        name: create_regression_model(
            name,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        for name in model_names
    }


# ---------------------------------------------------------------------------
# Consulta ao catálogo
# ---------------------------------------------------------------------------


def get_regression_model_catalog(
    priority: str | None = None,
) -> tuple[RegressionModelSpec, ...]:
    """Retorna o catálogo completo ou filtra por prioridade.

    Prioridades disponíveis:
    - baseline
    - core
    - advanced
    - experimental
    """

    if priority is None:
        return REGRESSION_MODEL_CATALOG

    if not isinstance(priority, str) or not priority.strip():
        raise ValueError("'priority' deve ser um texto não vazio ou None.")

    valid_priorities = {
        specification.priority for specification in REGRESSION_MODEL_CATALOG
    }

    if priority not in valid_priorities:
        raise ValueError(
            f"Prioridade inválida: '{priority}'. "
            f"Valores disponíveis: {', '.join(sorted(valid_priorities))}."
        )

    return tuple(
        specification
        for specification in REGRESSION_MODEL_CATALOG
        if specification.priority == priority
    )


__all__ = [
    "ADVANCED_REGRESSION_MODELS",
    "DEFAULT_REGRESSION_MODELS",
    "EXPERIMENTAL_REGRESSION_MODELS",
    "REGRESSION_MODEL_CATALOG",
    "RegressionModelSpec",
    "create_regression_model",
    "create_regression_model_suite",
    "get_regression_model_catalog",
]
