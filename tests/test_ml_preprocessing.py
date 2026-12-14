"""Testes do pré-processamento de atributos para experimentos de ML."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ai_analyst.ml.preprocessing import (
    create_preprocessor,
    infer_feature_columns,
)


@pytest.fixture
def mixed_dataframe():
    """DataFrame reproduzível com features numéricas e categóricas."""

    return pd.DataFrame(
        {
            "items_total": [45.0, 80.0, np.nan, 32.0, 60.0],
            "is_weekend": [True, False, True, False, True],
            "city": ["Sao Paulo", "Recife", None, "Curitiba", "Sao Paulo"],
            "payment_method": [
                "pix",
                "credit_card",
                "pix",
                None,
                "debit_card",
            ],
        }
    )


def _configured_transformers(
    preprocessor: ColumnTransformer,
) -> dict[str, object]:
    """Retorna os transformadores configurados antes de fit()."""

    return {name: transformer for name, transformer, _ in preprocessor.transformers}


# ---------------------------------------------------------------------------
# Inferência dos tipos de features
# ---------------------------------------------------------------------------


def test_infer_feature_columns_identifies_numeric_and_categorical(
    mixed_dataframe,
):
    numeric, categorical = infer_feature_columns(mixed_dataframe)

    assert numeric == ("items_total", "is_weekend")
    assert categorical == ("city", "payment_method")


def test_infer_feature_columns_recognizes_boolean_as_numeric():
    dataframe = pd.DataFrame(
        {
            "is_raining": [True, False, True],
            "is_weekend": [False, True, False],
        }
    )

    numeric, categorical = infer_feature_columns(dataframe)

    assert numeric == ("is_raining", "is_weekend")
    assert categorical == ()


def test_infer_feature_columns_recognizes_integer_and_float():
    dataframe = pd.DataFrame(
        {
            "order_hour": [10, 12, 20],
            "items_total": [45.5, 80.0, 32.2],
        }
    )

    numeric, categorical = infer_feature_columns(dataframe)

    assert numeric == ("order_hour", "items_total")
    assert categorical == ()


def test_infer_feature_columns_recognizes_object_strings():
    dataframe = pd.DataFrame(
        {
            "city": ["Sao Paulo", "Recife"],
            "payment_method": ["pix", "cash"],
        }
    )

    numeric, categorical = infer_feature_columns(dataframe)

    assert numeric == ()
    assert categorical == ("city", "payment_method")


def test_infer_feature_columns_recognizes_pandas_string_dtype():
    dataframe = pd.DataFrame(
        {
            "city": pd.Series(
                ["Sao Paulo", "Recife", "Curitiba"],
                dtype="string",
            )
        }
    )

    numeric, categorical = infer_feature_columns(dataframe)

    assert numeric == ()
    assert categorical == ("city",)


def test_infer_feature_columns_recognizes_categorical_dtype():
    dataframe = pd.DataFrame(
        {
            "city": pd.Series(
                ["Sao Paulo", "Recife", "Curitiba"],
                dtype="category",
            )
        }
    )

    numeric, categorical = infer_feature_columns(dataframe)

    assert numeric == ()
    assert categorical == ("city",)


def test_infer_feature_columns_preserves_original_column_order():
    dataframe = pd.DataFrame(
        {
            "city": ["Recife", "Curitiba"],
            "items_total": [45.0, 32.0],
            "payment_method": ["pix", "cash"],
            "distance_km": [4.5, 8.0],
        }
    )

    numeric, categorical = infer_feature_columns(dataframe)

    assert numeric == ("items_total", "distance_km")
    assert categorical == ("city", "payment_method")


# ---------------------------------------------------------------------------
# Validação dos DataFrames
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "invalid_dataframe",
    [
        None,
        [],
        "invalid",
    ],
)
def test_infer_feature_columns_rejects_non_dataframe(invalid_dataframe):
    with pytest.raises(TypeError, match="pandas.DataFrame"):
        infer_feature_columns(invalid_dataframe)


def test_infer_feature_columns_rejects_empty_dataframe():
    dataframe = pd.DataFrame()

    with pytest.raises(ValueError, match="vazio"):
        infer_feature_columns(dataframe)


def test_infer_feature_columns_rejects_dataframe_without_columns():
    dataframe = pd.DataFrame(index=range(3))

    with pytest.raises(ValueError, match="vazio"):
        infer_feature_columns(dataframe)


def test_infer_feature_columns_rejects_dataframe_without_rows():
    dataframe = pd.DataFrame(
        {
            "items_total": pd.Series(dtype=float),
        }
    )

    with pytest.raises(ValueError, match="vazio"):
        infer_feature_columns(dataframe)


def test_infer_feature_columns_rejects_duplicate_columns():
    dataframe = pd.DataFrame(
        [[10.0, 20.0]],
        columns=["items_total", "items_total"],
    )

    with pytest.raises(ValueError, match="duplicados"):
        infer_feature_columns(dataframe)


def test_infer_feature_columns_rejects_non_string_column_names():
    dataframe = pd.DataFrame(
        {
            123: [10.0, 20.0],
        }
    )

    with pytest.raises(ValueError, match="nomes de colunas"):
        infer_feature_columns(dataframe)


def test_infer_feature_columns_rejects_empty_column_names():
    dataframe = pd.DataFrame(
        {
            "": [10.0, 20.0],
        }
    )

    with pytest.raises(ValueError, match="nomes de colunas"):
        infer_feature_columns(dataframe)


def test_infer_feature_columns_rejects_datetime_columns():
    dataframe = pd.DataFrame(
        {
            "order_ts": pd.to_datetime(["2025-01-01", "2025-01-02"]),
        }
    )

    with pytest.raises(TypeError, match="não suportados"):
        infer_feature_columns(dataframe)


def test_infer_feature_columns_rejects_complex_columns():
    dataframe = pd.DataFrame(
        {
            "complex_feature": np.array(
                [1 + 2j, 3 + 4j],
                dtype=np.complex128,
            ),
        }
    )

    with pytest.raises(TypeError, match="não suportados"):
        infer_feature_columns(dataframe)


def test_infer_feature_columns_rejects_mixed_categorical_value_types():
    dataframe = pd.DataFrame(
        {
            "category": pd.Series(
                ["A", 1, "B"],
                dtype=object,
            )
        }
    )

    with pytest.raises(TypeError, match="tipos mistos"):
        infer_feature_columns(dataframe)


@pytest.mark.parametrize("infinite_value", [np.inf, -np.inf])
def test_infer_feature_columns_rejects_infinite_numeric_values_in_object_columns(
    infinite_value,
):
    dataframe = pd.DataFrame(
        {
            "category": pd.Series(
                [1.0, infinite_value],
                dtype=object,
            )
        }
    )

    with pytest.raises(ValueError, match="infinitos"):
        infer_feature_columns(dataframe)


# ---------------------------------------------------------------------------
# Construção do pré-processador
# ---------------------------------------------------------------------------


def test_create_preprocessor_returns_column_transformer(
    mixed_dataframe,
):
    preprocessor = create_preprocessor(mixed_dataframe)

    assert isinstance(preprocessor, ColumnTransformer)


def test_create_preprocessor_creates_numeric_and_categorical_pipelines(
    mixed_dataframe,
):
    preprocessor = create_preprocessor(mixed_dataframe)
    transformers = _configured_transformers(preprocessor)

    assert set(transformers) == {
        "numeric",
        "categorical",
    }

    numeric_pipeline = transformers["numeric"]
    categorical_pipeline = transformers["categorical"]

    assert isinstance(numeric_pipeline, Pipeline)
    assert isinstance(categorical_pipeline, Pipeline)

    assert isinstance(
        numeric_pipeline.named_steps["imputer"],
        SimpleImputer,
    )

    assert isinstance(
        categorical_pipeline.named_steps["imputer"],
        SimpleImputer,
    )

    assert isinstance(
        categorical_pipeline.named_steps["encoder"],
        OneHotEncoder,
    )


def test_create_preprocessor_uses_median_for_numeric_imputation(
    mixed_dataframe,
):
    transformers = _configured_transformers(create_preprocessor(mixed_dataframe))

    numeric_imputer = transformers["numeric"].named_steps["imputer"]

    assert numeric_imputer.strategy == "median"
    assert numeric_imputer.keep_empty_features is True


def test_create_preprocessor_uses_constant_for_categorical_imputation(
    mixed_dataframe,
):
    transformers = _configured_transformers(create_preprocessor(mixed_dataframe))

    categorical_imputer = transformers["categorical"].named_steps["imputer"]

    assert categorical_imputer.strategy == "constant"
    assert categorical_imputer.fill_value == "__ML_MISSING__"


def test_create_preprocessor_configures_unknown_categories(
    mixed_dataframe,
):
    transformers = _configured_transformers(create_preprocessor(mixed_dataframe))

    encoder = transformers["categorical"].named_steps["encoder"]

    assert encoder.handle_unknown == "ignore"
    assert encoder.sparse_output is False


def test_create_preprocessor_does_not_scale_numeric_by_default(
    mixed_dataframe,
):
    transformers = _configured_transformers(create_preprocessor(mixed_dataframe))

    numeric_pipeline = transformers["numeric"]

    assert "scaler" not in numeric_pipeline.named_steps


def test_create_preprocessor_can_enable_numeric_scaling(
    mixed_dataframe,
):
    transformers = _configured_transformers(
        create_preprocessor(
            mixed_dataframe,
            scale_numeric=True,
        )
    )

    numeric_pipeline = transformers["numeric"]

    assert isinstance(
        numeric_pipeline.named_steps["scaler"],
        StandardScaler,
    )


def test_create_preprocessor_rejects_non_boolean_scale_numeric(
    mixed_dataframe,
):
    with pytest.raises(TypeError, match="scale_numeric"):
        create_preprocessor(
            mixed_dataframe,
            scale_numeric="true",
        )


# ---------------------------------------------------------------------------
# Transformação e imputação
# ---------------------------------------------------------------------------


def test_preprocessor_transforms_mixed_features_without_missing_values(
    mixed_dataframe,
):
    preprocessor = create_preprocessor(
        mixed_dataframe,
        scale_numeric=True,
    )

    transformed = preprocessor.fit_transform(mixed_dataframe)

    assert isinstance(transformed, np.ndarray)
    assert transformed.shape[0] == len(mixed_dataframe)
    assert transformed.shape[1] > len(mixed_dataframe.columns)
    assert np.isfinite(transformed).all()


def test_preprocessor_returns_dense_output(mixed_dataframe):
    preprocessor = create_preprocessor(mixed_dataframe)

    transformed = preprocessor.fit_transform(mixed_dataframe)

    assert isinstance(transformed, np.ndarray)


def test_preprocessor_preserves_expected_feature_names(
    mixed_dataframe,
):
    preprocessor = create_preprocessor(mixed_dataframe)

    preprocessor.fit(mixed_dataframe)

    feature_names = preprocessor.get_feature_names_out()

    assert "items_total" in feature_names
    assert "is_weekend" in feature_names
    assert "city_Sao Paulo" in feature_names
    assert "payment_method_pix" in feature_names


def test_preprocessor_imputes_numeric_missing_values(
    mixed_dataframe,
):
    preprocessor = create_preprocessor(mixed_dataframe)

    transformed = preprocessor.fit_transform(mixed_dataframe)

    assert np.isfinite(transformed).all()


def test_preprocessor_imputes_categorical_missing_values(
    mixed_dataframe,
):
    preprocessor = create_preprocessor(mixed_dataframe)

    preprocessor.fit(mixed_dataframe)

    feature_names = preprocessor.get_feature_names_out()

    assert "city___ML_MISSING__" in feature_names
    assert "payment_method___ML_MISSING__" in feature_names


def test_preprocessor_uses_median_learned_from_training_data():
    X_train = pd.DataFrame(
        {
            "items_total": [10.0, 20.0, 30.0, np.nan],
        }
    )

    preprocessor = create_preprocessor(X_train)

    preprocessor.fit(X_train)

    numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]

    assert numeric_imputer.statistics_[0] == pytest.approx(20.0)


def test_preprocessor_preserves_numeric_values_when_scaling_disabled():
    X_train = pd.DataFrame(
        {
            "items_total": [10.0, 20.0, np.nan, 40.0],
        }
    )

    preprocessor = create_preprocessor(X_train)

    transformed = preprocessor.fit_transform(X_train)

    expected = np.array([10.0, 20.0, 20.0, 40.0])

    assert transformed[:, 0] == pytest.approx(expected)


def test_preprocessor_standardizes_numeric_values_when_enabled():
    X_train = pd.DataFrame(
        {
            "items_total": [10.0, 20.0, 30.0, 40.0],
        }
    )

    preprocessor = create_preprocessor(
        X_train,
        scale_numeric=True,
    )

    transformed = preprocessor.fit_transform(X_train)

    assert transformed[:, 0].mean() == pytest.approx(0.0)
    assert transformed[:, 0].std() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Prevenção de vazamento de dados
# ---------------------------------------------------------------------------


def test_preprocessor_learns_numeric_statistics_only_from_training_data():
    X_train = pd.DataFrame(
        {
            "items_total": [10.0, 20.0, 30.0],
            "city": ["Sao Paulo", "Recife", "Sao Paulo"],
        }
    )

    X_future = pd.DataFrame(
        {
            "items_total": [1000.0],
            "city": ["Brasilia"],
        }
    )

    preprocessor = create_preprocessor(X_train)

    preprocessor.fit(X_train)

    numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]

    assert numeric_imputer.statistics_[0] == pytest.approx(20.0)

    transformed = preprocessor.transform(X_future)

    assert transformed.shape[0] == 1


def test_preprocessor_does_not_learn_categories_from_future_data():
    X_train = pd.DataFrame(
        {
            "city": ["Sao Paulo", "Recife", "Curitiba"],
        }
    )

    X_future = pd.DataFrame(
        {
            "city": ["Brasilia"],
        }
    )

    preprocessor = create_preprocessor(X_train)

    preprocessor.fit(X_train)

    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]

    learned_categories = encoder.categories_[0]

    assert "Brasilia" not in learned_categories

    transformed = preprocessor.transform(X_future)

    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()


def test_preprocessor_does_not_learn_scaling_statistics_from_future_data():
    X_train = pd.DataFrame(
        {
            "items_total": [10.0, 20.0, 30.0],
        }
    )

    X_future = pd.DataFrame(
        {
            "items_total": [1000.0],
        }
    )

    preprocessor = create_preprocessor(
        X_train,
        scale_numeric=True,
    )

    preprocessor.fit(X_train)

    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    scaler = numeric_pipeline.named_steps["scaler"]

    assert scaler.mean_ == pytest.approx([20.0])
    assert scaler.var_ == pytest.approx([200.0 / 3.0])

    transformed = preprocessor.transform(X_future)

    expected = (1000.0 - 20.0) / np.sqrt(200.0 / 3.0)

    assert transformed[0, 0] == pytest.approx(expected)


def test_preprocessor_ignores_unseen_categories(
    mixed_dataframe,
):
    preprocessor = create_preprocessor(mixed_dataframe)

    preprocessor.fit(mixed_dataframe)

    unseen = pd.DataFrame(
        {
            "items_total": [90.0],
            "is_weekend": [False],
            "city": ["Brasilia"],
            "payment_method": ["cryptocurrency"],
        }
    )

    transformed = preprocessor.transform(unseen)

    assert transformed.shape[0] == 1
    assert transformed.shape[1] == len(preprocessor.get_feature_names_out())
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize(
    ("train_values", "future_values"),
    [
        (["Sao Paulo", "Recife"], [1, 2]),
        ([1, 2], ["Sao Paulo", "Recife"]),
    ],
)
def test_preprocessor_rejects_categorical_type_changes_between_fit_and_transform(
    train_values,
    future_values,
):
    X_train = pd.DataFrame(
        {
            "category": pd.Series(
                train_values,
                dtype=object,
            )
        }
    )

    X_future = pd.DataFrame(
        {
            "category": pd.Series(
                future_values,
                dtype=object,
            )
        }
    )

    preprocessor = create_preprocessor(X_train)

    preprocessor.fit(X_train)

    with pytest.raises(TypeError, match="tipo"):
        preprocessor.transform(X_future)


# ---------------------------------------------------------------------------
# Consistência de categorias numéricas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("train_values", "future_value"),
    [
        ([1, 2, 1], 1.0),
        ([1.0, 2.0, 1.0], 1),
        ([-0.0, 1.0], 0),
    ],
)
def test_preprocessor_normalizes_equivalent_numeric_categories_consistently(
    train_values,
    future_value,
):
    X_train = pd.DataFrame(
        {
            "category": pd.Series(
                train_values,
                dtype=object,
            )
        }
    )

    X_future = pd.DataFrame(
        {
            "category": pd.Series(
                [future_value],
                dtype=object,
            )
        }
    )

    preprocessor = create_preprocessor(X_train)

    transformed_train = preprocessor.fit_transform(X_train)
    transformed_future = preprocessor.transform(X_future)

    np.testing.assert_allclose(
        transformed_future[0],
        transformed_train[0],
    )


# ---------------------------------------------------------------------------
# Configurações de conjuntos específicos de features
# ---------------------------------------------------------------------------


def test_preprocessor_supports_numeric_only_data():
    dataframe = pd.DataFrame(
        {
            "items_total": [10.0, 20.0, np.nan],
            "distance_km": [2.0, 5.0, 8.0],
        }
    )

    preprocessor = create_preprocessor(dataframe)

    transformed = preprocessor.fit_transform(dataframe)

    assert transformed.shape == (3, 2)
    assert np.isfinite(transformed).all()


def test_preprocessor_supports_categorical_only_data():
    dataframe = pd.DataFrame(
        {
            "city": ["Sao Paulo", "Recife", None],
            "payment_method": ["pix", "cash", "credit_card"],
        }
    )

    preprocessor = create_preprocessor(dataframe)

    transformed = preprocessor.fit_transform(dataframe)

    assert transformed.shape[0] == 3
    assert transformed.shape[1] > 2
    assert np.isfinite(transformed).all()


def test_preprocessor_preserves_all_missing_numeric_feature():
    dataframe = pd.DataFrame(
        {
            "items_total": [np.nan, np.nan, np.nan],
        }
    )

    preprocessor = create_preprocessor(dataframe)

    transformed = preprocessor.fit_transform(dataframe)

    assert transformed.shape == (3, 1)
    assert np.isfinite(transformed).all()
    assert np.all(transformed == 0.0)


def test_preprocessor_preserves_all_missing_categorical_feature():
    dataframe = pd.DataFrame(
        {
            "city": [None, None, None],
        }
    )

    preprocessor = create_preprocessor(dataframe)

    transformed = preprocessor.fit_transform(dataframe)

    assert transformed.shape == (3, 1)
    assert np.isfinite(transformed).all()
    assert np.all(transformed == 1.0)


# ---------------------------------------------------------------------------
# Valores ausentes que aparecem somente na inferência
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_value",
    [
        None,
        np.nan,
        pd.NA,
    ],
)
def test_preprocessor_represents_missing_categories_not_seen_during_fit(
    missing_value,
):
    X_train = pd.DataFrame(
        {
            "city": pd.Series(
                ["Sao Paulo", "Recife", "Curitiba"],
                dtype=object,
            )
        }
    )

    X_future = pd.DataFrame(
        {
            "city": pd.Series(
                [missing_value],
                dtype=object,
            )
        }
    )

    preprocessor = create_preprocessor(X_train)

    preprocessor.fit(X_train)

    feature_names = preprocessor.get_feature_names_out()
    missing_feature_name = "city___ML_MISSING__"

    assert missing_feature_name in feature_names

    transformed = preprocessor.transform(X_future)
    missing_feature_index = list(feature_names).index(missing_feature_name)

    assert transformed[0, missing_feature_index] == pytest.approx(1.0)
    assert transformed[0].sum() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Robustez com tipos anuláveis e valores extremos
# ---------------------------------------------------------------------------


def test_preprocessor_supports_pandas_string_dtype_with_missing_values():
    dataframe = pd.DataFrame(
        {
            "city": pd.Series(
                ["Sao Paulo", pd.NA, "Recife"],
                dtype="string",
            )
        }
    )

    preprocessor = create_preprocessor(dataframe)

    transformed = preprocessor.fit_transform(dataframe)

    assert transformed.shape[0] == 3
    assert np.isfinite(transformed).all()

    feature_names = preprocessor.get_feature_names_out()

    assert "city___ML_MISSING__" in feature_names


def test_preprocessor_rejects_reserved_missing_token_during_fit():
    dataframe = pd.DataFrame(
        {
            "city": [
                "Sao Paulo",
                "__ML_MISSING__",
                None,
            ]
        }
    )

    preprocessor = create_preprocessor(dataframe)

    with pytest.raises(ValueError, match="valor reservado"):
        preprocessor.fit_transform(dataframe)


def test_preprocessor_rejects_reserved_missing_token_during_transform():
    X_train = pd.DataFrame(
        {
            "city": ["Sao Paulo", "Recife"],
        }
    )

    X_future = pd.DataFrame(
        {
            "city": ["__ML_MISSING__"],
        }
    )

    preprocessor = create_preprocessor(X_train)

    preprocessor.fit(X_train)

    with pytest.raises(ValueError, match="valor reservado"):
        preprocessor.transform(X_future)


@pytest.mark.parametrize("scale_numeric", [False, True])
def test_preprocessor_rejects_infinite_values_during_fit(scale_numeric):
    dataframe = pd.DataFrame(
        {
            "value": [1.0, np.inf, 3.0, -np.inf],
        }
    )

    preprocessor = create_preprocessor(
        dataframe,
        scale_numeric=scale_numeric,
    )

    with pytest.raises(ValueError, match="infinito"):
        preprocessor.fit_transform(dataframe)


def test_preprocessor_rejects_infinite_values_during_transform():
    X_train = pd.DataFrame(
        {
            "value": [10.0, 20.0, 30.0],
        }
    )

    X_future = pd.DataFrame(
        {
            "value": [np.inf],
        }
    )

    preprocessor = create_preprocessor(X_train)

    preprocessor.fit(X_train)

    with pytest.raises(ValueError, match="infinito"):
        preprocessor.transform(X_future)
