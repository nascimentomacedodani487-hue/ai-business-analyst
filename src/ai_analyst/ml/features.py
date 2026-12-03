"""Engenharia de atributos para os experimentos de delivery.

Este módulo transforma as tabelas relacionais do dataset em matrizes
de atributos, respeitando o instante em que cada informação estaria
disponível em um cenário de previsão.

Responsabilidades:
- Definir os catálogos de features do dataset de delivery.
- Selecionar features compatíveis com o instante de previsão.
- Combinar as tabelas relacionais por suas chaves.
- Derivar atributos temporais e tempo de cadastro do cliente.
- Construir features experimentais para classificação de cancelamentos.
- Excluir identificadores e variáveis de resultado das matrizes preditoras.

Não realiza treinamento, imputação, codificação de categorias ou acesso
direto ao banco de dados.
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

from .schemas import (
    FeatureAvailabilityMode,
    FeatureDefinition,
    PredictionMoment,
    validate_feature_availability,
)

_MOMENT_ORDER: dict[PredictionMoment, int] = {
    PredictionMoment.FORECAST_ORIGIN: 0,
    PredictionMoment.ORDER_CREATED: 1,
    PredictionMoment.COURIER_ASSIGNED: 2,
    PredictionMoment.RESTAURANT_DEPARTURE: 3,
    PredictionMoment.DELIVERY_COMPLETED: 4,
}

_ROW_POSITION_COLUMN = "__ml_feature_row_position__"
_MERGE_INDICATOR_COLUMN = "__ml_feature_merge_status__"

# Horários operacionais de pico conhecidos no momento da criação do pedido.
PREPARATION_PEAK_HOURS: tuple[int, ...] = (12, 13, 19, 20)

# O contrato do gerador v2 considera sexta-feira, sábado e domingo
# como dias com efeito adicional sobre a probabilidade de cancelamento.
CANCELLATION_PEAK_HOURS: tuple[int, ...] = PREPARATION_PEAK_HOURS


# ---------------------------------------------------------------------------
# Catálogo de features de delivery
# ---------------------------------------------------------------------------


_DELIVERY_FEATURE_CATALOG: tuple[FeatureDefinition, ...] = (
    FeatureDefinition(
        name="order_hour",
        source="orders.order_ts",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Hora do dia em que o pedido foi criado.",
    ),
    FeatureDefinition(
        name="order_day_of_week",
        source="orders.order_ts",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Dia da semana do pedido: segunda-feira=0 até domingo=6.",
    ),
    FeatureDefinition(
        name="order_month",
        source="orders.order_ts",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Mês de criação do pedido.",
    ),
    FeatureDefinition(
        name="is_weekend",
        source="orders.order_ts",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Indica se o pedido foi criado em sábado ou domingo.",
    ),
    FeatureDefinition(
        name="city",
        source="orders.city",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Cidade associada ao pedido.",
    ),
    FeatureDefinition(
        name="items_total",
        source="orders.items_total",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Valor total dos itens antes de taxa e desconto.",
    ),
    FeatureDefinition(
        name="delivery_fee",
        source="orders.delivery_fee",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Taxa de entrega do pedido.",
    ),
    FeatureDefinition(
        name="discount",
        source="orders.discount",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Valor do desconto aplicado ao pedido.",
    ),
    FeatureDefinition(
        name="payment_method",
        source="orders.payment_method",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Método de pagamento do pedido.",
    ),
    FeatureDefinition(
        name="restaurant_category",
        source="restaurants.category",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Categoria do restaurante.",
    ),
    FeatureDefinition(
        name="restaurant_avg_rating",
        source="restaurants.avg_rating",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Avaliação média disponível para o restaurante.",
    ),
    FeatureDefinition(
        name="customer_tenure_days",
        source="customers.signup_date + orders.order_ts",
        available_at=PredictionMoment.ORDER_CREATED,
        description="Dias completos entre cadastro do cliente e pedido.",
    ),
    FeatureDefinition(
        name="distance_km",
        source="orders.distance_km",
        available_at=PredictionMoment.COURIER_ASSIGNED,
        availability_mode=FeatureAvailabilityMode.CONDITIONAL,
        description="Distância restaurante-cliente registrada no pedido.",
    ),
    FeatureDefinition(
        name="vehicle",
        source="couriers.vehicle",
        available_at=PredictionMoment.COURIER_ASSIGNED,
        availability_mode=FeatureAvailabilityMode.CONDITIONAL,
        description="Tipo de veículo do entregador atribuído.",
    ),
    FeatureDefinition(
        name="prep_minutes",
        source="orders.prep_minutes",
        available_at=PredictionMoment.RESTAURANT_DEPARTURE,
        description="Duração observada do preparo, disponível após sua conclusão.",
    ),
    FeatureDefinition(
        name="is_raining",
        source="orders.is_raining",
        available_at=PredictionMoment.DELIVERY_COMPLETED,
        availability_mode=FeatureAvailabilityMode.RETROSPECTIVE,
        description=(
            "Indicador de chuva realizada no dia; "
            "disponível apenas em análises retrospectivas."
        ),
    ),
)


# ---------------------------------------------------------------------------
# Catálogo experimental de features para classificação de cancelamentos
# ---------------------------------------------------------------------------


_CANCELLATION_FEATURE_CATALOG: tuple[FeatureDefinition, ...] = (
    FeatureDefinition(
        name="is_peak_hour",
        source="orders.order_ts",
        available_at=PredictionMoment.ORDER_CREATED,
        description=(
            "Indica se o pedido foi criado em um horário de pico: 12h, 13h, 19h ou 20h."
        ),
    ),
    FeatureDefinition(
        name="is_friday_to_sunday",
        source="orders.order_ts",
        available_at=PredictionMoment.ORDER_CREATED,
        description=("Indica se o pedido foi criado entre sexta-feira e domingo."),
    ),
    FeatureDefinition(
        name="log_items_total",
        source="log(orders.items_total)",
        available_at=PredictionMoment.ORDER_CREATED,
        description=("Logaritmo natural do valor total dos itens do pedido."),
    ),
    FeatureDefinition(
        name="has_discount",
        source="orders.discount",
        available_at=PredictionMoment.ORDER_CREATED,
        description=("Indica se o pedido recebeu um desconto positivo."),
    ),
    FeatureDefinition(
        name="discount_rate",
        source="orders.discount / orders.items_total",
        available_at=PredictionMoment.ORDER_CREATED,
        description=("Proporção do valor descontado em relação ao valor dos itens."),
    ),
)


# ---------------------------------------------------------------------------
# Catálogo específico de features para previsão do tempo de preparo
# ---------------------------------------------------------------------------


_PREPARATION_FEATURE_CATALOG: tuple[FeatureDefinition, ...] = (
    FeatureDefinition(
        name="restaurant_category",
        source="restaurants.category",
        available_at=PredictionMoment.ORDER_CREATED,
        description=(
            "Categoria do restaurante associada ao pedido, "
            "disponível no momento de sua criação."
        ),
    ),
    FeatureDefinition(
        name="is_peak",
        source="orders.order_ts",
        available_at=PredictionMoment.ORDER_CREATED,
        description=("Indica se o pedido foi criado às 12h, 13h, 19h ou 20h."),
    ),
)


# ---------------------------------------------------------------------------
# Validação dos argumentos e das tabelas
# ---------------------------------------------------------------------------


def _coerce_prediction_moment(
    prediction_moment: PredictionMoment | str,
) -> PredictionMoment:
    """Converte o instante de previsão ou apresenta erro explícito."""

    try:
        return PredictionMoment(prediction_moment)
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(moment.value for moment in PredictionMoment)
        raise ValueError(
            f"prediction_moment inválido: {prediction_moment!r}. "
            f"Valores permitidos: {allowed}."
        ) from exc


def _require_dataframe(
    dataframe: pd.DataFrame,
    name: str,
    required_columns: set[str],
) -> None:
    """Valida o tipo da tabela e a existência das colunas necessárias."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(f"'{name}' deve ser um pandas.DataFrame.")

    if not dataframe.columns.is_unique:
        raise ValueError(f"'{name}' não pode possuir nomes de colunas duplicados.")

    missing_columns = required_columns.difference(dataframe.columns)

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"A tabela '{name}' não possui as colunas obrigatórias: {missing}."
        )


def _validate_unique_key(
    dataframe: pd.DataFrame,
    key: str,
    table_name: str,
) -> None:
    """Impede chaves primárias ou dimensionais ausentes e duplicadas."""

    if dataframe[key].isna().any():
        raise ValueError(
            f"A coluna '{key}' da tabela '{table_name}' contém valores nulos."
        )

    if dataframe[key].duplicated().any():
        raise ValueError(
            f"A coluna '{key}' da tabela '{table_name}' contém valores duplicados."
        )


def _merge_dimension(
    orders: pd.DataFrame,
    dimension: pd.DataFrame,
    *,
    table_name: str,
    key: str,
    attributes: tuple[str, ...],
    attribute_aliases: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Executa um relacionamento muitos-para-um com integridade validada.

    attribute_aliases permite utilizar nomes explícitos no resultado,
    sem alterar os nomes originais das colunas da dimensão recebida.
    """

    _require_dataframe(
        dimension,
        table_name,
        {key, *attributes},
    )
    _validate_unique_key(dimension, key, table_name)

    aliases = attribute_aliases or {}

    if not isinstance(aliases, dict):
        raise TypeError("'attribute_aliases' deve ser um dicionário.")

    unknown_aliases = set(aliases).difference(attributes)

    if unknown_aliases:
        raise ValueError(
            "Existem aliases para atributos não selecionados: "
            f"{sorted(unknown_aliases)}."
        )

    if any(
        not isinstance(alias, str) or not alias.strip() for alias in aliases.values()
    ):
        raise ValueError("Os aliases devem ser textos não vazios.")

    renamed_attributes = tuple(
        aliases.get(attribute, attribute) for attribute in attributes
    )

    if key in renamed_attributes:
        raise ValueError(f"Um alias de atributo não pode utilizar a chave '{key}'.")

    if len(renamed_attributes) != len(set(renamed_attributes)):
        raise ValueError(
            f"A dimensão '{table_name}' possui aliases de atributos duplicados."
        )

    if _MERGE_INDICATOR_COLUMN in orders.columns:
        raise ValueError(
            f"A tabela de pedidos contém a coluna reservada "
            f"'{_MERGE_INDICATOR_COLUMN}'."
        )

    if _MERGE_INDICATOR_COLUMN in dimension.columns:
        raise ValueError(
            f"A dimensão '{table_name}' contém a coluna reservada "
            f"'{_MERGE_INDICATOR_COLUMN}'."
        )

    overlapping_columns = set(renamed_attributes).intersection(orders.columns)

    if overlapping_columns:
        overlapping = ", ".join(sorted(overlapping_columns))
        raise ValueError(
            f"Colunas da dimensão '{table_name}' já existem na tabela "
            f"de pedidos: {overlapping}."
        )

    dimension_view = dimension.loc[:, [key, *attributes]].rename(columns=aliases)

    merged = orders.merge(
        dimension_view,
        how="left",
        on=key,
        validate="many_to_one",
        sort=False,
        indicator=_MERGE_INDICATOR_COLUMN,
    )

    unmatched = merged[_MERGE_INDICATOR_COLUMN].ne("both")

    if unmatched.any():
        examples = merged.loc[unmatched, key].drop_duplicates().head(5).tolist()
        raise ValueError(
            f"Existem pedidos sem correspondência na dimensão '{table_name}'. "
            f"Exemplos de chaves: {examples}."
        )

    return merged.drop(columns=_MERGE_INDICATOR_COLUMN)


def _validate_datetime_input(
    values: pd.Series,
    column: str,
    table_name: str,
) -> None:
    """Rejeita números e tipos incompatíveis antes da conversão para datetime.

    O pandas pode interpretar valores inteiros ou floats como nanossegundos
    desde a época Unix. Para colunas de datas, esse comportamento é
    ambíguo e poderia transformar números em timestamps de 1970.

    Strings explícitas, objetos date/datetime e valores numpy.datetime64
    são aceitos. Valores ausentes são tratados posteriormente pela
    validação do resultado convertido.
    """

    if pd.api.types.is_numeric_dtype(values.dtype) or pd.api.types.is_bool_dtype(
        values.dtype
    ):
        raise ValueError(
            f"A coluna '{table_name}.{column}' não pode conter valores "
            "numéricos ou booleanos. Utilize datas ou timestamps explícitos."
        )

    if (
        pd.api.types.is_object_dtype(values.dtype)
        or pd.api.types.is_string_dtype(values.dtype)
        or isinstance(values.dtype, pd.CategoricalDtype)
    ):
        allowed_types = (
            str,
            date,
            datetime,
            pd.Timestamp,
            np.datetime64,
        )

        invalid_values = [
            value
            for value in values.dropna().tolist()
            if not isinstance(value, allowed_types)
        ]

        if invalid_values:
            observed_types = ", ".join(
                sorted({type(value).__name__ for value in invalid_values})
            )
            raise ValueError(
                f"A coluna '{table_name}.{column}' contém valores "
                f"que não representam datas explícitas: {observed_types}. "
                "Utilize strings de data ou objetos date/datetime."
            )


def _parse_datetime_column(
    dataframe: pd.DataFrame,
    column: str,
    table_name: str,
) -> pd.Series:
    """Converte uma coluna para datetime sem inferência ambígua de formato."""

    values = dataframe[column]

    _validate_datetime_input(
        values,
        column,
        table_name,
    )

    try:
        parsed = pd.to_datetime(
            values,
            format="mixed",
            errors="raise",
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"A coluna '{table_name}.{column}' contém datas inválidas."
        ) from exc

    if parsed.isna().any():
        raise ValueError(f"A coluna '{table_name}.{column}' contém datas ausentes.")

    return parsed


# ---------------------------------------------------------------------------
# Derivação das features experimentais de cancelamento
# ---------------------------------------------------------------------------


def _numeric_values_for_engineering(
    values: pd.Series,
    *,
    source_name: str,
) -> np.ndarray:
    """Converte uma variável de origem para float64 com validação.

    Valores ausentes são preservados como NaN. Infinitos, valores
    booleanos e conteúdos não numéricos são rejeitados.
    """

    non_missing = values.dropna()

    if non_missing.map(lambda value: isinstance(value, (bool, np.bool_))).any():
        raise ValueError(f"A coluna '{source_name}' não pode conter valores booleanos.")

    try:
        numeric_values = pd.to_numeric(
            values,
            errors="raise",
        )

        result = numeric_values.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"A coluna '{source_name}' deve possuir valores numéricos válidos."
        ) from exc

    if np.isinf(result).any():
        raise ValueError(
            f"A coluna '{source_name}' não pode possuir valores infinitos."
        )

    return result


def _add_cancellation_features(
    working: pd.DataFrame,
) -> pd.DataFrame:
    """Adiciona features experimentais disponíveis em ORDER_CREATED.

    As transformações são determinísticas e utilizam somente informações
    disponíveis no momento de criação do pedido.

    Valores ausentes nas variáveis financeiras são preservados como
    ausentes nas features derivadas correspondentes.

    O cálculo de log_items_total exige valores estritamente positivos.
    O cálculo de discount_rate também exige items_total positivo.
    """

    derived = working.copy()

    # ---------------------------------------------------------------
    # Indicadores temporais
    # ---------------------------------------------------------------

    order_hours = derived["order_ts"].dt.hour

    derived["is_peak_hour"] = order_hours.isin(CANCELLATION_PEAK_HOURS).astype("int8")

    derived["is_friday_to_sunday"] = (
        derived["order_ts"].dt.day_of_week.ge(4).astype("int8")
    )

    # ---------------------------------------------------------------
    # Transformações do valor dos itens
    # ---------------------------------------------------------------

    items_total = _numeric_values_for_engineering(
        derived["items_total"],
        source_name="orders.items_total",
    )

    missing_items = np.isnan(items_total)
    invalid_items = (~missing_items) & (items_total <= 0.0)

    if invalid_items.any():
        raise ValueError(
            "'orders.items_total' deve ser positivo para calcular "
            "'log_items_total' e 'discount_rate'."
        )

    log_items_total = np.full(
        shape=items_total.shape,
        fill_value=np.nan,
        dtype=np.float64,
    )

    np.log(
        items_total,
        out=log_items_total,
        where=~missing_items,
    )

    derived["log_items_total"] = pd.Series(
        log_items_total,
        index=derived.index,
    )

    # ---------------------------------------------------------------
    # Transformações do desconto
    # ---------------------------------------------------------------

    discount = _numeric_values_for_engineering(
        derived["discount"],
        source_name="orders.discount",
    )

    missing_discount = np.isnan(discount)
    invalid_discount = (~missing_discount) & (discount < 0.0)

    if invalid_discount.any():
        raise ValueError("'orders.discount' não pode possuir valores negativos.")

    has_discount_values = [
        pd.NA if is_missing else bool(value > 0.0)
        for value, is_missing in zip(
            discount,
            missing_discount,
            strict=True,
        )
    ]

    derived["has_discount"] = pd.Series(
        pd.array(
            has_discount_values,
            dtype="boolean",
        ),
        index=derived.index,
    )

    valid_discount_rate = (~missing_discount) & (~missing_items)

    discount_rate = np.full(
        shape=discount.shape,
        fill_value=np.nan,
        dtype=np.float64,
    )

    np.divide(
        discount,
        items_total,
        out=discount_rate,
        where=valid_discount_rate,
    )

    derived["discount_rate"] = pd.Series(
        discount_rate,
        index=derived.index,
    )

    return derived


# ---------------------------------------------------------------------------
# Seleção temporal
# ---------------------------------------------------------------------------


def get_delivery_feature_definitions(
    prediction_moment: PredictionMoment | str,
    *,
    allow_retrospective_features: bool = False,
    include_cancellation_features: bool = False,
) -> tuple[FeatureDefinition, ...]:
    """Retorna as features permitidas no instante de previsão informado.

    Features posteriores ao instante de previsão são automaticamente
    excluídas.

    Features retrospectivas permanecem excluídas por padrão. Sua inclusão
    exige allow_retrospective_features=True.

    O perfil experimental include_cancellation_features=True acrescenta
    cinco features derivadas para classificação de cancelamentos:

    - is_peak_hour;
    - is_friday_to_sunday;
    - log_items_total;
    - has_discount;
    - discount_rate.

    Esse perfil é permitido exclusivamente em ORDER_CREATED. Por padrão,
    o catálogo original permanece inalterado.

    FORECAST_ORIGIN não é suportado por este catálogo de pedidos individuais.
    A engenharia de atributos de previsão de demanda deverá ter um contrato
    próprio para séries temporais agregadas.
    """

    moment = _coerce_prediction_moment(prediction_moment)

    if moment is PredictionMoment.FORECAST_ORIGIN:
        raise ValueError(
            "FORECAST_ORIGIN não é aplicável à engenharia de atributos "
            "de pedidos individuais. Utilize o conjunto específico de "
            "features de forecasting."
        )

    if not isinstance(allow_retrospective_features, bool):
        raise TypeError("'allow_retrospective_features' deve ser booleano.")

    if not isinstance(include_cancellation_features, bool):
        raise TypeError("'include_cancellation_features' deve ser booleano.")

    if include_cancellation_features and moment is not PredictionMoment.ORDER_CREATED:
        raise ValueError(
            "O perfil experimental de cancelamentos está disponível "
            "exclusivamente para ORDER_CREATED."
        )

    prediction_order = _MOMENT_ORDER[moment]

    available_features = tuple(
        feature
        for feature in _DELIVERY_FEATURE_CATALOG
        if (
            feature.availability_mode is FeatureAvailabilityMode.RETROSPECTIVE
            and allow_retrospective_features
        )
        or (
            feature.availability_mode is not FeatureAvailabilityMode.RETROSPECTIVE
            and _MOMENT_ORDER[feature.available_at] <= prediction_order
        )
    )

    if include_cancellation_features:
        available_features = (
            *available_features,
            *_CANCELLATION_FEATURE_CATALOG,
        )

    validate_feature_availability(
        available_features,
        moment,
        allow_retrospective_features=allow_retrospective_features,
    )

    return available_features


def get_preparation_feature_definitions() -> tuple[FeatureDefinition, ...]:
    """Retorna as features disponíveis para previsão no momento de criação.

    O catálogo é específico para o target prep_minutes e inclui somente:
    - restaurant_category;
    - is_peak.

    Todas as features são operacionalmente disponíveis em ORDER_CREATED.
    """

    validate_feature_availability(
        _PREPARATION_FEATURE_CATALOG,
        PredictionMoment.ORDER_CREATED,
        allow_retrospective_features=False,
    )

    return _PREPARATION_FEATURE_CATALOG


# ---------------------------------------------------------------------------
# Construção dos atributos para previsão de delivery
# ---------------------------------------------------------------------------


def build_delivery_feature_frame(
    orders: pd.DataFrame,
    restaurants: pd.DataFrame,
    customers: pd.DataFrame,
    couriers: pd.DataFrame | None = None,
    *,
    prediction_moment: PredictionMoment | str,
    allow_retrospective_features: bool = False,
    include_cancellation_features: bool = False,
) -> pd.DataFrame:
    """Constrói a matriz de atributos para previsão de pedidos de delivery.

    A matriz retornada:
    - contém somente features disponíveis no instante de previsão;
    - utiliza order_id como índice, nunca como variável preditora;
    - não inclui status, delivery_minutes ou customer_rating;
    - não inclui identificadores de clientes, restaurantes ou entregadores;
    - mantém a ordem original dos pedidos;
    - não modifica as tabelas recebidas.

    Dimensões de restaurantes e clientes são necessárias em todos os
    instantes de previsão. A dimensão de entregadores é necessária a partir
    do momento de atribuição do entregador.

    Valores ausentes em atributos de origem são preservados para que a etapa
    responsável pelo pipeline de pré-processamento decida como tratá-los.

    O perfil experimental include_cancellation_features=True acrescenta
    cinco features derivadas, exclusivamente em ORDER_CREATED. O perfil
    permanece desativado por padrão, preservando o contrato original
    utilizado pelos demais experimentos.

    Args:
        orders: Tabela de pedidos.
        restaurants: Dimensão de restaurantes.
        customers: Dimensão de clientes.
        couriers: Dimensão de entregadores, quando necessária.
        prediction_moment: Instante em que a previsão é realizada.
        allow_retrospective_features: Autoriza features retrospectivas.
        include_cancellation_features: Acrescenta features experimentais
            específicas para classificação de cancelamentos.

    Returns:
        DataFrame com atributos disponíveis no instante de previsão,
        indexado por order_id.

    Raises:
        TypeError: Se os argumentos possuírem tipos incompatíveis.
        ValueError: Se houver dados inválidos, relacionamentos ausentes
            ou incompatibilidade temporal das features.
    """

    moment = _coerce_prediction_moment(prediction_moment)

    feature_definitions = get_delivery_feature_definitions(
        moment,
        allow_retrospective_features=allow_retrospective_features,
        include_cancellation_features=include_cancellation_features,
    )

    if not isinstance(orders, pd.DataFrame):
        raise TypeError("'orders' deve ser um pandas.DataFrame.")

    if orders.empty:
        raise ValueError("'orders' não pode estar vazia.")

    if _ROW_POSITION_COLUMN in orders.columns:
        raise ValueError(
            f"A tabela de pedidos contém a coluna interna reservada "
            f"'{_ROW_POSITION_COLUMN}'."
        )

    required_order_columns = {
        "order_id",
        "order_ts",
        "city",
        "items_total",
        "delivery_fee",
        "discount",
        "payment_method",
        "restaurant_id",
        "customer_id",
    }

    feature_names = {feature.name for feature in feature_definitions}

    if "distance_km" in feature_names:
        required_order_columns.update({"distance_km", "courier_id"})

    if "prep_minutes" in feature_names:
        required_order_columns.add("prep_minutes")

    if "is_raining" in feature_names:
        required_order_columns.add("is_raining")

    _require_dataframe(
        orders,
        "orders",
        required_order_columns,
    )
    _validate_unique_key(orders, "order_id", "orders")

    if _MERGE_INDICATOR_COLUMN in orders.columns:
        raise ValueError(
            f"A tabela de pedidos contém a coluna reservada "
            f"'{_MERGE_INDICATOR_COLUMN}'."
        )

    working = orders.copy()
    working[_ROW_POSITION_COLUMN] = range(len(working))

    working["order_ts"] = _parse_datetime_column(
        working,
        "order_ts",
        "orders",
    )

    # Restaurante: aplica aliases para alinhar o resultado ao catálogo.
    working = _merge_dimension(
        working,
        restaurants,
        table_name="restaurants",
        key="restaurant_id",
        attributes=("category", "avg_rating"),
        attribute_aliases={
            "category": "restaurant_category",
            "avg_rating": "restaurant_avg_rating",
        },
    )

    # Cliente: usado apenas para calcular tempo de cadastro, sem expor seu ID.
    working = _merge_dimension(
        working,
        customers,
        table_name="customers",
        key="customer_id",
        attributes=("signup_date",),
    )

    signup_dates = _parse_datetime_column(
        working,
        "signup_date",
        "customers",
    )

    try:
        order_timezone = working["order_ts"].dt.tz
        signup_timezone = signup_dates.dt.tz
    except AttributeError as exc:
        raise ValueError(
            "As datas de pedidos e cadastros devem possuir "
            "um formato de fuso horário consistente."
        ) from exc

    if order_timezone != signup_timezone:
        raise ValueError(
            "'orders.order_ts' e 'customers.signup_date' "
            "devem utilizar fusos horários compatíveis."
        )

    customer_tenure = (working["order_ts"] - signup_dates).dt.total_seconds() // 86_400

    if customer_tenure.lt(0).any():
        raise ValueError("Existem pedidos com data anterior ao cadastro do cliente.")

    working["customer_tenure_days"] = customer_tenure.astype("int64")

    # Atributos derivados do timestamp de criação.
    working["order_hour"] = working["order_ts"].dt.hour.astype("int8")
    working["order_day_of_week"] = working["order_ts"].dt.day_of_week.astype("int8")
    working["order_month"] = working["order_ts"].dt.month.astype("int8")
    working["is_weekend"] = working["order_ts"].dt.day_of_week >= 5

    # Features experimentais específicas para classificação de cancelamentos.
    # Permanecem fora do contrato padrão dos demais experimentos.
    if include_cancellation_features:
        working = _add_cancellation_features(working)

    # Distância e veículo só são incorporados após a atribuição do entregador.
    if "vehicle" in feature_names:
        if couriers is None:
            raise ValueError(
                "'couriers' é obrigatório para previsão a partir "
                "da atribuição do entregador."
            )

        _require_dataframe(
            orders,
            "orders",
            {"courier_id"},
        )

        working = _merge_dimension(
            working,
            couriers,
            table_name="couriers",
            key="courier_id",
            attributes=("vehicle",),
        )

    # O tempo de preparo só é utilizado após sua conclusão.
    selected_columns = [feature.name for feature in feature_definitions]

    features = working.loc[:, selected_columns].copy()

    # Restaura explicitamente a ordem original após os relacionamentos.
    features[_ROW_POSITION_COLUMN] = working[_ROW_POSITION_COLUMN].to_numpy()
    features = features.sort_values(
        _ROW_POSITION_COLUMN,
        kind="stable",
    ).drop(columns=_ROW_POSITION_COLUMN)

    features.index = pd.Index(
        orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    return features


# ---------------------------------------------------------------------------
# Construção dos atributos para previsão do tempo de preparo
# ---------------------------------------------------------------------------


def build_preparation_feature_frame(
    orders: pd.DataFrame,
    restaurants: pd.DataFrame,
) -> pd.DataFrame:
    """Constrói as features para previsão de preparo em ORDER_CREATED.

    A matriz retornada contém exclusivamente:
    - restaurant_category: categoria obtida da dimensão de restaurantes;
    - is_peak: indicador derivado da hora de orders.order_ts.

    O construtor exige somente order_id, order_ts e restaurant_id na
    tabela de pedidos. Não depende de status, prep_minutes, clientes,
    entregadores, distância ou informações posteriores à criação.

    O horário de pico é definido por PREPARATION_PEAK_HOURS.

    A matriz:
    - preserva a ordem original dos pedidos;
    - utiliza order_id como índice, sem expô-lo como feature;
    - não inclui a variável-alvo prep_minutes;
    - não inclui status ou outros campos de resultado;
    - não modifica as tabelas recebidas.

    Args:
        orders: DataFrame de pedidos com order_id, order_ts e restaurant_id.
        restaurants: Dimensão de restaurantes com restaurant_id e category.

    Returns:
        DataFrame com restaurant_category e is_peak, indexado por order_id.

    Raises:
        TypeError: Se alguma tabela não for um pandas.DataFrame.
        ValueError: Se houver tabelas vazias, colunas ausentes ou duplicadas,
            identificadores inválidos, timestamps inválidos ou restaurantes
            sem correspondência.
    """

    feature_definitions = get_preparation_feature_definitions()

    if not isinstance(orders, pd.DataFrame):
        raise TypeError("'orders' deve ser um pandas.DataFrame.")

    if orders.empty:
        raise ValueError("'orders' não pode estar vazia.")

    if _ROW_POSITION_COLUMN in orders.columns:
        raise ValueError(
            f"A tabela de pedidos contém a coluna interna reservada "
            f"'{_ROW_POSITION_COLUMN}'."
        )

    required_order_columns = {
        "order_id",
        "order_ts",
        "restaurant_id",
    }

    _require_dataframe(
        orders,
        "orders",
        required_order_columns,
    )
    _validate_unique_key(orders, "order_id", "orders")

    if _MERGE_INDICATOR_COLUMN in orders.columns:
        raise ValueError(
            f"A tabela de pedidos contém a coluna reservada "
            f"'{_MERGE_INDICATOR_COLUMN}'."
        )

    working = orders.copy()
    working[_ROW_POSITION_COLUMN] = range(len(working))

    working["order_ts"] = _parse_datetime_column(
        working,
        "order_ts",
        "orders",
    )

    # Somente a categoria é obtida da dimensão de restaurantes.
    working = _merge_dimension(
        working,
        restaurants,
        table_name="restaurants",
        key="restaurant_id",
        attributes=("category",),
        attribute_aliases={
            "category": "restaurant_category",
        },
    )

    # Feature operacional derivada exclusivamente do timestamp de criação.
    working["is_peak"] = (
        working["order_ts"].dt.hour.isin(PREPARATION_PEAK_HOURS).astype("int8")
    )

    selected_columns = [feature.name for feature in feature_definitions]
    features = working.loc[:, selected_columns].copy()

    # Restaura explicitamente a ordem original após o relacionamento.
    features[_ROW_POSITION_COLUMN] = working[_ROW_POSITION_COLUMN].to_numpy()
    features = features.sort_values(
        _ROW_POSITION_COLUMN,
        kind="stable",
    ).drop(columns=_ROW_POSITION_COLUMN)

    features.index = pd.Index(
        orders["order_id"].to_numpy(copy=True),
        name="order_id",
    )

    return features


__all__ = [
    "CANCELLATION_PEAK_HOURS",
    "PREPARATION_PEAK_HOURS",
    "build_delivery_feature_frame",
    "build_preparation_feature_frame",
    "get_delivery_feature_definitions",
    "get_preparation_feature_definitions",
]
