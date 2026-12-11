"""Gerador de dados SINTÉTICOS de um marketplace de delivery de comida.

Os dados são fictícios e reproduzíveis (seed fixa). Padrões injetados
de propósito, para que haja o que descobrir e para que os testes possam
verificar o gerador:

- picos de pedidos no almoço e no jantar;
- mais pedidos de sexta a domingo;
- chuva aumenta o tempo de entrega e a taxa de cancelamento;
- notas dos clientes caem quando o tempo total passa de aproximadamente 45 min.

Existem duas gerações independentes:

- generate_tables(): Synthetic Delivery Dataset v1, preservado historicamente.
- generate_tables_v2(): Synthetic Delivery Dataset v2, com mecanismo probabilístico
  de cancelamento baseado em fatores observáveis em ORDER_CREATED e fatores
  latentes posteriores.

Qualquer insight encontrado nestes dados reflete as regras artificiais
deste gerador, não o comportamento do mundo real.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CITIES = ["Sao Paulo", "Rio de Janeiro", "Belo Horizonte", "Curitiba", "Recife"]
CITY_WEIGHTS = np.array([0.38, 0.22, 0.15, 0.13, 0.12])
RAIN_PROB = {
    "Sao Paulo": 0.30,
    "Rio de Janeiro": 0.25,
    "Belo Horizonte": 0.22,
    "Curitiba": 0.28,
    "Recife": 0.35,
}
CATEGORIES = [
    "Pizza",
    "Burger",
    "Japanese",
    "Brazilian",
    "Healthy",
    "Dessert",
    "Grocery",
]
PREP_BASE_MIN = {
    "Pizza": 22,
    "Burger": 17,
    "Japanese": 25,
    "Brazilian": 20,
    "Healthy": 15,
    "Dessert": 12,
    "Grocery": 14,
}
BASKET_MULT = {
    "Pizza": 1.2,
    "Burger": 1.0,
    "Japanese": 1.5,
    "Brazilian": 1.1,
    "Healthy": 0.9,
    "Dessert": 0.6,
    "Grocery": 2.2,
}
VEHICLES = ["motorcycle", "bicycle", "car"]
VEHICLE_WEIGHTS = [0.75, 0.15, 0.10]
SPEED_KMH = {"motorcycle": 28.0, "bicycle": 14.0, "car": 22.0}
PAYMENTS = ["credit_card", "debit_card", "pix", "meal_voucher", "cash"]
PAYMENT_WEIGHTS = [0.38, 0.12, 0.35, 0.10, 0.05]
PEAK_HOURS = (12, 13, 19, 20)
HOUR_WEIGHTS = np.array(
    [
        1,
        1,
        0.5,
        0.3,
        0.2,
        0.2,
        0.5,
        1,
        2,
        2,
        3,
        8,
        10,
        8,
        4,
        3,
        3,
        5,
        9,
        12,
        11,
        8,
        4,
        2,
    ],
    dtype=float,
)
START_DATE, END_DATE = "2025-01-01", "2025-12-31"

# Identidade da nova implementação. A v1 continua identificada pelo contrato
# histórico já registrado no manifesto original.
GENERATOR_VERSION_V2 = "synthetic-delivery-v2"

# Prevalência média esperada utilizada para calibrar o intercepto da v2.
# A taxa efetivamente observada varia devido à amostragem Bernoulli.
V2_TARGET_CANCELLATION_RATE = 0.036

# Efeitos artificiais em escala log-odds. São hipóteses explícitas do gerador,
# não estimativas sobre o comportamento real de consumidores ou restaurantes.
V2_CITY_LOG_ODDS_EFFECT = {
    "Sao Paulo": 0.00,
    "Rio de Janeiro": 0.12,
    "Belo Horizonte": 0.05,
    "Curitiba": 0.10,
    "Recife": 0.32,
}

V2_CATEGORY_LOG_ODDS_EFFECT = {
    "Pizza": 0.22,
    "Burger": 0.15,
    "Japanese": 0.42,
    "Brazilian": 0.08,
    "Healthy": -0.18,
    "Dessert": -0.22,
    "Grocery": 0.14,
}

V2_PAYMENT_LOG_ODDS_EFFECT = {
    "credit_card": 0.00,
    "debit_card": 0.08,
    "pix": -0.10,
    "meal_voucher": 0.20,
    "cash": 0.65,
}


def _restaurants(rng: np.random.Generator, n: int) -> pd.DataFrame:
    ids = np.arange(1, n + 1)
    return pd.DataFrame(
        {
            "restaurant_id": ids,
            "name": [f"Restaurante {i:03d}" for i in ids],
            "category": rng.choice(CATEGORIES, size=n),
            "city": rng.choice(CITIES, size=n, p=CITY_WEIGHTS),
            "avg_rating": np.round(np.clip(rng.normal(4.3, 0.35, n), 3.0, 5.0), 1),
        }
    )


def _customers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    # Cadastros antes de 2025, para nunca existir pedido anterior ao cadastro.
    signup = pd.Timestamp("2022-01-01") + pd.to_timedelta(
        rng.integers(0, 1095, n), unit="D"
    )
    return pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "city": rng.choice(CITIES, size=n, p=CITY_WEIGHTS),
            "signup_date": pd.Series(signup).dt.date,
        }
    )


def _couriers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "courier_id": np.arange(1, n + 1),
            "city": rng.choice(CITIES, size=n, p=CITY_WEIGHTS),
            "vehicle": rng.choice(VEHICLES, size=n, p=VEHICLE_WEIGHTS),
        }
    )


def _orders(rng, n, restaurants, customers, couriers) -> pd.DataFrame:
    days = pd.date_range(START_DATE, END_DATE, freq="D")
    day_w = np.where(days.day_of_week.to_numpy() >= 4, 1.25, 1.0)  # sex-dom: +25%
    day_idx = rng.choice(len(days), size=n, p=day_w / day_w.sum())
    hour = rng.choice(24, size=n, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum())
    seconds = hour * 3600 + rng.integers(0, 3600, size=n)
    order_ts = days.to_numpy()[day_idx] + seconds.astype("timedelta64[s]")

    pop = rng.lognormal(
        0.0, 0.8, len(restaurants)
    )  # restaurantes populares vendem mais
    rest = restaurants.iloc[
        rng.choice(len(restaurants), size=n, p=pop / pop.sum())
    ].reset_index(drop=True)
    city, category = rest["city"].to_numpy(), rest["category"].to_numpy()

    # Cliente e entregador sempre da mesma cidade do restaurante.
    cust_id = np.zeros(n, dtype=np.int64)
    cour_id = np.zeros(n, dtype=np.int64)
    rain = np.zeros(n, dtype=bool)
    rain_by_city = {c: rng.random(len(days)) < RAIN_PROB[c] for c in CITIES}
    for c in CITIES:
        m = city == c
        k = int(m.sum())
        if k == 0:
            continue
        cust_id[m] = rng.choice(
            customers.loc[customers["city"] == c, "customer_id"].to_numpy(), size=k
        )
        cour_id[m] = rng.choice(
            couriers.loc[couriers["city"] == c, "courier_id"].to_numpy(), size=k
        )
        rain[m] = rain_by_city[c][day_idx[m]]

    vehicle = couriers.set_index("courier_id").loc[cour_id, "vehicle"].to_numpy()
    speed = pd.Series(vehicle).map(SPEED_KMH).to_numpy()
    distance = np.round(np.clip(rng.gamma(2.2, 1.6, n) + 0.4, 0.4, 15.0), 1)
    is_peak = np.isin(hour, PEAK_HOURS)

    prep = np.clip(
        rng.normal(
            pd.Series(category).map(PREP_BASE_MIN).to_numpy() + 4 * is_peak, 4.0
        ),
        5,
        60,
    )
    delivery = (
        distance / speed * 60 * (1 + 0.25 * rain)
        + 3 * is_peak
        + 2 * rain
        + rng.normal(0, 3, n)
    )
    delivery = np.clip(delivery, 3, None)

    p_cancel = np.clip(0.03 + 0.02 * rain + 0.0015 * np.maximum(prep - 30, 0), 0, 0.5)
    canceled = rng.random(n) < p_cancel

    items = np.round(
        np.clip(
            rng.lognormal(np.log(45), 0.5, n)
            * pd.Series(category).map(BASKET_MULT).to_numpy(),
            10,
            600,
        ),
        2,
    )
    fee = np.where(rng.random(n) < 0.15, 0.0, np.round(3.99 + 1.1 * distance, 2))
    discount = np.where(
        rng.random(n) < 0.22,
        np.round(items * rng.choice([0.10, 0.15, 0.20, 0.30], size=n), 2),
        0.0,
    )

    rating_raw = np.clip(
        np.round(
            4.7 - 0.03 * np.maximum(prep + delivery - 45, 0) + rng.normal(0, 0.6, n)
        ),
        1,
        5,
    )
    rated = (rng.random(n) < 0.6) & ~canceled

    df = (
        pd.DataFrame(
            {
                "customer_id": cust_id,
                "restaurant_id": rest["restaurant_id"].to_numpy(),
                "courier_id": cour_id,
                "order_ts": order_ts,
                "city": city,
                "status": np.where(canceled, "canceled", "delivered"),
                "items_total": items,
                "delivery_fee": fee,
                "discount": discount,
                "payment_method": rng.choice(PAYMENTS, size=n, p=PAYMENT_WEIGHTS),
                "distance_km": distance,
                "prep_minutes": np.round(prep, 1),
                "delivery_minutes": pd.Series(np.round(delivery, 1)).where(~canceled),
                "is_raining": rain,
                "customer_rating": pd.Series(
                    rating_raw.astype(int), dtype="Int64"
                ).where(rated),
            }
        )
        .sort_values("order_ts", kind="stable")
        .reset_index(drop=True)
    )
    df.insert(0, "order_id", np.arange(1, n + 1))
    return df


def generate_tables(seed: int = 42, n_orders: int = 60_000) -> dict[str, pd.DataFrame]:
    """Gera as quatro tabelas da v1. Mesma seed => mesmos dados históricos."""

    rng = np.random.default_rng(seed)
    restaurants = _restaurants(rng, 200)
    customers = _customers(rng, 5_000)
    couriers = _couriers(rng, 300)
    orders = _orders(rng, n_orders, restaurants, customers, couriers)
    return {
        "restaurants": restaurants,
        "customers": customers,
        "couriers": couriers,
        "orders": orders,
    }


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Calcula a função logística de forma numericamente estável."""

    values = np.asarray(logits, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -values))


def _calibrate_logit_intercept(
    linear_predictor: np.ndarray,
    target_rate: float,
) -> float:
    """Calibra o intercepto pela média das probabilidades esperadas.

    A calibração utiliza somente o vetor de preditores e a prevalência-alvo.
    Ela ocorre antes da amostragem Bernoulli dos rótulos e não consulta
    resultados observados de cancelamento.

    O intercepto é encontrado por busca binária, mantendo a mesma regra
    probabilística para todos os registros do conjunto gerado.
    """

    values = np.asarray(linear_predictor, dtype=np.float64)

    if values.ndim != 1:
        raise ValueError("'linear_predictor' deve ser um vetor unidimensional.")

    if not np.isfinite(values).all():
        raise ValueError("'linear_predictor' deve conter somente valores finitos.")

    if (
        isinstance(target_rate, bool)
        or not isinstance(target_rate, (int, float, np.integer, np.floating))
        or not np.isfinite(target_rate)
        or not 0.0 < float(target_rate) < 1.0
    ):
        raise ValueError("'target_rate' deve estar estritamente entre zero e um.")

    if values.size == 0:
        return 0.0

    target = float(target_rate)
    lower = -40.0
    upper = 40.0

    for _ in range(100):
        midpoint = (lower + upper) / 2.0
        expected_rate = float(_sigmoid(values + midpoint).mean())

        if expected_rate > target:
            upper = midpoint
        else:
            lower = midpoint

    return (lower + upper) / 2.0


def _orders_v2(
    rng: np.random.Generator,
    n: int,
    restaurants: pd.DataFrame,
    customers: pd.DataFrame,
    couriers: pd.DataFrame,
) -> pd.DataFrame:
    """Gera pedidos v2 com target probabilístico e sinal operacional observável.

    Os efeitos observáveis são construídos exclusivamente com variáveis
    disponíveis ou deriváveis em ORDER_CREATED:

    - cidade;
    - categoria do restaurante;
    - horário e dia da semana;
    - valor dos itens;
    - taxa de entrega;
    - desconto;
    - forma de pagamento;
    - tempo de cadastro do cliente.

    Chuva observada, tempo de preparo realizado e um choque operacional
    aleatório participam do mecanismo gerador como componentes latentes.
    Esses componentes não são adicionados como novas colunas nem utilizados
    como features operacionais pelo classificador.

    A função conserva o schema das quatro tabelas da v1.
    """

    days = pd.date_range(START_DATE, END_DATE, freq="D")
    day_weights = np.where(days.day_of_week.to_numpy() >= 4, 1.25, 1.0)
    day_idx = rng.choice(
        len(days),
        size=n,
        p=day_weights / day_weights.sum(),
    )

    hour = rng.choice(
        24,
        size=n,
        p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum(),
    )
    seconds = hour * 3600 + rng.integers(0, 3600, size=n)
    order_ts = days.to_numpy()[day_idx] + seconds.astype("timedelta64[s]")

    popularity = rng.lognormal(0.0, 0.8, len(restaurants))
    selected_restaurants = restaurants.iloc[
        rng.choice(
            len(restaurants),
            size=n,
            p=popularity / popularity.sum(),
        )
    ].reset_index(drop=True)

    city = selected_restaurants["city"].to_numpy()
    category = selected_restaurants["category"].to_numpy()

    # Cliente e entregador permanecem na cidade do restaurante.
    customer_ids = np.zeros(n, dtype=np.int64)
    courier_ids = np.zeros(n, dtype=np.int64)
    raining = np.zeros(n, dtype=bool)

    rain_by_city = {
        city_name: rng.random(len(days)) < RAIN_PROB[city_name] for city_name in CITIES
    }

    for city_name in CITIES:
        city_mask = city == city_name
        city_count = int(city_mask.sum())

        if city_count == 0:
            continue

        customer_ids[city_mask] = rng.choice(
            customers.loc[
                customers["city"] == city_name,
                "customer_id",
            ].to_numpy(),
            size=city_count,
        )
        courier_ids[city_mask] = rng.choice(
            couriers.loc[
                couriers["city"] == city_name,
                "courier_id",
            ].to_numpy(),
            size=city_count,
        )
        raining[city_mask] = rain_by_city[city_name][day_idx[city_mask]]

    vehicle = couriers.set_index("courier_id").loc[courier_ids, "vehicle"].to_numpy()
    speed = pd.Series(vehicle).map(SPEED_KMH).to_numpy()

    distance = np.round(
        np.clip(rng.gamma(2.2, 1.6, n) + 0.4, 0.4, 15.0),
        1,
    )
    is_peak = np.isin(hour, PEAK_HOURS)

    prep = np.clip(
        rng.normal(
            pd.Series(category).map(PREP_BASE_MIN).to_numpy() + 4 * is_peak,
            4.0,
        ),
        5,
        60,
    )

    delivery = (
        distance / speed * 60 * (1 + 0.25 * raining)
        + 3 * is_peak
        + 2 * raining
        + rng.normal(0, 3, n)
    )
    delivery = np.clip(delivery, 3, None)

    # Variáveis transacionais conhecidas no momento ORDER_CREATED.
    items = np.round(
        np.clip(
            rng.lognormal(np.log(45), 0.5, n)
            * pd.Series(category).map(BASKET_MULT).to_numpy(),
            10,
            600,
        ),
        2,
    )

    fee = np.where(
        rng.random(n) < 0.15,
        0.0,
        np.round(3.99 + 1.1 * distance, 2),
    )

    discount = np.where(
        rng.random(n) < 0.22,
        np.round(
            items * rng.choice([0.10, 0.15, 0.20, 0.30], size=n),
            2,
        ),
        0.0,
    )

    payment_method = rng.choice(
        PAYMENTS,
        size=n,
        p=PAYMENT_WEIGHTS,
    )

    # Tempo de cadastro calculado somente a partir de datas anteriores ao pedido.
    signup_by_customer = customers.set_index("customer_id")["signup_date"]
    signup_dates = pd.to_datetime(pd.Series(customer_ids).map(signup_by_customer))
    order_dates = pd.to_datetime(pd.Series(order_ts)).dt.normalize()

    customer_tenure_days = (order_dates - signup_dates).dt.days.to_numpy(
        dtype=np.float64
    )

    day_of_week = days.day_of_week.to_numpy()[day_idx]
    friday_sunday = day_of_week >= 4

    # ---------------------------------------------------------------
    # Componente observável do risco
    # ---------------------------------------------------------------
    # Todos os efeitos abaixo dependem de variáveis disponíveis ou
    # deriváveis no instante em que o pedido é criado.

    city_effect = (
        pd.Series(city).map(V2_CITY_LOG_ODDS_EFFECT).to_numpy(dtype=np.float64)
    )

    category_effect = (
        pd.Series(category).map(V2_CATEGORY_LOG_ODDS_EFFECT).to_numpy(dtype=np.float64)
    )

    payment_effect = (
        pd.Series(payment_method)
        .map(V2_PAYMENT_LOG_ODDS_EFFECT)
        .to_numpy(dtype=np.float64)
    )

    discount_rate = np.divide(
        discount,
        items,
        out=np.zeros_like(items, dtype=np.float64),
        where=items > 0,
    )

    observable_log_odds = (
        0.70 * is_peak.astype(np.float64)
        + 0.30 * friday_sunday.astype(np.float64)
        + city_effect
        + category_effect
        + payment_effect
        + 0.20 * np.log(items / 45.0)
        + 0.22 * ((fee - 5.0) / 5.0)
        + 0.28 * (discount > 0).astype(np.float64)
        + 0.30 * discount_rate
        + 0.34 * ((730.0 - customer_tenure_days) / 365.0)
    )

    # ---------------------------------------------------------------
    # Componentes latentes do mecanismo gerador
    # ---------------------------------------------------------------
    # Chuva observada e preparo realizado influenciam a probabilidade
    # geradora, mas não são disponibilizados como features ORDER_CREATED.
    # O choque aleatório representa variação operacional não observada.

    latent_weather_effect = 0.40 * raining.astype(np.float64)
    latent_prep_effect = 0.035 * np.maximum(prep - 30.0, 0.0)
    latent_operational_noise = rng.normal(0.0, 0.25, n)

    linear_predictor = (
        observable_log_odds
        + latent_weather_effect
        + latent_prep_effect
        + latent_operational_noise
    )

    # O intercepto é calibrado sobre probabilidades esperadas, antes
    # de sortear os rótulos. Nenhum rótulo é utilizado na calibração.
    intercept = _calibrate_logit_intercept(
        linear_predictor,
        V2_TARGET_CANCELLATION_RATE,
    )

    cancellation_probabilities = _sigmoid(linear_predictor + intercept)

    canceled = rng.random(n) < cancellation_probabilities

    # A probabilidade individual não é persistida no DataFrame.
    # O consumidor recebe apenas o resultado observado do processo.
    rating_raw = np.clip(
        np.round(
            4.7 - 0.03 * np.maximum(prep + delivery - 45, 0) + rng.normal(0, 0.6, n)
        ),
        1,
        5,
    )
    rated = (rng.random(n) < 0.6) & ~canceled

    dataframe = (
        pd.DataFrame(
            {
                "customer_id": customer_ids,
                "restaurant_id": selected_restaurants["restaurant_id"].to_numpy(),
                "courier_id": courier_ids,
                "order_ts": order_ts,
                "city": city,
                "status": np.where(canceled, "canceled", "delivered"),
                "items_total": items,
                "delivery_fee": fee,
                "discount": discount,
                "payment_method": payment_method,
                "distance_km": distance,
                "prep_minutes": np.round(prep, 1),
                "delivery_minutes": pd.Series(np.round(delivery, 1)).where(~canceled),
                "is_raining": raining,
                "customer_rating": pd.Series(
                    rating_raw.astype(int),
                    dtype="Int64",
                ).where(rated),
            }
        )
        .sort_values("order_ts", kind="stable")
        .reset_index(drop=True)
    )

    dataframe.insert(0, "order_id", np.arange(1, n + 1))

    return dataframe


def generate_tables_v2(
    seed: int = 42,
    n_orders: int = 60_000,
) -> dict[str, pd.DataFrame]:
    """Gera as quatro tabelas do Synthetic Delivery Dataset v2.

    A estrutura das tabelas permanece compatível com a v1, mas o mecanismo
    de cancelamento é independente e utiliza fatores operacionais observáveis
    em ORDER_CREATED, além de componentes latentes posteriores.

    A mesma seed e a mesma quantidade de pedidos produzem exatamente as
    mesmas tabelas. O volume esperado de cancelamentos é calibrado para
    aproximadamente 3,6%, com variação natural da amostragem Bernoulli.

    Esta função não grava arquivos nem modifica o banco da v1.
    """

    rng = np.random.default_rng(seed)

    restaurants = _restaurants(rng, 200)
    customers = _customers(rng, 5_000)
    couriers = _couriers(rng, 300)

    orders = _orders_v2(
        rng,
        n_orders,
        restaurants,
        customers,
        couriers,
    )

    return {
        "restaurants": restaurants,
        "customers": customers,
        "couriers": couriers,
        "orders": orders,
    }
