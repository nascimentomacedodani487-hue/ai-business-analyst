# Etapa 12 — Clustering e detecção de anomalias

**Projeto:** AI Business Analyst\
**Dataset:** Synthetic Delivery Dataset v2\
**Status:** concluída — experimentos executados, relatórios persistidos e integridade verificada

## 1. Objetivo

A Etapa 12 implementou e avaliou duas frentes de aprendizado não supervisionado e diagnóstico operacional:

- segmentação de restaurantes a partir de perfis operacionais;
- detecção de anomalias nos resíduos de um modelo de duração de entrega.

A etapa também contemplou baselines, interpretação, persistência dos relatórios em JSON, metadados de rastreabilidade, verificação SHA-256, reconstrução dos contratos e testes automatizados.

## 2. Identidade e integridade do dataset

| Propriedade | Valor |
|---|---|
| Nome | Synthetic Delivery Dataset |
| Versão | `v2` |
| Fingerprint SHA-256 | `37f33301bba76242251e388a500233722ccf6497e0b86c445a30039d9e29014f` |
| Pedidos | 60.000 |
| Restaurantes | 200 |
| Clientes | 5.000 |
| Entregadores | 300 |

O fingerprint foi validado antes da execução do clustering e novamente durante a análise de anomalias. A função de detecção também validou a identidade do dataset e os relacionamentos dos pedidos do holdout com os restaurantes.

## 3. Etapa 12.1 — Clustering de restaurantes

### 3.1 Preparação dos perfis

Foram construídos perfis operacionais agregados por restaurante. A matriz utilizada no clustering contém 11 features:

1. `log1p_total_orders`
2. `cancellation_rate`
3. `avg_delivery_minutes`
4. `median_delivery_minutes`
5. `p90_delivery_minutes`
6. `avg_prep_minutes`
7. `p90_prep_minutes`
8. `avg_distance_km`
9. `log1p_avg_items_total`
10. `discount_order_rate`
11. `mean_discount_rate`

Foi aplicado `RobustScaler`. Identificadores, nomes, cidades e categorias comerciais não foram utilizados como features. A categoria comercial foi mantida exclusivamente como referência externa para o cálculo do Adjusted Rand Index (ARI).

A construção valida valores ausentes, valores não finitos, chaves duplicadas e consistência entre pedidos e restaurantes. Não foi necessário aplicar imputação ao dataset v2: as features utilizadas não apresentaram valores ausentes ou não finitos.

### 3.2 Comparação de algoritmos e seleção

Foram comparados:

- K-Means, com `n_init=20`;
- Agglomerative Clustering, linkage Ward;
- quantidades de clusters de 2 a 10;
- semente aleatória `42`;
- estabilidade por 10 subamostras sem reposição, cada uma com 80% dos restaurantes e novo ajuste do scaler.

A seleção entre os candidatos de clustering utilizou prioritariamente o maior Silhouette Score. Os desempates foram resolvidos pelo menor Davies-Bouldin, maior Calinski-Harabasz, menor quantidade de clusters e nome do algoritmo. O ARI foi uma métrica externa descritiva e não participou da seleção.

**Resultado selecionado: K-Means com 6 clusters.**

| Métrica | Resultado |
|---|---:|
| Silhouette Score | 0,188937 |
| Adjusted Rand Index (ARI) | 0,302778 |
| Davies-Bouldin | 1,4993 |
| Calinski-Harabasz | 33,11 |
| Estabilidade ARI média | 0,523528 |
| Estabilidade ARI desvio-padrão | 0,1426 |
| Restaurantes | 200 |

Os resultados indicam estrutura de agrupamento moderada, não uma separação perfeita. O ARI de aproximadamente 0,303 mostra concordância limitada a moderada com as categorias comerciais de referência; essas categorias não foram usadas para treinar o clustering.

### 3.3 Baselines

Foram mantidos dois baselines para contextualizar os agrupamentos:

| Abordagem | Grupos | ARI | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---:|---:|---:|---:|---:|
| K-Means selecionado | 6 | 0,3028 | 0,1889 | 1,4993 | 33,11 |
| Segmentação por cidade | 5 | 0,0026 | -0,0577 | 8,2238 | 4,53 |
| Regras operacionais | 4 | 0,0268 | -0,0134 | 3,6852 | 11,34 |

O baseline geográfico utiliza a cidade como atribuição de grupo. O baseline por regras utiliza limiares calculados nos quartis dos perfis:

- `total_orders_q25 = 113,75`;
- `total_orders_q75 = 386,25`;
- `cancellation_rate_q75 = 0,047891`;
- `avg_delivery_minutes_q75 = 13,068177`.

A regra `operational_attention` tem prioridade: cancelamento ou duração média de entrega no quartil superior. Os demais restaurantes são segmentados em baixo volume, alto volume ou volume regular.

| Segmento por regras | Restaurantes | Participação |
|---|---:|---:|
| `operational_attention` | 82 | 41,0% |
| `regular_volume` | 56 | 28,0% |
| `high_volume` | 37 | 18,5% |
| `low_volume` | 25 | 12,5% |

Os baselines são referências operacionais e não influenciaram a seleção do algoritmo K-Means/Agglomerative.

### 3.4 Leitura dos clusters selecionados

A interpretação dos perfis observados no K-Means com seis clusters foi:

| Cluster | Restaurantes | Características observadas |
|---|---:|---|
| 0 | 52 | Predomínio de Dessert (63,5%) e Healthy (32,7%); média de 346,7 pedidos; preparo médio de 14,86 minutos; cancelamento de 2,2%. |
| 1 | 15 | Menor volume médio, 129,7 pedidos; preparo médio de 21,56 minutos; ticket médio de 62,37; maior presença de Japanese (33,3%). |
| 2 | 23 | Maior presença de Brazilian (39,1%); entrega média de 13,34 minutos; distância média de 4,09 km; preparo médio de 21,67 minutos. |
| 3 | 18 | Todos classificados como Grocery; ticket médio de 112,1; preparo médio de 15,66 minutos. |
| 4 | 30 | Maior duração média de entrega, 13,52 minutos; concentração de 60% em Recife e Belo Horizonte. |
| 5 | 62 | Maior volume médio, 374,4 pedidos; preparo médio de 23,42 minutos; predominância de Brazilian, Japanese e Pizza. |

Essas descrições são interpretações dos perfis agregados, não relações causais. Devem ser usadas como apoio à investigação e à priorização operacional.

## 4. Etapa 12.2 — Detecção de anomalias nos resíduos

### 4.1 Modelo de duração utilizado

Foi reutilizado o artefato de regressão existente, sem novo treinamento:

| Propriedade | Valor |
|---|---|
| Experimento de referência | `delivery-duration-v2-iforest-20261205-175844` |
| Modelo | `hist_gradient_boosting_gamma` |
| Tipo | Regressão |
| Features | 14 |
| Semente | `42` |
| Treino até | 05/11/2025 |
| Início do holdout | 06/11/2025 |
| Fim do holdout | 31/12/2025 |
| Observações no holdout | 8.880 |
| Quantil de calibração do intervalo | 5,780150797028756 |
| Cobertura nominal do intervalo | 90% |
| Amostras de calibração reconstruídas | 9.885 |

O fingerprint do dataset e o SHA-256 do modelo foram verificados antes do carregamento:

`2c6bf3a18bd12fb45ab6c6447d6994536ad796989f61bf17c6700d10d3d31594`

As features retrospectivas estavam desativadas. O modelo foi carregado com a verificação de integridade do `ArtifactStore` e utilizado para inferência (`predict`) sobre o holdout reconstruído. Nenhuma chamada de `fit()` foi executada e os artefatos anteriores de regressão não foram alterados.

### 4.2 Conferência das métricas do holdout

As métricas reconstruídas coincidiram com os resultados anteriormente registrados:

| Métrica | Resultado reconstruído |
|---|---:|
| MAE | 2,937239 |
| RMSE | 3,699650 |
| Registros previstos | 8.880 |

A reconstrução temporal respeitou `holdout_train_end=2025-11-05`, `holdout_start=2025-11-06` e `holdout_end=2025-12-31`. O quantil do intervalo empírico foi recuperado dos metadados do artefato, e o limite inferior foi truncado em zero, conforme a política original.

### 4.3 Definição e métodos

O resíduo foi definido como:

`residual_minutes = observed_minutes - predicted_minutes`

Foram executados quatro detectores:

- **Z-score:** limiar 3,0;
- **IQR:** multiplicador 1,5;
- **MAD:** limiar robusto 3,5;
- **Isolation Forest:** contaminação 1%, 200 estimadores, `max_samples="auto"` e `random_state=42`.

O Isolation Forest foi aplicado aos resíduos assinados. A classificação de anomalia utiliza `decision_function < 0`.

### 4.4 Resultados

| Detector | Registros sinalizados | Taxa no holdout |
|---|---:|---:|
| Z-score | 43 | 0,48% |
| IQR | 110 | 1,24% |
| MAD | 16 | 0,18% |
| Isolation Forest | 89 | 1,00% |
| União dos quatro detectores | 116 | 1,31% |

Sobreposição observada entre os métodos:

- união dos três métodos estatísticos: 110 registros;
- união estatística e Isolation Forest: 116 registros;
- sinalizados tanto pela união estatística quanto pelo Isolation Forest: 83;
- somente pelos métodos estatísticos: 27;
- somente pelo Isolation Forest: 6;
- concordância simultânea dos quatro detectores: 16.

O Isolation Forest sinalizou 50 resíduos positivos e 39 negativos. A análise produziu cinco resumos por cidade e 200 resumos por restaurante.

### 4.5 Limitação metodológica

Os limiares de Z-score, IQR e MAD e o Isolation Forest foram ajustados sobre a própria distribuição de resíduos do holdout. Trata-se de diagnóstico retrospectivo e exploratório. Os resultados não representam uma calibração operacional feita antes do período monitorado e não devem ser interpretados como alertas em produção sem uma etapa específica de calibração temporal.

## 5. Etapa 12.3 — Comparação de baselines

A comparação de clustering contemplou K-Means, Agglomerative Ward, baseline geográfico por cidade e segmentação por regras operacionais. A seleção de clustering foi feita pelas métricas internas e não pelo ARI externo.

A detecção de anomalias comparou Z-score, IQR e MAD com Isolation Forest. A união dos detectores foi reportada separadamente da contagem individual de cada método, evitando somar sinalizações sobrepostas como se fossem pedidos distintos.

Para regressão, a avaliação do holdout foi confrontada com os resultados históricos de MAE e RMSE antes de liberar a persistência dos relatórios de anomalias.

## 6. Etapa 12.4 — Persistência e rastreabilidade dos relatórios

Os relatórios foram persistidos separadamente dos modelos, em diretórios próprios por identificador:

```text
data/ml/reports/
├── restaurant_clustering/
│   └── restaurant-clustering-v2-20261207T024917Z/
│       ├── report.json
│       └── metadata.json
└── residual_anomalies/
    └── residual-anomalies-v2-20261207T024917Z/
        ├── report.json
        └── metadata.json