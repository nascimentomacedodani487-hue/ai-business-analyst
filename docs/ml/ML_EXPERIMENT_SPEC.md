# AI Business Analyst — Especificação Técnica do Subsistema de Machine Learning

**Versão do projeto:** 0.1.0

**Status:** Subsistema ML modular implementado; Etapa 11c concluída em termos de integração experimental, ablação, testes e validação global. Consolidação documental registrada nesta revisão.

**Dataset principal:** Synthetic Delivery Dataset · 2025

**Banco de dados principal:** `data/delivery.duckdb`

**Última revisão:** 03/12/2026

---

# 1. Objetivo e escopo

Este documento descreve a arquitetura, os contratos técnicos, as premissas metodológicas e o estado de implementação do subsistema de Machine Learning do AI Business Analyst.

O subsistema foi desenvolvido para permitir:

- Preparação e validação de conjuntos de dados.
- Definição e controle da disponibilidade temporal das features.
- Divisão temporal e avaliação de modelos.
- Comparação com baselines.
- Regressão, previsão de demanda e classificação.
- Cálculo de métricas específicas de Machine Learning.
- Registro persistente de experimentos.
- Persistência, validação e recuperação de artefatos de modelos.
- Execução de experimentos temporais independentes por tipo de problema.
- Comparação de perfis de features por meio de estudos de ablação.

A implementação mantém o subsistema de ML separado da aplicação analítica principal e preserva o DuckDB original como fonte de dados.

## 1.1. Limites atuais

A existência dos módulos de ML não significa que todas as funcionalidades estejam disponíveis como recursos operacionais do produto.

O estado atual deve ser interpretado da seguinte maneira:

- Os módulos técnicos do pacote ML estão implementados.
- Os contratos de dados, experimentos, histórico e artefatos estão definidos.
- Existem executores específicos para regressão de duração da entrega, regressão do tempo de preparo e classificação de cancelamentos.
- Os testes específicos e integrados dos módulos relacionados às etapas implementadas foram aprovados.
- A validação independente da regressão do tempo de preparo foi concluída com uma segunda seed de geração.
- O estudo de ablação da classificação de cancelamentos foi executado com os perfis baseline e `cancellation_engineered`.
- A integração do feature engineering ao executor de classificação foi implementada com o baseline mantido como padrão.
- A validação global de 03/12/2026 aprovou 3.029 testes automatizados, com Ruff aprovado e 131 arquivos já formatados.
- A orquestração completa de todos os experimentos por um fluxo central de CLI ainda precisa ser consolidada.
- A integração com a API principal ainda não foi realizada.
- A interface frontend ainda não disponibiliza uma área operacional de ML.
- Não existe disponibilização geral dos modelos por um endpoint `/ml`.
- Os experimentos documentados utilizam dados sintéticos e não representam evidências de desempenho em operações reais.

Os resultados de testes direcionados e globais devem ser identificados com suas respectivas datas, escopos e configurações. Uma execução anterior da suíte não deve ser confundida com outra realizada posteriormente.

Os resultados experimentais devem permanecer associados às suas respectivas versões de dataset, configurações, fingerprints, períodos de avaliação e limitações metodológicas.

---

# 2. Estado atual dos dados

## 2.1. Estrutura confirmada do dataset principal

| Tabela | Registros |
|---|---:|
| `orders` | 60.000 |
| `customers` | 5.000 |
| `restaurants` | 200 |
| `couriers` | 300 |

Características do dataset principal:

- 57.828 pedidos entregues.
- 2.172 pedidos cancelados.
- Taxa de cancelamento: aproximadamente 3,62%.
- Período: 01/01/2025 a 31/12/2025.
- Cinco cidades.
- 365 dias observados por cidade.
- Seed de geração: 42.

A equivalência entre o DuckDB local e o gerador foi confirmada para as quatro tabelas.

A tabela `customers` inicialmente apresentou divergência por representação dos tipos de data. Os 5.000 registros foram posteriormente comparados e confirmados como idênticos após normalização.

Esses números representam a base principal gerada com seed 42. Não devem ser reutilizados como contagens das bases independentes geradas com outras seeds.

O estudo de ablação da classificação descrito na seção 7.6.4 utilizou especificamente o dataset v2, identificado pelo seguinte fingerprint:

`37f33301bba76242251e388a500233722ccf6497e0b86c445a30039d9e29014f`

Essa identificação deve ser considerada ao comparar seus resultados com outros experimentos históricos.

## 2.2. Colunas relevantes

**Orders:**

- `order_id`
- `customer_id`
- `restaurant_id`
- `courier_id`
- `order_ts`
- `city`
- `status`
- `items_total`
- `delivery_fee`
- `discount`
- `payment_method`
- `distance_km`
- `prep_minutes`
- `delivery_minutes`
- `is_raining`
- `customer_rating`

**Restaurants:**

- `restaurant_id`
- `name`
- `category`
- `city`
- `avg_rating`

**Couriers:**

- `courier_id`
- `city`
- `vehicle`

**Customers:**

- `customer_id`
- `city`
- `signup_date`

## 2.3. Preservação dos dados originais

O subsistema utiliza o DuckDB original como fonte de dados, sem alterar sua estrutura para executar experimentos.

O acesso aos dados para preparação dos conjuntos de ML é realizado por meio do módulo `datasets.py`, com conexão de leitura.

Qualquer ampliação futura da estrutura de dados deverá ser tratada por meio de uma versão específica do dataset, sem modificar silenciosamente os registros históricos da versão original.

Os experimentos com seeds independentes podem utilizar tabelas geradas em memória, encapsuladas em `DeliveryDataset`, com metadados e fingerprints próprios.

Essa abordagem permite validar a estabilidade dos modelos sem recriar o banco principal.

---

# 3. Características do gerador sintético

Os dados foram construídos com padrões deliberados:

- Sexta, sábado e domingo possuem peso maior na geração de pedidos.
- Horários de almoço e jantar apresentam maior concentração.
- Chuva aumenta a duração de entrega e pode influenciar a geração de cancelamentos.
- Categorias de restaurantes influenciam tempo de preparo e valor dos pedidos.
- Tipos de veículo possuem velocidades definidas.
- Avaliações tendem a diminuir quando o tempo total aumenta.

A duração de entrega é gerada principalmente por distância, velocidade atribuída ao veículo, chuva, horário de pico e ruído aleatório.

O tempo de preparo é gerado a partir de um valor-base por categoria, um acréscimo associado aos horários de pico e ruído aleatório.

Na versão v2 do gerador, o mecanismo de cancelamento também possui efeitos sintéticos explícitos associados a variáveis disponíveis na criação do pedido, incluindo horário de pico, cidade, categoria do restaurante, método de pagamento, valor dos itens, taxa de entrega e descontos.

Entre esses mecanismos, o horário de pico possui um efeito sintético positivo de aproximadamente `+0.70` na escala de log-odds do cancelamento.

A geração também contempla componentes latentes, como chuva e tempo de preparo, além de ruído aleatório.

Essas relações permitem construir experimentos controlados e avaliar se os modelos conseguem recuperar padrões conhecidos.

Entretanto, os resultados obtidos não devem ser confundidos com relações comprovadas em operações reais. O gerador possui mecanismos determinísticos e simplificações que podem facilitar a aprendizagem dos modelos.

## 3.1. Regra sintética do tempo de preparo

O gerador utiliza a seguinte lógica:

```python
prep = np.clip(
    rng.normal(
        pd.Series(category).map(PREP_BASE_MIN).to_numpy() + 4 * is_peak,
        4.0,
    ),
    5,
    60,
)
```

Os valores-base por categoria são:

| Categoria | Tempo-base |
|---|---:|
| Pizza | 22 min |
| Burger | 17 min |
| Japanese | 25 min |
| Brazilian | 20 min |
| Healthy | 15 min |
| Dessert | 12 min |
| Grocery | 14 min |

Os horários de pico utilizados pelo gerador são:

- 12h.
- 13h.
- 19h.
- 20h.

O resultado é limitado ao intervalo de cinco a sessenta minutos e posteriormente arredondado para uma casa decimal na geração da tabela de pedidos.

Essa estrutura é a principal referência para o experimento de regressão do tempo de preparo.

## 3.2. Limitação da validação sintética

A geração independente com outra seed modifica os registros e as realizações aleatórias, mas preserva a lógica estrutural do gerador.

Consequentemente:

- Uma nova seed permite avaliar estabilidade diante de diferentes amostras sintéticas.
- Uma nova seed não equivale a uma mudança de distribuição real.
- A proximidade entre resultados de duas seeds não comprova generalização para operações comerciais distintas.
- Os mecanismos conhecidos do gerador devem ser considerados na interpretação das métricas.
- Uma feature que representa diretamente um mecanismo sintético do target pode apresentar contribuição elevada sem que isso garanta a mesma relação em dados reais.

No estudo de classificação da seção 7.6.4, `is_peak_hour` é especialmente relevante porque representa explicitamente um efeito incluído no gerador v2.

---

# 4. Contrato temporal de disponibilidade das features

A disponibilidade temporal das variáveis é uma das principais restrições metodológicas do subsistema.

Uma variável pode estar presente no banco de dados sem necessariamente estar disponível no momento em que uma previsão seria realizada.

Por isso, cada feature deve declarar:

- Nome.
- Fonte.
- Momento de disponibilidade.
- Modo de disponibilidade.
- Descrição.

Essas informações são representadas pelos contratos de `FeatureDefinition`, `PredictionMoment` e `FeatureAvailabilityMode`, definidos em `schemas.py`.

O módulo `features.py` mantém o catálogo de features e suas definições de disponibilidade.

## 4.1. Estágio A — criação do pedido

Disponíveis ou potencialmente disponíveis:

- Data e hora do pedido.
- Cidade.
- Restaurante selecionado.
- Itens e valores.
- Método de pagamento.
- Categoria do restaurante.
- Distância calculada, caso a rota já tenha sido estabelecida.
- Condição meteorológica prevista, caso exista integração apropriada.

A disponibilidade de distância precisa ser comprovada em relação ao processo operacional.

A avaliação média do restaurante também exige cautela: sua presença no cadastro não comprova que o valor histórico utilizado estava disponível no instante de criação de cada pedido.

## 4.2. Estágio B — entregador atribuído ou saída do restaurante

Potencialmente disponíveis:

- Tipo de veículo.
- Distância.
- Informações de preparo concluído.
- Hora efetiva de saída.
- Condição meteorológica observada no instante.

O banco atual não registra todos esses eventos.

Consequentemente, features associadas a esse estágio devem ser tratadas como condicionais até que o instante real de disponibilidade seja comprovado.

## 4.3. Estágio C — entrega concluída

Informações posteriores:

- Duração real da entrega.
- Status final.
- Avaliação do cliente.

Essas variáveis podem servir como alvo, histórico ou avaliação, mas não como preditoras de eventos anteriores.

## 4.4. Restrições específicas

| Feature | Disponibilidade | Tratamento |
|---|---|---|
| `order_ts` | Criação do pedido | Disponível |
| `city` | Criação do pedido | Disponível |
| `items_total` | Criação do pedido | Disponível |
| `delivery_fee` | Criação do pedido | Disponível |
| `discount` | Criação do pedido | Disponível |
| `payment_method` | Criação do pedido | Disponível |
| `restaurant_category` | Criação do pedido | Disponível |
| `is_peak` | Derivada de `order_ts` | Disponível |
| `distance_km` | Depende do cálculo da rota | Condicional |
| `vehicle` | Após atribuição do entregador | Condicional |
| `prep_minutes` | Após conclusão do preparo | Target ou informação posterior; não usar como preditora em `ORDER_CREATED` |
| `is_raining` | Estado meteorológico realizado | Retrospectiva no dataset atual |
| `restaurant_avg_rating` | Disponibilidade histórica não comprovada | Pendente de validação temporal |
| `delivery_minutes` | Após entrega | Variável-alvo |
| `customer_rating` | Após entrega | Proibida como preditora |
| `status` | Resultado final | Usar somente como seleção ou alvo |
| IDs | Identificadores | Não utilizar diretamente como preditores |

O treinamento deverá recusar features incompatíveis com o instante de previsão configurado, salvo quando houver autorização explícita para experimentos retrospectivos.

A opção `allow_retrospective_features` deve ser interpretada como uma permissão metodológica para experimentação controlada, não como autorização para declarar um resultado retrospectivo como operacional.

## 4.5. Contrato específico para previsão de preparo

O experimento de tempo de preparo utiliza:

- Momento de previsão: `ORDER_CREATED`.
- Target: `prep_minutes`.
- Features: `restaurant_category` e `is_peak`.

O target é observado posteriormente, mas pode ser utilizado como variável de treinamento e avaliação.

Sua utilização como target não significa que esteja disponível como preditor no instante de criação do pedido.

Todos os pedidos são mantidos no conjunto supervisionado quando possuem target disponível, incluindo entregues e cancelados.

A coluna `order_ts` é mantida exclusivamente para as divisões temporais e não participa da matriz enviada ao estimador.

---

# 5. Experimento de previsão de demanda

## 5.1. Definição do problema

Prever a quantidade de pedidos por cidade e dia.

**Variável-alvo:** quantidade de pedidos criados em cada cidade durante cada dia, incluindo entregues e cancelados.

A estrutura resultante possui:

- 5 cidades.
- 365 dias.
- 1.825 observações.
- Nenhum dia sem pedidos no dataset atual.

A previsão deverá utilizar apenas informações disponíveis antes do período previsto.

## 5.2. Baselines avaliados

Protocolo histórico inicial:

- Treinamento: 01/01/2025 a 05/11/2025.
- Teste: 06/11/2025 a 31/12/2025.
- 309 dias de treinamento.
- 56 dias de teste.
- 1.545 observações de treinamento.
- 280 observações de teste.

Resultados históricos registrados:

| Baseline | MAE | RMSE | WAPE |
|---|---:|---:|---:|
| Média por cidade e dia da semana | 4,410 | 5,709 | 13,457% |
| Sazonal ingênuo (semana anterior) | 6,561 | 8,323 | 20,017% |

A média histórica por cidade e dia da semana apresentou redução de aproximadamente 32,8% no WAPE em relação ao baseline sazonal ingênuo.

Esses valores são referências de experimentos anteriores. Precisam ser reproduzidos pelo fluxo de experimentação consolidado antes de serem utilizados como benchmarks oficiais do subsistema.

O resultado ainda precisa ser confirmado com múltiplas janelas temporais.

## 5.3. Modelos candidatos

A comparação metodológica considera:

1. Média histórica por cidade e dia da semana.
2. Sazonal ingênuo.
3. Regressão de Poisson (GLM).
4. Regressão binomial negativa, caso a dispersão dos dados justifique.
5. Modelos com features de calendário e interações entre cidade e dia da semana.

Não adicionar boosting antes de avaliar os baselines e os modelos estatísticos.

O módulo `forecasting.py` contém os componentes de previsão de demanda implementados para esse conjunto de experimentos.

## 5.4. Features candidatas

- Cidade.
- Dia da semana.
- Dia do ano, apenas para experimentos controlados.
- Tendência temporal.
- Histórico de pedidos disponível antes da previsão.
- Variáveis temporais derivadas do calendário.

Não utilizar informações futuras ou agregações calculadas com dados posteriores ao instante de previsão.

Uma possível extensão é a previsão por cidade e hora, condicionada a uma avaliação específica de granularidade, quantidade de observações e protocolo temporal.

## 5.5. Métricas

- MAE.
- RMSE.
- WAPE.

A comparação deve ser realizada globalmente e por cidade.

Não utilizar divisão aleatória para avaliar previsão temporal.

A avaliação deverá utilizar as mesmas janelas e os mesmos critérios para todos os modelos comparados.

---

# 6. Experimento de regressão de duração da entrega

## 6.1. Definição do problema

Prever `delivery_minutes` para pedidos entregues.

Existem 57.828 registros com duração conhecida na base principal gerada com seed 42.

O significado do alvo é o tempo de entrega após a saída do restaurante.

**Limitação:** o dataset não possui timestamp de atribuição do entregador, preparação concluída ou saída do restaurante.

Portanto, o alvo não representa automaticamente um ETA operacional completo.

O modelo permanece experimental até que seja definido um instante de inferência coerente com a disponibilidade das features.

## 6.2. Experimentos históricos

Separação temporal inicial:

- Treinamento: janeiro a 05/11/2025.
- Teste: 06/11/2025 a 31/12/2025.
- 49.012 registros de treinamento.
- 8.816 registros de teste.

Resultados históricos:

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Média constante | 6,0680 | 8,0448 | aproximadamente 0 |
| Linear aditiva com chuva | 2,7350 | 3,5604 | 0,8041 |
| Interações veículo × distância, sem chuva | 2,7861 | 3,5237 | 0,8081 |
| Interações veículo × distância, com chuva | 2,2870 | 2,8570 | 0,8739 |

O modelo com interações e chuva reduziu o MAE em aproximadamente 62,3% em relação à média constante.

Esses números devem permanecer identificados como resultados experimentais históricos até serem reproduzidos com o fluxo atual de treinamento, divisão temporal e persistência de resultados.

## 6.3. Validação temporal expansiva

Foram registradas quatro janelas históricas:

| Teste | MAE sem chuva | MAE com chuva |
|---|---:|---:|
| Setembro | 2,7587 | 2,2742 |
| Outubro | 2,7831 | 2,2665 |
| Novembro | 2,8628 | 2,2811 |
| Dezembro | 2,7560 | 2,2978 |

Resultado consolidado:

| Métrica | Sem chuva | Com chuva |
|---|---:|---:|
| MAE | 2,7895 | 2,2798 |
| RMSE | 3,5227 | 2,8541 |
| P90 absoluto | 5,7552 | 4,6856 |

Foram avaliadas 19.450 previsões em quatro janelas temporais.

A inclusão da chuva reduziu o MAE em todas as quatro janelas, com melhoria média registrada de 18,27%.

## 6.4. Resultados segmentados

O modelo com chuva apresentou melhora nos segmentos avaliados.

Exemplos históricos de MAE:

| Segmento | Sem chuva | Com chuva |
|---|---:|---:|
| Belo Horizonte | 2,601 | 2,284 |
| Curitiba | 2,737 | 2,318 |
| Recife | 2,871 | 2,282 |
| Rio de Janeiro | 2,821 | 2,290 |
| São Paulo | 2,830 | 2,274 |
| Bicicleta | 3,222 | 2,368 |
| Carro | 2,883 | 2,372 |
| Moto | 2,676 | 2,256 |

Esses resultados são referências retrospectivas do conjunto de dados sintético, não estimativas garantidas de desempenho operacional.

## 6.5. Limitação da variável chuva

`is_raining` é constante por cidade e dia, conforme confirmado nas 1.825 combinações de cidade e data.

O campo representa o estado meteorológico realizado naquele dia, não uma previsão meteorológica registrada no instante de inferência.

Consequentemente:

- Modelo sem chuva: referência mais conservadora para uma avaliação sem essa informação.
- Modelo com chuva: experimento retrospectivo com informação meteorológica realizada.

O MAE de 2,2798 minutos não deve ser anunciado como desempenho operacional disponível sem restrições.

Uma evolução futura poderá integrar previsão meteorológica registrada com timestamp de consulta, preservando a informação que estaria disponível no instante real da previsão.

## 6.6. Features candidatas

| Feature | Regra |
|---|---|
| `distance_km` | Condicional à disponibilidade da rota |
| `vehicle` | Somente após atribuição do entregador |
| `order_ts` | Disponível no pedido, mas não equivale à saída |
| `is_raining` | Retrospectiva no dataset atual |
| `prep_minutes` | Somente quando o preparo estiver concluído e disponível |
| `delivery_minutes` | Variável-alvo |
| `customer_rating` | Informação posterior, proibida |
| `status` | Utilizada para selecionar pedidos entregues |
| IDs | Não utilizar diretamente |

O modelo inicial deverá utilizar somente features compatíveis com seu instante de inferência.

A inclusão de chuva será mantida como comparação retrospectiva até existir uma feature meteorológica operacional.

## 6.7. Métricas

- MAE.
- RMSE.
- R².
- P90 do erro absoluto.
- Erros por cidade.
- Erros por veículo.
- Erros por condição climática.

Também devem ser avaliadas previsões negativas, distribuição dos resíduos e possíveis intervalos preditivos.

---

# 7. Experimento de classificação de cancelamento

## 7.1. Definição

Prever a probabilidade de cancelamento de um pedido.

Distribuição da base principal:

- 2.172 cancelados.
- 57.828 entregues.
- Prevalência positiva: aproximadamente 3,62%.

O problema possui forte desbalanceamento de classes.

## 7.2. Problemas identificados

Todos os pedidos cancelados apresentam:

- `delivery_minutes` nulo.
- `customer_rating` nulo.

Além disso:

- 23.068 entregas concluídas também não possuem avaliação.
- `courier_id` está preenchido inclusive nos pedidos cancelados.
- O momento da atribuição do entregador não está registrado.
- `prep_minutes` influencia diretamente a geração do cancelamento.

O classificador não deverá utilizar informações posteriores ao instante da previsão.

A presença de `courier_id` ou de outra variável no registro não comprova, isoladamente, que ela estava disponível quando a previsão seria realizada.

## 7.3. Definição preliminar das features

Para previsão no momento de criação do pedido, considerar:

- `order_ts`.
- `city`.
- `items_total`.
- `delivery_fee`.
- `discount`.
- `payment_method`.
- `distance_km`, caso já esteja disponível.
- Categoria do restaurante.
- Avaliação média do restaurante, após comprovação de disponibilidade histórica.
- Previsão meteorológica, se disponível naquele instante.

Não utilizar:

- `prep_minutes` realizado.
- `delivery_minutes`.
- `customer_rating`.
- `courier_id` ou `vehicle` sem comprovação de disponibilidade no instante previsto.

O executor de classificação aplica uma lista de exclusão explícita às features cuja disponibilidade histórica ainda não foi comprovada. Atualmente, `restaurant_avg_rating` permanece excluída dos dois perfis avaliados.

### 7.3.1. Perfis de features implementados

O `classification_runner.py` disponibiliza dois perfis:

| Perfil | Identificador | Quantidade de features |
|---|---|---:|
| Original | `baseline` | 11 |
| Enriquecido | `cancellation_engineered` | 16 |

O perfil baseline permanece como padrão por compatibilidade e para preservar a referência experimental original.

O perfil enriquecido é habilitado explicitamente por meio do argumento:

`include_cancellation_features=True`

As cinco features experimentais adicionais são:

- `is_peak_hour`
- `is_friday_to_sunday`
- `log_items_total`
- `has_discount`
- `discount_rate`

Todas são derivadas de informações disponíveis em `ORDER_CREATED`.

A implementação mantém `restaurant_avg_rating` excluída nos dois perfis enquanto sua disponibilidade histórica não for comprovada.

O target e o timestamp utilizados na divisão temporal são preservados entre os perfis. A diferença entre os conjuntos é restrita às cinco features adicionais.

A inclusão dessas features não autoriza a utilização de variáveis retrospectivas ou de informações posteriores à criação do pedido.

## 7.4. Modelos candidatos

- Dummy Classifier, utilizado como referência de desempenho.
- Logistic Regression.
- Random Forest, somente se justificado.
- Modelos de boosting em experimentos futuros.

A comparação entre os modelos deve priorizar métricas adequadas ao desbalanceamento de classes.

## 7.5. Métricas

- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- PR-AUC / Average Precision.
- Brier Score.
- Calibração.
- Matriz de confusão.
- Avaliação por custo de erro.
- Precision e Recall em Top-K.
- Lift em Top-K.
- ECE e MCE para diagnóstico da calibração.

Não utilizar somente acurácia.

A prevalência baixa da classe positiva exige atenção especial à PR-AUC, ao recall, à precisão e à calibração das probabilidades.

Os cortes Top-K devem ser definidos separadamente em cada janela temporal, respeitando a quantidade de observações daquele período.

## 7.6. Estado dos experimentos de cancelamento

O projeto possui um executor específico de experimentos temporais de classificação em:

`src/ai_analyst/ml/classification_runner.py`

O executor considera:

- Previsão no instante `ORDER_CREATED`.
- Comparação temporal expansiva.
- Seleção do modelo por Average Precision.
- Seleção de threshold exclusivamente nas previsões de validação.
- Diagnósticos de threshold por janela.
- Diagnósticos de calibração.
- Importância por permutação nas janelas de validação.
- Avaliação única no holdout.
- Persistência de histórico e artefato.

A presença do executor não significa que o problema tenha sinal preditivo suficiente para utilização operacional.

### 7.6.1. Resultado exploratório anterior — seed 42

Experimento registrado:

`cancellation-risk-v1-20261202-225509`

Resultados registrados para o modelo logístico:

| Métrica | Validação | Holdout |
|---|---:|---:|
| Average Precision | 0,03554 | 0,04428 |
| ROC-AUC | 0,5018 | 0,51376 |
| Brier Score | 0,03327 | 0,03714 |
| Recall | 0 | 0 |
| F1 | 0 | 0 |

O resultado mostra capacidade discriminativa muito limitada, próxima de um classificador aleatório em ROC-AUC.

A seleção de threshold em 0,5 produziu F1 e recall iguais a zero no holdout.

Portanto, o modelo não demonstrou utilidade operacional suficiente.

Esse resultado pertence a uma execução exploratória anterior e deve ser interpretado de acordo com sua configuração e protocolo. Não deve ser comparado diretamente com a ablação da seção 7.6.4 sem verificar as diferenças de dataset, features e configuração experimental.

### 7.6.2. Investigação de uma abordagem em duas etapas

Foi avaliada uma abordagem exploratória com sinais provenientes de modelos auxiliares.

A investigação considerou proxies para condições meteorológicas e atraso de preparo.

A abordagem apresentou algum ganho na seed 42, mas não reproduziu essa melhoria na validação independente com seed 43.

Resultados agregados da investigação independente:

| Abordagem | Average Precision média |
|---|---:|
| Baseline | 0,036397 |
| Duas etapas | 0,035417 |

A abordagem em duas etapas foi rejeitada para integração ao executor oficial.

A evidência disponível não sustentou uma melhoria consistente entre as bases.

### 7.6.3. Decisão metodológica anterior

Os primeiros experimentos de classificação apresentaram limitações de capacidade discriminativa e de disponibilidade temporal das variáveis.

O modelo de classificação permanece experimental.

Não há justificativa atual para declarar o modelo como solução operacional de previsão de cancelamento.

A investigação deve priorizar a origem do sinal, a disponibilidade efetiva das variáveis e a representatividade do processo gerador.

Não utilizar chuva realizada ou tempo de preparo realizado como se fossem features disponíveis no instante de criação do pedido.

### 7.6.4. Estudo de ablação de feature engineering — dataset v2, seed 42

Em 03/12/2026, foi executado um estudo comparativo entre os perfis `baseline` e `cancellation_engineered`.

O objetivo foi verificar se as cinco features experimentais adicionavam capacidade preditiva ao classificador de cancelamentos, preservando as mesmas observações, janelas temporais, modelos e critérios de avaliação.

#### Identificação do experimento

| Propriedade | Valor |
|---|---|
| Dataset | Synthetic Delivery Dataset v2 |
| Seed de geração | 42 |
| Seed dos estimadores | 42 |
| Fingerprint | `37f33301bba76242251e388a500233722ccf6497e0b86c445a30039d9e29014f` |
| Total de pedidos no dataset | 60.000 |
| Perfil original | `baseline` |
| Features baseline | 11 |
| Perfil experimental | `cancellation_engineered` |
| Features enriquecidas | 16 |
| Novas features | 5 |
| Modelos comparados | Dummy Classifier e Logistic Regression |
| Calibração | 10 bins uniformes |
| Grade de thresholds | 0.000 a 1.000, resolução 0.001 |
| Repetições de permutation importance | 10 |
| Data de execução | 03/12/2026 |

A feature `restaurant_avg_rating` permaneceu excluída dos dois perfis.

As cinco features adicionadas ao perfil experimental foram:

| Feature | Derivação |
|---|---|
| `is_peak_hour` | Indicador de horário de pico |
| `is_friday_to_sunday` | Indicador de sexta-feira a domingo |
| `log_items_total` | Transformação logarítmica do valor dos itens |
| `has_discount` | Indicador de existência de desconto |
| `discount_rate` | Relação entre desconto e valor dos itens |

O estudo preservou o mesmo target e os mesmos timestamps nos dois perfis.

#### Protocolo temporal

A avaliação utilizou duas janelas de validação expansiva:

| Janela | Treinamento | Validação |
|---|---:|---:|
| Setembro de 2025 | 39.813 | 5.010 |
| Outubro de 2025 | 44.823 | 5.181 |

Os períodos de teste foram:

| Janela | Início | Fim |
|---|---|---|
| 1 | 01/09/2025 | 30/09/2025 |
| 2 | 01/10/2025 | 31/10/2025 |

A segunda janela utiliza treinamento expandido, incorporando as observações anteriores ao seu período de validação.

As partições foram idênticas para os dois perfis.

O dataset disponibilizado ao procedimento de ablação foi limitado a registros anteriores a novembro de 2025.

O holdout de novembro e dezembro não foi utilizado nesta comparação.

O estudo não criou novos registros no histórico de experimentos nem publicou novos artifacts. Os resultados foram calculados exclusivamente para a análise comparativa de validação.

#### Seleção dos modelos

Os dois modelos foram avaliados em ambos os perfis.

A seleção foi realizada pela média de Average Precision nas duas janelas.

| Perfil | Modelo | Setembro | Outubro | Average Precision média |
|---|---|---:|---:|---:|
| Baseline | Dummy Classifier | 0,031138 | 0,028952 | 0,030045 |
| Baseline | Logistic Regression | 0,063593 | 0,052019 | 0,057806 |
| Enriquecido | Dummy Classifier | 0,031138 | 0,028952 | 0,030045 |
| Enriquecido | Logistic Regression | 0,068525 | 0,066599 | 0,067562 |

A Logistic Regression foi selecionada nos dois perfis.

O Dummy Classifier apresentou resultados idênticos entre os perfis, como esperado, pois não utiliza as features adicionais.

A seleção da Logistic Regression ocorreu pela maior Average Precision média nas duas configurações.

#### Comparação consolidada

As métricas seguintes foram calculadas sobre as previsões agregadas das duas janelas, utilizando o threshold global selecionado para cada perfil.

| Métrica | Baseline | Enriquecido | Variação |
|---|---:|---:|---:|
| Average Precision média | 0,057806 | **0,067562** | +16,9% |
| Average Precision agregada | 0,057274 | **0,066328** | +15,8% |
| ROC-AUC | 0,647722 | **0,689320** | +0,041598 |
| F1 | **0,122056** | 0,119606 | -0,002449 |
| Precision | **0,090764** | 0,077833 | -0,012932 |
| Recall | 0,186275 | **0,258170** | +0,071895 |
| Brier Score | 0,028849 | **0,028686** | -0,000164 |
| ECE | 0,001172 | **0,001137** | -0,000035 |
| MCE | 0,284205 | **0,220376** | -0,063829 |

A Average Precision média apresentou aumento relativo de aproximadamente 16,9%.

A Average Precision agregada apresentou aumento relativo de aproximadamente 15,8%.

O ROC-AUC também melhorou, indicando maior capacidade de ordenação entre exemplos positivos e negativos.

O recall agregado aumentou de 0,186275 para 0,258170. Isso corresponde a um aumento absoluto de aproximadamente 7,19 pontos percentuais e a um ganho relativo de aproximadamente 38,6%.

Entretanto, a precision caiu de 0,090764 para 0,077833, e o F1 apresentou uma pequena redução.

O perfil enriquecido recuperou mais cancelamentos, mas também classificou mais pedidos que não seriam cancelados como positivos.

O Brier Score e o ECE apresentaram pequenas melhorias. O MCE também foi menor no resultado agregado do perfil enriquecido.

Esses indicadores de calibração devem ser interpretados com cautela: os resultados dependem da distribuição das probabilidades e dos bins utilizados, e a existência de uma melhora agregada não elimina diferenças de calibração entre janelas.

#### Comportamento por janela

A melhora da Average Precision ocorreu nas duas janelas:

| Janela | Baseline | Enriquecido | Variação relativa |
|---|---:|---:|---:|
| Setembro | 0,063593 | **0,068525** | +7,75% |
| Outubro | 0,052019 | **0,066599** | +28,02% |

O perfil enriquecido também apresentou ROC-AUC maior nas duas janelas:

| Janela | Baseline | Enriquecido |
|---|---:|---:|
| Setembro | 0,653744 | **0,684333** |
| Outubro | 0,641091 | **0,693928** |

Os resultados sugerem que o ganho de ranking não ficou concentrado em um único mês.

O ganho de outubro foi maior que o observado em setembro, o que também demonstra que a contribuição das features pode variar conforme o período avaliado.

#### Threshold global

Os thresholds selecionados exclusivamente com as previsões agregadas de validação foram:

| Perfil | Threshold |
|---|---:|
| Baseline | 0,060 |
| Enriquecido | 0,058 |

Cada perfil utilizou seu próprio threshold, otimizado pela maximização de F1 nas previsões de validação.

Portanto, as métricas operacionais de F1, precision e recall representam cada perfil sob sua própria configuração selecionada.

O threshold não foi selecionado com base no holdout.

#### Avaliação Top-K

O Top-K foi calculado separadamente em cada janela, utilizando o ranking de probabilidades da respectiva janela.

Posteriormente, os verdadeiros positivos, exemplos selecionados e positivos totais foram agregados.

| Ranking | Perfil | Selecionados | Cancelamentos encontrados | Precision | Recall | Lift |
|---|---|---:|---:|---:|---:|---:|
| 1% | Baseline | 103 | 5 | 0,048544 | 0,016340 | 1,62x |
| 1% | Enriquecido | 103 | **14** | **0,135922** | **0,045752** | **4,53x** |
| 2% | Baseline | 205 | 18 | 0,087805 | 0,058824 | 2,92x |
| 2% | Enriquecido | 205 | **24** | **0,117073** | **0,078431** | **3,90x** |
| 5% | Baseline | 511 | **48** | **0,093933** | **0,156863** | **3,13x** |
| 5% | Enriquecido | 511 | 47 | 0,091977 | 0,153595 | 3,06x |
| 10% | Baseline | 1.020 | 70 | 0,068627 | 0,228758 | 2,29x |
| 10% | Enriquecido | 1.020 | **77** | **0,075490** | **0,251634** | **2,51x** |

O perfil enriquecido apresentou resultados melhores no Top 1%, Top 2% e Top 10%.

No Top 5%, o baseline apresentou resultado ligeiramente superior.

O maior destaque foi o Top 1%: o perfil enriquecido identificou 14 cancelamentos, contra 5 no baseline, mantendo a mesma quantidade de pedidos selecionados.

Esse resultado indica potencial para estratégias que priorizam uma pequena parcela de pedidos de maior risco.

Entretanto, o Top-K deve ser interpretado como um diagnóstico de priorização. O resultado não demonstra, por si só, que uma intervenção operacional evitaria os cancelamentos identificados.

#### Estabilidade da importância por permutação

A importância por permutação foi calculada para a Logistic Regression selecionada, utilizando Average Precision nas duas janelas de validação.

Cada feature foi avaliada com dez repetições.

A importância corresponde à redução do Average Precision após a permutação da feature.

Valores positivos indicam que a permutação prejudicou o desempenho observado. Valores negativos são preservados, pois podem indicar que a permutação melhorou a métrica naquela amostra.

As cinco features experimentais apresentaram os seguintes resultados:

| Feature | Importância média | Ranking médio | Janelas com importância positiva |
|---|---:|---:|---:|
| `is_peak_hour` | **0,013910** | 1,5 | 2/2 |
| `has_discount` | 0,005697 | 4,0 | 2/2 |
| `log_items_total` | 0,004504 | 6,0 | 2/2 |
| `is_friday_to_sunday` | 0,002408 | 10,0 | 1/2 |
| `discount_rate` | 0,000343 | 11,0 | 2/2 |

`is_peak_hour` foi a feature experimental mais importante, com contribuição positiva nas duas janelas e primeiro lugar no ranking de outubro.

`has_discount` e `log_items_total` também apresentaram contribuições positivas nas duas janelas.

`is_friday_to_sunday` apresentou variação de importância entre os períodos, com contribuição positiva em apenas uma das janelas e grande amplitude de ranking.

`discount_rate` apresentou contribuição média pequena, apesar de valores positivos nas duas janelas.

O ranking de importância não deve ser interpretado como uma medida causal.

Features correlacionadas podem compartilhar informação, redistribuindo a importância observada entre variáveis relacionadas. Isso é particularmente relevante para `items_total` e `log_items_total`, assim como para `discount`, `has_discount` e `discount_rate`.

A importância observada também é condicionada ao modelo, à amostra e às duas janelas avaliadas.

#### Interpretação técnica

O estudo indica que o feature engineering adicionou sinal preditivo para a ordenação dos riscos de cancelamento no dataset v2.

O ganho de Average Precision ocorreu nas duas janelas e o ROC-AUC melhorou nos dois períodos.

A principal contribuição individual foi `is_peak_hour`, cuja importância é coerente com o mecanismo sintético de geração do cancelamento na versão v2.

Esse resultado demonstra também uma limitação metodológica importante: a feature representa explicitamente uma regra incorporada ao gerador.

Portanto, o desempenho observado não deve ser interpretado como comprovação de que a mesma magnitude de ganho será obtida em operações reais.

As métricas operacionais apresentam um trade-off:

- O perfil enriquecido recupera mais cancelamentos.
- O perfil enriquecido também produz mais falsos positivos.
- O F1 agregado ficou ligeiramente abaixo do baseline.
- O baseline permaneceu superior em precisão e F1.
- O enriquecido apresentou maior capacidade de ordenação e vantagem em três dos quatro cortes Top-K avaliados.

A quantidade de janelas ainda é limitada a dois meses, e as dez repetições de permutação não substituem uma avaliação estatística independente em múltiplas amostras ou distribuições.

A ablação deve ser tratada como evidência exploratória controlada, não como prova de generalização.

#### Decisão sobre os perfis

A decisão atual é:

| Perfil | Decisão |
|---|---|
| `baseline` | Mantido como padrão do executor |
| `cancellation_engineered` | Disponível como perfil experimental |

Não será feita a substituição automática do baseline.

O perfil enriquecido poderá ser selecionado explicitamente para novos experimentos por meio de `include_cancellation_features=True`.

A escolha entre os perfis deverá considerar a finalidade operacional da classificação, especialmente o custo relativo de falsos positivos e falsos negativos.

A adoção operacional depende de validação adicional, disponibilidade de dados reais e confirmação de que as features mantêm desempenho em outros contextos.

---

# 8. Experimento de regressão do tempo de preparo

## 8.1. Definição do problema

Prever `prep_minutes` no instante `ORDER_CREATED`.

O experimento considera todos os pedidos com target disponível, incluindo entregues e cancelados.

O alvo representa o tempo de preparo em minutos.

O executor utiliza apenas:

- `restaurant_category`;
- `is_peak`.

O horário de pico é derivado do horário do pedido, utilizando exatamente a definição adotada pelo gerador sintético.

## 8.2. Executor implementado

Arquivo:

`src/ai_analyst/ml/preparation_runner.py`

Função pública:

`run_preparation_time_regression_experiment`

O executor é independente dos runners de duração de entrega e classificação de cancelamentos.

Responsabilidades:

1. Validar a configuração e os argumentos.
2. Construir features e target alinhados.
3. Validar a disponibilidade temporal.
4. Construir as janelas de validação expansiva.
5. Comparar baselines e modelos lineares.
6. Selecionar pelo MAE médio.
7. Utilizar RMSE como critério secundário.
8. Ajustar novamente o modelo selecionado antes do holdout.
9. Avaliar o holdout uma única vez.
10. Persistir o pipeline e os metadados.
11. Registrar métricas e configuração no histórico.
12. Reverter a publicação do artefato quando necessário durante o tratamento de falhas.

## 8.3. Modelos comparados

| Grupo | Modelo |
|---|---|
| Baseline | `baseline_mean` |
| Baseline | `baseline_median` |
| Regressão | `linear_regression` |
| Regressão | `ridge` |

A comparação utiliza as mesmas janelas temporais.

A média do MAE por janela constitui o critério primário de seleção.

O RMSE médio é o primeiro critério secundário.

O nome do modelo é usado como desempate determinístico final.

## 8.4. Validação temporal

Janelas configuradas:

| Janela | Período de teste |
|---|---|
| 1 | 01/09/2025 a 30/09/2025 |
| 2 | 01/10/2025 a 31/10/2025 |

A validação é expansiva.

O holdout é separado do período de validação:

| Propriedade | Período |
|---|---|
| Último dia permitido no treinamento | 31/10/2025 |
| Início do holdout | 01/11/2025 |
| Fim do holdout | 31/12/2025 |

Depois da seleção, o modelo é ajustado novamente com todos os registros anteriores ao holdout.

O holdout não participa da seleção dos modelos.

## 8.5. Métricas

São utilizadas:

- MAE.
- RMSE.
- MedAE.
- R².
- WAPE.
- Média dos resíduos.
- Desvio padrão dos resíduos.
- Mínimo e máximo das previsões.

Convenção dos resíduos:

`resíduo = previsão - valor real`

Um resultado médio positivo representa tendência de superestimação.

## 8.6. Resultados exploratórios anteriores — seed 43

A seed 43 foi utilizada em uma investigação exploratória que antecedeu a consolidação do runner definitivo.

Identificação:

| Propriedade | Valor |
|---|---|
| Seed de geração | 43 |
| Pedidos | 60.000 |
| Entregues | 57.858 |
| Cancelados | 2.142 |
| Fingerprint | `f440f9213f7c3aa8782b1ba1a45df71eff41f4f3d0876714ca3008603cf7da63` |
| Features | `restaurant_category`, `is_peak` |

Resultados de validação registrados:

| Modelo | MAE médio | RMSE médio |
|---|---:|---:|
| Baseline de média | 5,0851 | 6,2576 |
| Categoria + horário de pico | 3,2289 | 4,0413 |

Resultados históricos de holdout:

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline de média | 5,07080 | 6,22959 | -0,00021 |
| Categoria + horário de pico | 3,17965 | 3,97988 | 0,59177 |

Diagnósticos registrados para o modelo com features:

| Métrica | Valor |
|---|---:|
| Resíduo médio | 0,04818 min |
| Desvio padrão dos resíduos | 3,97978 min |
| Menor previsão | aproximadamente 12,04 min |
| Maior previsão | aproximadamente 28,98 min |

Os valores da seed 43 são referências do experimento exploratório anterior.

Eles não devem ser tratados como resultados reproduzidos pelo runner consolidado da seed 44.

## 8.7. Validação independente consolidada — seed 44

A segunda base independente foi gerada por:

`generate_tables(seed=44, n_orders=60_000)`

As tabelas foram encapsuladas em `DeliveryDataset`, com metadados e fingerprint próprios.

Não foi necessário recriar ou alterar o DuckDB original.

Identificação:

| Propriedade | Valor |
|---|---|
| ID | `preparation-time-seed44-20261203` |
| Seed de geração | 44 |
| Seed dos estimadores | 42 |
| Pedidos | 60.000 |
| Entregues | 57.876 |
| Cancelados | 2.124 |
| Fingerprint | `c2c4c7ccfe1976ced6ad63fd9f054367b3346718ea144792464f2c783675a281` |
| Modelo selecionado | Ridge |
| Features | `restaurant_category`, `is_peak` |
| Status | `COMPLETED` |

### 8.7.1. Partições temporais

| Propriedade | Quantidade |
|---|---:|
| Registros de treinamento final | 50.042 |
| Registros de holdout | 9.958 |
| Modelos comparados | 4 |
| Janelas de validação | 2 |
| Ajustes de validação | 8 |

Limites observados:

- Último registro de treinamento: 31/10/2025 23:46:01.
- Primeiro registro de holdout: 01/11/2025 00:42:25.
- Último registro de holdout: 31/12/2025 23:41:02.

Não houve sobreposição temporal entre treinamento e holdout.

### 8.7.2. Resultados de validação

| Modelo | MAE médio | RMSE médio |
|---|---:|---:|
| Ridge | 3,1554 | 3,9605 |
| Linear Regression | 3,1554 | 3,9605 |
| Baseline Median | 4,9005 | 6,0590 |
| Baseline Mean | 4,9104 | 6,0558 |

O Ridge foi selecionado com base nos valores internos de precisão completa.

Ridge e Linear Regression apresentam métricas praticamente equivalentes quando arredondadas para quatro casas decimais.

Não há evidência de superioridade prática relevante entre os dois modelos lineares apenas com base nessa diferença.

### 8.7.3. Resultado final do holdout

| Métrica | Resultado |
|---|---:|
| MAE | 3,1987708797 min |
| RMSE | 3,9963202685 min |
| R² | 0,5742776173 |
| Resíduo médio | 0,0192493093 min |
| Desvio padrão dos resíduos | 3,9964745802 min |
| Menor previsão | 11,9485774844 min |
| Maior previsão | 28,9534176522 min |
| Quantidade de previsões | 9.958 |

O R² indica que o modelo explicou aproximadamente 57,43% da variância do target no holdout.

O resíduo médio positivo representa uma superestimação média muito pequena, de aproximadamente 1,15 segundo.

O resultado não significa que os erros individuais sejam necessariamente pequenos. O RMSE permanece próximo de quatro minutos.

### 8.7.4. Comparação entre seeds 43 e 44

| Métrica do holdout | Seed 43 | Seed 44 |
|---|---:|---:|
| MAE | 3,17965 | 3,19877 |
| RMSE | 3,97988 | 3,99632 |
| R² | 0,59177 | 0,57428 |
| Resíduo médio | 0,04818 | 0,01925 |

A diferença relativa de MAE entre as duas execuções é de aproximadamente 0,60%.

A diferença relativa de RMSE é de aproximadamente 0,41%.

Os resultados são próximos, indicando estabilidade diante da variação aleatória entre as duas amostras sintéticas.

Essa comparação deve ser interpretada como evidência de estabilidade dentro do gerador, não como validação em distribuições reais.

A seed 44 é a referência principal para o fluxo consolidado.

### 8.7.5. Persistência

Caminho do histórico:

`data/validation_seed44/history.sqlite3`

Caminho do artefato:

`data/validation_seed44/artifacts/preparation-time-seed44-20261203`

Estrutura publicada:

- `model.joblib`
- `metadata.json`

O artefato contém o pipeline final, os nomes das features, a identificação do dataset e informações de configuração.

O histórico registrou o experimento com status `COMPLETED`.

## 8.8. Conclusão do experimento de preparo

O experimento demonstrou consistência técnica e estabilidade entre duas amostras geradas por seeds diferentes.

As features operacionais utilizadas recuperaram parte relevante da estrutura conhecida do gerador e superaram os baselines nas janelas de validação da seed 44.

A Linear Regression e o Ridge apresentaram desempenho praticamente equivalente.

Não há justificativa atual para introduzir modelos mais complexos somente para tentar obter uma redução marginal de erro.

A próxima evolução deve priorizar diversidade dos dados, mais janelas de validação, análise segmentada e eventual avaliação com dados reais.

A documentação detalhada permanece em:

`docs/ml/PREPARATION_TIME_EXPERIMENT.md`

---

# 9. Arquitetura implementada do subsistema ML

O pacote está localizado em:

`src/ai_analyst/ml/`

A organização atual contém os seguintes módulos:

| Módulo | Responsabilidade |
|---|---|
| `schemas.py` | Contratos, configurações, estados, tarefas e resultados de experimentos |
| `features.py` | Catálogo e definições de features e disponibilidade temporal |
| `targets.py` | Construção de variáveis-alvo supervisionadas |
| `datasets.py` | Acesso, fingerprint e validação dos conjuntos de dados |
| `splitting.py` | Divisão temporal e validação de janelas |
| `preprocessing.py` | Transformações e preparação dos dados para modelos |
| `metrics.py` | Métricas de avaliação de Machine Learning |
| `baselines.py` | Modelos de referência |
| `regression.py` | Modelos de regressão |
| `regression_runner.py` | Orquestração de experimentos de regressão da duração de entrega |
| `preparation_runner.py` | Orquestração de experimentos de regressão do tempo de preparo |
| `forecasting.py` | Componentes de previsão de demanda |
| `classification.py` | Modelos de classificação |
| `classification_runner.py` | Orquestração de experimentos de classificação de cancelamentos |
| `artifacts.py` | Persistência, metadados, integridade e recuperação dos artefatos |
| `history.py` | Histórico persistente de experimentos |
| `serialization.py` | Serialização dos resultados e estruturas de ML |

O arquivo `__init__.py` permanece vazio intencionalmente.

Os módulos podem ser importados diretamente, sem expor automaticamente todos os componentes ou carregar dependências opcionais.

## 9.1. Contratos e validação

`schemas.py` centraliza os contratos usados pelos módulos.

Entre as estruturas previstas estão:

- Configuração de experimentos.
- Definição de features.
- Momento de previsão.
- Modo de disponibilidade.
- Tipos de tarefa.
- Estados do ciclo de vida.
- Resultado de experimentos.

A validação dos contratos deve ocorrer antes da execução dos componentes dependentes.

## 9.2. Preparação dos dados

`datasets.py` preserva o banco original e fornece acesso aos dados necessários aos experimentos.

O módulo também calcula fingerprints para identificar versões dos conjuntos de dados.

`preprocessing.py` concentra as transformações necessárias à preparação dos dados e à compatibilidade com os algoritmos.

A preparação deve evitar conversões implícitas perigosas, valores numéricos não finitos e inconsistências entre os conjuntos de treinamento e avaliação.

O módulo `targets.py` mantém a construção dos alvos supervisionados separada da construção das features.

## 9.3. Divisão temporal

`splitting.py` controla as separações temporais utilizadas na avaliação.

A divisão temporal é obrigatória para problemas em que as observações possuem ordenação cronológica relevante.

Não utilizar divisão aleatória como substituta de uma validação temporal.

Os executores específicos devem controlar a separação de treinamento, validação e holdout de maneira independente.

## 9.4. Modelos e executores

Os módulos específicos mantêm responsabilidades separadas:

- `baselines.py`: referências simples para comparação.
- `regression.py`: modelos de regressão.
- `regression_runner.py`: experimento de duração de entrega.
- `preparation_runner.py`: experimento de tempo de preparo.
- `forecasting.py`: componentes de previsão de demanda.
- `classification.py`: modelos de classificação.
- `classification_runner.py`: experimento de cancelamento.
- `metrics.py`: avaliação dos resultados.

Os executores são responsáveis por coordenar preparação, divisão temporal, treinamento, seleção, avaliação e persistência.

A separação dos runners impede que as particularidades metodológicas de um problema sejam incorporadas indevidamente aos demais.

## 9.5. Orquestração central

A arquitetura possui executores específicos para os experimentos implementados.

Entretanto, ainda não existe um fluxo único e consolidado que orquestre todos os tipos de experimentos por uma CLI geral.

A definição de um executor central deverá considerar:

- Validação da configuração.
- Verificação do dataset e fingerprint.
- Preparação das features.
- Construção do target.
- Divisão temporal.
- Treinamento.
- Avaliação.
- Seleção de modelos.
- Persistência dos resultados.
- Registro do histórico.
- Persistência do artefato, quando aplicável.

O executor central deverá reutilizar os contratos e módulos existentes, sem substituir as responsabilidades metodológicas dos runners específicos.

---

# 10. Persistência, histórico e artefatos

A persistência do subsistema utiliza componentes independentes.

## 10.1. Histórico SQLite

`history.py` implementa um repositório SQLite independente do DuckDB original.

Caminho padrão:

`data/ml/history.sqlite3`

Versão atual do schema:

`HISTORY_SCHEMA_VERSION = 1`

Estados permitidos:

`PENDING → RUNNING → COMPLETED`

`PENDING → RUNNING → FAILED`

`PENDING → RUNNING → CANCELLED`

O histórico registra configurações, métricas, timestamps, informações de falha e caminho do artefato.

A configuração persistida inclui:

- Identificador do experimento.
- Nome.
- Tipo de tarefa.
- Dataset e fingerprint.
- Variável-alvo.
- Momento de previsão.
- Definições de features.
- Algoritmo.
- Seed.
- Versão do gerador.
- Versão do código.
- Hiperparâmetros.
- Permissão para features retrospectivas.

O histórico também controla a evolução dos estados e valida a consistência dos registros recuperados.

## 10.2. Artefatos de modelos

`artifacts.py` implementa o armazenamento de modelos e seus metadados.

A persistência utiliza:

- Arquivo do modelo.
- Metadados JSON.
- Identificação do experimento.
- Tipo de tarefa.
- Features utilizadas.
- Hiperparâmetros.
- Seed.
- Informações de integridade.

O módulo utiliza hash SHA-256 e verificações de integridade para validar os arquivos persistidos.

O carregamento de modelos exige confiança explícita para operações de desserialização com Joblib.

A opção de confiança não deve ser habilitada automaticamente para arquivos desconhecidos.

O armazenamento de artefatos não deve ser confundido com uma camada completa de registro e disponibilização de modelos em produção.

## 10.3. Ciclo de vida e compensação

Os executores devem preservar a consistência entre histórico e artefatos.

Quando uma publicação é concluída, mas a finalização do histórico falha, o executor deve tentar reverter o artefato criado naquela execução.

A operação de rollback deve utilizar a identidade e os metadados exatos da publicação, evitando remover artefatos preexistentes ou divergentes.

Falhas de limpeza devem ser registradas sem substituir a exceção original que iniciou o tratamento.

Os testes de ciclo de vida verificam as transições de estado e os caminhos de compensação.

## 10.4. Limites atuais de reprodutibilidade

A configuração e o histórico atuais contemplam os principais elementos de identificação do experimento.

Entretanto, ainda precisam ser consolidados como informações de primeira classe:

- Definição completa das janelas de treinamento e avaliação.
- Estratégia exata de divisão temporal.
- Versões das dependências utilizadas.
- Identificação do ambiente de execução.
- Relação explícita entre cada artefato e todas as janelas que produziram suas métricas.

O registro de `code_version` e `generator_version` não substitui o registro completo do ambiente.

Esses itens deverão ser considerados na evolução do contrato de experimentos.

---

# 11. Dependências

As dependências específicas de Machine Learning são opcionais.

Grupo configurado no projeto:

`ml`

Dependências declaradas:

- `scikit-learn>=1.9.1`
- `statsmodels>=0.15.0`

A separação permite manter a instalação principal independente das bibliotecas específicas de ML.

A instalação das dependências opcionais não significa que a API ou a interface principal já estejam integradas ao subsistema.

Novas bibliotecas deverão ser adicionadas apenas quando houver uma necessidade metodológica ou técnica justificada.

---

# 12. Reprodutibilidade e critérios de avaliação

Cada experimento deverá identificar, no mínimo:

- Identificador único.
- Dataset e fingerprint.
- Versão do gerador.
- Seed.
- Conjunto de features.
- Definição do alvo.
- Instante de previsão.
- Algoritmo.
- Hiperparâmetros.
- Versão do código.
- Métricas.
- Artefato gerado, quando aplicável.

A evolução do contrato deverá incluir a definição completa das janelas temporais, das versões de dependências e do ambiente de execução.

Nenhum modelo deverá ser declarado melhor apenas com base em uma divisão de teste.

A comparação deve utilizar as mesmas janelas e o mesmo conjunto de observações sempre que possível.

Resultados de experimentos retrospectivos devem ser identificados separadamente daqueles que respeitam o instante de disponibilidade operacional.

Resultados produzidos com dados sintéticos devem ser identificados explicitamente como sintéticos.

Para validações independentes, a seed de geração do dataset deve ser registrada separadamente da seed de treinamento dos estimadores.

A utilização de uma segunda seed de geração não substitui a documentação do fingerprint e das configurações efetivamente executadas.

A comparação de métricas de execuções diferentes deve considerar se os protocolos, as janelas e os pipelines utilizados são equivalentes.

No caso da classificação de cancelamentos, os estudos de ablação devem identificar explicitamente:

- Perfil de features.
- Features originais e adicionais.
- Dataset e fingerprint.
- Modelos comparados.
- Janelas temporais.
- Critério de seleção.
- Threshold utilizado.
- Métricas por janela.
- Métricas agregadas.
- Método de cálculo da importância.
- Limitações da quantidade de janelas.

A comparação entre perfis deve preservar as mesmas observações e divisões temporais, de modo que as diferenças observadas possam ser associadas à alteração do conjunto de features e ao comportamento dos modelos.

---

# 13. Segurança e isolamento

O subsistema deve preservar os limites da aplicação principal.

Princípios:

1. O banco DuckDB original deve permanecer preservado.
2. O histórico de ML deve permanecer independente.
3. A desserialização de artefatos deve exigir confiança explícita.
4. Os experimentos devem validar suas configurações antes da execução.
5. As features devem respeitar o momento de previsão declarado.
6. Os artefatos devem ser verificados antes de serem utilizados.
7. Resultados retrospectivos não devem ser apresentados como resultados operacionais.
8. Experimentos com seeds independentes devem utilizar diretórios e identificadores próprios.
9. A publicação de artefatos não deve sobrescrever silenciosamente resultados anteriores.

A integração futura com a API deverá acrescentar validações de entrada, controle de acesso aos artefatos e tratamento adequado de erros.

---

# 14. Estado de implementação e validação

## 14.1. Registro histórico — 23/11/2026

Em 23/11/2026, a auditoria do subsistema ML foi concluída.

Naquela validação histórica, foram registrados:

| Verificação | Resultado |
|---|---:|
| Testes automatizados | 855 aprovados |
| Tempo de execução | 26,61 segundos |
| Ruff check | Aprovado |
| Ruff format | 25 arquivos formatados |

Esse resultado corresponde à situação do projeto naquela data e não deve ser confundido com a contagem de testes da validação global de dezembro.

## 14.2. Validação da regressão de tempo de preparo — 03/12/2026

A implementação do `preparation_runner.py` passou pela validação específica:

| Verificação | Resultado |
|---|---:|
| Testes coletados | 60 |
| Testes aprovados | 60 |
| Testes reprovados | 0 |
| Tempo | 9,44 segundos |
| Ruff check | Aprovado |
| Ruff format | Aprovado |

Os testes abrangem:

- Construção do conjunto supervisionado.
- Alinhamento de features, target e timestamps.
- Inclusão de pedidos entregues e cancelados.
- Ausência de features retrospectivas.
- Comparação de modelos.
- Seleção de modelos.
- Validação temporal e holdout.
- Métricas e resíduos.
- Persistência no histórico.
- Persistência e carregamento do artefato.
- Validação de argumentos.
- Tratamento de falhas e rollback.

## 14.3. Validação integrada direcionada — 03/12/2026

Foram executados em conjunto os testes de:

- Regressão do tempo de preparo.
- Regressão temporal.
- Runner de duração da entrega.
- Runner de classificação de cancelamentos.
- Ciclo de vida do runner de classificação.

Resultado:

| Verificação | Resultado |
|---|---:|
| Testes aprovados | 171 |
| Falhas | 0 |
| Tempo | 31,28 segundos |

Essa execução demonstrou compatibilidade entre o novo executor de preparo e os módulos selecionados da regressão e classificação.

Não equivale à execução de toda a suíte do projeto.

## 14.4. Validação independente — seed 44

A execução consolidada com seed 44 foi concluída em 03/12/2026.

| Métrica | Resultado |
|---|---:|
| Pedidos | 60.000 |
| Modelo selecionado | Ridge |
| MAE holdout | 3,1988 min |
| RMSE holdout | 3,9963 min |
| R² holdout | 0,5743 |
| Previsões no holdout | 9.958 |
| Status do histórico | `COMPLETED` |

Fingerprint:

`c2c4c7ccfe1976ced6ad63fd9f054367b3346718ea144792464f2c783675a281`

A validação utilizou a seed 44 para gerar os dados e seed 42 para os estimadores.

O artefato e o histórico foram persistidos em diretórios próprios.

## 14.5. Interpretação do estado atual

As validações direcionadas demonstram:

- Integridade dos contratos testados.
- Consistência temporal do experimento de preparo.
- Persistência funcional do modelo e do histórico.
- Compatibilidade com os runners existentes nos módulos executados.
- Estabilidade próxima entre duas amostras sintéticas de seeds diferentes.

Ainda não demonstram:

- Desempenho do modelo em operações reais.
- Generalização para outros processos geradores.
- Disponibilidade operacional dos modelos.
- Compatibilidade com todas as futuras versões do dataset.

A aprovação global da suíte do projeto foi verificada separadamente, conforme registrado na seção 14.6.

## 14.6. Validação global do projeto — 03/12/2026

Após as alterações dos módulos de ML e a formatação dos arquivos pendentes, foi executada a validação global do projeto.

Comandos utilizados:

```powershell
python -m ruff check src tests

python -m ruff format --check src tests

python -m pytest -q
```

Resultados:

| Verificação | Resultado |
|---|---:|
| Ruff check | Aprovado |
| Ruff format | 131 arquivos já formatados |
| Testes automatizados | 3.029 aprovados |
| Testes reprovados | 0 |
| Tempo de execução do Pytest | 130,64 segundos |

A execução terminou com:

`3029 passed in 130.64s`

Essa validação ocorreu após a formatação dos três arquivos anteriormente identificados:

- `src/ai_analyst/data/db.py`
- `src/ai_analyst/data/generate.py`
- `src/ai_analyst/ml/datasets.py`

Os arquivos foram formatados individualmente e aprovados pelas verificações do Ruff.

A validação global confirma que, no estado verificado em 03/12/2026, a suíte completa executada passou sem falhas e os arquivos abrangidos pela verificação de formatação estavam formatados.

Esse resultado comprova a integridade dos testes executados no estado atual do projeto. Não comprova desempenho em dados reais nem disponibilidade operacional dos modelos.

## 14.7. Validação do runner e dos perfis de classificação — 03/12/2026

Após a inclusão do feature engineering opcional no `classification_runner.py`, os testes específicos foram ampliados para verificar os dois perfis.

O arquivo:

`tests/test_ml_classification_runner.py`

foi validado com:

| Verificação | Resultado |
|---|---:|
| Testes aprovados | 99 |
| Testes reprovados | 0 |
| Tempo da execução final específica | 26,24 segundos |
| Ruff check | Aprovado |
| Ruff format | Aprovado |

A validação contemplou:

- Perfil baseline como padrão.
- Perfil enriquecido habilitado explicitamente.
- Construção dos conjuntos supervisionados.
- Preservação do target e timestamps.
- Integridade das janelas temporais.
- Persistência do identificador do perfil no histórico.
- Persistência dos nomes e quantidades de features.
- Persistência da configuração no metadata do artifact.
- Recuperação do pipeline baseline.
- Recuperação do pipeline enriquecido.
- Geração de probabilidades com os dois artifacts.
- Validação de argumentos.
- Ciclo de vida e tratamento de falhas.

A execução global registrada na seção 14.6 ocorreu após essas alterações.

## 14.8. Validação experimental da ablação — 03/12/2026

O estudo de ablação da classificação de cancelamentos foi concluído utilizando o dataset v2 de seed 42.

Principais resultados:

| Métrica | Baseline | Enriquecido |
|---|---:|---:|
| Average Precision média | 0,057806 | 0,067562 |
| Average Precision agregada | 0,057274 | 0,066328 |
| ROC-AUC | 0,647722 | 0,689320 |
| F1 | 0,122056 | 0,119606 |
| Precision | 0,090764 | 0,077833 |
| Recall | 0,186275 | 0,258170 |

A Average Precision média aumentou aproximadamente 16,9%.

A melhoria de ranking foi observada nas duas janelas de validação.

O perfil enriquecido também apresentou vantagem no Top 1%, Top 2% e Top 10%, enquanto o baseline permaneceu ligeiramente superior no Top 5%.

`is_peak_hour` foi a feature experimental de maior importância por permutação.

O resultado levou à decisão de manter o perfil baseline como padrão e disponibilizar `cancellation_engineered` como alternativa experimental.

A execução foi limitada às janelas de validação e não utilizou o holdout para a comparação.

Os resultados completos e as limitações estão descritos na seção 7.6.4.

---

# 15. Pendências técnicas

Antes de considerar o subsistema pronto para utilização operacional, permanecem as seguintes atividades:

1. Consolidar a documentação e os contratos arquiteturais.
2. Definir o instante exato de previsão da duração de entrega.
3. Comprovar a disponibilidade temporal das features condicionais.
4. Resolver a disponibilidade histórica de `restaurant_avg_rating`.
5. Diferenciar formalmente features operacionais e retrospectivas.
6. Consolidar o registro de janelas temporais e versões de dependências.
7. Consolidar a orquestração de experimentos por CLI.
8. Disponibilizar um fluxo reproduzível para todos os executores.
9. Ampliar a validação independente dos experimentos de regressão.
10. Reproduzir os benchmarks históricos restantes por meio dos fluxos consolidados.
11. Evoluir o registro e o gerenciamento de artefatos.
12. Planejar a integração com a API.
13. Desenvolver a interface de ML e seus testes de integração.
14. Avaliar a utilidade dos modelos de cancelamento com dados e sinais temporalmente válidos.
15. Ampliar a avaliação dos modelos de preparo com novas janelas e, futuramente, dados reais.

A definição do instante de inferência deve preceder qualquer declaração de que um modelo de duração ou cancelamento está operacionalmente disponível.

A regressão do tempo de preparo possui uma implementação validada, mas sua evidência de desempenho permanece restrita ao gerador sintético atual.

O estudo de ablação de cancelamentos demonstrou melhora de ranking no dataset v2, mas ainda não comprovou utilidade operacional. A avaliação deve ser ampliada para novas amostras e, futuramente, dados reais.

---

# 16. Evoluções futuras do dataset

Não modificar o dataset v1 nem os resultados históricos associados a ele.

Uma futura versão v2 específica para ML poderá incorporar:

- `courier_assigned_ts`.
- `restaurant_ready_ts`.
- `courier_departure_ts`.
- `delivery_completed_ts`.
- Previsões meteorológicas registradas com timestamp.
- Mais anos de observações.
- Variação temporal e geográfica mais rica.
- Anomalias sintéticas documentadas.
- Variação de tempo-base entre restaurantes da mesma categoria.
- Mudanças controladas na distribuição de pedidos.
- Eventos operacionais necessários para reconstruir a disponibilidade temporal das variáveis.

Os dados gerados devem ser identificados explicitamente como sintéticos.

A nova versão deve permitir reconstruir o instante de disponibilidade das variáveis e simular avaliações mais próximas de um cenário operacional.

A evolução do gerador deverá preservar a possibilidade de comparação com versões anteriores, identificando claramente as mudanças de mecanismo.

---

# 17. Diretrizes para integração futura

A integração com a aplicação principal deverá respeitar a separação entre treinamento e inferência.

O treinamento deverá produzir artefatos validados e metadados reproduzíveis.

A API deverá carregar apenas modelos identificados e validados, sem executar treinamento durante uma requisição comum.

A camada de inferência deverá validar:

- Tipo de tarefa.
- Identidade do modelo.
- Features necessárias.
- Ordem e tipos das features.
- Compatibilidade do contrato.
- Integridade do artefato.
- Momento de disponibilidade dos dados enviados ao modelo.

A interface deverá apresentar resultados com identificação do modelo, métricas, limitações metodológicas e origem dos dados.

Nenhum resultado de um experimento retrospectivo deverá ser apresentado como previsão operacional sem as restrições correspondentes.

O uso de dados sintéticos deverá ser visível para o usuário da interface e para consumidores da API.

---

# 18. Estado atual do roadmap

O subsistema ML faz parte do roadmap geral do AI Business Analyst.

As etapas de fundação e arquitetura descritas no histórico do projeto foram utilizadas para estabelecer os contratos, os módulos e os mecanismos de persistência.

No roadmap atual, a frente de expansão experimental de Machine Learning compreende:

- Auditoria dos dados e disponibilidade temporal.
- Regressão da duração de entrega.
- Classificação de cancelamentos.
- Regressão do tempo de preparo.

## 18.1. Estado da frente de experimentos

| Frente | Estado |
|---|---|
| Auditoria de dados e features | Implementada e documentada |
| Regressão da duração de entrega | Runner existente e testes integrados direcionados aprovados |
| Classificação de cancelamentos | Runner existente; ablação de feature engineering concluída; utilidade operacional ainda não comprovada |
| Regressão do tempo de preparo | Implementada e validada com seed independente |
| Consolidação documental | Atualizada nesta revisão de 03/12/2026 |

## 18.2. Etapa 11c — feature engineering e ablação da classificação de cancelamentos

A Etapa 11c foi concluída tecnicamente em 03/12/2026.

As quatro entregas realizadas foram:

1. Integração do feature engineering ao `classification_runner.py`, com perfis baseline e `cancellation_engineered`, mantendo o baseline como padrão.
2. Testes de integração dos perfis, seleção temporal e persistência de histórico e artifacts.
3. Ablação baseline versus enriquecido, considerando Average Precision, ROC-AUC, F1, precision, recall, Top-K em 1%, 2%, 5% e 10%, calibração e estabilidade da importância das features.
4. Validação global, revisão dos resultados e consolidação documental.

### 18.2.1. Integração

O executor passou a aceitar a configuração opcional:

`include_cancellation_features`

O valor padrão é `False`, preservando o perfil baseline.

Quando habilitado, o executor inclui as cinco features experimentais disponíveis em `ORDER_CREATED`.

A configuração do perfil, a quantidade de features e os respectivos nomes são registrados nos hiperparâmetros persistidos no histórico e nos metadados do artifact.

### 18.2.2. Testes

O arquivo `tests/test_ml_classification_runner.py` foi validado com 99 testes aprovados.

A suíte contempla os perfis baseline e enriquecido, a execução temporal e a persistência dos resultados.

### 18.2.3. Ablação

A comparação utilizou o dataset v2 de seed 42 e duas janelas de validação expansiva.

O perfil enriquecido apresentou:

- Average Precision média 16,9% superior.
- ROC-AUC agregado superior.
- Recall agregado superior.
- Melhor resultado em três dos quatro cortes Top-K.
- Maior importância para `is_peak_hour`.

O baseline permaneceu superior em F1, precision e no Top 5%.

A decisão foi manter o baseline como perfil padrão e disponibilizar o enriquecido como perfil experimental.

### 18.2.4. Validação global

A execução final da suíte do projeto apresentou:

| Verificação | Resultado |
|---|---:|
| Ruff check | Aprovado |
| Ruff format | 131 arquivos já formatados |
| Pytest | 3.029 aprovados |
| Falhas | 0 |
| Tempo de testes | 130,64 segundos |

A validação e os resultados foram consolidados nesta especificação.

## 18.3. Próximas frentes

Após a conclusão da Etapa 11c, as próximas atividades previstas no roadmap geral incluem:

- Expansão da frente de análise de demanda.
- Agrupamento de restaurantes.
- Detecção de anomalias.
- Evolução do registro e da explicabilidade de experimentos.
- Testes de integração de backend e frontend.
- Segurança, controle de acesso e disponibilização de demonstração.
- Consolidação das evidências e documentação do produto.

A priorização dessas atividades deverá considerar as dependências técnicas e o estado real de implementação de cada módulo.

---

# 19. Conclusão

O AI Business Analyst possui uma base modular de Machine Learning implementada, com contratos de dados, disponibilidade temporal, executores específicos, métricas, histórico e persistência de artefatos.

A regressão do tempo de preparo foi incorporada por um executor independente, validado por testes específicos e integrados e avaliado em uma segunda base sintética gerada com seed 44.

O resultado consolidado dessa execução foi:

- Modelo selecionado: Ridge.
- MAE no holdout: 3,1988 minutos.
- RMSE no holdout: 3,9963 minutos.
- R² no holdout: 0,5743.
- Quantidade de previsões: 9.958.

A validação independente produziu resultados próximos aos registrados na investigação anterior com seed 43.

A evidência é consistente dentro do gerador sintético utilizado, mas não comprova generalização para operações reais.

A classificação de cancelamentos também avançou com a integração de um perfil experimental de feature engineering.

No estudo de ablação realizado com o dataset v2 de seed 42:

- A Average Precision média passou de 0,057806 para 0,067562.
- O ROC-AUC agregado passou de 0,647722 para 0,689320.
- O recall agregado aumentou de 0,186275 para 0,258170.
- O F1 agregado apresentou uma pequena redução.
- A precision também diminuiu.
- `is_peak_hour` foi a feature experimental de maior importância.

O estudo demonstrou melhora na capacidade de ordenação dos pedidos por risco, mas não comprovou utilidade operacional suficiente para substituir o baseline.

Por esse motivo, o perfil baseline permanece como padrão do executor, enquanto `cancellation_engineered` permanece disponível para experimentação.

A validação global de 03/12/2026 confirmou:

- Ruff check aprovado.
- 131 arquivos já formatados.
- 3.029 testes aprovados.
- Nenhuma falha na suíte executada.

A prioridade do subsistema permanece a consolidação da arquitetura, a reprodutibilidade metodológica e a definição dos instantes de disponibilidade das features antes da integração operacional com API e frontend.

**Status da Etapa 11c:** integração do feature engineering, testes dos perfis, ablação baseline versus enriquecido, validação global e consolidação documental concluídos.

**Próximo objetivo:** avançar nas próximas frentes do roadmap de Machine Learning, mantendo a rastreabilidade dos experimentos e as limitações metodológicas documentadas.
