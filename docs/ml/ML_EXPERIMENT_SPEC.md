# AI Business Analyst — Especificação Técnica do Subsistema de Machine Learning

**Versão do projeto:** 0.1.0

**Status:** Subsistema ML modular implementado; validação temporal, persistência e experimentos independentes em consolidação documental.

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

A implementação mantém o subsistema de ML separado da aplicação analítica principal e preserva o DuckDB original como fonte de dados.

## 1.1. Limites atuais

A existência dos módulos de ML não significa que todas as funcionalidades estejam disponíveis como recursos operacionais do produto.

O estado atual deve ser interpretado da seguinte maneira:

- Os módulos técnicos do pacote ML estão implementados.
- Os contratos de dados, experimentos, histórico e artefatos estão definidos.
- Existem executores específicos para regressão de duração da entrega, regressão do tempo de preparo e classificação de cancelamentos.
- Os testes específicos e integrados dos módulos relacionados à etapa atual foram aprovados.
- A validação independente da regressão do tempo de preparo foi concluída com uma segunda seed de geração.
- A orquestração completa de todos os experimentos por um fluxo central de CLI ainda precisa ser consolidada.
- A integração com a API principal ainda não foi realizada.
- A interface frontend ainda não disponibiliza uma área operacional de ML.
- Não existe disponibilização geral dos modelos por um endpoint `/ml`.
- Os experimentos documentados utilizam dados sintéticos e não representam evidências de desempenho em operações reais.

O resultado de testes direcionados não deve ser interpretado como aprovação automática de toda a suíte do projeto.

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
- Chuva aumenta a duração de entrega e a probabilidade de cancelamento.
- Categorias de restaurantes influenciam tempo de preparo e valor dos pedidos.
- Tipos de veículo possuem velocidades definidas.
- Avaliações tendem a diminuir quando o tempo total aumenta.

A duração de entrega é gerada principalmente por distância, velocidade atribuída ao veículo, chuva, horário de pico e ruído aleatório.

A probabilidade de cancelamento é gerada por uma regra que considera chuva e tempo de preparo.

O tempo de preparo é gerado a partir de um valor-base por categoria, um acréscimo associado aos horários de pico e ruído aleatório.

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

## 7.4. Modelos candidatos

- Logistic Regression.
- Random Forest, somente se justificado.
- Modelos de boosting em experimentos futuros.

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

Não utilizar somente acurácia.

A prevalência baixa da classe positiva exige atenção especial à PR-AUC, ao recall, à precisão e à calibração das probabilidades.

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

### 7.6.1. Resultado exploratório da seed 42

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

### 7.6.3. Decisão metodológica

O classificador de cancelamento permanece experimental.

Não há justificativa atual para declarar o modelo como solução operacional de previsão de cancelamento.

A próxima investigação deve priorizar a origem do sinal, a disponibilidade efetiva das variáveis e a representatividade do processo gerador.

Não utilizar chuva realizada ou tempo de preparo realizado como se fossem features disponíveis no instante de criação do pedido.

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

Esse resultado corresponde à situação do projeto naquela data e não deve ser confundido com a contagem de testes da validação direcionada de dezembro.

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

## 14.3. Validação integrada — 03/12/2026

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
- Aprovação de toda a suíte de testes do projeto em 03/12/2026.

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
| Regressão da duração de entrega | Runner existente e testes integrados aprovados na validação direcionada |
| Classificação de cancelamentos | Runner existente; resultado exploratório sem utilidade operacional comprovada |
| Regressão do tempo de preparo | Implementada e validada com seed independente |
| Consolidação documental | Em andamento |

## 18.2. Etapa 11c — classificação e regressão do tempo de preparo

A Etapa 11c está concluída quanto à implementação e à validação técnica do experimento de preparação.

Entregas confirmadas:

- Runner específico de regressão de preparo.
- Construção do target e das features.
- Comparação de baselines e modelos lineares.
- Validação temporal expansiva.
- Holdout reservado.
- Persistência do pipeline e do histórico.
- Testes específicos aprovados: 60/60.
- Testes integrados direcionados aprovados: 171/171.
- Validação independente com seed 44 concluída.
- Artefato e histórico publicados.

O estudo de cancelamento permanece experimental, sem evidência de utilidade preditiva operacional suficiente.

## 18.3. Próximas frentes

Após a consolidação documental, as próximas atividades previstas no roadmap geral incluem:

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

A prioridade do subsistema permanece a consolidação da arquitetura, a reprodutibilidade metodológica e a definição dos instantes de disponibilidade das features antes da integração operacional com API e frontend.

**Status da Etapa 11c:** implementação, testes específicos, integração direcionada e validação independente da regressão do tempo de preparo concluídos.

**Próximo objetivo:** avançar nas próximas frentes do roadmap de Machine Learning, mantendo a rastreabilidade dos experimentos e as limitações metodológicas documentadas.