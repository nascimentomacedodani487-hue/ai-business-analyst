# AI Business Analyst — Experimento de Regressão do Tempo de Preparo

**Experimento:** Preparation Time Regression
**Data da consolidação:** 03/12/2026
**Status:** Validação técnica e independente concluída
**Subsistema:** Machine Learning
**Dataset:** Synthetic Delivery Dataset · 2025

---

# 1. Objetivo

Este documento registra a metodologia, a implementação, a validação e os resultados do experimento de regressão do tempo de preparo dos pedidos.

O objetivo é estimar `prep_minutes` no momento de criação do pedido (`ORDER_CREATED`), utilizando somente informações disponíveis nesse instante.

O experimento foi implementado em um executor próprio, sem alterar os fluxos existentes de:

- Regressão da duração de entrega.
- Classificação de cancelamentos.

O experimento compara baselines e modelos lineares, utiliza validação temporal expansiva, seleciona o modelo pelo MAE médio e realiza uma avaliação final em um holdout temporal reservado.

Os resultados apresentados são provenientes de dados sintéticos. Eles demonstram a capacidade do modelo de recuperar padrões presentes no gerador, mas não comprovam desempenho em operações reais.

# 2. Definição do problema

## 2.1. Variável-alvo

| Propriedade | Definição |
|---|---|
| Target | `prep_minutes` |
| Tipo de tarefa | Regressão |
| Momento da previsão | `ORDER_CREATED` |
| Unidade | Minutos |
| População | Todos os pedidos com target disponível |
| Dataset | Synthetic Delivery Dataset · 2025 |

Diferentemente do experimento de duração de entrega, o tempo de preparo está preenchido tanto para pedidos entregues quanto para pedidos cancelados.

Portanto, ambos participam da construção do conjunto supervisionado.

## 2.2. Features utilizadas

O experimento utiliza exclusivamente duas features:

| Feature | Tipo | Disponibilidade |
|---|---|---|
| `restaurant_category` | Categórica | Conhecida na criação do pedido |
| `is_peak` | Indicadora | Derivada do horário do pedido |

A variável `is_peak` utiliza a definição exata do gerador:

- 12h;
- 13h;
- 19h;
- 20h.

A feature indica se o pedido foi criado em um desses horários.

A categoria do restaurante é obtida a partir do relacionamento entre pedidos e restaurantes.

Não são utilizados identificadores como preditores.

## 2.3. Variáveis excluídas

As seguintes variáveis são excluídas da matriz de preditores:

| Variável | Motivo |
|---|---|
| `prep_minutes` | É o próprio target |
| `status` | Resultado final do pedido |
| `delivery_minutes` | Informação posterior |
| `customer_rating` | Informação posterior à entrega |
| `distance_km` | Desnecessária para este problema |
| `vehicle` | Não integra o conjunto operacional escolhido |
| `is_raining` | Condição meteorológica realizada no dataset atual |
| `order_id` | Identificador, sem utilização preditiva direta |
| IDs de cliente, restaurante e entregador | Identificadores, sem utilização preditiva direta |

A exclusão de variáveis retrospectivas é necessária para que o experimento represente o cenário de previsão no momento `ORDER_CREATED`.

# 3. Característica do gerador sintético

O gerador estabelece uma relação conhecida entre a categoria do restaurante, o horário de pico e o tempo de preparo.

A geração utiliza uma distribuição normal com desvio padrão de quatro minutos, adiciona quatro minutos em horários de pico e limita o resultado ao intervalo entre cinco e sessenta minutos.

Representação simplificada:

```python
prep = np.clip(
    rng.normal(
        category_base_minutes + 4 * is_peak,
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

O resultado é arredondado para uma casa decimal na construção da tabela de pedidos.

Essa estrutura explica por que categoria e horário de pico apresentam sinal preditivo relevante.

**Limitação metodológica:** como o gerador já incorpora essas relações, o bom desempenho dos modelos demonstra principalmente sua capacidade de recuperar a lógica sintética conhecida. Não comprova que as mesmas diferenças de tempo-base ou o efeito de horário de pico ocorrerão com a mesma intensidade em restaurantes reais.

# 4. Metodologia experimental

## 4.1. Estratégia de comparação

Foram definidos quatro modelos para comparação:

| Grupo | Modelo |
|---|---|
| Baseline | Média |
| Baseline | Mediana |
| Regressão | Linear Regression |
| Regressão | Ridge |

Os baselines são incluídos automaticamente pelo executor.

Os modelos de regressão são fornecidos por `regression.py`.

Cada modelo é ajustado separadamente em cada janela temporal.

O pré-processador também é ajustado exclusivamente com os dados de treinamento de cada janela, evitando que informações da validação participem da preparação do modelo.

## 4.2. Validação temporal expansiva

Foram utilizadas duas janelas de validação:

| Janela | Período de teste |
|---|---|
| 1 | 01/09/2025 a 30/09/2025 |
| 2 | 01/10/2025 a 31/10/2025 |

A segunda janela utiliza um período de treinamento maior que a primeira, preservando a estratégia expansiva.

A seleção é realizada com a média simples das métricas das janelas.

Critério primário:

`mean_validation_mae`

Critérios secundários:

1. `mean_validation_rmse`;
2. nome do modelo, em ordem determinística, quando as métricas anteriores forem idênticas.

A seleção não considera as métricas do holdout.

## 4.3. Holdout temporal

O intervalo final reservado é:

| Propriedade | Período |
|---|---|
| Último dia permitido no treinamento | 31/10/2025 |
| Início do holdout | 01/11/2025 |
| Fim do holdout | 31/12/2025 |

Após a seleção, o modelo escolhido é novamente ajustado com todos os registros permitidos até 31/10/2025.

O holdout é utilizado uma única vez para a avaliação final.

Nenhuma observação do período de teste participa do ajuste final.

## 4.4. Métricas

As métricas utilizadas são:

- MAE: erro absoluto médio, em minutos.
- RMSE: raiz do erro quadrático médio, em minutos.
- R²: proporção da variância explicada pelo modelo.
- MedAE: erro absoluto mediano.
- WAPE: erro percentual absoluto ponderado.

O relatório também registra diagnósticos dos resíduos:

- Média dos resíduos.
- Desvio padrão dos resíduos.
- Menor previsão.
- Maior previsão.

A convenção utilizada pelo runner é:

`resíduo = previsão - valor real`

Assim, um resíduo médio positivo indica leve tendência de superestimação.

# 5. Implementação

O executor foi desenvolvido em:

`src/ai_analyst/ml/preparation_runner.py`

Função pública:

`run_preparation_time_regression_experiment`

O módulo possui as seguintes responsabilidades:

1. Validar os argumentos e a configuração do experimento.
2. Construir as features e o target.
3. Verificar o alinhamento dos registros.
4. Criar as divisões temporais.
5. Executar os baselines e os modelos candidatos.
6. Comparar os resultados das janelas.
7. Selecionar o modelo.
8. Ajustar novamente o modelo selecionado com os dados anteriores ao holdout.
9. Avaliar o holdout uma única vez.
10. Persistir o pipeline e seus metadados.
11. Registrar os resultados no histórico SQLite.
12. Tratar falhas e tentar reverter a publicação de artefatos quando necessário.

## 5.1. Contratos de saída

O módulo disponibiliza:

- `PreparationModelResult`
- `PreparationRegressionReport`

O relatório contém:

- Identificador do experimento.
- Modelo selecionado.
- Features utilizadas.
- Resultados dos modelos.
- Métricas de cada janela.
- Contagens das partições.
- Métricas finais do holdout.
- Limites temporais.
- Caminho do artefato.
- Tempo total de execução.

## 5.2. Integridade temporal

O conjunto supervisionado mantém `order_id` como índice para permitir o alinhamento entre:

- Features.
- Target.
- Timestamp original do pedido.

A coluna `order_ts` é mantida exclusivamente para a divisão temporal e não é enviada ao estimador.

A integridade do target e dos timestamps é verificada antes da execução.

O executor rejeita configurações incompatíveis com a separação temporal entre validação e holdout.

## 5.3. Isolamento dos runners existentes

O experimento utiliza um módulo separado.

Não foram feitas alterações nos executores de:

- Duração da entrega.
- Classificação de cancelamentos.

A validação integrada posterior confirmou que os testes desses componentes continuam aprovados.

# 6. Validação automatizada

## 6.1. Testes específicos

Foi criado o arquivo:

`tests/test_ml_preparation_runner.py`

Resultado da primeira execução após correções:

| Verificação | Resultado |
|---|---:|
| Testes coletados | 60 |
| Aprovados | 60 |
| Reprovados | 0 |
| Tempo | 9,44 segundos |

Os testes cobrem:

- Construção do conjunto supervisionado.
- Alinhamento por `order_id`.
- Alinhamento de timestamps.
- Inclusão de pedidos entregues e cancelados.
- Ausência de target nulo.
- Features operacionais permitidas.
- Comparação de baselines e modelos.
- Seleção por MAE e RMSE.
- Divisões temporais.
- Holdout reservado.
- Métricas e resíduos.
- Persistência no histórico.
- Persistência e carregamento do artefato.
- Validação de argumentos.
- Tratamento de falhas.
- Rollback do artefato.

## 6.2. Validação integrada

Após a execução específica, foram executados em conjunto os módulos:

```powershell
pytest `
    .\tests\test_ml_preparation_runner.py `
    .\tests\test_ml_temporal_regression.py `
    .\tests\test_ml_regression_runner.py `
    .\tests\test_ml_classification_runner.py `
    .\tests\test_ml_classification_runner_lifecycle.py -q
```

Resultado:

| Verificação | Resultado |
|---|---:|
| Testes aprovados | 171 |
| Falhas | 0 |
| Tempo | 31,28 segundos |

Essa validação não representa a execução completa de toda a suíte do projeto. Ela abrange os cinco módulos selecionados para verificar a nova implementação e sua compatibilidade com os componentes existentes.

## 6.3. Qualidade estática

Para o novo arquivo de testes:

- Ruff check: aprovado.
- Ruff format: aprovado.
- Importação dos módulos: validada durante a execução dos testes.

# 7. Validação independente — Seed 43

## 7.1. Identificação

A seed 43 foi utilizada em um experimento exploratório anterior à consolidação do runner definitivo.

| Propriedade | Valor |
|---|---|
| Seed de geração | 43 |
| Pedidos | 60.000 |
| Fingerprint | `f440f9213f7c3aa8782b1ba1a45df71eff41f4f3d0876714ca3008603cf7da63` |
| Período de avaliação final | Novembro a dezembro de 2025 |
| Target | `prep_minutes` |
| Features | `restaurant_category`, `is_peak` |

Distribuição registrada:

- 57.858 entregues.
- 2.142 cancelados.

## 7.2. Resultados de validação temporal anteriores

Os resultados registrados nas janelas de setembro e outubro foram:

| Modelo | MAE médio | RMSE médio |
|---|---:|---:|
| Baseline de média | 5,0851 | 6,2576 |
| Categoria + horário de pico | 3,2289 | 4,0413 |

A inclusão das duas features operacionais representou melhora relevante em relação ao baseline de média.

Esses números são referências do experimento exploratório anterior e não devem ser tratados como reprodução formal do relatório produzido pelo runner consolidado.

## 7.3. Holdout anterior

| Modelo | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline de média | 5,07080 | 6,22959 | -0,00021 |
| Categoria + horário de pico | 3,17965 | 3,97988 | 0,59177 |

Diagnósticos registrados para o modelo com as duas features:

| Métrica | Valor |
|---|---:|
| Resíduo médio | 0,04818 min |
| Desvio padrão dos resíduos | 3,97978 min |
| Menor previsão | aproximadamente 12,04 min |
| Maior previsão | aproximadamente 28,98 min |

O baseline de média apresentou desempenho próximo de uma previsão constante, enquanto as features operacionais permitiram recuperar parte relevante do padrão sintético do tempo de preparo.

**Nota de comparabilidade:** como essa execução antecedeu a consolidação do runner, seus resultados devem permanecer identificados como referência exploratória. Não devem ser agregados aos resultados da seed 44 como se os dois relatórios tivessem sido produzidos pelo mesmo fluxo de execução.

# 8. Validação independente — Seed 44

## 8.1. Identificação

A seed 44 foi utilizada para gerar uma segunda base sintética independente da seed 43.

Diferentemente da referência exploratória anterior, essa execução utilizou o runner consolidado:

`run_preparation_time_regression_experiment`

| Propriedade | Valor |
|---|---|
| ID do experimento | `preparation-time-seed44-20261203` |
| Seed de geração | 44 |
| Seed dos estimadores | 42 |
| Pedidos | 60.000 |
| Entregues | 57.876 |
| Cancelados | 2.124 |
| Fingerprint | `c2c4c7ccfe1976ced6ad63fd9f054367b3346718ea144792464f2c783675a281` |
| Features | `restaurant_category`, `is_peak` |
| Modelo selecionado | Ridge |
| Status do histórico | `COMPLETED` |

A seed utilizada para gerar os dados é independente da utilizada na base de referência.

A seed dos estimadores foi mantida em 42 para facilitar a reprodutibilidade da configuração de treinamento.

## 8.2. Execução temporal

O executor registrou:

| Propriedade | Resultado |
|---|---:|
| Modelos comparados | 4 |
| Janelas de validação | 2 |
| Ajustes de validação | 8 |
| Registros de treinamento final | 50.042 |
| Registros de holdout | 9.958 |

Limites observados:

| Partição | Timestamp |
|---|---|
| Último registro de treinamento | 31/10/2025 23:46:01 |
| Primeiro registro de holdout | 01/11/2025 00:42:25 |
| Último registro de holdout | 31/12/2025 23:41:02 |

Não houve sobreposição entre treinamento e holdout.

O total de registros das duas partições corresponde aos 60.000 pedidos da base.

## 8.3. Resultados das janelas de validação

| Modelo | MAE médio | RMSE médio |
|---|---:|---:|
| Ridge | 3,1554 | 3,9605 |
| Linear Regression | 3,1554 | 3,9605 |
| Baseline Median | 4,9005 | 6,0590 |
| Baseline Mean | 4,9104 | 6,0558 |

O Ridge foi selecionado pelo critério de MAE médio, com RMSE como critério secundário.

Os valores apresentados foram arredondados para quatro casas decimais. Ridge e Linear Regression aparecem empatados nessa precisão, mas o executor selecionou Ridge com base nos valores internos não arredondados.

A diferença é muito pequena e não representa evidência de superioridade prática relevante do Ridge em relação à regressão linear.

A comparação mostra que ambos os modelos lineares tiveram desempenho substancialmente melhor que os baselines de média e mediana nas janelas de validação.

## 8.4. Resultado do holdout

O modelo selecionado foi reajustado com os registros anteriores ao holdout e avaliado no período reservado.

<|table|>
| Métrica | Resultado |
|---|---:|
| MAE | **3,1988 min** |
| RMSE | **3,9963 min** |
| R² | **0,5743** |
| Resíduo médio | 0,01925 min |
| Desvio padrão dos resíduos | 3,99647 min |
| Menor previsão | 11,9486 min |
| Maior previsão | 28,9534 min |
| Quantidade de previsões | 9.958 |
</|table|>

O MAE representa o erro absoluto médio das previsões em relação aos tempos observados.

O R² indica que o modelo explicou aproximadamente 57,43% da variância do target no holdout.

O resíduo médio foi positivo, indicando uma superestimação média muito pequena: aproximadamente 0,019 minuto, ou 1,15 segundo.

Esse resultado indica ausência de viés médio relevante nessa partição, mas não significa que cada previsão individual apresente erro pequeno.

## 8.5. Comparação exploratória entre seeds

| Métrica do holdout | Seed 43 | Seed 44 |
|---|---:|---:|
| MAE | 3,17965 | 3,19877 |
| RMSE | 3,97988 | 3,99632 |
| R² | 0,59177 | 0,57428 |
| Resíduo médio | 0,04818 | 0,01925 |

A diferença relativa de MAE entre as duas execuções é de aproximadamente 0,60%.

A diferença relativa de RMSE é de aproximadamente 0,41%.

Os resultados são próximos, indicando estabilidade diante da variação da amostra sintética.

Entretanto, a comparação não representa uma estimativa estatística completa da variabilidade do desempenho. São apenas duas seeds, e a seed 43 foi executada pelo protocolo exploratório anterior.

A seed 44 deve ser considerada a principal referência da implementação consolidada.

Não se deve interpretar a proximidade dos resultados como uma validação em distribuições reais ou independentes do mecanismo do gerador.

# 9. Persistência e reprodutibilidade

## 9.1. Histórico

O experimento da seed 44 foi registrado com o identificador:

`preparation-time-seed44-20261203`

O status final armazenado foi:

`COMPLETED`

O histórico registra configurações e métricas de validação e holdout.

## 9.2. Artefato

Caminho relativo:

`data/validation_seed44/artifacts/preparation-time-seed44-20261203`

Estrutura publicada pelo `ArtifactStore`:

- `model.joblib`
- `metadata.json`

O pipeline final contém:

- Etapa de pré-processamento.
- Regressor selecionado.

O artefato foi verificado e carregado durante a suíte de testes, com geração de previsões finitas.

## 9.3. Histórico SQLite

Caminho:

`data/validation_seed44/history.sqlite3`

O armazenamento de histórico foi separado do DuckDB original.

## 9.4. Preservação do dataset principal

A validação da seed 44 utilizou `generate_tables(seed=44, n_orders=60_000)` para gerar os dados em memória.

As tabelas foram encapsuladas em `DeliveryDataset`, com fingerprint e metadados próprios.

Não foi necessário recriar ou alterar:

`data/delivery.duckdb`

A base original permaneceu fora do fluxo de geração da seed 44.

## 9.5. Script de reprodução

O trecho abaixo representa a estratégia utilizada para gerar a segunda base e executar o runner.

Para repetir o experimento, utilize um identificador novo e um diretório isolado, evitando sobrescrever o histórico ou o artefato já publicados.

```python
from pathlib import Path

from ai_analyst.data.generate import generate_tables
from ai_analyst.ml.artifacts import ArtifactStore
from ai_analyst.ml.datasets import (
    DATASET_NAME,
    DATASET_PERIOD,
    DATASET_VERSION,
    FINGERPRINT_ALGORITHM,
    DatasetMetadata,
    DeliveryDataset,
    calculate_dataset_fingerprint,
)
from ai_analyst.ml.history import ExperimentHistoryStore
from ai_analyst.ml.preparation_runner import (
    run_preparation_time_regression_experiment,
)

tables = generate_tables(
    seed=44,
    n_orders=60_000,
)

fingerprint = calculate_dataset_fingerprint(
    tables,
    algorithm=FINGERPRINT_ALGORITHM,
)

metadata = DatasetMetadata(
    name=DATASET_NAME,
    version=DATASET_VERSION,
    period=DATASET_PERIOD,
    source_path="synthetic://validation-seed44",
    fingerprint=fingerprint.sha256,
    fingerprint_algorithm=FINGERPRINT_ALGORITHM,
    table_fingerprints=fingerprint.table_sha256,
    row_counts={name: len(dataframe) for name, dataframe in tables.items()},
)

dataset = DeliveryDataset(
    _tables=tables,
    metadata=metadata,
)

# Utilize um novo identificador para cada execução de reprodução.
experiment_id = "preparation-time-seed44-reproduction-001"

root = Path("data/validation_seed44_reproduction")
root.mkdir(parents=True, exist_ok=True)

history = ExperimentHistoryStore(
    root / "history.sqlite3",
)

artifacts = ArtifactStore(
    root / "artifacts",
)

report = run_preparation_time_regression_experiment(
    experiment_id=experiment_id,
    dataset=dataset,
    history_store=history,
    artifact_store=artifacts,
    random_seed=42,
    verbose=True,
)

print("Fingerprint:", dataset.metadata.fingerprint)
print("Modelo selecionado:", report.selected_model_name)
print("MAE holdout:", report.holdout_metrics["mae"])
print("RMSE holdout:", report.holdout_metrics["rmse"])
print("R² holdout:", report.holdout_metrics["r2"])
print("Artefato:", report.artifact_path)
```

# 10. Interpretação e limitações

## 10.1. Resultados sustentados pela avaliação

Os experimentos indicam que:

1. Categoria do restaurante contém sinal preditivo importante para o tempo de preparo.
2. A indicação de horário de pico acrescenta informação útil.
3. Os modelos lineares superaram os baselines de média e mediana nas janelas avaliadas da seed 44.
4. O desempenho foi próximo entre as duas seeds independentes.
5. A implementação respeitou a separação temporal e persistiu o modelo e o histórico.
6. A suíte direcionada de integração não identificou regressões nos runners testados.

## 10.2. Limitações

Os resultados possuem as seguintes restrições:

- Dataset totalmente sintético.
- Duas seeds avaliadas.
- Apenas duas janelas de validação na implementação consolidada.
- Duas features operacionais.
- Ausência de validação em restaurantes reais.
- Ausência de avaliação de mudanças reais de comportamento ao longo do tempo.
- Ausência de garantias de estabilidade em cidades, categorias ou operações não representadas pelo gerador.
- Ausência de avaliação de intervalos preditivos ou cobertura de incerteza.

O resultado não deve ser apresentado como uma estimativa de erro esperado em uma operação real.

A proximidade entre as seeds demonstra robustez à variação aleatória do gerador, não generalização para outra distribuição de dados.

## 10.3. Decisão sobre complexidade dos modelos

A regressão linear e o Ridge apresentaram resultados praticamente equivalentes.

Diante disso, não há justificativa atual para adicionar algoritmos mais complexos somente para tentar obter uma redução marginal de erro.

A prioridade deverá ser:

- Melhorar a qualidade e a diversidade dos dados.
- Validar o comportamento em mais períodos.
- Testar maior variedade de categorias e restaurantes.
- Investigar mudanças de distribuição.
- Medir estabilidade do erro por categoria e horário.

A inclusão de Random Forest, boosting ou modelos mais complexos deverá depender de evidência de melhoria consistente em avaliações independentes.

# 11. Conclusão

A Etapa 11c implementou e validou um executor específico para regressão temporal do tempo de preparo.

A implementação:

- Prevê `prep_minutes` em `ORDER_CREATED`.
- Utiliza apenas `restaurant_category` e `is_peak`.
- Inclui pedidos entregues e cancelados.
- Compara baselines de média e mediana com Linear Regression e Ridge.
- Seleciona pelo MAE médio das janelas, com RMSE como critério secundário.
- Reserva o holdout temporal para avaliação final.
- Persiste o pipeline e o histórico do experimento.
- Trata falhas e rollback de artefatos.

A execução consolidada com seed 44 obteve:

- MAE de 3,1988 minutos.
- RMSE de 3,9963 minutos.
- R² de 0,5743.
- 9.958 previsões no holdout.

Os testes específicos e integrados foram aprovados.

**Status final da Etapa 11c: implementação, testes, integração e validação independente concluídos.**

A próxima evolução recomendada é consolidar a documentação geral do subsistema ML e avançar para as próximas frentes do roadmap, preservando os limites metodológicos e a identificação explícita dos resultados sintéticos.