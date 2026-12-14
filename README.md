<!-- Main project documentation. Visual assets are recorded manually; see docs/assets/README.md. -->
<a id="top"></a>

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b1020,50:3b0764,100:0e7490&height=190&section=header&text=AI%20Business%20Analyst&fontSize=46&fontColor=ffffff&fontAlignY=40&desc=Business%20Intelligence%20%7C%20LLM%20Evaluation%20%7C%20Secure%20SQL&descAlignY=62&descSize=16" width="100%" alt="AI Business Analyst"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&duration=2800&pause=900&color=00E5FF&center=true&vCenter=true&width=680&height=34&lines=AI-Powered+Business+Intelligence;Multi-LLM+Orchestration;Natural+Language+to+Secure+SQL;LLM+Benchmark+Evaluation;Experimental+Machine+Learning" alt="AI Business Analyst capabilities"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.11%2B-0b1020?style=for-the-badge&logo=python&logoColor=00E5FF)
![FastAPI](https://img.shields.io/badge/FastAPI-0b1020?style=for-the-badge&logo=fastapi&logoColor=00E5FF)
![Next.js](https://img.shields.io/badge/Next.js-16.4.6-0b1020?style=for-the-badge&logo=nextdotjs&logoColor=8B5CF6)
![TypeScript](https://img.shields.io/badge/TypeScript-0b1020?style=for-the-badge&logo=typescript&logoColor=8B5CF6)
![DuckDB](https://img.shields.io/badge/DuckDB-0b1020?style=for-the-badge&logo=duckdb&logoColor=00E5FF)
![SQLGlot](https://img.shields.io/badge/SQLGlot-guardrails-0b1020?style=for-the-badge&logoColor=8B5CF6)
![Gemini](https://img.shields.io/badge/Gemini-0b1020?style=for-the-badge&logo=googlegemini&logoColor=8B5CF6)
![OpenAI](https://img.shields.io/badge/OpenAI-0b1020?style=for-the-badge&logo=openai&logoColor=00E5FF)
![Anthropic](https://img.shields.io/badge/Anthropic-0b1020?style=for-the-badge&logo=anthropic&logoColor=8B5CF6)

[![CI](https://github.com/nascimentomacedodani487-hue/ai-business-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/nascimentomacedodani487-hue/ai-business-analyst/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/status-active%20development%20(v0.1.0)-0e7490?style=flat-square)

**[English](#english)** · **[Português](#portugues)**

</div>

---

<a id="english"></a>

# English

**AI Business Analyst is an AI-powered business intelligence and LLM evaluation product, not a simple chatbot.**

It transforms natural-language business questions into validated SQL queries, executes them against a read-only analytical database, and returns results with charts and written business insights.

The platform also includes an AI Evaluation Engine for browsing benchmark history, inspecting evaluation reports and comparing compatible benchmark runs.

An independent experimental Machine Learning subsystem provides reusable components for dataset validation, temporal evaluation, model development, experiment history and artifact management. It is not yet integrated into the application API or frontend.

> **Status:** Active development (v0.1.0). The application runs locally; there is no hosted deployment or production claim. The business dataset is synthetic.

**Contents:** [Product experience](#product-experience) · [Core capabilities](#core-capabilities) · [AI Evaluation Engine](#ai-evaluation-engine) · [Experimental ML subsystem](#experimental-ml-subsystem) · [Architecture](#architecture) · [Security](#security-and-reliability) · [Dataset](#dataset) · [Technology stack](#technology-stack) · [Installation](#installation) · [Testing](#testing-and-quality) · [Automation](#automation) · [Roadmap](#roadmap)

## Product experience

<p align="center">
  <img src="docs/assets/dashboard.png" width="860" alt="AI Business Analyst dashboard showing monthly delivered and cancelled orders, chart and results table"/>
</p>

<!-- When docs/assets/demo.gif is recorded from the real application, add:
<p align="center"><img src="docs/assets/demo.gif" width="860" alt="AI Business Analyst demonstration"/></p>
-->

> **Demo GIF: pending recording.** Visual assets must be captured from the real running application. See [`docs/assets/README.md`](docs/assets/README.md) for recording instructions. No simulated screenshots are presented as product evidence.

The product has two main application workflows:

| Workflow | What it does | Main implementation |
|---|---|---|
| Business analysis | Turns a natural-language question into a validated SQL query, executes it and presents insights | `src/ai_analyst/agent/`, `src/ai_analyst/api/` |
| LLM evaluation | Exposes benchmark history, report details and historical comparisons | `src/ai_analyst/evaluation/`, `src/ai_analyst/api/evaluation.py` |

The experimental ML subsystem is maintained separately and is not currently an application workflow.

### Business analysis pipeline

1. The user submits a business question.
2. The agent interprets the request and builds schema context.
3. The selected LLM provider generates SQL.
4. SQLGlot guardrails validate the query at the AST level.
5. A read-only DuckDB connection executes the approved query.
6. Results are interpreted and a chart configuration is generated.
7. The UI presents the SQL, results, chart, business explanation and execution timeline.

### Evaluation workflow

1. Benchmark runs produce evaluation reports.
2. The Evaluation Engine exposes historical benchmark records.
3. A user opens a report to inspect its evaluation details.
4. Compatible reports can be compared to identify metric changes, improvements and regressions.

## Core capabilities

### AI business intelligence

- Natural-language questions over a synthetic delivery marketplace.
- LLM-generated SQL followed by AST-based validation.
- Analytical results presented in tables and charts.
- Written business interpretations.
- Execution timeline with individual processing stages.

### Multi-LLM architecture

- Provider abstraction for Gemini, OpenAI and Anthropic.
- Provider and model selection through the application architecture.
- Retry logic with exponential backoff for transient failures.
- Controlled handling of provider errors, rate limits and timeouts.

Each provider requires its own API credentials for live requests. Automated tests use controlled test doubles where external provider calls are not required.

### Agent orchestration

- Staged workflow: cache lookup, SQL generation, validation, execution, response generation and chart generation.
- Up to two SQL correction attempts for recoverable execution errors.
- In-memory result cache with a 30-minute TTL and a 100-entry limit.
- Separation between agent orchestration, provider integrations, security and data access.

### Analysis management

- Persistent analysis history in SQLite.
- Search, status and project filters.
- Pagination and archived-record visibility.
- Pin, lock, archive, rename, delete and restore operations.
- Projects to organize analyses.

### Observability

- `X-Request-ID` on API responses.
- Structured logs with request identifiers.
- Per-stage execution timing.
- LLM metrics endpoint (`GET /metrics/llm`), including retry information.
- Recorded execution steps and controlled error information.

## AI Evaluation Engine

The AI Evaluation Engine provides a dedicated interface for reviewing historical benchmark runs and examining evaluation results.

**Implemented capabilities:**

- Benchmark history listing.
- Individual benchmark report details.
- Historical comparison between compatible reports.
- Metric-by-metric comparison to identify improvements and regressions.
- Compatibility checks before comparing reports.

### Comparison constraints

Historical comparison is intentionally restricted to compatible reports. The current comparison logic requires matching dataset, provider and model. It does not represent an unrestricted cross-provider comparison.

Financial cost metrics are excluded from historical comparisons because available cost metadata does not necessarily represent the actual amount billed by a provider.

Main implementation:

| Component | Responsibility |
|---|---|
| `src/ai_analyst/evaluation/` | Evaluation and benchmark logic |
| `src/ai_analyst/api/evaluation.py` | Evaluation API routes |
| `frontend/app/evaluation/page.tsx` | Evaluation Engine page |
| `frontend/components/evaluation/benchmark-history.tsx` | Benchmark history, details and comparison interface |
| `frontend/lib/evaluation.ts` | Frontend API integration |

**Important distinction:** the AI Evaluation Engine evaluates LLM benchmark runs. It is separate from the experimental Machine Learning subsystem described below.

## Experimental Machine Learning subsystem

The repository includes a modular Machine Learning subsystem under:

`src/ai_analyst/ml/`

Its purpose is to support controlled and reproducible experiments using the synthetic delivery dataset, with particular attention to temporal availability, data leakage, validation and artifact integrity.

**Current status:**

- The 12 functional modules have been implemented and individually audited.
- The integrated ML test suite passed 855 tests on November 23, 2026.
- Ruff validation passed, and 25 files were already formatted during the integrated validation.
- The subsystem is not connected to the FastAPI application.
- There is no `/ml` endpoint or ML frontend workflow.
- A consolidated experiment orchestration and CLI workflow remains to be completed.

### Implemented modules

| Module | Responsibility |
|---|---|
| `schemas.py` | Experiment configurations, feature definitions, task types, statuses and result contracts |
| `features.py` | Feature catalog and temporal availability definitions |
| `datasets.py` | Dataset access, validation and fingerprinting |
| `splitting.py` | Temporal dataset splitting and validation |
| `preprocessing.py` | Data transformations and model preprocessing |
| `metrics.py` | Machine Learning evaluation metrics |
| `baselines.py` | Reference models and baseline evaluation |
| `regression.py` | Regression models and experiments |
| `forecasting.py` | Demand forecasting models |
| `classification.py` | Classification models |
| `artifacts.py` | Model artifact persistence, metadata and integrity validation |
| `history.py` | Persistent experiment history using SQLite |

The package's `__init__.py` is intentionally empty. Modules are imported directly without automatically loading every component or optional dependency.

### Experimental problem types

The initial problem definitions are:

- **Demand forecasting:** predict daily order counts by city.
- **Delivery duration regression:** estimate delivery duration for delivered orders.
- **Cancellation classification:** estimate the probability that an order will be cancelled.

These are experimental use cases built around a synthetic dataset. They are not currently available as product features.

### Temporal validity and leakage prevention

Feature availability is a central design constraint.

A field being present in the analytical database does not prove it would have been available at prediction time.

The subsystem uses explicit feature definitions, prediction moments and availability modes to distinguish:

- Information available when an order is created.
- Information that may become available after courier assignment or restaurant preparation.
- Information only available after delivery completion.

Retrospective features, such as the realized daily weather condition in the current dataset, must not be presented as operational inputs when they would not have been known at inference time.

### Experiment history and artifacts

The experiment history is stored separately from the analytical database:

`data/ml/history.sqlite3`

The history records configurations, features, dataset fingerprints, seeds, hyperparameters, model identifiers, metrics, execution status and timestamps.

The artifact module provides model persistence, JSON metadata and SHA-256 integrity checks. Model deserialization requires explicit trust.

These components provide a foundation for experiment reproducibility. A complete experiment execution workflow, environment manifest and operational model registry remain future work.

### Optional installation

Machine Learning dependencies are declared in the optional `ml` dependency group.

For a development installation that also includes ML dependencies:

```powershell
pip install -e ".[dev,ml]"
```

This optional installation does not connect ML to the API or frontend.

### ML documentation

The technical specification is maintained at:

[`docs/ml/ML_EXPERIMENT_SPEC.md`](docs/ml/ML_EXPERIMENT_SPEC.md)

It describes the dataset assumptions, experimental problems, temporal feature contracts, architecture, persistence and remaining limitations.

## API surface

The FastAPI application exposes the following areas:

| Area | Main operations |
|---|---|
| Health | `GET /health` |
| Data catalog | `GET /data/catalog` |
| Business analysis | `POST /analyze` |
| LLM metrics | `GET /metrics/llm` |
| Analysis history | History search, filters, pagination and record management |
| Analysis projects | Project creation and management |
| Evaluation Engine | Benchmark history, report details and historical comparison |

Interactive API documentation is available locally at `http://127.0.0.1:8000/docs`.

**There are currently no Machine Learning API routes.** The ML subsystem is independent of the application API.

## Architecture

```mermaid
flowchart TD
    U["User"] --> FE["Next.js, React, TypeScript"]
    FE --> API["FastAPI"]

    API --> AG["Business Analyst Agent"]
    AG --> LLM["LLM orchestration"]
    LLM --> GEM["Gemini"]
    LLM --> OAI["OpenAI"]
    LLM --> ANT["Anthropic"]

    AG --> SQL["SQL generation"]
    SQL --> GUARD["SQLGlot guardrails"]
    GUARD --> DB["DuckDB read-only"]
    DB --> RESULT["Analytical results"]
    RESULT --> INSIGHT["Business interpretation"]
    RESULT --> CHART["Chart configuration"]
    INSIGHT --> FE
    CHART --> FE

    API --> EVAL["AI Evaluation Engine"]
    EVAL --> BENCH["Benchmark reports"]
    BENCH --> HISTORY["Benchmark history"]
    HISTORY --> DETAIL["Report details"]
    HISTORY --> COMPARE["Historical comparison"]
    DETAIL --> FE
    COMPARE --> FE

    AG -.- CACHE["In-memory result cache"]
    API -.- AH["SQLite analysis history"]

    DB -.-> MLDS["ML dataset access"]
    MLDS --> ML["Independent experimental ML subsystem"]
    ML --> MLH["SQLite experiment history"]
    ML --> MLA["Model artifacts and metadata"]
```

The ML branch is shown separately to indicate its use of the existing analytical dataset. It does not currently participate in the FastAPI request flow or the frontend.

### Architectural decisions

- **Separation of concerns:** agent orchestration, provider integrations, security, data access and HTTP routes are organized into separate modules.
- **Provider abstraction:** LLM providers share a common interface, allowing the application to select a provider without coupling the agent to a single SDK.
- **SQL validation before execution:** generated SQL is parsed and checked as an AST before reaching the database.
- **Read-only analytical access:** DuckDB runs in read-only mode with external access disabled and configuration locked.
- **Separate persistence concerns:** analytical data is held in DuckDB, while analysis history and projects use SQLite. ML experiment history uses a separate SQLite database.
- **Evaluation compatibility:** historical comparisons check dataset, provider and model compatibility before calculating differences.
- **Observability:** request IDs, execution timings, LLM metrics and controlled error handling make application behavior easier to inspect.
- **ML isolation:** Machine Learning modules remain independent of the main API and application workflows until their integration is explicitly implemented.

## Security and reliability

These controls are designed to restrict LLM-generated queries to the intended analytical environment. They are not a claim of absolute security.

| Control | Implementation |
|---|---|
| AST validation | SQL parsed with SQLGlot before execution |
| SELECT-only | Root statements other than `SELECT` are rejected |
| Single statement | Multiple statements are rejected |
| Blocked functions | File, scan and extension functions such as `read_csv`, `read_parquet`, `glob`, `pragma`, `install` and `load` are blocked |
| Table allowlist | Only `orders`, `restaurants`, `customers` and `couriers` are allowed |
| Read-only database | DuckDB connection uses `read_only=True` |
| No external files | `enable_external_access` is disabled and `lock_configuration` is enabled |
| Provider resilience | Retry with backoff and controlled provider error handling |
| SQL correction | Recoverable SQL errors can trigger up to two correction attempts |

The repository includes automated tests for SQL guardrails, query execution, LLM retry logic, caching, analysis history, evaluation, API behavior and the isolated ML modules.

## Dataset

The business dataset is **100% synthetic**, generated by `src/ai_analyst/data/generate.py` with a fixed seed (`42`) so that the generated data is reproducible.

| Entity | Records |
|---|---:|
| Restaurants | 200 |
| Customers | 5,000 |
| Delivery partners | 300 |
| Orders | 60,000 |

The dataset represents a delivery marketplace with five cities and orders from 2025. Generated patterns include lunch and dinner peaks, higher demand from Friday to Sunday, and rain-related increases in delivery time and cancellations.

Of the 60,000 orders:

- 57,828 were delivered.
- 2,172 were cancelled.
- Cancellation rate: 3.62%.

> Insights reflect the deliberately generated patterns, not real marketplace behavior. They must not be interpreted as real-world business benchmarks.

## Technology stack

| Layer | Technologies |
|---|---|
| Backend | Python 3.11+, FastAPI, Uvicorn, Pydantic |
| Frontend | Next.js 16.4.6, React 19, TypeScript, Tailwind CSS |
| Data | DuckDB, SQLite, Pandas, NumPy |
| AI | Gemini (`google-genai`), OpenAI, Anthropic |
| LLM evaluation | Benchmark runner, evaluation reports and historical comparison |
| Machine Learning | Scikit-learn and Statsmodels as optional dependencies |
| Security | SQLGlot |
| Visualization | Recharts |
| Backend quality | Pytest, Ruff |
| Frontend quality | ESLint, TypeScript compiler, Next.js production build |
| Development | Git, GitHub Actions, Node.js, npm |

## Installation

Instructions for Windows PowerShell. Requirements: Python 3.11+ and Node.js 20.9+.

### 1. Clone the repository

```powershell
git clone https://github.com/nascimentomacedodani487-hue/ai-business-analyst.git
cd ai-business-analyst
```

### 2. Configure the backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"

Copy-Item .env.example .env
```

Configure the API key for the provider you intend to use in `.env`:

```text
GEMINI_API_KEY=
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
```

Only the selected provider needs a valid key for live requests. Never commit `.env` or expose API keys in screenshots, logs or documentation.

### 3. Generate the analytical database

```powershell
python -m ai_analyst.data.db
```

### 4. Start the backend

```powershell
python -m uvicorn ai_analyst.api.main:app --reload
```

The API runs at `http://127.0.0.1:8000`.

### 5. Configure and start the frontend

Open a second terminal:

```powershell
cd frontend

npm install

"NEXT_PUBLIC_API_URL=http://127.0.0.1:8000" | Out-File -Encoding ascii .env.local

npm run dev
```

Open `http://localhost:3000` in your browser. Use `localhost` because the API CORS configuration allows `http://localhost:3000`.

### 6. Install optional ML dependencies

The main application does not require the optional ML dependencies.

To install the development and ML dependency groups together in a fresh environment:

```powershell
pip install -e ".[dev,ml]"
```

The ML subsystem remains independent of the API and frontend after installation.

## Testing and quality

Test counts and execution results are recorded with their verification dates and scopes. Results from different dates or test subsets must not be added together and presented as a single current total.

### General backend validation

The following full backend results were verified locally on **November 17, 2026**:

```powershell
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

Previously verified results:

- **1,214 tests passed.**
- Ruff checks passed.
- 77 Python files already formatted.

This is a historical full-suite result from November 17, 2026, not a new full-suite execution on November 23.

### Machine Learning validation

The 12 ML module test suites were executed together on **November 23, 2026**.

Verified results:

- **855 ML tests passed** in 26.61 seconds.
- Ruff checks passed.
- 25 files already formatted during the ML-focused validation.

The ML validation covered:

- Schemas and feature contracts.
- Dataset access and integrity.
- Temporal splitting and preprocessing.
- Metrics and baselines.
- Regression, classification and forecasting.
- Artifact persistence and validation.
- Experiment history and SQLite persistence.

These 855 tests are specific to the ML subsystem. They are not an additional full-backend test count.

### Frontend

```powershell
cd frontend

npx eslint .
npx tsc --noEmit
npm run build
```

Previously verified results:

- ESLint completed without errors or warnings.
- TypeScript completed without errors.
- Next.js 16.4.6 production build completed successfully.
- Static routes generated: `/`, `/_not-found` and `/evaluation`.

The automated test suite does not require paid OpenAI or Anthropic API calls.

## Automation

| Workflow | Trigger | Purpose |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | Push to `main` and pull requests | Runs backend tests and the frontend TypeScript check |
| [`snake.yml`](.github/workflows/snake.yml) | Daily and manual | Generates the GitHub contribution snake and publishes it to the `output` branch |

The contribution snake is decorative. It represents the owner's GitHub contribution graph, not the activity of this repository. It appears after `snake.yml` has run and the generated image has been published to the `output` branch.

<details>
<summary><b>About the author</b></summary>

<div align="center">

<a href="https://github.com/nascimentomacedodani487-hue/ai-business-analyst"><img height="150" src="https://github-readme-stats.vercel.app/api/pin/?username=nascimentomacedodani487-hue&repo=ai-business-analyst&theme=tokyonight&hide_border=true" alt="Repository card"/></a>
<img height="150" src="https://github-readme-stats.vercel.app/api/top-langs/?username=nascimentomacedodani487-hue&layout=compact&theme=tokyonight&hide_border=true" alt="Top languages of the account"/>

<br/>

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Daniel%20Macedo-0b1020?style=for-the-badge&logo=linkedin&logoColor=00E5FF)](https://www.linkedin.com/in/daniel-macedo-54bb46210/)
[![GitHub](https://img.shields.io/badge/GitHub-nascimentomacedodani487--hue-0b1020?style=for-the-badge&logo=github&logoColor=8B5CF6)](https://github.com/nascimentomacedodani487-hue)

</div>

The top-languages card reflects the entire GitHub account, not only this project.

</details>

## Roadmap

### Implemented application capabilities

- [x] Natural-language business analysis with LLM-generated SQL.
- [x] SQL AST guardrails and read-only analytical execution.
- [x] Multi-provider architecture with retry and observability.
- [x] Persistent analysis history and project management.
- [x] AI Evaluation Engine with benchmark history and report details.
- [x] Historical comparison of compatible benchmark reports.

### Experimental ML subsystem

- [x] ML contracts and feature availability definitions.
- [x] Dataset access and validation.
- [x] Temporal splitting and preprocessing.
- [x] Baselines, regression, forecasting and classification modules.
- [x] ML metrics, experiment history and artifact persistence.
- [x] Individual and integrated ML module validation.
- [ ] Consolidate experiment orchestration and CLI execution.
- [ ] Complete reproducibility metadata, including temporal windows and dependency versions.
- [ ] Reproduce historical benchmarks through the consolidated experiment workflow.
- [ ] Define and validate operational prediction moments and feature availability.
- [ ] Integrate selected ML capabilities with the backend API.
- [ ] Develop the ML frontend experience and integration tests.

### Other improvements

- [ ] Expand benchmark datasets and evaluation case coverage.
- [ ] Cross-provider benchmark comparison with explicit compatibility criteria.
- [ ] Broader automated frontend testing.
- [ ] Hosted deployment.
- [ ] Real application screenshots and demonstration GIF.

<p align="right"><a href="#top">Back to top ↑</a></p>

---

<a id="portugues"></a>

# Português

**O AI Business Analyst é um produto de inteligência de negócios com IA e avaliação de LLMs, não um simples chatbot.**

Ele transforma perguntas de negócio em linguagem natural em consultas SQL validadas, executa essas consultas em um banco analítico somente leitura e apresenta resultados com gráficos e interpretações de negócio.

A plataforma também possui um AI Evaluation Engine para consultar o histórico de benchmarks, inspecionar relatórios de avaliação e comparar execuções compatíveis.

Um subsistema independente e experimental de Machine Learning oferece componentes reutilizáveis para validação de dados, avaliação temporal, desenvolvimento de modelos, histórico de experimentos e gerenciamento de artefatos. Ele ainda não está integrado à API ou ao frontend da aplicação.

> **Status:** Em desenvolvimento ativo (v0.1.0). A aplicação roda localmente; ainda não há deploy hospedado nem alegação de uso em produção. O conjunto de dados de negócio é sintético.

**Conteúdo:** [Experiência do produto](#experiência-do-produto) · [Capacidades](#capacidades) · [AI Evaluation Engine](#ai-evaluation-engine-1) · [Subsistema experimental de ML](#subsistema-experimental-de-machine-learning) · [Arquitetura](#arquitetura) · [Segurança](#segurança-e-confiabilidade) · [Dados](#conjunto-de-dados) · [Tecnologias](#tecnologias) · [Instalação](#instalação) · [Testes](#testes-e-qualidade) · [Automação](#automação) · [Roadmap](#próximos-passos)

## Experiência do produto

<p align="center">
  <img src="docs/assets/dashboard.png" width="860" alt="Painel do AI Business Analyst com gráfico mensal de pedidos entregues e cancelados e tabela de resultados"/>
</p>

<!-- Quando docs/assets/demo.gif for gravado a partir da aplicação real, adicione:
<p align="center"><img src="docs/assets/demo.gif" width="860" alt="Demonstração do AI Business Analyst"/></p>
-->

> **GIF de demonstração: gravação pendente.** Os materiais visuais devem ser capturados a partir da aplicação real em execução. Consulte [`docs/assets/README.md`](docs/assets/README.md) para as instruções. Não são utilizadas capturas simuladas como evidência do produto.

O produto possui dois fluxos principais na aplicação:

| Fluxo | O que faz | Implementação principal |
|---|---|---|
| Análise de negócio | Transforma uma pergunta em linguagem natural em SQL validado, executa a consulta e apresenta insights | `src/ai_analyst/agent/`, `src/ai_analyst/api/` |
| Avaliação de LLMs | Disponibiliza histórico de benchmarks, detalhes de relatórios e comparações históricas | `src/ai_analyst/evaluation/`, `src/ai_analyst/api/evaluation.py` |

O subsistema experimental de ML é mantido separadamente e ainda não constitui um fluxo da aplicação.

### Pipeline de análise de negócio

1. O usuário envia uma pergunta de negócio.
2. O agente interpreta a solicitação e monta o contexto do schema.
3. O provedor de LLM selecionado gera o SQL.
4. Os guardrails do SQLGlot validam a consulta no nível da AST.
5. Uma conexão DuckDB somente leitura executa a consulta aprovada.
6. Os resultados são interpretados e a configuração do gráfico é gerada.
7. A interface apresenta SQL, resultados, gráfico, explicação de negócio e linha do tempo de execução.

### Fluxo de avaliação

1. Execuções de benchmark produzem relatórios de avaliação.
2. O Evaluation Engine disponibiliza os registros históricos.
3. O usuário abre um relatório para inspecionar seus detalhes.
4. Relatórios compatíveis podem ser comparados para identificar mudanças nas métricas, melhorias e regressões.

## Capacidades

### Inteligência de negócios com IA

- Perguntas em linguagem natural sobre um marketplace de delivery sintético.
- Geração de SQL por LLM, seguida de validação por AST.
- Resultados analíticos apresentados em tabelas e gráficos.
- Interpretações de negócio escritas.
- Linha do tempo com as etapas de processamento.

### Arquitetura multi-LLM

- Abstração de provedores para Gemini, OpenAI e Anthropic.
- Seleção de provedor e modelo pela arquitetura da aplicação.
- Lógica de retry com backoff exponencial para falhas transitórias.
- Tratamento controlado de erros de provedor, limites de taxa e timeouts.

Cada provedor exige suas próprias credenciais para chamadas reais. Os testes automatizados utilizam implementações controladas de teste quando não é necessária uma chamada externa.

### Orquestração do agente

- Fluxo em etapas: consulta ao cache, geração de SQL, validação, execução, geração de resposta e gráfico.
- Até duas tentativas de correção de SQL em erros recuperáveis.
- Cache de resultados em memória com TTL de 30 minutos e limite de 100 entradas.
- Separação entre orquestração, integração com provedores, segurança e acesso a dados.

### Gestão de análises

- Histórico persistente em SQLite.
- Busca, filtros por status e projeto.
- Paginação e visualização de registros arquivados.
- Fixar, bloquear, arquivar, renomear, excluir e restaurar análises.
- Projetos para organizar análises.

### Observabilidade

- `X-Request-ID` nas respostas da API.
- Logs estruturados com identificadores de requisição.
- Tempo de execução por etapa.
- Endpoint de métricas de LLM (`GET /metrics/llm`), incluindo informações de retry.
- Registro de etapas de execução e informações controladas de erro.

## AI Evaluation Engine

O AI Evaluation Engine oferece uma interface dedicada para consultar benchmarks históricos e inspecionar resultados de avaliação.

**Funcionalidades implementadas:**

- Listagem do histórico de benchmarks.
- Detalhes individuais dos relatórios.
- Comparação histórica entre relatórios compatíveis.
- Comparação métrica a métrica para identificar melhorias e regressões.
- Verificação de compatibilidade antes da comparação.

### Restrições da comparação

A comparação histórica é intencionalmente restrita a relatórios compatíveis. A implementação atual exige correspondência de dataset, provedor e modelo. Portanto, ainda não representa uma comparação irrestrita entre provedores diferentes.

Métricas financeiras são excluídas das comparações históricas porque os metadados de custo disponíveis não representam necessariamente o valor efetivamente cobrado pelo provedor.

Implementação principal:

| Componente | Responsabilidade |
|---|---|
| `src/ai_analyst/evaluation/` | Lógica de avaliação e benchmarks |
| `src/ai_analyst/api/evaluation.py` | Rotas da API de avaliação |
| `frontend/app/evaluation/page.tsx` | Página do Evaluation Engine |
| `frontend/components/evaluation/benchmark-history.tsx` | Interface de histórico, detalhes e comparação |
| `frontend/lib/evaluation.ts` | Integração do frontend com a API |

**Distinção importante:** o AI Evaluation Engine avalia execuções de benchmarks de LLMs. Ele é separado do subsistema experimental de Machine Learning descrito a seguir.

## Subsistema experimental de Machine Learning

O repositório possui um subsistema modular de Machine Learning localizado em:

`src/ai_analyst/ml/`

Seu objetivo é oferecer suporte a experimentos controlados e reproduzíveis com o dataset sintético de delivery, com atenção especial à disponibilidade temporal, vazamento de dados, validação e integridade de artefatos.

**Estado atual:**

- Os 12 módulos funcionais foram implementados e auditados individualmente.
- A suíte integrada de testes de ML passou em 855 testes em 23 de novembro de 2026.
- A validação Ruff foi aprovada e 25 arquivos já estavam formatados durante a validação integrada.
- O subsistema não está conectado à aplicação FastAPI.
- Não existe endpoint `/ml` nem fluxo de ML no frontend.
- A consolidação da orquestração de experimentos e do fluxo CLI permanece pendente.

### Módulos implementados

| Módulo | Responsabilidade |
|---|---|
| `schemas.py` | Configurações de experimentos, definições de features, tipos de tarefa, estados e contratos de resultado |
| `features.py` | Catálogo de features e definições de disponibilidade temporal |
| `datasets.py` | Acesso, validação e fingerprint dos conjuntos de dados |
| `splitting.py` | Divisão e validação temporal dos conjuntos |
| `preprocessing.py` | Transformações e preparação de dados para modelos |
| `metrics.py` | Métricas de avaliação de Machine Learning |
| `baselines.py` | Modelos de referência e avaliação de baselines |
| `regression.py` | Modelos e experimentos de regressão |
| `forecasting.py` | Modelos de previsão de demanda |
| `classification.py` | Modelos de classificação |
| `artifacts.py` | Persistência de artefatos, metadados e validação de integridade |
| `history.py` | Histórico persistente de experimentos em SQLite |

O `__init__.py` do pacote permanece vazio intencionalmente. Os módulos são importados diretamente, sem carregar automaticamente todos os componentes ou dependências opcionais.

### Tipos de problemas experimentais

As definições iniciais incluem:

- **Previsão de demanda:** prever a quantidade diária de pedidos por cidade.
- **Regressão de duração da entrega:** estimar a duração de entrega dos pedidos entregues.
- **Classificação de cancelamento:** estimar a probabilidade de um pedido ser cancelado.

Esses são casos de uso experimentais construídos sobre um dataset sintético. Eles ainda não estão disponíveis como funcionalidades do produto.

### Validade temporal e prevenção de vazamento

A disponibilidade das features é uma restrição central do subsistema.

O fato de um campo estar presente no banco analítico não comprova que ele estaria disponível no instante da previsão.

O subsistema utiliza definições explícitas de features, momentos de previsão e modos de disponibilidade para distinguir:

- Informações disponíveis na criação do pedido.
- Informações que podem se tornar disponíveis após a atribuição do entregador ou a preparação do restaurante.
- Informações disponíveis somente após a conclusão da entrega.

Features retrospectivas, como a condição meteorológica realizada no dia no dataset atual, não devem ser apresentadas como entradas operacionais quando não seriam conhecidas no instante de inferência.

### Histórico de experimentos e artefatos

O histórico de experimentos é armazenado separadamente do banco analítico:

`data/ml/history.sqlite3`

O histórico registra configurações, features, fingerprints do dataset, seeds, hiperparâmetros, identificadores de modelos, métricas, estados de execução e timestamps.

O módulo de artefatos oferece persistência de modelos, metadados JSON e verificações de integridade SHA-256. A desserialização de modelos exige confiança explícita.

Esses componentes fornecem uma base para reprodutibilidade dos experimentos. Um fluxo completo de execução, um manifesto do ambiente e um registro operacional de modelos ainda são trabalhos futuros.

### Instalação opcional

As dependências de Machine Learning são declaradas no grupo opcional `ml`.

Para uma instalação de desenvolvimento que também inclua as dependências de ML:

```powershell
pip install -e ".[dev,ml]"
```

Essa instalação opcional não conecta o ML à API ou ao frontend.

### Documentação de ML

A especificação técnica está em:

[`docs/ml/ML_EXPERIMENT_SPEC.md`](docs/ml/ML_EXPERIMENT_SPEC.md)

Ela descreve as premissas do dataset, os problemas experimentais, os contratos temporais de features, a arquitetura, a persistência e as limitações restantes.

## Superfície da API

A aplicação FastAPI disponibiliza as seguintes áreas:

| Área | Operações principais |
|---|---|
| Saúde | `GET /health` |
| Catálogo de dados | `GET /data/catalog` |
| Análise de negócio | `POST /analyze` |
| Métricas de LLM | `GET /metrics/llm` |
| Histórico de análises | Busca, filtros, paginação e gerenciamento de registros |
| Projetos de análise | Criação e gerenciamento de projetos |
| Evaluation Engine | Histórico de benchmarks, detalhes de relatórios e comparação histórica |

A documentação interativa da API fica disponível localmente em `http://127.0.0.1:8000/docs`.

**Atualmente não existem rotas de Machine Learning na API.** O subsistema de ML permanece independente da API da aplicação.

## Arquitetura

```mermaid
flowchart TD
    U["Usuário"] --> FE["Next.js, React, TypeScript"]
    FE --> API["FastAPI"]

    API --> AG["Agente Business Analyst"]
    AG --> LLM["Orquestração de LLMs"]
    LLM --> GEM["Gemini"]
    LLM --> OAI["OpenAI"]
    LLM --> ANT["Anthropic"]

    AG --> SQL["Geração de SQL"]
    SQL --> GUARD["Guardrails SQLGlot"]
    GUARD --> DB["DuckDB somente leitura"]
    DB --> RESULT["Resultados analíticos"]
    RESULT --> INSIGHT["Interpretação de negócio"]
    RESULT --> CHART["Configuração do gráfico"]
    INSIGHT --> FE
    CHART --> FE

    API --> EVAL["AI Evaluation Engine"]
    EVAL --> BENCH["Relatórios de benchmark"]
    BENCH --> HISTORY["Histórico de benchmarks"]
    HISTORY --> DETAIL["Detalhes dos relatórios"]
    HISTORY --> COMPARE["Comparação histórica"]
    DETAIL --> FE
    COMPARE --> FE

    AG -.- CACHE["Cache em memória"]
    API -.- AH["Histórico de análises SQLite"]

    DB -.-> MLDS["Acesso aos dados para ML"]
    MLDS --> ML["Subsistema experimental de ML independente"]
    ML --> MLH["Histórico de experimentos SQLite"]
    ML --> MLA["Artefatos e metadados de modelos"]
```

O fluxo de ML aparece separado para representar seu acesso ao dataset analítico existente. Ele não participa atualmente do fluxo de requisições da FastAPI ou do frontend.

### Decisões de arquitetura

- **Separação de responsabilidades:** orquestração do agente, integração com provedores, segurança, acesso a dados e rotas HTTP são organizados em módulos distintos.
- **Abstração de provedores:** os provedores de LLM compartilham uma interface, permitindo selecionar um modelo sem acoplar o agente a um único SDK.
- **Validação do SQL antes da execução:** o SQL gerado é analisado e validado como AST antes de chegar ao banco.
- **Acesso analítico somente leitura:** o DuckDB funciona em modo somente leitura, com acesso externo desabilitado e configuração travada.
- **Persistência separada por responsabilidade:** os dados analíticos ficam no DuckDB, enquanto histórico de análises e projetos usam SQLite. O histórico de experimentos de ML utiliza outro banco SQLite independente.
- **Compatibilidade na avaliação:** comparações históricas verificam dataset, provedor e modelo antes de calcular diferenças.
- **Observabilidade:** request IDs, tempos de execução, métricas de LLM e tratamento controlado de erros facilitam a inspeção do comportamento da aplicação.
- **Isolamento de ML:** os módulos de Machine Learning permanecem independentes da API e dos fluxos da aplicação até que sua integração seja implementada explicitamente.

## Segurança e confiabilidade

Estes controles foram projetados para restringir as consultas geradas por LLM ao ambiente analítico pretendido. Não representam uma alegação de segurança absoluta.

| Controle | Implementação |
|---|---|
| Validação por AST | SQL analisado com SQLGlot antes da execução |
| Somente SELECT | Instruções cuja raiz não seja `SELECT` são rejeitadas |
| Instrução única | Múltiplas instruções são rejeitadas |
| Funções bloqueadas | Funções de arquivo, scan e extensões como `read_csv`, `read_parquet`, `glob`, `pragma`, `install` e `load` são bloqueadas |
| Allowlist de tabelas | Apenas `orders`, `restaurants`, `customers` e `couriers` são permitidas |
| Banco somente leitura | Conexão DuckDB utiliza `read_only=True` |
| Sem arquivos externos | `enable_external_access` é desabilitado e `lock_configuration` é habilitado |
| Resiliência dos provedores | Retry com backoff e tratamento controlado de erros |
| Correção de SQL | Erros recuperáveis podem gerar até duas tentativas de correção |

O repositório inclui testes automatizados para guardrails de SQL, execução de consultas, retry de LLM, cache, histórico de análises, avaliação, comportamento da API e módulos isolados de ML.

## Conjunto de dados

O conjunto de dados de negócio é **100% sintético**, gerado por `src/ai_analyst/data/generate.py` com seed fixa (`42`), tornando os dados reproduzíveis.

| Entidade | Registros |
|---|---:|
| Restaurantes | 200 |
| Clientes | 5.000 |
| Entregadores | 300 |
| Pedidos | 60.000 |

O dataset representa um marketplace de delivery com cinco cidades e pedidos de 2025. Foram inseridos padrões como picos de almoço e jantar, maior demanda de sexta a domingo e aumento do tempo de entrega e dos cancelamentos em dias de chuva.

Dos 60.000 pedidos:

- 57.828 foram entregues.
- 2.172 foram cancelados.
- Taxa de cancelamento: 3,62%.

> Os insights refletem padrões gerados intencionalmente, não o comportamento real de um marketplace. Não devem ser interpretados como benchmarks de negócio do mundo real.

## Tecnologias

| Camada | Tecnologias |
|---|---|
| Backend | Python 3.11+, FastAPI, Uvicorn, Pydantic |
| Frontend | Next.js 16.4.6, React 19, TypeScript, Tailwind CSS |
| Dados | DuckDB, SQLite, Pandas, NumPy |
| IA | Gemini (`google-genai`), OpenAI, Anthropic |
| Avaliação de LLMs | Runner de benchmarks, relatórios e comparação histórica |
| Machine Learning | Scikit-learn e Statsmodels como dependências opcionais |
| Segurança | SQLGlot |
| Visualização | Recharts |
| Qualidade do backend | Pytest, Ruff |
| Qualidade do frontend | ESLint, compilador TypeScript, build Next.js |
| Desenvolvimento | Git, GitHub Actions, Node.js, npm |

## Instalação

Instruções para Windows PowerShell. Requisitos: Python 3.11+ e Node.js 20.9+.

### 1. Clonar o repositório

```powershell
git clone https://github.com/nascimentomacedodani487-hue/ai-business-analyst.git
cd ai-business-analyst
```

### 2. Configurar o backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"

Copy-Item .env.example .env
```

Configure no `.env` a chave do provedor que pretende utilizar:

```text
GEMINI_API_KEY=
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
```

Somente o provedor selecionado precisa de uma chave válida para chamadas reais. Nunca faça commit do `.env` nem exponha chaves em screenshots, logs ou documentação.

### 3. Gerar o banco analítico

```powershell
python -m ai_analyst.data.db
```

### 4. Iniciar o backend

```powershell
python -m uvicorn ai_analyst.api.main:app --reload
```

A API estará disponível em `http://127.0.0.1:8000`.

### 5. Configurar e iniciar o frontend

Abra um segundo terminal:

```powershell
cd frontend

npm install

"NEXT_PUBLIC_API_URL=http://127.0.0.1:8000" | Out-File -Encoding ascii .env.local

npm run dev
```

Abra `http://localhost:3000` no navegador. Use `localhost` porque a configuração CORS da API permite `http://localhost:3000`.

### 6. Instalar dependências opcionais de ML

A aplicação principal não exige as dependências opcionais de ML.

Para instalar os grupos de desenvolvimento e ML juntos em um ambiente novo:

```powershell
pip install -e ".[dev,ml]"
```

O subsistema ML permanece independente da API e do frontend depois da instalação.

## Testes e qualidade

As contagens de testes e os resultados de execução são registrados com suas respectivas datas e escopos. Resultados de datas ou subconjuntos diferentes não devem ser somados e apresentados como um único total atual.

### Validação geral do backend

Os resultados completos abaixo foram verificados localmente em **17 de novembro de 2026**:

```powershell
python -m pytest -q
ruff check src tests
ruff format --check src tests
```

Resultados anteriormente verificados:

- **1.214 testes aprovados.**
- Verificações do Ruff aprovadas.
- 77 arquivos Python já formatados.

Esse é um resultado histórico da suíte completa em 17 de novembro de 2026, não uma nova execução de toda a suíte em 23 de novembro.

### Validação de Machine Learning

As 12 suítes de testes dos módulos de ML foram executadas em conjunto em **23 de novembro de 2026**.

Resultados verificados:

- **855 testes de ML aprovados** em 26,61 segundos.
- Verificações do Ruff aprovadas.
- 25 arquivos já formatados durante a validação focada em ML.

A validação contemplou:

- Schemas e contratos de features.
- Acesso e integridade dos datasets.
- Divisão temporal e preprocessing.
- Métricas e baselines.
- Regressão, classificação e previsão de demanda.
- Persistência e validação de artefatos.
- Histórico de experimentos.

Esses 855 testes são específicos do subsistema ML. Não representam uma contagem adicional da suíte completa do backend.

### Frontend

```powershell
cd frontend

npx eslint .
npx tsc --noEmit
npm run build
```

Resultados anteriormente verificados:

- ESLint concluído sem erros ou avisos.
- TypeScript concluído sem erros.
- Build de produção do Next.js 16.4.6 concluído com sucesso.
- Rotas estáticas geradas: `/`, `/_not-found` e `/evaluation`.

A suíte automatizada não exige chamadas pagas às APIs da OpenAI ou Anthropic.

## Automação

| Workflow | Gatilho | Finalidade |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | Push na `main` e pull requests | Executa os testes do backend e a checagem TypeScript do frontend |
| [`snake.yml`](.github/workflows/snake.yml) | Diário e manual | Gera a cobrinha de contribuições do GitHub e publica na branch `output` |

A cobrinha é decorativa. Ela representa o gráfico de contribuições da conta do proprietário no GitHub, não a atividade deste repositório. A imagem aparece depois que `snake.yml` é executado e o arquivo gerado é publicado na branch `output`.

<details>
<summary><b>Sobre o autor</b></summary>

<div align="center">

<a href="https://github.com/nascimentomacedodani487-hue/ai-business-analyst"><img height="150" src="https://github-readme-stats.vercel.app/api/pin/?username=nascimentomacedodani487-hue&repo=ai-business-analyst&theme=tokyonight&hide_border=true" alt="Card do repositório"/></a>
<img height="150" src="https://github-readme-stats.vercel.app/api/top-langs/?username=nascimentomacedodani487-hue&layout=compact&theme=tokyonight&hide_border=true" alt="Principais linguagens da conta"/>

<br/>

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Daniel%20Macedo-0b1020?style=for-the-badge&logo=linkedin&logoColor=00E5FF)](https://www.linkedin.com/in/daniel-macedo-54bb46210/)
[![GitHub](https://img.shields.io/badge/GitHub-nascimentomacedodani487--hue-0b1020?style=for-the-badge&logo=github&logoColor=8B5CF6)](https://github.com/nascimentomacedodani487-hue)

</div>

O card de linguagens reflete toda a conta do GitHub, não apenas este projeto.

</details>

## Próximos passos

### Capacidades da aplicação implementadas

- [x] Análise de negócio em linguagem natural com SQL gerado por LLM.
- [x] Guardrails de SQL por AST e execução analítica somente leitura.
- [x] Arquitetura multi-provedor com retry e observabilidade.
- [x] Histórico persistente de análises e gerenciamento de projetos.
- [x] AI Evaluation Engine com histórico de benchmarks e detalhes dos relatórios.
- [x] Comparação histórica entre relatórios de benchmark compatíveis.

### Subsistema experimental de ML

- [x] Contratos de ML e definições de disponibilidade de features.
- [x] Acesso e validação de datasets.
- [x] Divisão temporal e preprocessing.
- [x] Módulos de baselines, regressão, previsão de demanda e classificação.
- [x] Métricas de ML, histórico de experimentos e persistência de artefatos.
- [x] Validação individual e integrada dos módulos de ML.
- [ ] Consolidar a orquestração de experimentos e a execução por CLI.
- [ ] Completar os metadados de reprodutibilidade, incluindo janelas temporais e versões de dependências.
- [ ] Reproduzir benchmarks históricos pelo fluxo consolidado de experimentos.
- [ ] Definir e validar instantes operacionais de previsão e disponibilidade das features.
- [ ] Integrar capacidades selecionadas de ML à API backend.
- [ ] Desenvolver a experiência de ML no frontend e os testes de integração.

### Outras melhorias

- [ ] Expandir os datasets de benchmark e a cobertura dos casos de avaliação.
- [ ] Comparação de benchmarks entre provedores com critérios explícitos de compatibilidade.
- [ ] Ampliar os testes automatizados do frontend.
- [ ] Deploy hospedado.
- [ ] Screenshots reais e GIF de demonstração da aplicação.

<p align="right"><a href="#top">Voltar ao topo ↑</a></p>