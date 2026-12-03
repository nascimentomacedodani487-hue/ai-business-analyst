# Frontend — AI Business Analyst

Frontend do **AI Business Analyst**, desenvolvido com Next.js, React e TypeScript.

A interface conecta o usuário à API FastAPI e disponibiliza dois fluxos principais:

- **Business Analyst:** perguntas de negócio em linguagem natural, consultas SQL, resultados, gráficos e interpretações.
- **AI Evaluation Engine:** histórico de benchmarks, visualização de relatórios e comparação histórica entre avaliações compatíveis.

O subsistema experimental de Machine Learning é independente e ainda não possui interface frontend integrada.

## Technology stack

| Technology | Purpose |
|---|---|
| Next.js 16.4.6 | React framework and application routing |
| React 19 | User interface |
| TypeScript | Static typing |
| Tailwind CSS | Styling |
| Recharts | Data visualization |
| ESLint | Code quality |
| npm | Dependency management |

## Project structure

The following tree highlights the main application files and components. It is not an exhaustive listing of every frontend file.

```text
frontend/
├── app/
│   ├── page.tsx
│   └── evaluation/
│       └── page.tsx
├── components/
│   ├── history-manager.tsx
│   └── evaluation/
│       └── benchmark-history.tsx
├── lib/
│   └── evaluation.ts
├── public/
├── package.json
├── package-lock.json
└── next.config.ts
```

### Main routes

| Route | Description |
|---|---|
| `/` | Main Business Analyst interface |
| `/evaluation` | AI Evaluation Engine and benchmark history |

There is currently no `/ml` route or dedicated Machine Learning interface.

## Requirements

- Node.js 20.9 or newer.
- npm.
- Backend API running locally.

## Configuration

The frontend communicates with the backend through the `NEXT_PUBLIC_API_URL` environment variable.

Create a `.env.local` file in this directory:

```powershell
"NEXT_PUBLIC_API_URL=http://127.0.0.1:8000" | Out-File -Encoding ascii .env.local
```

The backend must allow requests from `http://localhost:3000` through its CORS configuration.

**Security:** Do not place Gemini, OpenAI or Anthropic API keys in frontend environment variables prefixed with `NEXT_PUBLIC_`. Variables with this prefix can be exposed to the browser. Provider credentials belong exclusively in the backend environment.

## Run locally

From the repository root, first initialize the backend according to the main [`README.md`](../README.md).

Then open a second terminal:

```powershell
cd frontend

# Install dependencies
npm install

# Start the development server
npm run dev
```

Open the main application:

**http://localhost:3000**

The Evaluation Engine is available at:

**http://localhost:3000/evaluation**

The frontend requires the backend to be running and correctly configured to perform API-dependent operations.

## Quality checks

Run these commands from the `frontend/` directory.

```powershell
# ESLint
npx eslint .

# TypeScript
npx tsc --noEmit

# Production build
npm run build
```

The project has been locally validated with ESLint, TypeScript and a successful Next.js production build.

These checks validate frontend code quality and compilation. They do not replace end-to-end validation of the complete application workflows.

## Integration boundaries

The frontend currently provides interfaces for:

- Business analysis and its results.
- Analysis history and organization.
- LLM benchmark history.
- Benchmark report details.
- Historical comparison of compatible benchmark runs.

The experimental Machine Learning subsystem is not integrated into the frontend. Its models, experiment history and artifacts are managed independently, without a dedicated user interface or `/ml` API workflow.

Do not present planned Machine Learning capabilities as available frontend features.

## Related documentation

- [Main project README](../README.md) — architecture, backend, AI orchestration, Evaluation Engine, security, installation and testing.
- [Product demonstration assets](../docs/assets/README.md) — instructions for recording application screenshots and demonstration GIFs.
- [Machine Learning specification](../docs/ml/ML_EXPERIMENT_SPEC.md) — experimental ML architecture, data contracts, validation and current limitations.

---

**AI Business Analyst** · Frontend documentation