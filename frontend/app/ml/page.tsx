"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import MLVisualAnalytics from "@/components/visualization/ml-visual-analytics";
import {
  fetchMLExecution,
  fetchMLExperiments,
  fetchMLHealth,
  fetchMLExperimentDetail,
  submitMLExperiment,
  type MLExecutionRecord,
  type MLExperiment,
  type MLExperimentType,
  type MLHealthResponse
} from "@/lib/ml";

const PAGE_SIZE = 20;
const POLLING_INTERVAL_MS = 2000;
const MAX_RANDOM_SEED = 2 ** 32 - 1;

const EXPERIMENT_TYPES: {
  value: MLExperimentType;
  label: string;
  description: string;
}[] = [
  {
    value: "cancellation_classification",
    label: "Classificação de cancelamentos",
    description:
      "Treina modelos para estimar a probabilidade de cancelamento de pedidos."
  },
  {
    value: "delivery_duration_regression",
    label: "Previsão de duração da entrega",
    description:
      "Compara modelos de regressão para estimar o tempo de entrega."
  },
  {
    value: "preparation_time_regression",
    label: "Previsão do tempo de preparo",
    description:
      "Compara modelos para estimar o tempo de preparação dos pedidos."
  }
];

function formatDate(value?: string | null): string {
  if (!value) return "—";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString("pt-BR", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit"
  });
}

function formatNumber(value: number): string {
  if (!Number.isFinite(value)) return "—";

  return new Intl.NumberFormat("pt-BR").format(value);
}

function formatFingerprint(value?: string): string {
  if (!value) return "Não informado";

  if (value.length <= 20) return value;

  return `${value.slice(0, 12)}...${value.slice(-8)}`;
}

function formatValue(value: unknown): string {
  if (value === null || value === undefined) {
    return "—";
  }

  if (typeof value === "number") {
    return Number.isFinite(value)
      ? new Intl.NumberFormat("pt-BR", {
          maximumFractionDigits: 6
        }).format(value)
      : "—";
  }

  if (typeof value === "boolean") {
    return value ? "Sim" : "Não";
  }

  if (typeof value === "string") {
    return value;
  }

  try {
    return JSON.stringify(value, null, 2) ?? "—";
  } catch {
    return "Valor indisponível";
  }
}

function getExperimentTypeLabel(type: string): string {
  return (
    EXPERIMENT_TYPES.find((item) => item.value === type)?.label ?? type
  );
}

function getStatusLabel(status: string): string {
  const labels: Record<string, string> = {
    available: "Disponível",
    degraded: "Degradado",
    queued: "Na fila",
    running: "Em execução",
    completed: "Concluído",
    failed: "Falhou",
    pending: "Pendente",
    success: "Concluído",
    failure: "Falhou"
  };

  return labels[status] ?? status;
}

function getStatusClasses(status: string): string {
  switch (status) {
    case "available":
    case "completed":
    case "success":
      return "border-emerald-500/20 bg-emerald-500/[0.07] text-emerald-400";

    case "running":
      return "border-blue-500/20 bg-blue-500/[0.07] text-blue-400";

    case "degraded":
    case "queued":
    case "pending":
      return "border-amber-500/20 bg-amber-500/[0.07] text-amber-300";

    case "failed":
    case "failure":
      return "border-red-500/20 bg-red-500/[0.07] text-red-400";

    default:
      return "border-white/10 bg-white/[0.04] text-zinc-400";
  }
}

function StatusBadge({ status }: { status: string }) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-1 text-[10px] font-medium ${getStatusClasses(status)}`}
    >
      {status === "running" && (
        <span className="mr-2 h-1.5 w-1.5 animate-pulse rounded-full bg-blue-400" />
      )}
      {getStatusLabel(status)}
    </span>
  );
}

function HealthIndicator({
  label,
  status
}: {
  label: string;
  status: string;
}) {
  const available = status === "available";

  return (
    <div className="flex items-center justify-between gap-3">
      <span className="text-xs text-zinc-400">{label}</span>

      <span
        className={`flex items-center gap-2 text-[10px] ${
          available ? "text-emerald-400" : "text-amber-300"
        }`}
      >
        <span
          className={`h-1.5 w-1.5 rounded-full ${
            available ? "bg-emerald-400" : "bg-amber-300"
          }`}
        />
        {available ? "Disponível" : "Indisponível"}
      </span>
    </div>
  );
}

function MetricCard({
  label,
  value,
  description
}: {
  label: string;
  value: string;
  description: string;
}) {
  return (
    <div className="rounded-xl border border-white/[0.07] bg-[#11141c] p-5">
      <p className="text-xs text-zinc-500">{label}</p>
      <p className="mt-3 text-2xl font-semibold text-white">{value}</p>
      <p className="mt-2 text-[10px] text-zinc-600">{description}</p>
    </div>
  );
}

export default function MLPage() {
  const [health, setHealth] = useState<MLHealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState("");

  const [experiments, setExperiments] = useState<MLExperiment[]>([]);
  const [totalExperiments, setTotalExperiments] = useState(0);
  const [hasMore, setHasMore] = useState(false);
  const [offset, setOffset] = useState(0);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [historyError, setHistoryError] = useState("");

  const [experimentType, setExperimentType] =
    useState<MLExperimentType>("cancellation_classification");
  const [randomSeed, setRandomSeed] = useState("42");
  const [submitting, setSubmitting] = useState(false);
  const [submissionError, setSubmissionError] = useState("");

  const [activeExecution, setActiveExecution] =
    useState<MLExecutionRecord | null>(null);
  const [executionPollingError, setExecutionPollingError] = useState("");

  const [selectedExperiment, setSelectedExperiment] =
    useState<MLExperiment | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState("");

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError("");

    try {
      const result = await fetchMLHealth();
      setHealth(result);
    } catch (error) {
      setHealth(null);
      setHealthError(
        error instanceof Error
          ? error.message
          : "Não foi possível consultar a disponibilidade do módulo ML."
      );
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const loadExperiments = useCallback(async (nextOffset = 0) => {
    setHistoryLoading(true);
    setHistoryError("");

    try {
      const result = await fetchMLExperiments({
        limit: PAGE_SIZE,
        offset: nextOffset
      });

      setExperiments(result.items);
      setTotalExperiments(result.pagination.total);
      setHasMore(result.pagination.has_more);
      setOffset(nextOffset);
    } catch (error) {
      setHistoryError(
        error instanceof Error
          ? error.message
          : "Não foi possível carregar o histórico de experimentos."
      );
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  const refreshDashboard = useCallback(async () => {
    await Promise.allSettled([
      loadHealth(),
      loadExperiments(0)
    ]);
  }, [loadHealth, loadExperiments]);

  // Agenda a carga inicial fora da execução síncrona do efeito.
  // Os estados iniciais já representam a interface em carregamento.
  useEffect(() => {
    const timeoutId = window.setTimeout(() => {
      void refreshDashboard();
    }, 0);

    return () => {
      window.clearTimeout(timeoutId);
    };
  }, [refreshDashboard]);

  // Consulta periodicamente a execução enquanto ela estiver ativa.
  useEffect(() => {
    const executionId = activeExecution?.experiment_id;
    const currentStatus = activeExecution?.status;

    if (
      !executionId ||
      (currentStatus !== "queued" && currentStatus !== "running")
    ) {
      return;
    }

    let disposed = false;

    const pollExecution = async () => {
      try {
        const latest = await fetchMLExecution(executionId);

        if (disposed) return;

        setActiveExecution(latest);
        setExecutionPollingError("");

        if (
          latest.status === "completed" ||
          latest.status === "failed"
        ) {
          void loadExperiments(0);
        }
      } catch (error) {
        if (disposed) return;

        setExecutionPollingError(
          error instanceof Error
            ? error.message
            : "Não foi possível atualizar o estado da execução."
        );
      }
    };

    const timer = window.setInterval(
      () => void pollExecution(),
      POLLING_INTERVAL_MS
    );

    void pollExecution();

    return () => {
      disposed = true;
      window.clearInterval(timer);
    };
  }, [
    activeExecution?.experiment_id,
    activeExecution?.status,
    loadExperiments
  ]);

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (submitting) return;

    const parsedSeed = Number(randomSeed);

    if (
      !Number.isSafeInteger(parsedSeed) ||
      parsedSeed < 0 ||
      parsedSeed > MAX_RANDOM_SEED
    ) {
      setSubmissionError(
        "Informe uma semente inteira entre 0 e 4294967295."
      );
      return;
    }

    setSubmitting(true);
    setSubmissionError("");
    setExecutionPollingError("");
    setSelectedExperiment(null);

    try {
      const result = await submitMLExperiment({
        experiment_type: experimentType,
        random_seed: parsedSeed
      });

      setActiveExecution(result.execution);
      void loadExperiments(0);
    } catch (error) {
      setSubmissionError(
        error instanceof Error
          ? error.message
          : "Não foi possível enviar o experimento."
      );
    } finally {
      setSubmitting(false);
    }
  }

  async function handleViewDetails(experimentId: string) {
    setDetailLoading(true);
    setDetailError("");
    setSelectedExperiment(null);

    try {
      const result = await fetchMLExperimentDetail(experimentId);
      setSelectedExperiment(result);
    } catch (error) {
      setDetailError(
        error instanceof Error
          ? error.message
          : "Não foi possível recuperar os detalhes do experimento."
      );
    } finally {
      setDetailLoading(false);
    }
  }

  const activeType = EXPERIMENT_TYPES.find(
    (item) => item.value === experimentType
  );

  const completedCount = experiments.filter(
    (item) => item.status === "completed"
  ).length;

  const failedCount = experiments.filter(
    (item) => item.status === "failed"
  ).length;

  const runningCount = experiments.filter(
    (item) => item.status === "running"
  ).length;

  return (
    <main className="min-h-screen bg-[#090b10] text-zinc-100">
      <header className="border-b border-white/[0.07] bg-[#0d0f15]">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-5 py-5 md:px-8">
          <div>
            <div className="flex items-center gap-2 text-[10px] font-semibold uppercase tracking-[0.2em] text-blue-400">
              <span>AI Business Analyst</span>
              <span className="text-zinc-700">/</span>
              <span>Machine Learning</span>
            </div>

            <h1 className="mt-2 text-2xl font-semibold text-white md:text-3xl">
              ML Experiments
            </h1>

            <p className="mt-2 max-w-2xl text-xs leading-6 text-zinc-500">
              Execute, acompanhe e consulte experimentos de classificação
              e regressão sobre o dataset de delivery.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Link
              href="/"
              className="rounded-lg border border-white/10 px-3 py-2 text-xs text-zinc-400 transition hover:bg-white/[0.05] hover:text-zinc-200"
            >
              ← Workspace
            </Link>

            <Link
              href="/evaluation"
              className="rounded-lg border border-white/10 px-3 py-2 text-xs text-zinc-400 transition hover:bg-white/[0.05] hover:text-zinc-200"
            >
              Evaluation Engine
            </Link>

            <button
              type="button"
              onClick={() => void refreshDashboard()}
              disabled={healthLoading || historyLoading}
              className="rounded-lg bg-blue-600 px-3 py-2 text-xs font-semibold text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {healthLoading || historyLoading
                ? "Atualizando..."
                : "↻ Atualizar"}
            </button>
          </div>
        </div>
      </header>

      <div className="mx-auto max-w-7xl space-y-8 px-5 py-8 md:px-8 md:py-10">
        {/* HEALTH */}
        <section className="grid grid-cols-1 gap-4 lg:grid-cols-[1.2fr_1fr]">
          <div className="rounded-xl border border-white/[0.07] bg-[#11141c] p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-violet-400">
                  System health
                </p>
                <h2 className="mt-2 text-base font-semibold text-white">
                  Disponibilidade do subsistema ML
                </h2>
              </div>

              {healthLoading ? (
                <span className="text-xs text-zinc-500">
                  Verificando...
                </span>
              ) : health ? (
                <StatusBadge status={health.status} />
              ) : (
                <StatusBadge status="failed" />
              )}
            </div>

            {healthError && (
              <div className="mt-4 rounded-lg border border-red-500/20 bg-red-500/[0.05] p-3">
                <p className="text-xs text-red-300">{healthError}</p>
              </div>
            )}

            {health && (
              <>
                <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-3">
                  <div className="rounded-lg bg-white/[0.03] p-3">
                    <HealthIndicator
                      label="Dataset"
                      status={health.checks.dataset_file}
                    />
                  </div>

                  <div className="rounded-lg bg-white/[0.03] p-3">
                    <HealthIndicator
                      label="Histórico"
                      status={health.checks.history_store}
                    />
                  </div>

                  <div className="rounded-lg bg-white/[0.03] p-3">
                    <HealthIndicator
                      label="Dependências ML"
                      status={health.checks.ml_dependencies}
                    />
                  </div>
                </div>

                <p className="mt-4 text-[10px] text-zinc-600">
                  Experimentos persistidos: {" "}
                  {health.experiment_count === null
                    ? "Não informado"
                    : formatNumber(health.experiment_count)}
                </p>
              </>
            )}

            {!health && !healthLoading && !healthError && (
              <p className="mt-4 text-xs text-zinc-500">
                Informações de disponibilidade não recebidas.
              </p>
            )}
          </div>

          <div className="rounded-xl border border-white/[0.07] bg-[#11141c] p-5">
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-blue-400">
              Experiment overview
            </p>

            <h2 className="mt-2 text-base font-semibold text-white">
              Histórico carregado
            </h2>

            <div className="mt-5 grid grid-cols-2 gap-3">
              <MetricCard
                label="Total de experimentos"
                value={formatNumber(totalExperiments)}
                description="Registros persistidos"
              />
              <MetricCard
                label="Em execução"
                value={formatNumber(runningCount)}
                description="Nesta página do histórico"
              />
              <MetricCard
                label="Concluídos"
                value={formatNumber(completedCount)}
                description="Nesta página do histórico"
              />
              <MetricCard
                label="Com falha"
                value={formatNumber(failedCount)}
                description="Nesta página do histórico"
              />
            </div>
          </div>
        </section>

        {/* SUBMISSION */}
        <section className="rounded-xl border border-white/[0.07] bg-[#11141c] p-5 md:p-6">
          <div className="mb-6">
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-violet-400">
              Experiment runner
            </p>

            <h2 className="mt-2 text-lg font-semibold text-white">
              Novo experimento
            </h2>

            <p className="mt-2 max-w-2xl text-xs leading-6 text-zinc-500">
              Escolha uma tarefa e envie o experimento para a fila controlada
              do backend. Os modelos e hiperparâmetros são definidos pelos
              catálogos internos do projeto.
            </p>
          </div>

          <form onSubmit={handleSubmit} className="space-y-5">
            <div>
              <label
                htmlFor="experiment-type"
                className="mb-2 block text-xs font-medium text-zinc-300"
              >
                Tipo de experimento
              </label>

              <select
                id="experiment-type"
                value={experimentType}
                onChange={(event) =>
                  setExperimentType(
                    event.target.value as MLExperimentType
                  )
                }
                disabled={submitting}
                className="w-full rounded-lg border border-white/10 bg-[#0d0f15] px-3 py-3 text-sm text-zinc-200 outline-none transition focus:border-blue-500/50 disabled:opacity-50"
              >
                {EXPERIMENT_TYPES.map((item) => (
                  <option
                    key={item.value}
                    value={item.value}
                    className="bg-[#11141c]"
                  >
                    {item.label}
                  </option>
                ))}
              </select>

              {activeType && (
                <p className="mt-2 text-[11px] leading-5 text-zinc-500">
                  {activeType.description}
                </p>
              )}
            </div>

            <div className="max-w-xs">
              <label
                htmlFor="random-seed"
                className="mb-2 block text-xs font-medium text-zinc-300"
              >
                Random seed
              </label>

              <input
                id="random-seed"
                type="number"
                min={0}
                max={MAX_RANDOM_SEED}
                step={1}
                value={randomSeed}
                onChange={(event) => setRandomSeed(event.target.value)}
                disabled={submitting}
                className="w-full rounded-lg border border-white/10 bg-[#0d0f15] px-3 py-3 text-sm text-zinc-200 outline-none transition focus:border-blue-500/50 disabled:opacity-50"
              />

              <p className="mt-2 text-[10px] text-zinc-600">
                Valor padrão: 42. Intervalo permitido: 0 a {" "}
                {formatNumber(MAX_RANDOM_SEED)}.
              </p>
            </div>

            {submissionError && (
              <div className="rounded-lg border border-red-500/20 bg-red-500/[0.05] p-3">
                <p className="text-xs text-red-300">{submissionError}</p>
              </div>
            )}

            <div className="flex flex-wrap items-center gap-3 border-t border-white/[0.06] pt-5">
              <button
                type="submit"
                disabled={submitting}
                className="rounded-lg bg-blue-600 px-5 py-3 text-xs font-semibold text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {submitting
                  ? "Enviando experimento..."
                  : "Iniciar experimento"}
              </button>

              <span className="text-[10px] text-zinc-600">
                A capacidade da fila é limitada pelo backend.
              </span>
            </div>
          </form>
        </section>

        {/* EXECUTION STATUS */}
        {activeExecution && (
          <section className="rounded-xl border border-blue-500/20 bg-blue-500/[0.035] p-5 md:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-blue-400">
                  Execution monitor
                </p>

                <h2 className="mt-2 text-base font-semibold text-white">
                  Acompanhamento da execução
                </h2>
              </div>

              <StatusBadge status={activeExecution.status} />
            </div>

            <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <div className="rounded-lg border border-white/[0.06] bg-black/20 p-3">
                <p className="text-[10px] text-zinc-500">Identificador</p>
                <p className="mt-2 break-all font-mono text-[11px] text-zinc-300">
                  {activeExecution.experiment_id}
                </p>
              </div>

              <div className="rounded-lg border border-white/[0.06] bg-black/20 p-3">
                <p className="text-[10px] text-zinc-500">Tipo</p>
                <p className="mt-2 text-xs text-zinc-300">
                  {getExperimentTypeLabel(activeExecution.experiment_type)}
                </p>
              </div>

              <div className="rounded-lg border border-white/[0.06] bg-black/20 p-3">
                <p className="text-[10px] text-zinc-500">Random seed</p>
                <p className="mt-2 text-xs text-zinc-300">
                  {activeExecution.random_seed}
                </p>
              </div>
            </div>

            {(activeExecution.status === "queued" ||
              activeExecution.status === "running") && (
              <div className="mt-5 flex items-center gap-3 rounded-lg bg-black/20 p-3">
                <span className="h-4 w-4 animate-spin rounded-full border-2 border-blue-400/30 border-t-blue-400" />

                <p className="text-xs text-zinc-400">
                  {activeExecution.status === "queued"
                    ? "O experimento está aguardando disponibilidade na fila."
                    : "O experimento está sendo processado pelo runner ML."}
                </p>
              </div>
            )}

            {activeExecution.status === "completed" && (
              <div className="mt-5 rounded-lg border border-emerald-500/15 bg-emerald-500/[0.04] p-3">
                <p className="text-xs text-emerald-300">
                  Execução concluída. Consulte o histórico para abrir os
                  resultados persistidos.
                </p>
              </div>
            )}

            {activeExecution.status === "failed" && (
              <div className="mt-5 rounded-lg border border-red-500/15 bg-red-500/[0.04] p-3">
                <p className="text-xs text-red-300">
                  {activeExecution.error_message ||
                    "A execução falhou. Consulte os registros persistidos para mais informações."}
                </p>
              </div>
            )}

            {executionPollingError && (
              <div className="mt-4 rounded-lg border border-amber-500/15 bg-amber-500/[0.04] p-3">
                <p className="text-xs text-amber-300">
                  Não foi possível atualizar o estado em tempo real: {" "}
                  {executionPollingError}
                </p>
                <p className="mt-1 text-[10px] text-zinc-500">
                  O acompanhamento utiliza memória local do processo da API.
                </p>
              </div>
            )}

            <p className="mt-4 text-[10px] text-zinc-600">
              O identificador da execução e o identificador do experimento
              persistido são compartilhados nesta integração.
            </p>
          </section>
        )}

        {/* HISTORY */}
        <section className="rounded-xl border border-white/[0.07] bg-[#11141c] p-5 md:p-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-violet-400">
                Experiment history
              </p>

              <h2 className="mt-2 text-lg font-semibold text-white">
                Histórico de experimentos
              </h2>

              <p className="mt-2 text-xs text-zinc-500">
                Registros persistidos pelo subsistema ML.
              </p>
            </div>

            <button
              type="button"
              onClick={() => void loadExperiments(0)}
              disabled={historyLoading}
              className="rounded-lg border border-white/10 px-3 py-2 text-xs text-zinc-400 transition hover:bg-white/[0.05] disabled:opacity-50"
            >
              {historyLoading ? "Carregando..." : "↻ Atualizar"}
            </button>
          </div>

          {historyError && (
            <div className="mt-5 rounded-lg border border-red-500/20 bg-red-500/[0.05] p-3">
              <p className="text-xs text-red-300">{historyError}</p>
            </div>
          )}

          {historyLoading && experiments.length === 0 && (
            <div className="flex items-center gap-3 py-10">
              <span className="h-4 w-4 animate-spin rounded-full border-2 border-blue-400/30 border-t-blue-400" />
              <p className="text-xs text-zinc-500">
                Consultando histórico...
              </p>
            </div>
          )}

          {!historyLoading && experiments.length === 0 && !historyError && (
            <div className="mt-6 rounded-lg border border-dashed border-white/10 px-4 py-10 text-center">
              <p className="text-sm font-medium text-zinc-300">
                Nenhum experimento registrado
              </p>
              <p className="mt-2 text-xs text-zinc-600">
                Os experimentos submetidos aparecerão aqui depois que
                forem registrados pelo runner.
              </p>
            </div>
          )}

          {experiments.length > 0 && (
            <div className="mt-6 space-y-3">
              {experiments.map((experiment) => (
                <article
                  key={experiment.experiment_id}
                  className="rounded-lg border border-white/[0.06] bg-white/[0.02] p-4 transition hover:border-white/[0.12]"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0">
                      <h3 className="break-words text-sm font-medium text-zinc-200">
                        {experiment.name || experiment.algorithm}
                      </h3>

                      <p className="mt-1 text-xs text-zinc-500">
                        {getExperimentTypeLabel(experiment.task_type)}
                      </p>
                    </div>

                    <StatusBadge status={experiment.status} />
                  </div>

                  <div className="mt-4 grid grid-cols-2 gap-3 text-xs md:grid-cols-4">
                    <div>
                      <p className="text-[10px] text-zinc-600">Algoritmo</p>
                      <p className="mt-1 break-words text-zinc-300">
                        {experiment.algorithm}
                      </p>
                    </div>

                    <div>
                      <p className="text-[10px] text-zinc-600">Target</p>
                      <p className="mt-1 break-words text-zinc-300">
                        {experiment.target}
                      </p>
                    </div>

                    <div>
                      <p className="text-[10px] text-zinc-600">Random seed</p>
                      <p className="mt-1 text-zinc-300">
                        {experiment.random_seed}
                      </p>
                    </div>

                    <div>
                      <p className="text-[10px] text-zinc-600">Criado em</p>
                      <p className="mt-1 text-zinc-300">
                        {formatDate(experiment.created_at)}
                      </p>
                    </div>
                  </div>

                  <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.05] pt-3">
                    <p className="min-w-0 break-all font-mono text-[10px] text-zinc-600">
                      {experiment.experiment_id}
                    </p>

                    <button
                      type="button"
                      onClick={() =>
                        void handleViewDetails(experiment.experiment_id)
                      }
                      disabled={detailLoading}
                      className="rounded-lg border border-blue-500/20 bg-blue-500/[0.06] px-3 py-2 text-[10px] font-medium text-blue-300 transition hover:bg-blue-500/[0.12] disabled:opacity-50"
                    >
                      Ver detalhes
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}

          {experiments.length > 0 && (
            <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-4">
              <p className="text-[10px] text-zinc-600">
                Exibindo {offset + 1}–{offset + experiments.length} de {totalExperiments}
              </p>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    void loadExperiments(Math.max(0, offset - PAGE_SIZE))
                  }
                  disabled={historyLoading || offset === 0}
                  className="rounded-lg border border-white/10 px-3 py-2 text-xs text-zinc-400 transition hover:bg-white/[0.05] disabled:cursor-not-allowed disabled:opacity-30"
                >
                  ← Anterior
                </button>

                <button
                  type="button"
                  onClick={() =>
                    void loadExperiments(offset + PAGE_SIZE)
                  }
                  disabled={historyLoading || !hasMore}
                  className="rounded-lg border border-white/10 px-3 py-2 text-xs text-zinc-400 transition hover:bg-white/[0.05] disabled:cursor-not-allowed disabled:opacity-30"
                >
                  Próxima →
                </button>
              </div>
            </div>
          )}
        </section>

        {/* DETAIL */}
        {(detailLoading || detailError || selectedExperiment) && (
          <section className="rounded-xl border border-white/[0.07] bg-[#11141c] p-5 md:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-blue-400">
                  Experiment details
                </p>

                <h2 className="mt-2 text-lg font-semibold text-white">
                  Detalhes do experimento
                </h2>
              </div>

              {selectedExperiment && (
                <button
                  type="button"
                  onClick={() => setSelectedExperiment(null)}
                  className="rounded-lg border border-white/10 px-3 py-2 text-xs text-zinc-400 transition hover:bg-white/[0.05]"
                >
                  Fechar
                </button>
              )}
            </div>

            {detailLoading && (
              <p className="mt-5 text-xs text-zinc-500">
                Carregando detalhes...
              </p>
            )}

            {detailError && (
              <p className="mt-5 rounded-lg border border-red-500/20 bg-red-500/[0.05] p-3 text-xs text-red-300">
                {detailError}
              </p>
            )}

            {selectedExperiment && (
              <div className="mt-5 space-y-5">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  <div className="rounded-lg bg-white/[0.03] p-3">
                    <p className="text-[10px] text-zinc-600">Status</p>
                    <div className="mt-2">
                      <StatusBadge status={selectedExperiment.status} />
                    </div>
                  </div>

                  <div className="rounded-lg bg-white/[0.03] p-3">
                    <p className="text-[10px] text-zinc-600">Dataset</p>
                    <p className="mt-2 text-xs text-zinc-300">
                      {selectedExperiment.dataset.name}
                    </p>
                  </div>

                  <div className="rounded-lg bg-white/[0.03] p-3">
                    <p className="text-[10px] text-zinc-600">
                      Artefato registrado
                    </p>
                    <p className="mt-2 text-xs text-zinc-300">
                      {selectedExperiment.artifact_registered ? "Sim" : "Não"}
                    </p>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold text-zinc-300">
                    Identidade do dataset
                  </p>

                  <div className="rounded-lg bg-black/20 p-3">
                    <p
                      className="break-all font-mono text-[10px] leading-5 text-zinc-500"
                      title={selectedExperiment.dataset.fingerprint}
                    >
                      SHA-256: {" "}
                      {formatFingerprint(
                        selectedExperiment.dataset.fingerprint
                      )}
                    </p>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold text-zinc-300">
                    Configuração do experimento
                  </p>

                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {[
                      ["Tarefa", selectedExperiment.task_type],
                      ["Target", selectedExperiment.target],
                      ["Algoritmo", selectedExperiment.algorithm],
                      ["Random seed", selectedExperiment.random_seed],
                      [
                        "Prediction moment",
                        selectedExperiment.prediction_moment
                      ],
                      [
                        "Features retrospectivas",
                        selectedExperiment.allow_retrospective_features
                      ],
                      ["Criado em", formatDate(selectedExperiment.created_at)],
                      ["Iniciado em", formatDate(selectedExperiment.started_at)],
                      [
                        "Finalizado em",
                        formatDate(selectedExperiment.finished_at)
                      ]
                    ].map(([label, value]) => (
                      <div
                        key={String(label)}
                        className="rounded-lg bg-white/[0.03] p-3"
                      >
                        <p className="text-[10px] text-zinc-600">{label}</p>
                        <p className="mt-2 break-words text-xs text-zinc-300">
                          {formatValue(value)}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold text-zinc-300">
                    Features utilizadas
                  </p>

                  {selectedExperiment.features.length > 0 ? (
                    <div className="overflow-x-auto rounded-lg border border-white/[0.06]">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-white/[0.03] text-zinc-500">
                          <tr>
                            <th className="px-3 py-3 font-medium">Feature</th>
                            <th className="px-3 py-3 font-medium">Origem</th>
                            <th className="px-3 py-3 font-medium">
                              Disponibilidade
                            </th>
                            <th className="px-3 py-3 font-medium">Modo</th>
                          </tr>
                        </thead>

                        <tbody>
                          {selectedExperiment.features.map((feature) => (
                            <tr
                              key={`${feature.source}-${feature.name}`}
                              className="border-t border-white/[0.05] text-zinc-300"
                            >
                              <td className="px-3 py-3 font-mono text-blue-300">
                                {feature.name}
                              </td>
                              <td className="px-3 py-3">{feature.source}</td>
                              <td className="px-3 py-3">
                                {feature.available_at}
                              </td>
                              <td className="px-3 py-3">
                                {feature.availability_mode}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <p className="text-xs text-zinc-500">
                      Nenhuma feature registrada.
                    </p>
                  )}
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold text-zinc-300">
                    Métricas
                  </p>

                  {Object.keys(selectedExperiment.metrics).length > 0 ? (
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                      {Object.entries(selectedExperiment.metrics).map(
                        ([key, value]) => (
                          <div
                            key={key}
                            className="rounded-lg bg-white/[0.03] p-3"
                          >
                            <p className="break-words text-[10px] text-zinc-500">
                              {key}
                            </p>
                            <p className="mt-2 break-words text-xs text-zinc-200">
                              {formatValue(value)}
                            </p>
                          </div>
                        )
                      )}
                    </div>
                  ) : (
                    <p className="text-xs text-zinc-500">
                      Nenhuma métrica registrada para este experimento.
                    </p>
                  )}
                </div>

                <div>
                  <p className="mb-2 text-xs font-semibold text-zinc-300">
                    Hiperparâmetros
                  </p>

                  <pre className="max-h-96 overflow-auto rounded-lg border border-white/[0.06] bg-black/20 p-4 text-[11px] leading-6 text-zinc-400">
                    {JSON.stringify(
                      selectedExperiment.hyperparameters,
                      null,
                      2
                    )}
                  </pre>
                </div>

                {selectedExperiment.status === "completed" &&
                  selectedExperiment.task_type === "regression" && (
                    <div className="border-t border-white/[0.06] pt-5">
                      <MLVisualAnalytics
                        experimentId={selectedExperiment.experiment_id}
                      />
                    </div>
                  )}

                {selectedExperiment.error && (
                  <div className="rounded-lg border border-red-500/20 bg-red-500/[0.05] p-3">
                    <p className="text-xs text-red-300">
                      {selectedExperiment.error}
                    </p>
                  </div>
                )}

                <div className="border-t border-white/[0.06] pt-4">
                  <p className="break-all font-mono text-[10px] text-zinc-600">
                    Experiment ID: {selectedExperiment.experiment_id}
                  </p>

                  <p className="mt-2 text-[10px] text-zinc-600">
                    Generator: {selectedExperiment.generator_version} · Code: {" "}
                    {selectedExperiment.code_version}
                  </p>
                </div>
              </div>
            )}
          </section>
        )}

        <footer className="border-t border-white/[0.06] pt-5">
          <p className="text-center text-[10px] leading-5 text-zinc-600">
            AI Business Analyst · Machine Learning Experiments
            <br />
            Execuções locais com histórico persistente e acompanhamento
            em memória do processo da API.
          </p>
        </footer>
      </div>
    </main>
  );
}
