
"use client";

import dynamic from "next/dynamic";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState
} from "react";

type PointCount = 10_000 | 100_000 | 300_000;

type BenchmarkProfile =
  | "basic"
  | "color"
  | "colorbar"
  | "full";

type UpdateStrategy = "react" | "imperative";

type CompletionSource = "wrapper" | "restyle";

type BenchmarkDataset = {
  pointCount: PointCount;
  x: Float32Array;
  y: Float32Array;
  z: Float32Array;
};

type ProfileMeasurement = {
  pointCount: PointCount;
  strategy: UpdateStrategy;
  fromProfile: BenchmarkProfile | null;
  profile: BenchmarkProfile;
  renderMs: number;
  heapBeforeBytes: number | null;
  heapAfterBytes: number | null;
};

type PendingRender = {
  pointCount: PointCount;
  strategy: UpdateStrategy;
  fromProfile: BenchmarkProfile | null;
  profile: BenchmarkProfile;
  startedAt: number;
  heapBeforeBytes: number | null;
  completionSource: CompletionSource;
  recordMeasurement: boolean;
};

type InteractionResult = {
  averageFps: number;
  p95FrameMs: number;
  slowFramePercent: number;
  sampleCount: number;
  durationMs: number;
};

type PerformanceWithMemory = Performance & {
  memory?: {
    usedJSHeapSize: number;
    totalJSHeapSize: number;
    jsHeapSizeLimit: number;
  };
};

type PlotlyCustomModule =
  typeof import("@/lib/visualization/plotly-custom");

type PlotlyRestyleUpdate = Parameters<
  PlotlyCustomModule["PlotlyAPI"]["restyle"]
>[1];

const POINT_OPTIONS: {
  value: PointCount;
  label: string;
}[] = [
  { value: 10_000, label: "10.000 pontos" },
  { value: 100_000, label: "100.000 pontos" },
  { value: 300_000, label: "300.000 pontos" }
];

const PROFILE_OPTIONS: {
  value: BenchmarkProfile;
  label: string;
  description: string;
}[] = [
  {
    value: "basic",
    label: "A — Básico",
    description: "Cor uniforme, sem colorbar e sem tooltip."
  },
  {
    value: "color",
    label: "B — Color",
    description: "Cor variável por Z, sem colorbar e sem tooltip."
  },
  {
    value: "colorbar",
    label: "C — Colorbar",
    description: "Cor variável por Z e colorbar, sem tooltip."
  },
  {
    value: "full",
    label: "D — Completo",
    description: "Cor variável por Z, colorbar e tooltip."
  }
];

const STRATEGY_OPTIONS: {
  value: UpdateStrategy;
  label: string;
  description: string;
}[] = [
  {
    value: "react",
    label: "React — Plotly.react()",
    description:
      "Atualização declarativa pelo wrapper React do Plotly."
  },
  {
    value: "imperative",
    label: "Imperativo — Plotly.restyle()",
    description:
      "Atualização direcionada dos atributos do trace existente."
  }
];

const PLOT_HEIGHT = 640;
const FPS_SAMPLE_DURATION_MS = 5_000;
const SLOW_FRAME_THRESHOLD_MS = 20;
const RENDER_TIMEOUT_MS = 60_000;

const SLATE_BLUE_COLOR = "#7896A9";

const SLATE_BLUE_COLORSCALE: [number, string][] = [
  [0.0, "#32495C"],
  [0.2, "#425D72"],
  [0.4, "#5A788D"],
  [0.6, "#7896A9"],
  [0.8, "#A0BBCB"],
  [1.0, "#D0E0E9"]
];

const HOVER_TEMPLATE =
  "X: %{x:.4f}<br>" +
  "Y: %{y:.4f}<br>" +
  "Z: %{z:.4f}<extra></extra>";

/**
 * Fallback de carregamento do módulo Plotly.
 */
function PlotLoadingFallback() {
  return (
    <div className="flex min-h-[400px] items-center justify-center">
      <p className="text-xs text-zinc-500">
        Carregando o mecanismo de visualização 3D...
      </p>
    </div>
  );
}

/**
 * Componente Plotly criado no escopo do módulo.
 *
 * O carregamento ocorre exclusivamente no navegador.
 * A identidade do componente permanece estável.
 */
const PlotComponent = dynamic(
  () =>
    import("@/lib/visualization/plotly-custom").then(
      (module) => module.Plot
    ),
  {
    ssr: false,
    loading: PlotLoadingFallback
  }
);

function getProfileLabel(
  profile: BenchmarkProfile
): string {
  return (
    PROFILE_OPTIONS.find(
      (option) => option.value === profile
    )?.label ?? profile
  );
}

function getStrategyLabel(
  strategy: UpdateStrategy
): string {
  return (
    STRATEGY_OPTIONS.find(
      (option) => option.value === strategy
    )?.label ?? strategy
  );
}

function readHeapBytes(): number | null {
  if (typeof performance === "undefined") {
    return null;
  }

  const extendedPerformance =
    performance as PerformanceWithMemory;

  const value =
    extendedPerformance.memory?.usedJSHeapSize;

  return typeof value === "number" &&
    Number.isFinite(value)
    ? value
    : null;
}

function formatDuration(value: number | null): string {
  if (value === null || !Number.isFinite(value)) {
    return "—";
  }

  return `${value.toFixed(2)} ms`;
}

function formatMemory(value: number | null): string {
  if (value === null) {
    return "Não disponível";
  }

  return `${(value / (1024 * 1024)).toFixed(2)} MB`;
}

function generateDataset(
  pointCount: PointCount
): BenchmarkDataset {
  const x = new Float32Array(pointCount);
  const y = new Float32Array(pointCount);
  const z = new Float32Array(pointCount);

  const modulus = 2_147_483_647;

  for (let i = 0; i < pointCount; i += 1) {
    const phase = i * 0.017;

    const noiseX =
      ((i * 48_271) % modulus) / modulus - 0.5;

    const noiseY =
      ((i * 69_621 + 17) % modulus) / modulus - 0.5;

    const noiseZ =
      ((i * 40_699 + 31) % modulus) / modulus - 0.5;

    x[i] =
      Math.sin(phase) * 1.2 +
      noiseX * 0.35;

    y[i] =
      Math.cos(phase * 0.83) * 0.9 +
      noiseY * 0.3;

    z[i] =
      Math.sin(phase * 0.37 + noiseZ) * 0.7 +
      Math.cos(phase * 1.21) * 0.25;
  }

  return {
    pointCount,
    x,
    y,
    z
  };
}

function calculateInteractionResult(
  intervals: number[],
  durationMs: number
): InteractionResult {
  const sorted = [...intervals].sort(
    (a, b) => a - b
  );

  const count = intervals.length;

  const averageFps =
    durationMs > 0
      ? count * 1000 / durationMs
      : 0;

  const p95Index = Math.min(
    count - 1,
    Math.ceil(count * 0.95) - 1
  );

  const p95FrameMs =
    count > 0
      ? sorted[p95Index]
      : 0;

  const slowFrames = intervals.filter(
    (value) => value > SLOW_FRAME_THRESHOLD_MS
  ).length;

  return {
    averageFps,
    p95FrameMs,
    slowFramePercent:
      count > 0
        ? slowFrames / count * 100
        : 0,
    sampleCount: count,
    durationMs
  };
}

/**
 * Monta o trace utilizado pelo modo declarativo.
 */
function buildPlotTrace(
  dataset: BenchmarkDataset,
  profile: BenchmarkProfile
) {
  const marker: Record<string, unknown> = {
    size: 2.5,
    opacity: 0.78
  };

  const trace: Record<string, unknown> = {
    type: "scatter3d",
    mode: "markers",
    name: "Observações sintéticas",
    x: dataset.x,
    y: dataset.y,
    z: dataset.z,
    marker
  };

  if (profile === "basic") {
    marker.color = SLATE_BLUE_COLOR;
    trace.hoverinfo = "skip";

    return trace;
  }

  marker.color = dataset.z;
  marker.colorscale = SLATE_BLUE_COLORSCALE;

  if (profile === "color") {
    marker.showscale = false;
    trace.hoverinfo = "skip";

    return trace;
  }

  marker.showscale = true;

  marker.colorbar = {
    title: {
      text: "Intensidade Z"
    },
    tickfont: {
      color: "#A0BBCB"
    },
    outlinecolor: "#334155",
    bgcolor: "#11141c"
  };

  if (profile === "colorbar") {
    trace.hoverinfo = "skip";

    return trace;
  }

  trace.hovertemplate = HOVER_TEMPLATE;

  return trace;
}

/**
 * Constrói uma atualização direcionada para o trace 0.
 *
 * Os valores são envolvidos em arrays para que o Plotly
 * interprete os arrays internos como valores dos pontos,
 * e não como valores destinados a traces diferentes.
 */
function buildRestyleUpdate(
  dataset: BenchmarkDataset,
  profile: BenchmarkProfile
): PlotlyRestyleUpdate {
  const hasVariableColor =
    profile !== "basic";

  const hasColorbar =
    profile === "colorbar" ||
    profile === "full";

  const hasTooltip =
    profile === "full";

  const colorValue = hasVariableColor
    ? dataset.z
    : SLATE_BLUE_COLOR;

  const colorScaleValue = hasVariableColor
    ? SLATE_BLUE_COLORSCALE
    : null;

  const colorbarValue = hasColorbar
    ? {
        title: {
          text: "Intensidade Z"
        },
        tickfont: {
          color: "#A0BBCB"
        },
        outlinecolor: "#334155",
        bgcolor: "#11141c"
      }
    : null;

  const update: Record<string, unknown> = {
    "marker.color": [colorValue],
    "marker.colorscale": [colorScaleValue],
    "marker.showscale": [hasColorbar],
    "marker.colorbar": [colorbarValue],
    hovertemplate: [
      hasTooltip
        ? HOVER_TEMPLATE
        : null
    ],
    hoverinfo: [
      hasTooltip
        ? "all"
        : "skip"
    ]
  };

  return update as PlotlyRestyleUpdate;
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
    <div className="rounded-xl border border-white/[0.08] bg-[#11141c] p-4">
      <p className="text-xs text-zinc-500">
        {label}
      </p>

      <p className="mt-3 break-words text-xl font-semibold text-white">
        {value}
      </p>

      <p className="mt-2 text-[10px] leading-5 text-zinc-600">
        {description}
      </p>
    </div>
  );
}

function TransitionHistory({
  results
}: {
  results: ProfileMeasurement[];
}) {
  return (
    <section className="rounded-xl border border-white/[0.08] bg-[#11141c] p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-white">
            Comparação React × Imperativo
          </h3>

          <p className="mt-2 text-[10px] leading-5 text-zinc-500">
            Histórico preservado por método e transição.
            A inicialização do gráfico é identificada separadamente.
          </p>
        </div>

        <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-[10px] text-[#A0BBCB]">
          {results.length} medições
        </span>
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[760px] text-left text-xs">
          <thead className="text-zinc-500">
            <tr>
              <th className="px-3 py-3 font-medium">
                Execução
              </th>

              <th className="px-3 py-3 font-medium">
                Método
              </th>

              <th className="px-3 py-3 font-medium">
                Transição
              </th>

              <th className="px-3 py-3 font-medium">
                Renderização
              </th>

              <th className="px-3 py-3 font-medium">
                Heap antes
              </th>

              <th className="px-3 py-3 font-medium">
                Heap depois
              </th>
            </tr>
          </thead>

          <tbody>
            {results.length === 0 ? (
              <tr>
                <td
                  colSpan={6}
                  className="border-t border-white/[0.06] px-3 py-6 text-center text-zinc-600"
                >
                  Nenhuma medição registrada.
                </td>
              </tr>
            ) : (
              results.map((result, index) => {
                const transition =
                  result.fromProfile === null
                    ? `Novo conjunto → ${getProfileLabel(result.profile)}`
                    : `${getProfileLabel(result.fromProfile)} → ${getProfileLabel(result.profile)}`;

                return (
                  <tr
                    key={`${index}-${result.strategy}-${result.profile}`}
                    className="border-t border-white/[0.06] text-zinc-300"
                  >
                    <td className="px-3 py-3 tabular-nums">
                      {index + 1}
                    </td>

                    <td className="px-3 py-3">
                      {result.strategy === "react"
                        ? "React"
                        : "Imperativo"}
                    </td>

                    <td className="px-3 py-3 font-medium">
                      {transition}

                      {result.fromProfile === null && (
                        <span className="ml-2 text-[9px] text-zinc-500">
                          Aquecimento
                        </span>
                      )}
                    </td>

                    <td className="px-3 py-3 tabular-nums">
                      {formatDuration(result.renderMs)}
                    </td>

                    <td className="px-3 py-3">
                      {formatMemory(result.heapBeforeBytes)}
                    </td>

                    <td className="px-3 py-3">
                      {formatMemory(result.heapAfterBytes)}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function PlotlyBenchmark() {
  const [plotReady, setPlotReady] = useState(false);
  const [plotLoadError, setPlotLoadError] = useState("");

  const [pointCount, setPointCount] =
    useState<PointCount>(10_000);

  const [strategy, setStrategy] =
    useState<UpdateStrategy>("react");

  const [profile, setProfile] =
    useState<BenchmarkProfile>("basic");

  /**
   * reactProfile representa exclusivamente o perfil
   * declarado nas propriedades do wrapper React.
   *
   * No modo imperativo ele permanece estável em A,
   * enquanto o trace real muda por Plotly.restyle().
   */
  const [reactProfile, setReactProfile] =
    useState<BenchmarkProfile>("basic");

  const [plotRevision, setPlotRevision] =
    useState(0);

  const [dataset, setDataset] =
    useState<BenchmarkDataset | null>(null);

  const [generationMs, setGenerationMs] =
    useState<number | null>(null);

  const [isGenerating, setIsGenerating] =
    useState(false);

  const [isRendering, setIsRendering] =
    useState(false);

  const [renderError, setRenderError] =
    useState("");

  const [measurements, setMeasurements] =
    useState<ProfileMeasurement[]>([]);

  const [isMeasuringFps, setIsMeasuringFps] =
    useState(false);

  const [interactionResult, setInteractionResult] =
    useState<InteractionResult | null>(null);

  const pendingRenderRef =
    useRef<PendingRender | null>(null);

  const renderTimeoutRef =
    useRef<number | null>(null);

  const generationFrameRef =
    useRef<number | null>(null);

  const fpsAnimationFrameRef =
    useRef<number | null>(null);

  const frameIntervalsRef =
    useRef<number[]>([]);

  const previousFrameTimeRef =
    useRef<number | null>(null);

  const graphDivRef =
    useRef<HTMLElement | null>(null);

  const plotModuleRef =
    useRef<PlotlyCustomModule | null>(null);

  /**
   * Referências síncronas para bloquear operações concorrentes.
   */
  const isGeneratingRef = useRef(false);
  const isRenderingRef = useRef(false);
  const isMeasuringFpsRef = useRef(false);

  /**
   * Pré-carrega a instância central do Plotly.
   *
   * O mesmo módulo disponibiliza o componente React
   * e a API imperativa.
   */
  useEffect(() => {
    let active = true;

    import("@/lib/visualization/plotly-custom")
      .then((module) => {
        if (!active) {
          return;
        }

        plotModuleRef.current = module;
        setPlotReady(true);
      })
      .catch((error: unknown) => {
        if (!active) {
          return;
        }

        setPlotLoadError(
          error instanceof Error
            ? error.message
            : "Não foi possível carregar o módulo Plotly."
        );
      });

    return () => {
      active = false;
    };
  }, []);

  /**
   * Limpa operações pendentes no desmontar.
   */
  useEffect(() => {
    return () => {
      if (generationFrameRef.current !== null) {
        cancelAnimationFrame(
          generationFrameRef.current
        );
      }

      if (fpsAnimationFrameRef.current !== null) {
        cancelAnimationFrame(
          fpsAnimationFrameRef.current
        );
      }

      if (renderTimeoutRef.current !== null) {
        window.clearTimeout(
          renderTimeoutRef.current
        );
      }

      pendingRenderRef.current = null;
      graphDivRef.current = null;

      isGeneratingRef.current = false;
      isRenderingRef.current = false;
      isMeasuringFpsRef.current = false;
    };
  }, []);

  const clearRenderTimeout = useCallback(() => {
    if (renderTimeoutRef.current !== null) {
      window.clearTimeout(
        renderTimeoutRef.current
      );

      renderTimeoutRef.current = null;
    }
  }, []);

  /**
   * Agenda uma operação de atualização.
   */
  const scheduleRenderMeasurement = useCallback(
    (pending: PendingRender) => {
      clearRenderTimeout();

      pendingRenderRef.current = pending;
      isRenderingRef.current = true;

      setIsRendering(true);

      renderTimeoutRef.current = window.setTimeout(
        () => {
          if (pendingRenderRef.current !== pending) {
            return;
          }

          pendingRenderRef.current = null;
          renderTimeoutRef.current = null;
          isRenderingRef.current = false;

          setIsRendering(false);

          setRenderError(
            "O Plotly não confirmou a conclusão da atualização em 60 segundos. Verifique o estado do gráfico antes de iniciar outra medição."
          );
        },
        RENDER_TIMEOUT_MS
      );
    },
    [clearRenderTimeout]
  );

  /**
   * Finaliza uma medição somente pela fonte de conclusão
   * esperada para aquela operação.
   *
   * Isso evita que eventos do wrapper sejam confundidos
   * com a conclusão de uma chamada imperativa.
   */
  const completePendingRender = useCallback(
    (
      source: CompletionSource,
      expected?: PendingRender
    ) => {
      const pending = pendingRenderRef.current;

      if (
        !pending ||
        pending.completionSource !== source ||
        (expected && pending !== expected)
      ) {
        return;
      }

      clearRenderTimeout();

      if (pending.recordMeasurement) {
        const measurement: ProfileMeasurement = {
          pointCount: pending.pointCount,
          strategy: pending.strategy,
          fromProfile: pending.fromProfile,
          profile: pending.profile,
          renderMs:
            performance.now() - pending.startedAt,
          heapBeforeBytes: pending.heapBeforeBytes,
          heapAfterBytes: readHeapBytes()
        };

        setMeasurements((previous) => [
          ...previous,
          measurement
        ]);
      }

      pendingRenderRef.current = null;
      isRenderingRef.current = false;

      setIsRendering(false);
    },
    [clearRenderTimeout]
  );

  /**
   * Encerra uma operação que falhou.
   */
  const failPendingRender = useCallback(
    (
      message: string,
      expected?: PendingRender
    ) => {
      const pending = pendingRenderRef.current;

      if (!pending || (expected && pending !== expected)) {
        return;
      }

      clearRenderTimeout();

      pendingRenderRef.current = null;
      isRenderingRef.current = false;

      setIsRendering(false);
      setRenderError(message);
    },
    [clearRenderTimeout]
  );

  /**
   * Callback do wrapper React.
   *
   * O graphDiv é reutilizado pelas operações imperativas.
   */
  const handlePlotLifecycle = useCallback(
    (
      _figure: unknown,
      graphDiv: HTMLElement
    ) => {
      graphDivRef.current = graphDiv;

      completePendingRender("wrapper");
    },
    [completePendingRender]
  );

  const handlePlotError = useCallback(
    (error: Error) => {
      failPendingRender(
        error.message ||
          "Ocorreu um erro durante a atualização do Plotly."
      );
    },
    [failPendingRender]
  );

  const handleWebGlContextLost = useCallback(() => {
    failPendingRender(
      "O contexto WebGL foi perdido. Reduza a quantidade de pontos ou recarregue a página."
    );
  }, [failPendingRender]);

  /**
   * Gera o conjunto e cria o gráfico inicial no perfil A.
   *
   * A inicialização é sempre realizada pelo wrapper React.
   * O histórico identifica explicitamente esse aquecimento.
   */
  const handleGenerateBenchmark = useCallback(() => {
    if (
      !plotReady ||
      isGeneratingRef.current ||
      isRenderingRef.current ||
      isMeasuringFpsRef.current
    ) {
      return;
    }

    isGeneratingRef.current = true;

    setIsGenerating(true);
    setRenderError("");
    setInteractionResult(null);
    setGenerationMs(null);
    setMeasurements([]);

    setProfile("basic");
    setReactProfile("basic");

    generationFrameRef.current =
      requestAnimationFrame(() => {
        generationFrameRef.current = null;

        const generationStartedAt =
          performance.now();

        try {
          const generated =
            generateDataset(pointCount);

          const elapsed =
            performance.now() - generationStartedAt;

          setGenerationMs(elapsed);

          const heapBeforeBytes = readHeapBytes();

          const pending: PendingRender = {
            pointCount: generated.pointCount,
            strategy: "react",
            fromProfile: null,
            profile: "basic",
            startedAt: performance.now(),
            heapBeforeBytes,
            completionSource: "wrapper",
            recordMeasurement: true
          };

          scheduleRenderMeasurement(pending);

          setDataset(generated);
        } catch (error: unknown) {
          failPendingRender(
            error instanceof Error
              ? `Falha ao gerar ou preparar o gráfico: ${error.message}`
              : "Falha ao gerar ou preparar o gráfico."
          );
        } finally {
          isGeneratingRef.current = false;
          setIsGenerating(false);
        }
      });
  }, [
    plotReady,
    pointCount,
    scheduleRenderMeasurement,
    failPendingRender
  ]);

  /**
   * Alterna o mecanismo de atualização.
   *
   * A mudança de método sempre sincroniza o gráfico para A
   * por Plotly.react(), sem acrescentar uma linha de medição.
   *
   * Assim, cada estratégia inicia a comparação a partir
   * do mesmo perfil visual.
   */
  const handleStrategyChange = useCallback(
    (nextStrategy: UpdateStrategy) => {
      if (
        !dataset ||
        nextStrategy === strategy ||
        isGeneratingRef.current ||
        isRenderingRef.current ||
        isMeasuringFpsRef.current
      ) {
        return;
      }

      setRenderError("");
      setInteractionResult(null);

      const pending: PendingRender = {
        pointCount: dataset.pointCount,
        strategy: nextStrategy,
        fromProfile: profile,
        profile: "basic",
        startedAt: performance.now(),
        heapBeforeBytes: readHeapBytes(),
        completionSource: "wrapper",
        recordMeasurement: false
      };

      scheduleRenderMeasurement(pending);

      setStrategy(nextStrategy);
      setProfile("basic");
      setReactProfile("basic");

      /**
       * Força a sincronização pelo wrapper mesmo se
       * reactProfile já estiver em A.
       */
      setPlotRevision((previous) => previous + 1);
    },
    [
      dataset,
      strategy,
      profile,
      scheduleRenderMeasurement
    ]
  );

  /**
   * Atualiza o perfil visual usando o método selecionado.
   */
  const handleProfileChange = useCallback(
    (nextProfile: BenchmarkProfile) => {
      if (
        !dataset ||
        nextProfile === profile ||
        isGeneratingRef.current ||
        isRenderingRef.current ||
        isMeasuringFpsRef.current
      ) {
        return;
      }

      setRenderError("");
      setInteractionResult(null);

      const completionSource: CompletionSource =
        strategy === "react"
          ? "wrapper"
          : "restyle";

      const pending: PendingRender = {
        pointCount: dataset.pointCount,
        strategy,
        fromProfile: profile,
        profile: nextProfile,
        startedAt: performance.now(),
        heapBeforeBytes: readHeapBytes(),
        completionSource,
        recordMeasurement: true
      };

      scheduleRenderMeasurement(pending);

      setProfile(nextProfile);

      if (strategy === "react") {
        /**
         * Alterar reactProfile cria um novo trace imutável,
         * acionando o mecanismo declarativo do wrapper.
         */
        setReactProfile(nextProfile);

        return;
      }

      /**
       * No modo imperativo, reactProfile permanece estável.
       * Somente os atributos do trace existente são atualizados.
       */
      void (async () => {
        try {
          const graphDiv = graphDivRef.current;
          const plotModule = plotModuleRef.current;

          if (!graphDiv) {
            throw new Error(
              "O elemento gráfico Plotly ainda não está disponível."
            );
          }

          if (!plotModule) {
            throw new Error(
              "O módulo Plotly ainda não está carregado."
            );
          }

          const update = buildRestyleUpdate(
            dataset,
            nextProfile
          );

          await plotModule.PlotlyAPI.restyle(
            graphDiv,
            update,
            0
          );

          completePendingRender("restyle", pending);
        } catch (error: unknown) {
          failPendingRender(
            error instanceof Error
              ? `Falha na atualização imperativa: ${error.message}`
              : "Falha na atualização imperativa.",
            pending
          );
        }
      })();
    },
    [
      dataset,
      profile,
      strategy,
      scheduleRenderMeasurement,
      completePendingRender,
      failPendingRender
    ]
  );

  /**
   * Mede callbacks requestAnimationFrame durante cinco segundos.
   *
   * Essa métrica não representa FPS direto da GPU.
   */
  const handleMeasureFps = useCallback(() => {
    if (
      !dataset ||
      isMeasuringFpsRef.current ||
      isGeneratingRef.current ||
      isRenderingRef.current
    ) {
      return;
    }

    isMeasuringFpsRef.current = true;

    setInteractionResult(null);
    setIsMeasuringFps(true);

    frameIntervalsRef.current = [];
    previousFrameTimeRef.current = null;

    const startedAt = performance.now();

    const sampleFrame = (timestamp: number) => {
      const previous =
        previousFrameTimeRef.current;

      if (previous !== null) {
        frameIntervalsRef.current.push(
          timestamp - previous
        );
      }

      previousFrameTimeRef.current = timestamp;

      const elapsed = timestamp - startedAt;

      if (elapsed >= FPS_SAMPLE_DURATION_MS) {
        const measured = calculateInteractionResult(
          frameIntervalsRef.current,
          elapsed
        );

        setInteractionResult(measured);

        isMeasuringFpsRef.current = false;

        setIsMeasuringFps(false);

        fpsAnimationFrameRef.current = null;

        return;
      }

      fpsAnimationFrameRef.current =
        requestAnimationFrame(sampleFrame);
    };

    fpsAnimationFrameRef.current =
      requestAnimationFrame(sampleFrame);
  }, [dataset]);

  /**
   * Trace declarativo.
   *
   * No modo imperativo, reactProfile não muda entre transições.
   * Portanto, o wrapper não recebe novos atributos de trace.
   */
  const plotData = useMemo(() => {
    if (!dataset) {
      return [];
    }

    return [
      buildPlotTrace(dataset, reactProfile)
    ];
  }, [dataset, reactProfile]);

  const plotLayout = useMemo(
    () => ({
      title: {
        text: "Plotly WebGL — Scatter 3D",
        font: {
          color: "#e4e4e7",
          size: 16
        }
      },
      autosize: true,
      height: PLOT_HEIGHT,
      margin: {
        l: 0,
        r: 0,
        t: 55,
        b: 0
      },
      paper_bgcolor: "#11141c",
      plot_bgcolor: "#11141c",
      font: {
        color: "#d4d4d8"
      },
      scene: {
        bgcolor: "#11141c",
        xaxis: {
          title: { text: "X sintético" },
          gridcolor: "#303642",
          zerolinecolor: "#555e6b"
        },
        yaxis: {
          title: { text: "Y sintético" },
          gridcolor: "#303642",
          zerolinecolor: "#555e6b"
        },
        zaxis: {
          title: { text: "Z sintético" },
          gridcolor: "#303642",
          zerolinecolor: "#555e6b"
        }
      },
      uirevision: "plotly-benchmark-3d"
    }),
    []
  );

  const plotConfig = useMemo(
    () => ({
      responsive: true,
      displaylogo: false,
      scrollZoom: true
    }),
    []
  );

  const plotStyle = useMemo(
    () => ({
      width: "100%",
      height: `${PLOT_HEIGHT}px`
    }),
    []
  );

  const activeMeasurement = useMemo(
    () =>
      [...measurements]
        .reverse()
        .find(
          (measurement) =>
            measurement.strategy === strategy &&
            measurement.profile === profile
        ),
    [measurements, strategy, profile]
  );

  return (
    <main className="min-h-screen bg-[#090b10] px-5 py-8 text-zinc-100">
      <div className="mx-auto max-w-7xl space-y-6">
        <header className="space-y-2">
          <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-blue-400">
            AI Business Analyst / Visual Analytics
          </p>

          <h1 className="text-2xl font-semibold text-white md:text-3xl">
            Plotly 3D Benchmark
          </h1>

          <p className="max-w-3xl text-xs leading-6 text-zinc-500">
            Comparação experimental entre atualização declarativa
            com Plotly.react() e atualização direcionada com
            Plotly.restyle(). Dados sintéticos determinísticos,
            sem observações reais dos experimentos ML.
          </p>
        </header>

        <section className="rounded-xl border border-white/[0.08] bg-[#11141c] p-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <div>
              <label
                htmlFor="benchmark-point-count"
                className="mb-2 block text-xs font-medium text-zinc-300"
              >
                Quantidade de pontos
              </label>

              <select
                id="benchmark-point-count"
                value={pointCount}
                onChange={(event) =>
                  setPointCount(
                    Number(event.target.value) as PointCount
                  )
                }
                disabled={
                  isGenerating ||
                  isRendering ||
                  isMeasuringFps ||
                  Boolean(dataset)
                }
                className="w-full rounded-lg border border-white/10 bg-[#0d0f15] px-3 py-3 text-sm text-zinc-200 outline-none focus:border-blue-500/50 disabled:opacity-50"
              >
                {POINT_OPTIONS.map((option) => (
                  <option
                    key={option.value}
                    value={option.value}
                    className="bg-[#11141c]"
                  >
                    {option.label}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="benchmark-strategy"
                className="mb-2 block text-xs font-medium text-zinc-300"
              >
                Mecanismo de atualização
              </label>

              <select
                id="benchmark-strategy"
                value={strategy}
                onChange={(event) =>
                  handleStrategyChange(
                    event.target.value as UpdateStrategy
                  )
                }
                disabled={
                  !dataset ||
                  isGenerating ||
                  isRendering ||
                  isMeasuringFps
                }
                className="w-full rounded-lg border border-white/10 bg-[#0d0f15] px-3 py-3 text-sm text-zinc-200 outline-none focus:border-blue-500/50 disabled:opacity-50"
              >
                {STRATEGY_OPTIONS.map((option) => (
                  <option
                    key={option.value}
                    value={option.value}
                    className="bg-[#11141c]"
                  >
                    {option.label}
                  </option>
                ))}
              </select>

              <p className="mt-2 text-[10px] text-zinc-500">
                {
                  STRATEGY_OPTIONS.find(
                    (item) => item.value === strategy
                  )?.description
                }
              </p>
            </div>

            <div>
              <label
                htmlFor="benchmark-profile"
                className="mb-2 block text-xs font-medium text-zinc-300"
              >
                Perfil de renderização
              </label>

              <select
                id="benchmark-profile"
                value={profile}
                onChange={(event) =>
                  handleProfileChange(
                    event.target.value as BenchmarkProfile
                  )
                }
                disabled={
                  !dataset ||
                  isGenerating ||
                  isRendering ||
                  isMeasuringFps
                }
                className="w-full rounded-lg border border-white/10 bg-[#0d0f15] px-3 py-3 text-sm text-zinc-200 outline-none focus:border-blue-500/50 disabled:opacity-50"
              >
                {PROFILE_OPTIONS.map((option) => (
                  <option
                    key={option.value}
                    value={option.value}
                    className="bg-[#11141c]"
                  >
                    {option.label}
                  </option>
                ))}
              </select>

              <p className="mt-2 text-[10px] text-zinc-500">
                {
                  PROFILE_OPTIONS.find(
                    (item) => item.value === profile
                  )?.description
                }
              </p>
            </div>
          </div>

          <div className="mt-5 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleGenerateBenchmark}
              disabled={
                !plotReady ||
                isGenerating ||
                isRendering ||
                isMeasuringFps
              }
              className="rounded-lg bg-blue-600 px-5 py-3 text-xs font-semibold text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isGenerating
                ? "Gerando dados..."
                : isRendering
                  ? "Atualizando gráfico..."
                  : !plotReady
                    ? "Carregando Plotly..."
                    : dataset
                      ? "Gerar novo conjunto"
                      : "Gerar conjunto e renderizar"}
            </button>

            {dataset && (
              <span className="text-[10px] text-zinc-500">
                Conjunto mantido em memória:{" "}
                {dataset.pointCount.toLocaleString("pt-BR")} pontos
              </span>
            )}
          </div>

          {!plotReady && !plotLoadError && (
            <p className="mt-4 text-xs text-zinc-500">
              Preparando a instância modular do Plotly...
            </p>
          )}

          {isRendering && (
            <p className="mt-4 text-xs text-[#A0BBCB]">
              Aguardando a confirmação da atualização pelo Plotly...
            </p>
          )}

          {plotLoadError && (
            <p className="mt-4 rounded-lg border border-red-500/20 bg-red-500/[0.05] p-3 text-xs text-red-300">
              {plotLoadError}
            </p>
          )}

          {renderError && (
            <p className="mt-4 rounded-lg border border-red-500/20 bg-red-500/[0.05] p-3 text-xs text-red-300">
              {renderError}
            </p>
          )}
        </section>

        <section className="overflow-hidden rounded-xl border border-white/[0.08] bg-[#11141c]">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.06] px-5 py-4">
            <div>
              <h2 className="text-sm font-semibold text-white">
                Visualização tridimensional
              </h2>

              <p className="mt-1 text-[10px] text-zinc-500">
                Rotação, zoom e exploração da nuvem de pontos.
              </p>
            </div>

            {dataset && (
              <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-[10px] text-[#A0BBCB]">
                {dataset.pointCount.toLocaleString("pt-BR")} pontos
              </span>
            )}
          </div>

          <div className="min-h-[400px] p-2 md:p-4">
            {dataset ? (
              <PlotComponent
                data={plotData}
                layout={plotLayout}
                config={plotConfig}
                revision={plotRevision}
                useResizeHandler
                style={plotStyle}
                onInitialized={handlePlotLifecycle}
                onUpdate={handlePlotLifecycle}
                onError={handlePlotError}
                onWebGlContextLost={handleWebGlContextLost}
              />
            ) : (
              <div className="flex min-h-[400px] items-center justify-center">
                <p className="max-w-md text-center text-xs leading-6 text-zinc-600">
                  {plotReady
                    ? "Gere um conjunto de pontos para iniciar a visualização."
                    : "Aguardando carregamento do Plotly."}
                </p>
              </div>
            )}
          </div>
        </section>

        <section className="space-y-3">
          <h2 className="text-sm font-semibold text-white">
            Métricas do perfil ativo
          </h2>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            <MetricCard
              label="Pontos"
              value={
                dataset
                  ? dataset.pointCount.toLocaleString("pt-BR")
                  : "—"
              }
              description="Observações sintéticas mantidas no conjunto atual."
            />

            <MetricCard
              label="Geração dos dados"
              value={formatDuration(generationMs)}
              description="Tempo para preencher os três vetores Float32Array."
            />

            <MetricCard
              label="Renderização / atualização"
              value={formatDuration(
                activeMeasurement?.renderMs ?? null
              )}
              description="Tempo até a confirmação da atualização pelo mecanismo ativo."
            />

            <MetricCard
              label="FPS médio estimado"
              value={
                interactionResult
                  ? interactionResult.averageFps.toFixed(1)
                  : "—"
              }
              description="Frequência média dos callbacks requestAnimationFrame."
            />

            <MetricCard
              label="P95 do intervalo"
              value={formatDuration(
                interactionResult?.p95FrameMs ?? null
              )}
              description="Percentil 95 dos intervalos entre callbacks."
            />

            <MetricCard
              label="Frames acima de 20 ms"
              value={
                interactionResult
                  ? `${interactionResult.slowFramePercent.toFixed(1)}%`
                  : "—"
              }
              description="Percentual de intervalos acima do limite definido."
            />
          </div>
        </section>

        <TransitionHistory results={measurements} />

        <section className="rounded-xl border border-white/[0.08] bg-[#11141c] p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-semibold text-white">
                Medição de interação
              </h3>

              <p className="mt-1 max-w-2xl text-[10px] leading-5 text-zinc-500">
                Inicie a medição e arraste o gráfico para rotacionar
                e aplicar zoom durante cinco segundos. A medição
                representa os intervalos entre callbacks do navegador,
                não o FPS direto da GPU.
              </p>
            </div>

            <button
              type="button"
              onClick={handleMeasureFps}
              disabled={
                !dataset ||
                isMeasuringFps ||
                isGenerating ||
                isRendering
              }
              className="rounded-lg border border-white/10 px-4 py-2.5 text-xs font-medium text-zinc-300 transition hover:bg-white/[0.05] disabled:cursor-not-allowed disabled:opacity-40"
            >
              {isMeasuringFps
                ? "Medindo por 5 segundos..."
                : "Iniciar medição"}
            </button>
          </div>

          {interactionResult && (
            <p className="mt-4 text-[10px] leading-5 text-zinc-500">
              Método: {getStrategyLabel(strategy)}
              {" · "}
              Perfil: {profile.toUpperCase()}
              {" · "}
              Amostra: {interactionResult.sampleCount} intervalos
              {" · "}
              Duração: {interactionResult.durationMs.toFixed(0)} ms
              {" · "}
              Limite: {SLOW_FRAME_THRESHOLD_MS} ms
            </p>
          )}
        </section>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <MetricCard
            label="Heap antes da atualização"
            value={formatMemory(
              activeMeasurement?.heapBeforeBytes ?? null
            )}
            description="Memória JavaScript reportada antes da atualização."
          />

          <MetricCard
            label="Heap depois da atualização"
            value={formatMemory(
              activeMeasurement?.heapAfterBytes ?? null
            )}
            description="Memória JavaScript reportada após a atualização. Não representa necessariamente a memória da GPU."
          />
        </div>

        <footer className="border-t border-white/[0.06] pt-5">
          <p className="text-center text-[10px] leading-5 text-zinc-600">
            AI Business Analyst · ML Visual Analytics · Etapa 13.5.5.4
          </p>
        </footer>
      </div>
    </main>
  );
}
