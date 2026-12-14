"use client";

import { useMemo, useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Brush,
  ScatterChart,
  Scatter,
  ZAxis
} from "recharts";

type ChartType = "bar" | "line" | "pie";

type VisualizationType =
  | "standard"
  | "grouped"
  | "kpi"
  | "heatmap"
  | "scatter"
  | "multi";

type MetricFormat =
  | "currency"
  | "percentage"
  | "integer"
  | "number";

type ChartSeries = {
  data_key: string;
  label: string;
};

type ChartMetric = {
  key: string;
  label: string;
  value: number;
  format?: MetricFormat;
  unit_group?: string;
};

type ChartInteraction = {
  tooltip?: boolean;
  legend_toggle?: boolean;
  zoom?: boolean;
};

export interface AnalyticsChartConfig {
  type?: ChartType;
  visualization?: VisualizationType;
  title: string;
  label_key: string;
  value_key: string;
  data?: Record<string, unknown>[];
  series?: ChartSeries[];
  layout?: "horizontal" | "vertical";
  metrics?: ChartMetric[];
  charts?: AnalyticsChartConfig[];
  x_key?: string | null;
  y_key?: string | null;
  size_key?: string | null;
  color_key?: string | null;
  x_label?: string | null;
  y_label?: string | null;
  size_label?: string | null;
  metric_format?: MetricFormat;
  interaction?: ChartInteraction;
}

interface AnalyticsChartProps {
  data?: Record<string, unknown>[];
  type?: ChartType;
  title?: string;
  labelKey?: string;
  valueKey?: string;
  series?: ChartSeries[];
  config?: AnalyticsChartConfig;
  visualization?: VisualizationType;
  layout?: "horizontal" | "vertical";
  metrics?: ChartMetric[];
  charts?: AnalyticsChartConfig[];
  xKey?: string | null;
  yKey?: string | null;
  sizeKey?: string | null;
  colorKey?: string | null;
  metricFormat?: MetricFormat;
  interaction?: ChartInteraction;
}

type SelectedHeatmapCell = {
  x: string;
  y: string;
  value: number | null;
};

const EMPTY_CHART_DATA: Record<string, unknown>[] = [];

const COLORS = [
  "#3B82F6",
  "#8B5CF6",
  "#06B6D4",
  "#10B981",
  "#F59E0B",
  "#EC4899",
  "#F97316",
  "#14B8A6"
];

const MONTHS = [
  "jan",
  "fev",
  "mar",
  "abr",
  "mai",
  "jun",
  "jul",
  "ago",
  "set",
  "out",
  "nov",
  "dez"
];

const TOOLTIP_STYLE = {
  backgroundColor: "#18181b",
  border: "1px solid #3f3f46",
  borderRadius: "10px",
  color: "#fff",
  padding: "10px 14px",
  boxShadow: "0 8px 24px rgba(0, 0, 0, 0.25)"
};

const TOOLTIP_LABEL_STYLE = {
  color: "#a1a1aa",
  fontSize: "12px",
  fontWeight: 600,
  marginBottom: "6px"
};

const TOOLTIP_ITEM_STYLE = {
  color: "#e4e4e7",
  fontSize: "12px",
  paddingTop: "3px",
  paddingBottom: "3px"
};

const AXIS_TICK = {
  fill: "#a1a1aa",
  fontSize: 11
};

const GRID_STYLE = {
  strokeDasharray: "3 3",
  stroke: "#27272a"
};

const PERCENT_FORMATTER = new Intl.NumberFormat("pt-BR", {
  style: "percent",
  maximumFractionDigits: 1
});

function normalizeMetricName(value: string): string {
  return value
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[_-]+/g, " ");
}

/**
 * Identifica o formato de uma métrica usando seu nome.
 */
function resolveMetricFormat(identifier: string): MetricFormat {
  const normalized = normalizeMetricName(identifier);

  const currencyPattern =
    /\b(revenue|faturamento|receita|amount|valor|preco|price|ticket|cost|custo|despesa|expense|gmv|vendas valor|sales value)\b/;

  const percentagePattern =
    /\b(percent|percentage|percentual|porcentagem|taxa|rate|margin|margem|share|participacao|proportion|conversion|conversao)\b/;

  const integerPattern =
    /\b(count|quantidade|qtd|pedidos|orders|order|clientes|customers|customer|restaurantes|restaurants|motoristas|drivers|unidades|units|itens|items|volume)\b/;

  if (currencyPattern.test(normalized)) {
    return "currency";
  }

  if (percentagePattern.test(normalized)) {
    return "percentage";
  }

  if (integerPattern.test(normalized)) {
    return "integer";
  }

  return "number";
}

function toFiniteNumber(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }

  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);

    if (Number.isFinite(parsed)) {
      return parsed;
    }
  }

  return null;
}

/**
 * Alguns indicadores chegam como fração decimal (0.0362),
 * enquanto outros já chegam em escala percentual (3.62).
 */
function normalizePercentage(value: number): number {
  if (value !== 0 && Math.abs(value) <= 1) {
    return value * 100;
  }

  return value;
}

function formatMetricValue(
  value: unknown,
  format: MetricFormat
): string {
  const numericValue = toFiniteNumber(value);

  if (numericValue === null) {
    return value === null || value === undefined
      ? "—"
      : String(value);
  }

  switch (format) {
    case "currency":
      return new Intl.NumberFormat("pt-BR", {
        style: "currency",
        currency: "BRL",
        minimumFractionDigits: 2,
        maximumFractionDigits: 2
      }).format(numericValue);

    case "percentage":
      return (
        new Intl.NumberFormat("pt-BR", {
          minimumFractionDigits: 1,
          maximumFractionDigits: 2
        }).format(normalizePercentage(numericValue)) + "%"
      );

    case "integer":
      return new Intl.NumberFormat("pt-BR", {
        maximumFractionDigits: 0
      }).format(numericValue);

    default:
      return new Intl.NumberFormat("pt-BR", {
        minimumFractionDigits: 0,
        maximumFractionDigits: 2
      }).format(numericValue);
  }
}

/**
 * Formatação compacta para os eixos.
 */
function formatAxisValue(
  value: unknown,
  format: MetricFormat
): string {
  const numericValue = toFiniteNumber(value);

  if (numericValue === null) {
    return String(value ?? "");
  }

  if (format === "currency") {
    return new Intl.NumberFormat("pt-BR", {
      style: "currency",
      currency: "BRL",
      notation: "compact",
      maximumFractionDigits: 1
    }).format(numericValue);
  }

  if (format === "percentage") {
    return (
      new Intl.NumberFormat("pt-BR", {
        minimumFractionDigits: 0,
        maximumFractionDigits: 1
      }).format(normalizePercentage(numericValue)) + "%"
    );
  }

  return new Intl.NumberFormat("pt-BR", {
    notation: "compact",
    maximumFractionDigits: format === "integer" ? 0 : 1
  }).format(numericValue);
}

/**
 * Melhora a apresentação dos períodos no eixo X.
 *
 * 2025-01    -> jan/2025
 * 2025-01-15 -> 15/01
 */
function formatCategoryLabel(value: unknown): string {
  const label = String(value ?? "");

  const monthlyMatch = /^(\d{4})-(\d{2})$/.exec(label);

  if (monthlyMatch) {
    const year = monthlyMatch[1];
    const month = Number(monthlyMatch[2]);

    if (month >= 1 && month <= 12) {
      return `${MONTHS[month - 1]}/${year}`;
    }
  }

  const dailyMatch = /^(\d{4})-(\d{2})-(\d{2})(?:T.*)?$/.exec(
    label
  );

  if (dailyMatch) {
    return `${dailyMatch[3]}/${dailyMatch[2]}`;
  }

  return label;
}

function humanizeLabel(value: string): string {
  return value
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

function getRowValues(
  data: Record<string, unknown>[],
  key: string
): string[] {
  return Array.from(
    new Set(
      data
        .map((row) => row[key])
        .filter(
          (value): value is string | number =>
            value !== null &&
            value !== undefined &&
            (typeof value === "string" || typeof value === "number")
        )
        .map(String)
    )
  );
}

function getCellColor(
  value: number,
  minimum: number,
  maximum: number
): string {
  const range = maximum - minimum;

  const intensity =
    range === 0
      ? 0.5
      : Math.max(0, Math.min(1, (value - minimum) / range));

  const lightness = 17 + intensity * 29;

  return `hsl(220, 82%, ${lightness}%)`;
}

function SeriesLegend({
  items,
  colors,
  hiddenItems,
  onToggle
}: {
  items: { key: string; label: string }[];
  colors: string[];
  hiddenItems: string[];
  onToggle: (key: string) => void;
}) {
  if (items.length === 0) {
    return null;
  }

  return (
    <div className="mt-4 flex flex-wrap items-center justify-center gap-x-4 gap-y-2">
      {items.map((item, index) => {
        const hidden = hiddenItems.includes(item.key);

        return (
          <button
            key={item.key}
            type="button"
            onClick={() => onToggle(item.key)}
            aria-pressed={!hidden}
            className={`flex items-center gap-2 rounded-md px-2 py-1 text-xs transition ${
              hidden
                ? "text-zinc-600 opacity-50"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
            title={hidden ? "Mostrar série" : "Ocultar série"}
          >
            <span
              className="h-2.5 w-2.5 rounded-full"
              style={{
                backgroundColor: hidden ? "#52525b" : colors[index % colors.length]
              }}
            />
            <span className={hidden ? "line-through" : ""}>
              {item.label}
            </span>
          </button>
        );
      })}
    </div>
  );
}

function MetricCard({
  metric
}: {
  metric: ChartMetric;
}) {
  const format =
    metric.format ?? resolveMetricFormat(metric.key);

  return (
    <div className="rounded-xl border border-white/[0.07] bg-[#11141c] p-4 transition hover:border-blue-500/30 hover:bg-white/[0.035]">
      <p className="text-xs font-medium text-zinc-500">
        {metric.label}
      </p>

      <p className="mt-3 break-words text-2xl font-semibold text-white">
        {formatMetricValue(metric.value, format)}
      </p>

      {metric.unit_group && (
        <p className="mt-2 text-[10px] capitalize text-zinc-600">
          {metric.unit_group === "percentage"
            ? "Percentual"
            : metric.unit_group === "duration"
              ? "Tempo"
              : metric.unit_group === "currency"
                ? "Financeiro"
                : metric.unit_group === "count"
                  ? "Quantidade"
                  : "Indicador"}
        </p>
      )}
    </div>
  );
}

function HeatmapVisualization({
  data,
  title,
  xKey,
  yKey,
  valueKey
}: {
  data: Record<string, unknown>[];
  title: string;
  xKey: string;
  yKey: string;
  valueKey: string;
}) {
  const [selectedCell, setSelectedCell] =
    useState<SelectedHeatmapCell | null>(null);

  const xValues = useMemo(
    () => getRowValues(data, xKey),
    [data, xKey]
  );

  const yValues = useMemo(
    () => getRowValues(data, yKey),
    [data, yKey]
  );

  const cellMap = useMemo(() => {
    const cells = new Map<string, number>();

    for (const row of data) {
      const x = String(row[xKey] ?? "");
      const y = String(row[yKey] ?? "");
      const value = toFiniteNumber(row[valueKey]);

      if (!x || !y || value === null) {
        continue;
      }

      cells.set(`${x}\u0000${y}`, value);
    }

    return cells;
  }, [data, xKey, yKey, valueKey]);

  const numericValues = Array.from(cellMap.values());

  const minimum =
    numericValues.length > 0 ? Math.min(...numericValues) : 0;

  const maximum =
    numericValues.length > 0 ? Math.max(...numericValues) : 0;

  function selectCell(x: string, y: string) {
    const value = cellMap.get(`${x}\u0000${y}`);

    setSelectedCell({
      x,
      y,
      value: value ?? null
    });
  }

  return (
    <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-5">
      <div className="mb-5">
        <h3 className="text-sm font-semibold text-zinc-200">
          {title}
        </h3>

        <p className="mt-1 text-[11px] text-zinc-500">
          Selecione uma célula para explorar o valor correspondente.
        </p>
      </div>

      <div className="overflow-x-auto pb-2">
        <div
          className="min-w-max"
          style={{
            display: "grid",
            gridTemplateColumns: `minmax(110px, 140px) repeat(${xValues.length}, minmax(64px, 1fr))`,
            gap: "5px"
          }}
        >
          <div className="flex items-end pb-2 text-[10px] font-medium text-zinc-500">
            {humanizeLabel(yKey)} / {humanizeLabel(xKey)}
          </div>

          {xValues.map((x) => (
            <div
              key={x}
              className="flex items-end justify-center px-1 pb-2 text-center text-[10px] text-zinc-500"
            >
              {formatCategoryLabel(x)}
            </div>
          ))}

          {yValues.map((y) => (
            <div
              key={`row-${y}`}
              className="contents"
            >
              <div
                className="flex items-center truncate pr-2 text-xs text-zinc-400"
                title={y}
              >
                {y}
              </div>

              {xValues.map((x) => {
                const value = cellMap.get(`${x}\u0000${y}`);
                const isSelected =
                  selectedCell?.x === x && selectedCell?.y === y;

                return (
                  <button
                    key={`${x}-${y}`}
                    type="button"
                    disabled={value === undefined}
                    onClick={() => selectCell(x, y)}
                    title={`${humanizeLabel(yKey)}: ${y}\n${humanizeLabel(xKey)}: ${formatCategoryLabel(x)}\nValor: ${formatMetricValue(value, resolveMetricFormat(valueKey))}`}
                    aria-label={`${y}, ${x}, ${formatMetricValue(value, resolveMetricFormat(valueKey))}`}
                    className={`flex h-10 min-w-[64px] items-center justify-center rounded-md border text-[10px] font-medium transition hover:brightness-125 disabled:cursor-default disabled:opacity-20 ${
                      isSelected
                        ? "border-white ring-2 ring-blue-400/70"
                        : "border-white/[0.04]"
                    }`}
                    style={{
                      backgroundColor:
                        value === undefined
                          ? "#18181b"
                          : getCellColor(value, minimum, maximum),
                      color: value === undefined ? "#52525b" : "#fff"
                    }}
                  >
                    {value === undefined
                      ? "—"
                      : formatAxisValue(value, resolveMetricFormat(valueKey))}
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      </div>

      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-4">
        <div className="flex items-center gap-2">
          <span className="text-[10px] text-zinc-500">
            Menor intensidade
          </span>

          <div className="h-2.5 w-28 rounded-full bg-gradient-to-r from-[#172554] to-[#60a5fa]" />

          <span className="text-[10px] text-zinc-500">
            Maior intensidade
          </span>
        </div>

        <span className="text-[10px] text-zinc-600">
          {cellMap.size} célula(s) com dados
        </span>
      </div>

      {selectedCell && (
        <div className="mt-4 rounded-lg border border-blue-500/20 bg-blue-500/[0.06] p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-[10px] font-semibold uppercase tracking-wider text-blue-400">
                Célula selecionada
              </p>

              <p className="mt-2 text-sm font-medium text-zinc-200">
                {selectedCell.y} · {formatCategoryLabel(selectedCell.x)}
              </p>
            </div>

            <p className="text-lg font-semibold text-white">
              {formatMetricValue(
                selectedCell.value,
                resolveMetricFormat(valueKey)
              )}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}

function KPIVisualization({
  metrics,
  data,
  title
}: {
  metrics: ChartMetric[];
  data: Record<string, unknown>[];
  title: string;
}) {
  const resolvedMetrics = useMemo(() => {
    if (metrics.length > 0) {
      return metrics;
    }

    return data
      .filter((row) => {
        return (
          typeof row.metric === "string" &&
          toFiniteNumber(row.value) !== null
        );
      })
      .map((row) => ({
        key: String(row.metric),
        label: String(row.metric),
        value: Number(row.value),
        format: resolveMetricFormat(String(row.metric))
      }));
  }, [metrics, data]);

  if (resolvedMetrics.length === 0) {
    return null;
  }

  return (
    <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-5">
      <div className="mb-5">
        <h3 className="text-sm font-semibold text-zinc-200">
          {title}
        </h3>

        <p className="mt-1 text-[11px] text-zinc-500">
          Indicadores retornados pela consulta SQL.
        </p>
      </div>

      <div
        className={`grid grid-cols-1 gap-3 sm:grid-cols-2 ${
          resolvedMetrics.length >= 4 ? "lg:grid-cols-4" : "lg:grid-cols-3"
        }`}
      >
        {resolvedMetrics.map((metric) => (
          <MetricCard key={metric.key} metric={metric} />
        ))}
      </div>
    </div>
  );
}

export default function AnalyticsChart({
  data,
  type,
  title,
  labelKey,
  valueKey,
  series,
  config,
  visualization,
  layout,
  metrics,
  charts,
  xKey,
  yKey,
  sizeKey,
  colorKey,
  metricFormat,
  interaction
}: AnalyticsChartProps) {
  const [hiddenSeries, setHiddenSeries] = useState<string[]>([]);
  const [brushVersion, setBrushVersion] = useState(0);

  const [showDetails, setShowDetails] = useState(false);

  // Mantém a referência estável quando não há dados informados.
  const chartData = useMemo<Record<string, unknown>[]>(
    () => config?.data ?? data ?? EMPTY_CHART_DATA,
    [config?.data, data]
  );

  const chartType = config?.type ?? type ?? "bar";

  const chartTitle = config?.title ?? title ?? "Visualização analítica";

  const resolvedLabelKey =
    config?.label_key ?? labelKey ?? "label";

  const resolvedValueKey =
    config?.value_key ?? valueKey ?? "value";

  const groupedSeries =
    config?.series ?? series ?? [];

  const resolvedVisualization =
    config?.visualization ?? visualization ?? "standard";

  const resolvedLayout =
    config?.layout ?? layout ?? "vertical";

  const resolvedMetrics =
    config?.metrics ?? metrics ?? [];

  const nestedCharts =
    config?.charts ?? charts ?? [];

  const resolvedXKey =
    config?.x_key ?? xKey ?? null;

  const resolvedYKey =
    config?.y_key ?? yKey ?? null;

  const resolvedSizeKey =
    config?.size_key ?? sizeKey ?? null;

  const resolvedColorKey =
    config?.color_key ?? colorKey ?? null;

  const resolvedInteraction =
    config?.interaction ?? interaction ?? {};

  const seriesFormats = groupedSeries.map((item) =>
    resolveMetricFormat(`${item.data_key} ${item.label}`)
  );

  const uniqueSeriesFormats = Array.from(new Set(seriesFormats));

  const axisFormat: MetricFormat =
    config?.metric_format ??
    metricFormat ??
    (groupedSeries.length > 0
      ? uniqueSeriesFormats.length === 1
        ? uniqueSeriesFormats[0]
        : "number"
      : resolveMetricFormat(`${resolvedValueKey} ${chartTitle}`));

  const pieLegendItems = useMemo(
    () =>
      chartData.map((row, index) => ({
        key: String(row[resolvedLabelKey] ?? index),
        label: String(row[resolvedLabelKey] ?? `Categoria ${index + 1}`)
      })),
    [chartData, resolvedLabelKey]
  );

  const seriesLegendItems = groupedSeries.map((item) => ({
    key: item.data_key,
    label: item.label
  }));

  const legendItems =
    chartType === "pie"
      ? pieLegendItems
      : seriesLegendItems;

  const isLegendInteractive =
    resolvedInteraction.legend_toggle !== false &&
    legendItems.length > 0;

  const visibleChartData =
    chartType === "pie"
      ? chartData.filter(
          (row, index) =>
            !hiddenSeries.includes(
              String(row[resolvedLabelKey] ?? index)
            )
        )
      : chartData;

  const hasValidLabelColumn = chartData.every((row) =>
    Object.prototype.hasOwnProperty.call(row, resolvedLabelKey)
  );

  const hasValidGroupedSeries =
    groupedSeries.length === 0 ||
    groupedSeries.every((item) => {
      const hasAnyValidValue = chartData.some((row) => {
        const value = row[item.data_key];

        return value === undefined || toFiniteNumber(value) !== null;
      });

      const hasInvalidValue = chartData.some((row) => {
        const value = row[item.data_key];

        return (
          value !== undefined &&
          value !== null &&
          toFiniteNumber(value) === null
        );
      });

      return hasAnyValidValue && !hasInvalidValue;
    });

  const hasValidValueColumn = chartData.every((row) => {
    const value = row[resolvedValueKey];

    return toFiniteNumber(value) !== null;
  });

  const isGroupedChart =
    groupedSeries.length > 0 &&
    (resolvedVisualization === "grouped" || groupedSeries.length > 0);

  const shouldRenderZoom =
    resolvedInteraction.zoom ??
    (chartType === "line" && chartData.length > 10);

  function toggleSeries(key: string) {
    setHiddenSeries((previous) =>
      previous.includes(key)
        ? previous.filter((item) => item !== key)
        : [...previous, key]
    );
  }

  function resetZoom() {
    setBrushVersion((previous) => previous + 1);
  }

  const tooltipFormatter = (
    value: unknown,
    name: unknown
  ): [string, string] => {
    const selectedSeries = groupedSeries.find(
      (item) =>
        item.label === String(name) ||
        item.data_key === String(name)
    );

    const metricIdentifier = selectedSeries
      ? `${selectedSeries.data_key} ${selectedSeries.label}`
      : `${String(name ?? "")} ${resolvedValueKey} ${chartTitle}`;

    const format = selectedSeries
      ? resolveMetricFormat(metricIdentifier)
      : axisFormat;

    return [
      formatMetricValue(value, format),
      selectedSeries?.label ?? String(name ?? chartTitle)
    ];
  };

  const renderTooltip = () => (
    <Tooltip
      contentStyle={TOOLTIP_STYLE}
      labelStyle={TOOLTIP_LABEL_STYLE}
      itemStyle={TOOLTIP_ITEM_STYLE}
      formatter={tooltipFormatter}
      labelFormatter={(label) => formatCategoryLabel(label)}
      cursor={{
        fill: "rgba(255, 255, 255, 0.04)"
      }}
    />
  );

  const renderGrid = () => (
    <CartesianGrid
      strokeDasharray={GRID_STYLE.strokeDasharray}
      stroke={GRID_STYLE.stroke}
      vertical={false}
    />
  );

  const renderVerticalXAxis = () => (
    <XAxis
      dataKey={resolvedLabelKey}
      stroke="#71717a"
      tick={AXIS_TICK}
      tickFormatter={formatCategoryLabel}
      tickLine={{ stroke: "#3f3f46" }}
      axisLine={{ stroke: "#3f3f46" }}
      minTickGap={20}
    />
  );

  const renderVerticalYAxis = () => (
    <YAxis
      stroke="#71717a"
      tick={AXIS_TICK}
      tickFormatter={(value) => formatAxisValue(value, axisFormat)}
      tickLine={{ stroke: "#3f3f46" }}
      axisLine={false}
      width={76}
    />
  );

  // --------------------------------------------------
  // 1. PAINÉIS COM VÁRIOS GRÁFICOS
  // --------------------------------------------------

  // O painel multi pode não ter dados próprios:
  // seus gráficos internos carregam os respectivos conjuntos de dados.
  // Por isso, esta condição precisa ser avaliada antes da validação de vazio.
  if (
    resolvedVisualization === "multi" &&
    nestedCharts.length > 0
  ) {
    return (
      <div className="space-y-4 rounded-xl border border-white/[0.07] bg-white/[0.02] p-5">
        <div>
          <h3 className="text-sm font-semibold text-zinc-200">
            {chartTitle}
          </h3>

          <p className="mt-1 text-[11px] text-zinc-500">
            Métricas apresentadas em visualizações independentes.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {nestedCharts.map((nestedChart, index) => (
            <AnalyticsChart
              key={`${nestedChart.title}-${index}`}
              config={nestedChart}
            />
          ))}
        </div>
      </div>
    );
  }

  // --------------------------------------------------
  // 2. CARDS DE INDICADORES
  // --------------------------------------------------

  if (resolvedVisualization === "kpi") {
    return (
      <KPIVisualization
        metrics={resolvedMetrics}
        data={chartData}
        title={chartTitle}
      />
    );
  }

  // As demais visualizações precisam de dados tabulares.
  if (!Array.isArray(chartData) || chartData.length === 0) {
    return null;
  }

  // --------------------------------------------------
  // 3. HEATMAP
  // --------------------------------------------------

  if (resolvedVisualization === "heatmap") {
    const heatmapXKey = resolvedXKey ?? resolvedLabelKey;
    const heatmapYKey = resolvedYKey;

    if (!heatmapYKey) {
      console.error(
        "AnalyticsChart: heatmap sem a dimensão do eixo Y.",
        { config }
      );

      return null;
    }

    const validHeatmapData = chartData.every(
      (row) =>
        Object.prototype.hasOwnProperty.call(row, heatmapXKey) &&
        Object.prototype.hasOwnProperty.call(row, heatmapYKey) &&
        toFiniteNumber(row[resolvedValueKey]) !== null
    );

    if (!validHeatmapData) {
      console.error(
        "AnalyticsChart: dados inválidos para o heatmap.",
        { heatmapXKey, heatmapYKey, resolvedValueKey }
      );

      return null;
    }

    return (
      <HeatmapVisualization
        data={chartData}
        title={chartTitle}
        xKey={heatmapXKey}
        yKey={heatmapYKey}
        valueKey={resolvedValueKey}
      />
    );
  }

  // --------------------------------------------------
  // 4. DISPERSÃO MULTIDIMENSIONAL
  // --------------------------------------------------

  if (resolvedVisualization === "scatter") {
    const scatterXKey = resolvedXKey;
    const scatterYKey = resolvedYKey;

    if (!scatterXKey || !scatterYKey) {
      console.error(
        "AnalyticsChart: dispersão sem eixos X e Y.",
        { config }
      );

      return null;
    }

    const requiredKeys = [
      scatterXKey,
      scatterYKey,
      ...(resolvedSizeKey ? [resolvedSizeKey] : []),
      ...(resolvedColorKey ? [resolvedColorKey] : [])
    ];

    const validScatterData = chartData.every((row) =>
      requiredKeys.every((key) =>
        resolvedColorKey === key
          ? row[key] !== null && row[key] !== undefined
          : toFiniteNumber(row[key]) !== null
      )
    );

    if (!validScatterData) {
      console.error(
        "AnalyticsChart: existem valores inválidos na dispersão.",
        { requiredKeys }
      );

      return null;
    }

    const scatterCategories = resolvedColorKey
      ? getRowValues(chartData, resolvedColorKey)
      : [];

    const scatterGroups =
      resolvedColorKey && scatterCategories.length > 0
        ? scatterCategories.map((category) => ({
            label: category,
            data: chartData.filter(
              (row) => String(row[resolvedColorKey]) === category
            )
          }))
        : [
            {
              label: chartTitle,
              data: chartData
            }
          ];

    return (
      <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-5">
        <div className="mb-5">
          <h3 className="text-sm font-semibold text-zinc-200">
            {chartTitle}
          </h3>

          <p className="mt-1 text-[11px] text-zinc-500">
            Explore a relação entre variáveis operacionais.
          </p>
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <ScatterChart
              margin={{
                top: 12,
                right: 20,
                bottom: 16,
                left: 12
              }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#27272a"
              />

              <XAxis
                type="number"
                dataKey={scatterXKey}
                name={config?.x_label ?? humanizeLabel(scatterXKey)}
                stroke="#71717a"
                tick={AXIS_TICK}
                tickFormatter={(value) =>
                  formatAxisValue(
                    value,
                    resolveMetricFormat(scatterXKey)
                  )
                }
                label={{
                  value: config?.x_label ?? humanizeLabel(scatterXKey),
                  position: "insideBottom",
                  offset: -10,
                  fill: "#a1a1aa",
                  fontSize: 11
                }}
              />

              <YAxis
                type="number"
                dataKey={scatterYKey}
                name={config?.y_label ?? humanizeLabel(scatterYKey)}
                stroke="#71717a"
                tick={AXIS_TICK}
                tickFormatter={(value) =>
                  formatAxisValue(
                    value,
                    resolveMetricFormat(scatterYKey)
                  )
                }
                width={78}
              />

              {resolvedSizeKey && (
                <ZAxis
                  type="number"
                  dataKey={resolvedSizeKey}
                  range={[60, 420]}
                  name={
                    config?.size_label ??
                    humanizeLabel(resolvedSizeKey)
                  }
                />
              )}

              <Tooltip
                contentStyle={TOOLTIP_STYLE}
                labelStyle={TOOLTIP_LABEL_STYLE}
                itemStyle={TOOLTIP_ITEM_STYLE}
                formatter={(value, name) => [
                  formatMetricValue(
                    value,
                    resolveMetricFormat(String(name))
                  ),
                  humanizeLabel(String(name))
                ]}
              />

              {scatterGroups.map((group, index) => (
                <Scatter
                  key={group.label}
                  name={group.label}
                  data={group.data}
                  fill={COLORS[index % COLORS.length]}
                  fillOpacity={0.75}
                  stroke="#18181b"
                  strokeWidth={1}
                />
              ))}
            </ScatterChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-3">
          <span className="text-[10px] text-zinc-500">
            {chartData.length} observação(ões)
          </span>

          {resolvedSizeKey && (
            <span className="text-[10px] text-zinc-500">
              Tamanho: {config?.size_label ?? humanizeLabel(resolvedSizeKey)}
            </span>
          )}

          {resolvedColorKey && (
            <span className="text-[10px] text-zinc-500">
              Cor: {humanizeLabel(resolvedColorKey)}
            </span>
          )}
        </div>

        {scatterGroups.length > 1 && (
          <div className="mt-3 flex flex-wrap gap-3">
            {scatterGroups.map((group, index) => (
              <span
                key={group.label}
                className="flex items-center gap-2 text-[10px] text-zinc-400"
              >
                <span
                  className="h-2.5 w-2.5 rounded-full"
                  style={{
                    backgroundColor: COLORS[index % COLORS.length]
                  }}
                />
                {group.label}
              </span>
            ))}
          </div>
        )}
      </div>
    );
  }

  // --------------------------------------------------
  // 5. VALIDAÇÃO DOS GRÁFICOS CONVENCIONAIS
  // --------------------------------------------------

  if (!hasValidLabelColumn) {
    console.error(
      "AnalyticsChart: coluna do eixo X não encontrada nos dados.",
      {
        labelKey: resolvedLabelKey,
        availableColumns: Object.keys(chartData[0])
      }
    );

    return null;
  }

  if (isGroupedChart && !hasValidGroupedSeries) {
    console.error(
      "AnalyticsChart: uma ou mais séries possuem valores inválidos.",
      { series: groupedSeries }
    );

    return null;
  }

  if (!isGroupedChart && chartType !== "pie" && !hasValidValueColumn) {
    console.error(
      "AnalyticsChart: a métrica selecionada contém valores inválidos.",
      { valueKey: resolvedValueKey }
    );

    return null;
  }

  if (
    chartType === "pie" &&
    chartData.some(
      (row) => toFiniteNumber(row[resolvedValueKey]) === null
    )
  ) {
    console.error(
      "AnalyticsChart: o gráfico de pizza contém valores inválidos.",
      { valueKey: resolvedValueKey }
    );

    return null;
  }

  const allowZoom =
    shouldRenderZoom &&
    chartData.length > 8 &&
    chartType !== "pie" &&
    resolvedLayout !== "horizontal";

  const showLegend =
    isLegendInteractive &&
    legendItems.length > 0;

  // --------------------------------------------------
  // 6. RENDERIZAÇÃO
  // --------------------------------------------------

  return (
    <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-5">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-zinc-200">
            {chartTitle}
          </h3>

          <p className="mt-1 text-[10px] text-zinc-600">
            {resolvedVisualization === "grouped"
              ? "Comparação de séries"
              : chartType === "line"
                ? "Evolução temporal"
                : chartType === "pie"
                  ? "Distribuição proporcional"
                  : resolvedLayout === "horizontal"
                    ? "Ranking comparativo"
                    : "Análise comparativa"}
          </p>
        </div>

        {allowZoom && (
          <button
            type="button"
            onClick={resetZoom}
            className="rounded-lg border border-white/10 px-3 py-1.5 text-[10px] text-zinc-400 transition hover:border-blue-500/30 hover:bg-blue-500/[0.06] hover:text-blue-300"
          >
            ↺ Redefinir período
          </button>
        )}
      </div>

      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          {chartType === "bar" ? (
            <BarChart
              data={visibleChartData}
              layout={
                resolvedLayout === "horizontal"
                  ? "vertical"
                  : "horizontal"
              }
              barGap={4}
              barCategoryGap="20%"
              margin={{
                top: 8,
                right: 12,
                bottom: 8,
                left: 4
              }}
            >
              {renderGrid()}

              {resolvedLayout === "horizontal" ? (
                <>
                  <XAxis
                    type="number"
                    stroke="#71717a"
                    tick={AXIS_TICK}
                    tickFormatter={(value) =>
                      formatAxisValue(value, axisFormat)
                    }
                    tickLine={{ stroke: "#3f3f46" }}
                    axisLine={false}
                  />

                  <YAxis
                    type="category"
                    dataKey={resolvedLabelKey}
                    stroke="#71717a"
                    tick={AXIS_TICK}
                    tickLine={{ stroke: "#3f3f46" }}
                    axisLine={false}
                    width={112}
                  />
                </>
              ) : (
                <>
                  {renderVerticalXAxis()}
                  {renderVerticalYAxis()}
                </>
              )}

              {renderTooltip()}

              {isGroupedChart ? (
                <>
                  {groupedSeries.map((item, index) =>
                    hiddenSeries.includes(item.data_key) ? null : (
                      <Bar
                        key={item.data_key}
                        dataKey={item.data_key}
                        name={item.label}
                        fill={COLORS[index % COLORS.length]}
                        radius={
                          resolvedLayout === "horizontal"
                            ? [0, 5, 5, 0]
                            : [5, 5, 0, 0]
                        }
                        maxBarSize={48}
                      />
                    )
                  )}
                </>
              ) : (
                <Bar
                  dataKey={resolvedValueKey}
                  name={chartTitle}
                  fill="#3B82F6"
                  radius={
                    resolvedLayout === "horizontal"
                      ? [0, 5, 5, 0]
                      : [5, 5, 0, 0]
                  }
                  maxBarSize={56}
                />
              )}

              {allowZoom && (
                <Brush
                  key={brushVersion}
                  dataKey={resolvedLabelKey}
                  height={22}
                  stroke="#8B5CF6"
                  travellerWidth={8}
                  fill="#18181b"
                />
              )}
            </BarChart>
          ) : chartType === "line" ? (
            <LineChart
              data={visibleChartData}
              margin={{
                top: 8,
                right: 12,
                bottom: 8,
                left: 4
              }}
            >
              {renderGrid()}

              {renderVerticalXAxis()}
              {renderVerticalYAxis()}

              {renderTooltip()}

              {isGroupedChart ? (
                <>
                  {groupedSeries.map((item, index) =>
                    hiddenSeries.includes(item.data_key) ? null : (
                      <Line
                        key={item.data_key}
                        type="monotone"
                        dataKey={item.data_key}
                        name={item.label}
                        stroke={COLORS[index % COLORS.length]}
                        strokeWidth={2.5}
                        dot={false}
                        activeDot={{
                          r: 6,
                          stroke: "#fff",
                          strokeWidth: 2
                        }}
                        connectNulls={false}
                      />
                    )
                  )}
                </>
              ) : (
                <Line
                  type="monotone"
                  dataKey={resolvedValueKey}
                  name={chartTitle}
                  stroke="#8B5CF6"
                  strokeWidth={3}
                  dot={{
                    fill: "#8B5CF6",
                    stroke: "#18181b",
                    strokeWidth: 2,
                    r: 3
                  }}
                  activeDot={{
                    fill: "#8B5CF6",
                    stroke: "#fff",
                    strokeWidth: 2,
                    r: 6
                  }}
                  connectNulls={false}
                />
              )}

              {allowZoom && (
                <Brush
                  key={brushVersion}
                  dataKey={resolvedLabelKey}
                  height={22}
                  stroke="#8B5CF6"
                  travellerWidth={8}
                  fill="#18181b"
                />
              )}
            </LineChart>
          ) : (
            <PieChart>
              <Pie
                data={visibleChartData}
                dataKey={resolvedValueKey}
                nameKey={resolvedLabelKey}
                cx="50%"
                cy="45%"
                outerRadius={95}
                innerRadius={56}
                paddingAngle={2}
                stroke="#18181b"
                strokeWidth={2}
                label={
                  visibleChartData.length <= 8
                    ? ({ name, percent }) =>
                        `${String(name ?? "")} (${PERCENT_FORMATTER.format(
                          Number(percent ?? 0)
                        )})`
                    : false
                }
                labelLine={false}
              >
                {visibleChartData.map((entry, index) => (
                  <Cell
                    key={`cell-${index}`}
                    fill={COLORS[index % COLORS.length]}
                  />
                ))}
              </Pie>

              <Tooltip
                contentStyle={TOOLTIP_STYLE}
                labelStyle={TOOLTIP_LABEL_STYLE}
                itemStyle={TOOLTIP_ITEM_STYLE}
                formatter={tooltipFormatter}
              />
            </PieChart>
          )}
        </ResponsiveContainer>
      </div>

      {showLegend && (
        <SeriesLegend
          items={legendItems}
          colors={COLORS}
          hiddenItems={hiddenSeries}
          onToggle={toggleSeries}
        />
      )}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-white/[0.06] pt-3">
        <span className="text-[10px] text-zinc-500">
          {chartData.length} ponto(s) de dados
        </span>

        <div className="flex items-center gap-3">
          {isGroupedChart && (
            <span className="text-[10px] text-zinc-600">
              {groupedSeries.length} série(s)
            </span>
          )}

          {allowZoom && (
            <span className="text-[10px] text-zinc-600">
              Arraste a seleção inferior para explorar o período
            </span>
          )}

          <button
            type="button"
            onClick={() => setShowDetails((previous) => !previous)}
            className="text-[10px] text-blue-400 transition hover:text-blue-300"
            aria-expanded={showDetails}
          >
            {showDetails ? "Ocultar detalhes" : "Detalhes"}
          </button>
        </div>
      </div>

      {showDetails && (
        <div className="mt-4 rounded-lg border border-white/[0.06] bg-black/10 p-4">
          <p className="text-xs font-semibold text-zinc-300">
            Configuração da visualização
          </p>

          <div className="mt-3 grid grid-cols-1 gap-3 text-xs sm:grid-cols-2">
            <div>
              <p className="text-[10px] text-zinc-600">
                Dimensão
              </p>
              <p className="mt-1 text-zinc-300">
                {humanizeLabel(resolvedLabelKey)}
              </p>
            </div>

            <div>
              <p className="text-[10px] text-zinc-600">
                Métrica principal
              </p>
              <p className="mt-1 text-zinc-300">
                {humanizeLabel(resolvedValueKey)}
              </p>
            </div>

            <div>
              <p className="text-[10px] text-zinc-600">
                Tipo de gráfico
              </p>
              <p className="mt-1 capitalize text-zinc-300">
                {chartType}
              </p>
            </div>

            <div>
              <p className="text-[10px] text-zinc-600">
                Organização
              </p>
              <p className="mt-1 capitalize text-zinc-300">
                {resolvedLayout}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}