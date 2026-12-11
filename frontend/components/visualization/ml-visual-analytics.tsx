
"use client";

import dynamic from "next/dynamic";
import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ChangeEvent,
  type CSSProperties
} from "react";
import {
  fetchMLExperimentDetail,
  fetchMLVisualAnalytics,
  fetchMLVisualAnalyticsObservations,
  type MLEvaluationSplit,
  type MLExperiment,
  type MLVisualAnalyticsReport,
  type MLVisualField,
  type MLVisualObservation,
  type MLVisualObservationsResponse
} from "@/lib/ml";
import type { PlotlyPlotProps } from "@/lib/visualization/plotly-custom";

type VisualizationMode = "scatter3d" | "parallel";
type SplitFilter = MLEvaluationSplit | "all";
type TemporalGranularity = "hour" | "day";

type TemporalFrameState = {
  signature: string;
  index: number;
};

type TemporalPlaybackState = {
  signature: string;
  playing: boolean;
};

type ScatterMarkerSymbol =
  | "circle"
  | "cross"
  | "diamond"
  | "square"
  | "x";

type ScatterPoint = {
  observation: MLVisualObservation;
  x: number;
  y: number;
  z: number;
  colorValue: unknown;
  sizeValue: number | null;
  shapeValue: unknown;
  opacityValue: number | null;
  timestamp: string | null;
  timeKey: string | null;
};

type ShapeLegendItem = {
  label: string;
  symbol: ScatterMarkerSymbol;
};

type OpacityGroup = {
  opacity: number;
  index: number;
  points: ScatterPoint[];
};

type FilterCategoryOption = {
  key: string;
  label: string;
};

type ParallelConstraintRange = [number, number][];

type ParallelConstraintState = {
  scopeSignature: string;
  byField: Record<string, ParallelConstraintRange>;
};

type CoordinatedSelectionSource = "scatter3d" | "parallel";

type CoordinatedSelectionState = {
  scopeSignature: string;
  source: CoordinatedSelectionSource;
  observationIds: string[];
};

type ParallelConstraintUpdate = {
  dimensionIndex: number;
  ranges: ParallelConstraintRange | null;
};

type AsyncLoadState<T> =
  | {
      requestKey: string;
      status: "success";
      data: T;
    }
  | {
      requestKey: string;
      status: "error";
      error: string;
    };

const PAGE_SIZE = 100;
const TEMPORAL_DATASET_LIMIT = 10_000;
const MAX_PARALLEL_DIMENSIONS = 12;
const MAX_FILTER_CATEGORY_OPTIONS_RENDERED = 100;
const PLOT_HEIGHT = 620;
const TEMPORAL_FRAME_INTERVAL_MS = 900;

const MIN_MARKER_SIZE = 9;
const MAX_MARKER_SIZE = 25;
const DEFAULT_MARKER_SIZE = 11;
const CONSTANT_MARKER_SIZE = 17;
const SELECTED_MARKER_SIZE_INCREMENT = 3;

const BRAND_COLORS = {
  primary: "#0B1118",
  secondary: "#1B3445",
  accent: "#35D6C3"
} as const;

const SELECTION_COLORS = {
  selected: BRAND_COLORS.accent,
  unselected: "#35515F"
} as const;

const PARALLEL_SELECTION_COLORSCALE: [number, string][] = [
  [0, SELECTION_COLORS.unselected],
  [0.49, SELECTION_COLORS.unselected],
  [0.5, SELECTION_COLORS.selected],
  [1, SELECTION_COLORS.selected]
];

const AURORA_COLORSCALE: [number, string][] = [
  [0, "#183746"],
  [0.2, "#1E5963"],
  [0.4, "#247B7B"],
  [0.6, "#2A9D91"],
  [0.8, BRAND_COLORS.accent],
  [1, "#B1F1E8"]
];

const CATEGORY_PALETTE = [
  "#DFC18D",
  "#DCE3C9",
  "#B3DFBE",
  "#8EC9D7",
  "#71E0BC",
  "#477F8A",
  "#91B8BF",
  "#6F9A87",
  "#D2C59E",
  "#7DADB0"
];

const CITY_COLOR_COUNT = 5;

const CITY_COLOR_INDEX: Readonly<Record<string, number>> = {
  "sao paulo": 0,
  "rio de janeiro": 1,
  recife: 2,
  curitiba: 3,
  "belo horizonte": 4
};

const SHAPE_SYMBOLS: readonly ScatterMarkerSymbol[] = [
  "circle",
  "cross",
  "diamond",
  "square",
  "x"
];

const SHAPE_GLYPHS: Readonly<Record<ScatterMarkerSymbol, string>> = {
  circle: "●",
  cross: "✚",
  diamond: "◆",
  square: "■",
  x: "×"
};

const SHAPE_LABELS: Readonly<Record<ScatterMarkerSymbol, string>> = {
  circle: "Círculo preenchido",
  cross: "Cruz",
  diamond: "Losango preenchido",
  square: "Quadrado preenchido",
  x: "X"
};

const KNOWN_SHAPE_SYMBOLS: Readonly<
  Record<string, ScatterMarkerSymbol>
> = {
  bicycle: "cross",
  bike: "cross",
  car: "circle",
  automobile: "circle",
  motorcycle: "diamond",
  motorbike: "diamond"
};

const OPACITY_LEVELS = [0.28, 0.43, 0.58, 0.73, 0.88] as const;

const EVALUATION_SPLITS: readonly MLEvaluationSplit[] = [
  "train",
  "validation",
  "holdout",
  "test",
  "unknown"
];

const VISUAL_VALUE_TYPES = [
  "numeric",
  "categorical",
  "boolean",
  "datetime"
] as const;

const VISUAL_FIELD_ROLES = [
  "feature",
  "target",
  "prediction",
  "residual",
  "identifier",
  "metadata"
] as const;

const AVAILABILITY_MODES = [
  "operational",
  "conditional",
  "retrospective"
] as const;

const SPLIT_OPTIONS: { value: SplitFilter; label: string }[] = [
  { value: "all", label: "Todos os conjuntos" },
  { value: "train", label: "Treino" },
  { value: "validation", label: "Validação" },
  { value: "holdout", label: "Holdout" },
  { value: "test", label: "Teste" },
  { value: "unknown", label: "Desconhecido" }
];

const PlotComponent = dynamic(
  () =>
    import("@/lib/visualization/plotly-custom").then(
      (module) => module.Plot
    ),
  {
    ssr: false,
    loading: () => (
      <div className="flex min-h-[360px] items-center justify-center">
        <p className="text-xs text-zinc-400">
          Carregando o mecanismo de visualização...
        </p>
      </div>
    )
  }
);

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isPlainRecord(
  value: unknown
): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  );
}

function isEvaluationSplit(value: unknown): value is MLEvaluationSplit {
  return (
    typeof value === "string" &&
    EVALUATION_SPLITS.includes(value as MLEvaluationSplit)
  );
}

function isValidSha256(value: unknown): value is string {
  return (
    typeof value === "string" &&
    /^[a-f0-9]{64}$/i.test(value)
  );
}

function normalizeFingerprint(value: string): string {
  return value.trim().toLowerCase();
}

function getDeclaredEvaluationSplit(
  report: MLVisualAnalyticsReport | null
): MLEvaluationSplit | null {
  if (!report) {
    return null;
  }

  const value = report.metadata.evaluation_split;

  return isEvaluationSplit(value) ? value : null;
}

/**
 * Valida a estrutura recebida antes de aceitar o relatório.
 *
 * A API também realiza essas verificações no backend. Esta segunda
 * camada impede que respostas incompletas ou inconsistentes sejam
 * utilizadas silenciosamente pela interface.
 */
function validateVisualAnalyticsReport(
  payload: unknown,
  requestedExperimentId: string,
  experiment: MLExperiment
): string | null {
  if (!isPlainRecord(payload)) {
    return "A API retornou uma estrutura inválida para o relatório visual.";
  }

  const report = payload;

  if (report.experiment_id !== requestedExperimentId) {
    return "O relatório retornado não corresponde ao identificador do experimento solicitado.";
  }

  if (experiment.experiment_id !== requestedExperimentId) {
    return "Os dados do histórico não correspondem ao identificador do experimento solicitado.";
  }

  if (experiment.status !== "completed") {
    return "O relatório visual só pode ser associado a experimentos concluídos.";
  }

  if (!isPlainRecord(report.dataset)) {
    return "O relatório não contém a identidade válida do dataset.";
  }

  if (!isPlainRecord(report.artifact)) {
    return "O relatório não contém os metadados válidos do artefato persistido.";
  }

  if (!isPlainRecord(report.metadata)) {
    return "Os metadados do relatório visual estão ausentes ou inválidos.";
  }

  if (
    typeof report.dataset.name !== "string" ||
    !report.dataset.name.trim()
  ) {
    return "O relatório não identifica o nome do dataset.";
  }

  if (
    report.dataset.name !== experiment.dataset.name
  ) {
    return "O nome do dataset do relatório diverge do histórico do experimento.";
  }

  if (
    report.dataset.version !== experiment.dataset.version
  ) {
    return "A versão do dataset do relatório diverge do histórico do experimento.";
  }

  if (!isValidSha256(report.dataset.fingerprint)) {
    return "O fingerprint do dataset do relatório está ausente ou possui formato inválido.";
  }

  if (
    !isValidSha256(experiment.dataset.fingerprint) ||
    normalizeFingerprint(report.dataset.fingerprint) !==
      normalizeFingerprint(experiment.dataset.fingerprint)
  ) {
    return "O fingerprint do dataset do relatório não corresponde ao histórico do experimento.";
  }

  if (report.artifact.report_type !== "visual_analytics") {
    return "O artefato associado não está identificado como relatório de Visual Analytics.";
  }

  if (report.artifact.report_class !== "VisualAnalyticsReport") {
    return "A classe do artefato persistido não corresponde a VisualAnalyticsReport.";
  }

  if (report.artifact.report_id !== requestedExperimentId) {
    return "O identificador do artefato não corresponde ao identificador do experimento.";
  }

  if (
    report.artifact.dataset_version !== experiment.dataset.version
  ) {
    return "A versão do dataset registrada no artefato diverge do histórico do experimento.";
  }

  if (!isValidSha256(report.artifact.dataset_fingerprint)) {
    return "O fingerprint registrado nos metadados do artefato está inválido.";
  }

  if (
    normalizeFingerprint(report.artifact.dataset_fingerprint) !==
    normalizeFingerprint(experiment.dataset.fingerprint)
  ) {
    return "O fingerprint registrado no artefato diverge do histórico do experimento.";
  }

  if (
    normalizeFingerprint(report.artifact.dataset_fingerprint) !==
    normalizeFingerprint(report.dataset.fingerprint)
  ) {
    return "O fingerprint do artefato diverge da identidade do dataset declarada pelo relatório.";
  }

  if (!isValidSha256(report.artifact.report_sha256)) {
    return "O resumo SHA-256 do relatório persistido está ausente ou inválido.";
  }

  if (
    !Number.isInteger(report.artifact.schema_version) ||
    Number(report.artifact.schema_version) < 1
  ) {
    return "A versão do schema do artefato é inválida.";
  }

  if (
    !Number.isInteger(report.artifact.report_size_bytes) ||
    Number(report.artifact.report_size_bytes) <= 0
  ) {
    return "O tamanho registrado para o relatório persistido é inválido.";
  }

  if (
    typeof report.created_at !== "string" ||
    !report.created_at.trim()
  ) {
    return "A data de criação do relatório não foi informada.";
  }

  if (
    typeof report.observation_count !== "number" ||
    !Number.isInteger(report.observation_count) ||
    report.observation_count < 0
  ) {
    return "A quantidade de observações registrada no relatório é inválida.";
  }

  if (!Array.isArray(report.fields)) {
    return "O relatório não contém uma lista válida de campos.";
  }

  if (!Array.isArray(report.projections)) {
    return "A lista de projeções do relatório está ausente ou inválida.";
  }

  if (!isPlainRecord(report.artifact.environment)) {
    return "Os metadados de ambiente do artefato estão inválidos.";
  }

  if (
    typeof report.metadata.evaluation_split === "string" &&
    !isEvaluationSplit(report.metadata.evaluation_split)
  ) {
    return "O relatório declara uma divisão de avaliação não reconhecida.";
  }

  const fieldNames = new Set<string>();

  for (const rawField of report.fields) {
    if (!isPlainRecord(rawField)) {
      return "O relatório contém uma definição de campo inválida.";
    }

    if (
      typeof rawField.name !== "string" ||
      !rawField.name.trim()
    ) {
      return "O relatório contém um campo sem nome válido.";
    }

    if (fieldNames.has(rawField.name)) {
      return `O relatório contém o campo duplicado '${rawField.name}'.`;
    }

    fieldNames.add(rawField.name);

    if (
      typeof rawField.value_type !== "string" ||
      !VISUAL_VALUE_TYPES.includes(
        rawField.value_type as (typeof VISUAL_VALUE_TYPES)[number]
      )
    ) {
      return `O campo '${rawField.name}' possui um tipo não reconhecido.`;
    }

    if (
      typeof rawField.role !== "string" ||
      !VISUAL_FIELD_ROLES.includes(
        rawField.role as (typeof VISUAL_FIELD_ROLES)[number]
      )
    ) {
      return `O campo '${rawField.name}' possui um papel não reconhecido.`;
    }

    if (
      typeof rawField.source !== "string" ||
      typeof rawField.description !== "string"
    ) {
      return `O campo '${rawField.name}' possui metadados de origem inválidos.`;
    }

    if (
      rawField.availability_mode !== null &&
      rawField.availability_mode !== undefined &&
      (
        typeof rawField.availability_mode !== "string" ||
        !AVAILABILITY_MODES.includes(
          rawField.availability_mode as (typeof AVAILABILITY_MODES)[number]
        )
      )
    ) {
      return `O campo '${rawField.name}' possui um modo de disponibilidade inválido.`;
    }

    if (
      rawField.available_at !== null &&
      rawField.available_at !== undefined &&
      typeof rawField.available_at !== "string"
    ) {
      return `O campo '${rawField.name}' possui um momento de disponibilidade inválido.`;
    }
  }

  if (report.encoding !== null) {
    if (!isPlainRecord(report.encoding)) {
      return "A codificação visual do relatório possui uma estrutura inválida.";
    }

    if (!isPlainRecord(report.encoding.channels)) {
      return "Os canais da codificação visual estão inválidos.";
    }

    if (
      !Array.isArray(report.encoding.coordinated_views) ||
      !report.encoding.coordinated_views.every(
        (fieldName) => typeof fieldName === "string"
      )
    ) {
      return "As visualizações coordenadas do relatório estão inválidas.";
    }

    if (
      typeof report.encoding.encoded_dimensions !== "number" ||
      !Number.isInteger(report.encoding.encoded_dimensions) ||
      report.encoding.encoded_dimensions < 0
    ) {
      return "A quantidade de dimensões codificadas no relatório é inválida.";
    }

    for (const fieldName of Object.values(report.encoding.channels)) {
      if (
        typeof fieldName !== "string" ||
        !fieldNames.has(fieldName)
      ) {
        return "Um canal visual referencia um campo que não existe no relatório.";
      }
    }

    for (const fieldName of report.encoding.coordinated_views) {
      if (!fieldNames.has(fieldName)) {
        return "Uma visualização coordenada referencia um campo que não existe no relatório.";
      }
    }
  }

  return null;
}

/**
 * Valida a resposta paginada e preserva o vínculo entre:
 * experiment_id, relatório, divisão e observation_id.
 */
function validateVisualObservationsResponse(
  payload: unknown,
  experimentId: string,
  report: MLVisualAnalyticsReport,
  requestedSplit: SplitFilter,
  requestedLimit: number,
  requestedOffset: number
): string | null {
  if (!isPlainRecord(payload)) {
    return "A API retornou uma estrutura inválida para as observações.";
  }

  if (payload.experiment_id !== experimentId) {
    return "As observações retornadas pertencem a outro experimento.";
  }

  if (!Array.isArray(payload.items)) {
    return "A resposta não contém uma lista válida de observações.";
  }

  if (!isPlainRecord(payload.pagination)) {
    return "Os metadados de paginação das observações estão inválidos.";
  }

  if (!isPlainRecord(payload.filters)) {
    return "Os filtros informados na resposta das observações estão inválidos.";
  }

  const expectedSplit =
    requestedSplit === "all" ? null : requestedSplit;

  if (payload.filters.split !== expectedSplit) {
    return "A divisão de avaliação retornada não corresponde ao filtro solicitado.";
  }

  const pagination = payload.pagination;

  if (
    pagination.limit !== requestedLimit ||
    pagination.offset !== requestedOffset
  ) {
    return "A paginação retornada não corresponde à consulta solicitada.";
  }

  if (
    typeof pagination.total !== "number" ||
    !Number.isInteger(pagination.total) ||
    pagination.total < 0
  ) {
    return "O total de observações informado pela API é inválido.";
  }

  if (typeof pagination.has_more !== "boolean") {
    return "O indicador de continuidade da paginação é inválido.";
  }

  if (payload.items.length > requestedLimit) {
    return "A API retornou mais observações do que o limite solicitado.";
  }

  if (requestedSplit === "all") {
    if (pagination.total !== report.observation_count) {
      return "A quantidade de observações diverge do total registrado no relatório.";
    }
  } else if (pagination.total > report.observation_count) {
    return "A divisão retornou mais observações do que o relatório registra.";
  }

  const declaredSplit = getDeclaredEvaluationSplit(report);

  if (
    declaredSplit &&
    requestedSplit === declaredSplit &&
    pagination.total !== report.observation_count
  ) {
    return "A quantidade de observações da divisão declarada diverge do total do relatório.";
  }

  const expectedHasMore =
    requestedOffset + payload.items.length < pagination.total;

  if (pagination.has_more !== expectedHasMore) {
    return "O indicador de continuidade não corresponde aos registros retornados.";
  }

  const observationIds = new Set<string>();

  for (const rawObservation of payload.items) {
    if (!isPlainRecord(rawObservation)) {
      return "A resposta contém uma observação com estrutura inválida.";
    }

    if (
      typeof rawObservation.observation_id !== "string" ||
      !rawObservation.observation_id.trim()
    ) {
      return "Uma observação retornada não possui identificador válido.";
    }

    if (observationIds.has(rawObservation.observation_id)) {
      return `A resposta contém o observation_id duplicado '${rawObservation.observation_id}'.`;
    }

    observationIds.add(rawObservation.observation_id);

    if (!isEvaluationSplit(rawObservation.split)) {
      return `A observação '${rawObservation.observation_id}' possui uma divisão de avaliação inválida.`;
    }

    if (
      requestedSplit !== "all" &&
      rawObservation.split !== requestedSplit
    ) {
      return `A observação '${rawObservation.observation_id}' não pertence à divisão solicitada.`;
    }

    if (
      declaredSplit &&
      rawObservation.split !== declaredSplit
    ) {
      return `A observação '${rawObservation.observation_id}' diverge da divisão declarada pelo relatório.`;
    }

    if (
      rawObservation.timestamp !== null &&
      rawObservation.timestamp !== undefined &&
      typeof rawObservation.timestamp !== "string"
    ) {
      return `A observação '${rawObservation.observation_id}' possui um timestamp inválido.`;
    }

    if (!isPlainRecord(rawObservation.values)) {
      return `A observação '${rawObservation.observation_id}' não contém valores válidos.`;
    }
  }

  return null;
}

function getAvailableSplitOptions(
  report: MLVisualAnalyticsReport | null
): { value: SplitFilter; label: string }[] {
  if (!report) {
    return SPLIT_OPTIONS;
  }

  const evaluationSplit = report.metadata.evaluation_split;

  if (typeof evaluationSplit !== "string") {
    return SPLIT_OPTIONS;
  }

  if (!isEvaluationSplit(evaluationSplit)) {
    return SPLIT_OPTIONS.filter((option) => option.value === "all");
  }

  return SPLIT_OPTIONS.filter(
    (option) =>
      option.value === "all" || option.value === evaluationSplit
  );
}

/**
 * Valida um timestamp ISO sem fuso horário.
 *
 * Não utiliza Date.parse(), UTC ou timezone local.
 * A ordenação permanece baseada na representação ISO original.
 */
function getISODateTime(value: unknown): string | null {
  if (typeof value !== "string") {
    return null;
  }

  const match =
    /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?$/.exec(
      value
    );

  if (!match) {
    return null;
  }

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4]);
  const minute = Number(match[5]);
  const second = Number(match[6]);

  if (
    month < 1 ||
    month > 12 ||
    hour > 23 ||
    minute > 59 ||
    second > 59
  ) {
    return null;
  }

  const isLeapYear =
    year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);

  const daysPerMonth = [
    31,
    isLeapYear ? 29 : 28,
    31,
    30,
    31,
    30,
    31,
    31,
    30,
    31,
    30,
    31
  ];

  const maximumDay = daysPerMonth[month - 1];

  if (day < 1 || day > maximumDay) {
    return null;
  }

  return value;
}

function getTemporalFrameKey(
  timestamp: string,
  granularity: TemporalGranularity
): string {
  return granularity === "day"
    ? timestamp.slice(0, 10)
    : timestamp.slice(0, 13);
}

function formatTemporalFrameLabel(
  frameKey: string,
  granularity: TemporalGranularity
): string {
  return granularity === "day"
    ? frameKey
    : `${frameKey.replace("T", " ")}:00`;
}

function resolveTemporalFieldName(
  report: MLVisualAnalyticsReport | null
): string | null {
  if (!report) {
    return null;
  }

  const encodedTimeField = report.encoding?.channels.time;

  if (
    encodedTimeField &&
    report.fields.some((field) => field.name === encodedTimeField)
  ) {
    return encodedTimeField;
  }

  const timestampField = report.fields.find(
    (field) =>
      field.name === "order_timestamp" ||
      field.name === "timestamp"
  );

  if (timestampField) {
    return timestampField.name;
  }

  const datetimeField = report.fields.find(
    (field) => field.value_type === "datetime"
  );

  return datetimeField?.name ?? null;
}

function getObservationTimestamp(
  observation: MLVisualObservation,
  temporalFieldName: string | null
): string | null {
  const fieldValue = temporalFieldName
    ? observation.values[temporalFieldName]
    : null;

  return (
    getISODateTime(fieldValue) ??
    getISODateTime(observation.timestamp)
  );
}

function displayValue(value: unknown): string {
  if (value === null || value === undefined) return "—";

  if (typeof value === "number") {
    return Number.isFinite(value)
      ? new Intl.NumberFormat("pt-BR", {
          maximumFractionDigits: 5
        }).format(value)
      : "—";
  }

  if (typeof value === "boolean") return value ? "Sim" : "Não";
  if (typeof value === "string") return value;

  try {
    return JSON.stringify(value) ?? "—";
  } catch {
    return "Valor indisponível";
  }
}

function fieldLabel(field: MLVisualField): string {
  return field.unit ? `${field.name} (${field.unit})` : field.name;
}

function getFieldRoleLabel(role: MLVisualField["role"]): string {
  const labels: Record<MLVisualField["role"], string> = {
    feature: "Entrada",
    target: "Observado",
    prediction: "Previsto / intervalo",
    residual: "Resíduo",
    identifier: "Identificador",
    metadata: "Contexto / diagnóstico"
  };

  return labels[role];
}

function fieldOptionLabel(field: MLVisualField): string {
  return `${fieldLabel(field)} · ${getFieldRoleLabel(field.role)}`;
}

function getAvailabilityLabel(value: string | null): string {
  if (!value) return "Não aplicável";

  const labels: Record<string, string> = {
    operational: "Operacional",
    conditional: "Condicional",
    retrospective: "Retrospectiva"
  };

  return labels[value] ?? value;
}

function normalizeCategoryLabel(value: string): string {
  return value
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .trim()
    .toLocaleLowerCase("pt-BR");
}

function getFilterCategoryKey(value: unknown): string {
  if (value === null) return "null:";
  if (value === undefined) return "undefined:";

  return `${typeof value}:${String(value)}`;
}

/**
 * Extrai os IDs originais de um evento de clique do Plotly.
 *
 * Primeiro tenta usar point.customdata. Como alternativa, consulta
 * customdata do trace pelo pointNumber, quando disponível.
 */
function extractClickedObservationIds(event: unknown): string[] {
  if (!isPlainRecord(event) || !Array.isArray(event.points)) {
    return [];
  }

  const observationIds = new Set<string>();

  for (const rawPoint of event.points) {
    if (!isPlainRecord(rawPoint)) {
      continue;
    }

    const directCustomdata = rawPoint.customdata;

    if (
      Array.isArray(directCustomdata) &&
      typeof directCustomdata[0] === "string"
    ) {
      observationIds.add(directCustomdata[0]);
      continue;
    }

    if (typeof directCustomdata === "string") {
      observationIds.add(directCustomdata);
      continue;
    }

    const pointNumber = rawPoint.pointNumber;
    const trace = rawPoint.data;

    if (
      !isFiniteNumber(pointNumber) ||
      !isPlainRecord(trace) ||
      !Array.isArray(trace.customdata)
    ) {
      continue;
    }

    const pointCustomdata = trace.customdata[pointNumber];

    if (
      Array.isArray(pointCustomdata) &&
      typeof pointCustomdata[0] === "string"
    ) {
      observationIds.add(pointCustomdata[0]);
    } else if (typeof pointCustomdata === "string") {
      observationIds.add(pointCustomdata);
    }
  }

  return Array.from(observationIds);
}

/**
 * Converte o constraintrange recebido pelo Plotly em uma lista
 * normalizada de intervalos numéricos.
 *
 * Aceita:
 *   [minimum, maximum]
 *   [[minimum, maximum], [minimum, maximum]]
 *
 * null, undefined ou array vazio representam limpeza da dimensão.
 */
function parseParallelConstraintRanges(
  value: unknown
): ParallelConstraintRange | null {
  if (!Array.isArray(value) || value.length === 0) {
    return null;
  }

  const candidates = Array.isArray(value[0])
    ? value
    : [value];

  const ranges: ParallelConstraintRange = [];

  for (const candidate of candidates) {
    if (
      !Array.isArray(candidate) ||
      candidate.length < 2 ||
      !isFiniteNumber(candidate[0]) ||
      !isFiniteNumber(candidate[1])
    ) {
      continue;
    }

    ranges.push([
      Math.min(candidate[0], candidate[1]),
      Math.max(candidate[0], candidate[1])
    ]);
  }

  return ranges.length > 0 ? ranges : null;
}

/**
 * Interpreta o evento plotly_restyle.
 *
 * O Plotly envia alterações de dimensão no formato:
 * dimensions[index].constraintrange
 */
function extractParallelConstraintUpdates(
  event: unknown
): ParallelConstraintUpdate[] {
  if (!Array.isArray(event) || !isPlainRecord(event[0])) {
    return [];
  }

  const update = event[0];
  const updates: ParallelConstraintUpdate[] = [];

  for (const [path, value] of Object.entries(update)) {
    const match =
      /^dimensions\[(\d+)\]\.constraintrange$/.exec(path);

    if (!match) {
      continue;
    }

    updates.push({
      dimensionIndex: Number(match[1]),
      ranges: parseParallelConstraintRanges(value)
    });
  }

  return updates;
}

/**
 * Verifica se uma observação satisfaz todos os eixos restringidos.
 *
 * Dentro de um mesmo eixo, múltiplos intervalos funcionam como OR.
 * Entre eixos diferentes, as condições funcionam como AND.
 */
function observationMatchesParallelConstraints(
  observation: MLVisualObservation,
  constraints: Record<string, ParallelConstraintRange>
): boolean {
  return Object.entries(constraints).every(
    ([fieldName, ranges]) => {
      const value = observation.values[fieldName];

      if (!isFiniteNumber(value)) {
        return false;
      }

      return ranges.some(
        ([minimum, maximum]) =>
          value >= minimum && value <= maximum
      );
    }
  );
}

function getStableCityColorIndex(label: string): number {
  const normalized = normalizeCategoryLabel(label);
  const knownIndex = CITY_COLOR_INDEX[normalized];

  if (knownIndex !== undefined) {
    return knownIndex;
  }

  let hash = 2166136261;

  for (let index = 0; index < normalized.length; index += 1) {
    hash ^= normalized.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }

  return (hash >>> 0) % CITY_COLOR_COUNT;
}

function getStableShapeSymbol(value: unknown): ScatterMarkerSymbol {
  if (typeof value === "boolean") {
    return value ? "diamond" : "circle";
  }

  if (value === null || value === undefined) {
    return "circle";
  }

  const normalized = normalizeCategoryLabel(String(value));
  const knownSymbol = KNOWN_SHAPE_SYMBOLS[normalized];

  if (knownSymbol) {
    return knownSymbol;
  }

  let hash = 2166136261;

  for (let index = 0; index < normalized.length; index += 1) {
    hash ^= normalized.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }

  return SHAPE_SYMBOLS[(hash >>> 0) % SHAPE_SYMBOLS.length];
}

function getShapeCategoryKey(value: unknown): string {
  return `${typeof value}:${String(value)}`;
}

/**
 * Cria uma atribuicao deterministica e compartilhada de simbolos.
 *
 * As categorias especiais recebem seus simbolos preferenciais.
 * As demais recebem primeiro os simbolos ainda livres.
 * Assim, ate cinco categorias distintas recebem simbolos distintos.
 * Acima desse limite, o compartilhamento permanece deterministico.
 */
function createStableShapeSymbolMap(
  values: readonly unknown[]
): Map<string, ScatterMarkerSymbol> {
  const categories = new Map<string, unknown>();

  values.forEach((value) => {
    if (value === null || value === undefined) return;

    const key = getShapeCategoryKey(value);

    if (!categories.has(key)) {
      categories.set(key, value);
    }
  });

  const orderedCategories = Array.from(categories.entries()).sort(
    ([leftKey, leftValue], [rightKey, rightValue]) => {
      const leftLabel = normalizeCategoryLabel(String(leftValue));
      const rightLabel = normalizeCategoryLabel(String(rightValue));

      return (
        leftLabel.localeCompare(rightLabel, "pt-BR") ||
        leftKey.localeCompare(rightKey)
      );
    }
  );

  const assignments = new Map<string, ScatterMarkerSymbol>();
  const reservedSymbols = new Set<ScatterMarkerSymbol>();
  const pending: Array<[string, unknown]> = [];

  orderedCategories.forEach(([key, value]) => {
    const preferredSymbol: ScatterMarkerSymbol | undefined =
      typeof value === "boolean"
        ? value
          ? "diamond"
          : "circle"
        : KNOWN_SHAPE_SYMBOLS[
            normalizeCategoryLabel(String(value))
          ];

    if (preferredSymbol && !reservedSymbols.has(preferredSymbol)) {
      assignments.set(key, preferredSymbol);
      reservedSymbols.add(preferredSymbol);
    } else {
      pending.push([key, value]);
    }
  });

  const availableSymbols = SHAPE_SYMBOLS.filter(
    (symbol) => !reservedSymbols.has(symbol)
  );

  pending.forEach(([key, value], index) => {
    let symbol: ScatterMarkerSymbol;

    if (index < availableSymbols.length) {
      symbol = availableSymbols[index];
    } else {
      const normalized = normalizeCategoryLabel(String(value));
      let hash = 2166136261;

      for (
        let characterIndex = 0;
        characterIndex < normalized.length;
        characterIndex += 1
      ) {
        hash ^= normalized.charCodeAt(characterIndex);
        hash = Math.imul(hash, 16777619);
      }

      symbol = SHAPE_SYMBOLS[
        (hash >>> 0) % SHAPE_SYMBOLS.length
      ];
    }

    assignments.set(key, symbol);
  });

  return assignments;
}

function resolveAxes(
  fields: MLVisualField[],
  requested: [string, string, string]
): [string, string, string] {
  const available = new Set(fields.map((field) => field.name));
  const used = new Set<string>();
  const result: string[] = [];

  for (let index = 0; index < 3; index += 1) {
    const requestedName = requested[index];
    const selected =
      requestedName && available.has(requestedName) && !used.has(requestedName)
        ? requestedName
        : fields.find((field) => !used.has(field.name))?.name ?? "";

    result.push(selected);
    if (selected) used.add(selected);
  }

  return [result[0] ?? "", result[1] ?? "", result[2] ?? ""];
}

function createDiscreteColorScale(
  categoryCount: number
): [number, string][] {
  if (categoryCount <= 0) {
    return [
      [0, CATEGORY_PALETTE[0]],
      [1, CATEGORY_PALETTE[0]]
    ];
  }

  const colors: [number, string][] = [];

  for (let index = 0; index < categoryCount; index += 1) {
    const start = index / categoryCount;
    const end = (index + 1) / categoryCount;
    const color = CATEGORY_PALETTE[index % CATEGORY_PALETTE.length];

    colors.push([start, color], [end, color]);
  }

  return colors;
}

function getNumericRange(values: number[]): [number, number] | null {
  if (values.length === 0) return null;

  let minimum = values[0];
  let maximum = values[0];

  for (const value of values) {
    minimum = Math.min(minimum, value);
    maximum = Math.max(maximum, value);
  }

  return [minimum, maximum];
}

/**
 * Converte um valor quantitativo em uma das cinco faixas.
 *
 * O intervalo é calculado sobre todo o conjunto carregado,
 * não apenas sobre os pontos do quadro temporal atual.
 */
function getOpacityBin(
  value: number,
  range: [number, number]
): number {
  const [minimum, maximum] = range;

  if (minimum === maximum) {
    return 2;
  }

  const normalized = (value - minimum) / (maximum - minimum);
  const bin = Math.floor(normalized * OPACITY_LEVELS.length);

  return Math.min(OPACITY_LEVELS.length - 1, Math.max(0, bin));
}

function FieldSelect({
  id,
  label,
  value,
  fields,
  disabledNames = [],
  disabled = false,
  emptyLabel,
  onChange
}: {
  id: string;
  label: string;
  value: string;
  fields: MLVisualField[];
  disabledNames?: string[];
  disabled?: boolean;
  emptyLabel?: string;
  onChange: (value: string) => void;
}) {
  return (
    <div>
      <label
        htmlFor={id}
        className="mb-2 block text-[11px] font-medium text-[#D4E1E7]"
      >
        {label}
      </label>
      <select
        id={id}
        value={value}
        onChange={(event: ChangeEvent<HTMLSelectElement>) =>
          onChange(event.target.value)
        }
        disabled={disabled}
        className="w-full rounded-lg border border-[#29495A] bg-[#102531] px-3 py-2.5 text-xs text-[#E5EFF2] outline-none transition focus:border-[#35D6C3] disabled:opacity-50"
      >
        {emptyLabel && <option value="__none__">{emptyLabel}</option>}
        {fields.length === 0 && !emptyLabel && (
          <option value="" disabled>
            Nenhum campo disponível
          </option>
        )}
        {fields.map((field) => (
          <option
            key={field.name}
            value={field.name}
            disabled={
              disabledNames.includes(field.name) && field.name !== value
            }
          >
            {fieldOptionLabel(field)}
          </option>
        ))}
      </select>
    </div>
  );
}

function Metric({
  label,
  value,
  detail
}: {
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <div className="rounded-lg border border-[#1B3445] bg-[#142B39] p-3">
      <p className="text-[10px] text-zinc-500">{label}</p>
      <p className="mt-2 text-lg font-semibold text-[#E8F1F4]">{value}</p>
      <p className="mt-1 text-[10px] leading-5 text-zinc-600">{detail}</p>
    </div>
  );
}

function MLVisualAnalyticsContent({
  experimentId
}: {
  experimentId: string;
}) {
  const [reportLoadState, setReportLoadState] =
    useState<AsyncLoadState<MLVisualAnalyticsReport> | null>(null);
  const [observationsLoadState, setObservationsLoadState] =
    useState<AsyncLoadState<MLVisualObservationsResponse> | null>(null);

  const [offset, setOffset] = useState(0);
  const [split, setSplit] = useState<SplitFilter>("all");

  const [mode, setMode] = useState<VisualizationMode>("scatter3d");
  const [requestedX, setRequestedX] = useState("");
  const [requestedY, setRequestedY] = useState("");
  const [requestedZ, setRequestedZ] = useState("");
  const [colorSelection, setColorSelection] = useState("");
  const [sizeSelection, setSizeSelection] = useState("");
  const [shapeSelection, setShapeSelection] = useState("");
  const [opacitySelection, setOpacitySelection] = useState("__none__");
  const [parallelSelection, setParallelSelection] = useState<string[] | null>(null);
  const [includeNonOperational, setIncludeNonOperational] = useState(false);
  const [plotError, setPlotError] = useState("");

  /**
   * 9D — filtro adicional compartilhado.
   */
  const [additionalFilterSelection, setAdditionalFilterSelection] =
    useState("__none__");
  const [additionalFilterMinimum, setAdditionalFilterMinimum] =
    useState<number | null>(null);
  const [additionalFilterMaximum, setAdditionalFilterMaximum] =
    useState<number | null>(null);
  const [additionalFilterCategories, setAdditionalFilterCategories] =
    useState<string[] | null>(null);
  const [additionalFilterCategorySearch, setAdditionalFilterCategorySearch] =
    useState("");

  /**
   * 13.5.5.5 — seleção coordenada.
   */
  const [coordinatedSelectionState, setCoordinatedSelectionState] =
    useState<CoordinatedSelectionState | null>(null);

  const [parallelConstraintState, setParallelConstraintState] =
    useState<ParallelConstraintState | null>(null);

  const [parallelResetRevision, setParallelResetRevision] = useState(0);

  /**
   * 8D — dimensão temporal.
   */
  const [temporalEnabled, setTemporalEnabled] = useState(true);
  const [temporalGranularity, setTemporalGranularity] =
    useState<TemporalGranularity>("hour");
  const [temporalFrameState, setTemporalFrameState] =
    useState<TemporalFrameState>({
      signature: "",
      index: -1
    });
  const [temporalPlaybackState, setTemporalPlaybackState] =
    useState<TemporalPlaybackState>({
      signature: "",
      playing: false
    });

  /**
   * A granularidade diária no Scatter 3D utiliza o conjunto completo
   * carregado pela API, respeitando o limite máximo do endpoint.
   *
   * A granularidade horária e a visualização de coordenadas paralelas
   * continuam utilizando a paginação padrão de 100 observações.
   */
  const useGlobalDailyObservations =
    mode === "scatter3d" &&
    temporalEnabled &&
    temporalGranularity === "day";

  const observationsLimit = useGlobalDailyObservations
    ? TEMPORAL_DATASET_LIMIT
    : PAGE_SIZE;

  const observationsOffset = useGlobalDailyObservations ? 0 : offset;

  /**
   * Carrega simultaneamente o histórico do experimento e o relatório.
   *
   * O relatório só é aceito depois de comparar:
   * - experiment_id;
   * - dataset name;
   * - dataset version;
   * - dataset fingerprint;
   * - report_id;
   * - tipo e classe do artefato;
   * - SHA-256 do relatório.
   */
  useEffect(() => {
    let active = true;

    Promise.all([
      fetchMLExperimentDetail(experimentId),
      fetchMLVisualAnalytics(experimentId)
    ])
      .then(([experiment, result]) => {
        const validationError = validateVisualAnalyticsReport(
          result,
          experimentId,
          experiment
        );

        if (validationError) {
          throw new Error(validationError);
        }

        if (!active) return;

        setReportLoadState({
          requestKey: experimentId,
          status: "success",
          data: result
        });
      })
      .catch((error: unknown) => {
        if (!active) return;

        setReportLoadState({
          requestKey: experimentId,
          status: "error",
          error:
            error instanceof Error
              ? error.message
              : "Não foi possível carregar e validar o relatório de Visual Analytics."
        });
      });

    return () => {
      active = false;
    };
  }, [experimentId]);

  const matchingReportState =
    reportLoadState?.requestKey === experimentId
      ? reportLoadState
      : null;

  const report =
    matchingReportState?.status === "success"
      ? matchingReportState.data
      : null;

  const reportLoading = matchingReportState === null;

  const reportError =
    matchingReportState?.status === "error"
      ? matchingReportState.error
      : "";

  const availableSplitOptions = useMemo(
    () => getAvailableSplitOptions(report),
    [report]
  );

  const temporalFieldName = useMemo(
    () => resolveTemporalFieldName(report),
    [report]
  );

  /**
   * A identidade da consulta inclui:
   * - experimento;
   * - hash do artefato;
   * - limite e offset efetivos;
   * - divisão de avaliação.
   *
   * Uma resposta de outro relatório ou de outra consulta não é reutilizada.
   */
  const observationsRequestKey = JSON.stringify([
    experimentId,
    report?.artifact.report_sha256 ?? null,
    observationsLimit,
    observationsOffset,
    split
  ]);

  useEffect(() => {
    if (!report) {
      return;
    }

    let active = true;

    const filters = {
      limit: observationsLimit,
      offset: observationsOffset,
      ...(split !== "all" ? { split } : {})
    };

    fetchMLVisualAnalyticsObservations(experimentId, filters)
      .then((result) => {
        const validationError = validateVisualObservationsResponse(
          result,
          experimentId,
          report,
          split,
          observationsLimit,
          observationsOffset
        );

        if (validationError) {
          throw new Error(validationError);
        }

        if (!active) return;

        setObservationsLoadState({
          requestKey: observationsRequestKey,
          status: "success",
          data: result
        });
      })
      .catch((error: unknown) => {
        if (!active) return;

        setObservationsLoadState({
          requestKey: observationsRequestKey,
          status: "error",
          error:
            error instanceof Error
              ? error.message
              : "Não foi possível carregar e validar as observações do relatório."
        });
      });

    return () => {
      active = false;
    };
  }, [
    report,
    experimentId,
    observationsLimit,
    observationsOffset,
    split,
    observationsRequestKey
  ]);

  const matchingObservationsState =
    observationsLoadState?.requestKey === observationsRequestKey
      ? observationsLoadState
      : null;

  const observationsResponse =
    matchingObservationsState?.status === "success"
      ? matchingObservationsState.data
      : null;

  const observationsLoading =
    report !== null && matchingObservationsState === null;

  const observationsError =
    matchingObservationsState?.status === "error"
      ? matchingObservationsState.error
      : "";

  const observations = useMemo(
    () => observationsResponse?.items ?? [],
    [observationsResponse]
  );

  /**
   * Features de entrada são mantidas separadas dos campos de avaliação.
   * Isso impede que target, prediction ou residual sejam classificados
   * como features operacionais.
   */
  const featureFields = useMemo(
    () => report?.fields.filter((field) => field.role === "feature") ?? [],
    [report]
  );

  /**
   * Canais explicitamente definidos pelo relatório.
   *
   * Campos como city, vehicle, order_timestamp e absolute_error_minutes
   * podem ser disponibilizados quando o relatório os declara em seus
   * canais visuais, sem transformá-los em features de entrada.
   */
  const encodedChannelNames = useMemo(
    () =>
      new Set(
        Object.values(report?.encoding?.channels ?? {})
      ),
    [report]
  );

  /**
   * Campos elegíveis para exploração visual.
   *
   * Regras:
   * - identificadores não são usados como dimensões;
   * - features de entrada exigem proveniência operacional por padrão;
   * - target, prediction e residual são campos de avaliação;
   * - metadados entram quando declarados em um canal visual;
   * - metadados adicionais e campos não operacionais exigem habilitação.
   */
  const selectableFeatureFields = useMemo(
    () =>
      report?.fields.filter((field) => {
        if (field.role === "identifier") {
          return false;
        }

        if (
          !["numeric", "categorical", "boolean"].includes(
            field.value_type
          )
        ) {
          return false;
        }

        if (field.role === "feature") {
          return (
            includeNonOperational ||
            (
              field.availability_mode === "operational" &&
              field.available_at !== null
            )
          );
        }

        if (
          field.role === "target" ||
          field.role === "prediction" ||
          field.role === "residual"
        ) {
          return true;
        }

        if (field.role === "metadata") {
          return (
            includeNonOperational ||
            encodedChannelNames.has(field.name)
          );
        }

        return includeNonOperational;
      }) ?? [],
    [report, includeNonOperational, encodedChannelNames]
  );

  const numericFeatureFields = useMemo(
    () =>
      selectableFeatureFields.filter(
        (field) => field.value_type === "numeric"
      ),
    [selectableFeatureFields]
  );

  const axes = useMemo(
    () =>
      resolveAxes(numericFeatureFields, [
        requestedX || report?.encoding?.channels.x || "",
        requestedY || report?.encoding?.channels.y || "",
        requestedZ || report?.encoding?.channels.z || ""
      ]),
    [
      numericFeatureFields,
      requestedX,
      requestedY,
      requestedZ,
      report
    ]
  );

  const [xFieldName, yFieldName, zFieldName] = axes;

  const axisFields = useMemo(
    () =>
      axes.map(
        (name) =>
          numericFeatureFields.find((field) => field.name === name) ?? null
      ),
    [axes, numericFeatureFields]
  );

  const colorFields = useMemo(
    () =>
      selectableFeatureFields.filter(
        (field) =>
          !axes.includes(field.name) &&
          field.name !== shapeSelection &&
          field.name !== sizeSelection &&
          field.name !== opacitySelection
      ),
    [
      selectableFeatureFields,
      axes,
      shapeSelection,
      sizeSelection,
      opacitySelection
    ]
  );

  const activeColorField =
    colorSelection === "__none__"
      ? null
      : colorFields.find(
          (field) =>
            field.name ===
            (colorSelection || report?.encoding?.channels.color)
        ) ??
        colorFields[0] ??
        null;

  const shapeFields = useMemo(
    () =>
      selectableFeatureFields.filter(
        (field) =>
          field.name !== activeColorField?.name &&
          ["categorical", "boolean"].includes(field.value_type)
      ),
    [selectableFeatureFields, activeColorField]
  );

  const activeShapeField =
    shapeSelection === "__none__"
      ? null
      : shapeFields.find(
          (field) =>
            field.name ===
            (shapeSelection || report?.encoding?.channels.shape)
        ) ??
        shapeFields[0] ??
        null;

  const sizeFields = useMemo(
    () =>
      numericFeatureFields.filter((field) => {
        if (axes.includes(field.name)) return false;
        if (activeColorField?.name === field.name) return false;
        if (field.name === opacitySelection) return false;

        const values = observations
          .map((observation) => observation.values[field.name])
          .filter(isFiniteNumber);

        return new Set(values).size > 1;
      }),
    [
      numericFeatureFields,
      axes,
      activeColorField,
      opacitySelection,
      observations
    ]
  );

  const activeSizeField =
    sizeSelection === "__none__"
      ? null
      : sizeFields.find(
          (field) =>
            field.name ===
            (sizeSelection || report?.encoding?.channels.size)
        ) ??
        sizeFields[0] ??
        null;

  const opacityFields = useMemo(
    () =>
      numericFeatureFields.filter(
        (field) =>
          !axes.includes(field.name) &&
          field.name !== activeColorField?.name &&
          field.name !== activeSizeField?.name
      ),
    [numericFeatureFields, axes, activeColorField, activeSizeField]
  );

  const activeOpacityField =
    opacitySelection === "__none__"
      ? null
      : opacityFields.find(
          (field) =>
            field.name ===
            (opacitySelection || report?.encoding?.channels.opacity)
        ) ??
        opacityFields[0] ??
        null;

  /**
   * A dimensão 9D permanece independente dos eixos e dos demais
   * canais visuais. Também pode filtrar campos de avaliação e diagnóstico.
   */
  const additionalFilterFields = useMemo(
    () =>
      selectableFeatureFields.filter(
        (field) =>
          !axes.includes(field.name) &&
          field.name !== activeColorField?.name &&
          field.name !== activeSizeField?.name &&
          field.name !== activeShapeField?.name &&
          field.name !== activeOpacityField?.name
      ),
    [
      selectableFeatureFields,
      axes,
      activeColorField,
      activeSizeField,
      activeShapeField,
      activeOpacityField
    ]
  );

  const activeAdditionalFilterField =
    additionalFilterSelection === "__none__"
      ? null
      : additionalFilterFields.find(
          (field) => field.name === additionalFilterSelection
        ) ?? null;

  /**
   * Domínio quantitativo calculado sobre as observações carregadas.
   */
  const additionalFilterNumericRange = useMemo(
    () =>
      activeAdditionalFilterField?.value_type === "numeric"
        ? getNumericRange(
            observations
              .map(
                (observation) =>
                  observation.values[activeAdditionalFilterField.name]
              )
              .filter(isFiniteNumber)
          )
        : null,
    [activeAdditionalFilterField, observations]
  );

  /**
   * Categorias reais da variável selecionada.
   */
  const additionalFilterCategoryOptions =
    useMemo<FilterCategoryOption[]>(() => {
      if (
        !activeAdditionalFilterField ||
        activeAdditionalFilterField.value_type === "numeric"
      ) {
        return [];
      }

      const categories = new Map<string, FilterCategoryOption>();

      observations.forEach((observation) => {
        const value =
          observation.values[activeAdditionalFilterField.name];
        const key = getFilterCategoryKey(value);

        if (categories.has(key)) return;

        categories.set(key, {
          key,
          label:
            value === null || value === undefined
              ? "(Sem valor)"
              : displayValue(value)
        });
      });

      return Array.from(categories.values()).sort((a, b) =>
        a.label.localeCompare(b.label, "pt-BR")
      );
    }, [activeAdditionalFilterField, observations]);

  const visibleAdditionalFilterCategories = useMemo(() => {
    const normalizedSearch = normalizeCategoryLabel(
      additionalFilterCategorySearch
    );

    const matchingCategories = additionalFilterCategoryOptions.filter(
      (option) =>
        normalizeCategoryLabel(option.label).includes(normalizedSearch)
    );

    return {
      total: matchingCategories.length,
      items: matchingCategories.slice(
        0,
        MAX_FILTER_CATEGORY_OPTIONS_RENDERED
      )
    };
  }, [
    additionalFilterCategoryOptions,
    additionalFilterCategorySearch
  ]);

  /**
   * Aplicação do filtro 9D na camada de dados compartilhada.
   *
   * A mesma coleção alimenta Scatter 3D, linha temporal e
   * Coordenadas Paralelas.
   */
  const filteredObservations = useMemo(() => {
    if (!activeAdditionalFilterField) {
      return observations;
    }

    const fieldName = activeAdditionalFilterField.name;

    if (activeAdditionalFilterField.value_type === "numeric") {
      if (!additionalFilterNumericRange) {
        return [];
      }

      const minimum =
        additionalFilterMinimum ?? additionalFilterNumericRange[0];
      const maximum =
        additionalFilterMaximum ?? additionalFilterNumericRange[1];

      if (minimum > maximum) {
        return [];
      }

      return observations.filter((observation) => {
        const value = observation.values[fieldName];

        return (
          isFiniteNumber(value) &&
          value >= minimum &&
          value <= maximum
        );
      });
    }

    if (additionalFilterCategories === null) {
      return observations;
    }

    const selectedCategories = new Set(additionalFilterCategories);

    return observations.filter((observation) =>
      selectedCategories.has(
        getFilterCategoryKey(observation.values[fieldName])
      )
    );
  }, [
    observations,
    activeAdditionalFilterField,
    additionalFilterNumericRange,
    additionalFilterMinimum,
    additionalFilterMaximum,
    additionalFilterCategories
  ]);

  const additionalFilterExcludedCount = Math.max(
    0,
    observations.length - filteredObservations.length
  );

  const additionalFilterRangeInvalid =
    activeAdditionalFilterField?.value_type === "numeric" &&
    additionalFilterMinimum !== null &&
    additionalFilterMaximum !== null &&
    additionalFilterMinimum > additionalFilterMaximum;

  /**
   * Escopo de seleção coordenada.
   *
   * Inclui hash do relatório, consulta e observações filtradas.
   * Uma seleção de outra página, divisão, relatório ou filtro não
   * é reutilizada.
   */
  const coordinatedSelectionScopeSignature = useMemo(
    () =>
      JSON.stringify([
        observationsRequestKey,
        report?.artifact.report_sha256 ?? null,
        filteredObservations.map(
          (observation) => observation.observation_id
        )
      ]),
    [
      observationsRequestKey,
      report,
      filteredObservations
    ]
  );

  const activeCoordinatedSelection =
    coordinatedSelectionState?.scopeSignature ===
    coordinatedSelectionScopeSignature
      ? coordinatedSelectionState
      : null;

  const coordinatedSelectionIds = useMemo(
    () => new Set(activeCoordinatedSelection?.observationIds ?? []),
    [activeCoordinatedSelection]
  );

  /**
   * Mantém a referência do objeto estável entre renderizações.
   */
  const parallelConstraints = useMemo(
    () =>
      parallelConstraintState?.scopeSignature ===
      coordinatedSelectionScopeSignature
        ? parallelConstraintState.byField
        : {},
    [parallelConstraintState, coordinatedSelectionScopeSignature]
  );

  const hasCoordinatedSelection =
    coordinatedSelectionIds.size > 0;

  const selectedCategoryCount =
    additionalFilterCategories === null
      ? additionalFilterCategoryOptions.length
      : additionalFilterCategories.length;

  const handleAdditionalFilterFieldChange = useCallback(
    (value: string) => {
      setAdditionalFilterSelection(value);
      setAdditionalFilterMinimum(null);
      setAdditionalFilterMaximum(null);
      setAdditionalFilterCategories(null);
      setAdditionalFilterCategorySearch("");
    },
    []
  );

  const handleAdditionalFilterMinimumChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const rawValue = event.target.value;

      if (rawValue === "") {
        setAdditionalFilterMinimum(null);
        return;
      }

      const parsedValue = Number(rawValue);

      setAdditionalFilterMinimum(
        Number.isFinite(parsedValue) ? parsedValue : null
      );
    },
    []
  );

  const handleAdditionalFilterMaximumChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const rawValue = event.target.value;

      if (rawValue === "") {
        setAdditionalFilterMaximum(null);
        return;
      }

      const parsedValue = Number(rawValue);

      setAdditionalFilterMaximum(
        Number.isFinite(parsedValue) ? parsedValue : null
      );
    },
    []
  );

  const handleAdditionalFilterCategoryToggle = useCallback(
    (categoryKey: string, checked: boolean) => {
      setAdditionalFilterCategories((current) => {
        const selected =
          current ??
          additionalFilterCategoryOptions.map((option) => option.key);

        const next = checked
          ? selected.includes(categoryKey)
            ? selected
            : [...selected, categoryKey]
          : selected.filter((key) => key !== categoryKey);

        if (next.length >= additionalFilterCategoryOptions.length) {
          return null;
        }

        return next;
      });
    },
    [additionalFilterCategoryOptions]
  );

  const parallelFields = useMemo(() => {
    if (parallelSelection === null) {
      return numericFeatureFields.slice(0, MAX_PARALLEL_DIMENSIONS);
    }

    return parallelSelection
      .filter((name) =>
        numericFeatureFields.some((field) => field.name === name)
      )
      .slice(0, MAX_PARALLEL_DIMENSIONS)
      .map(
        (name) => numericFeatureFields.find((field) => field.name === name)!
      );
  }, [numericFeatureFields, parallelSelection]);

  /**
   * A assinatura temporal utiliza os IDs já filtrados e o campo temporal
   * declarado no relatório.
   */
  const temporalFrameSignature = useMemo(
    () =>
      JSON.stringify([
        experimentId,
        report?.artifact.report_sha256 ?? null,
        observationsLimit,
        observationsOffset,
        split,
        temporalGranularity,
        temporalFieldName,
        filteredObservations.map(
          (observation) => observation.observation_id
        )
      ]),
    [
      experimentId,
      report,
      observationsLimit,
      observationsOffset,
      split,
      temporalGranularity,
      temporalFieldName,
      filteredObservations
    ]
  );

  const temporalFrames = useMemo(() => {
    const frameKeys = filteredObservations.flatMap((observation) => {
      const timestamp = getObservationTimestamp(
        observation,
        temporalFieldName
      );

      return timestamp
        ? [getTemporalFrameKey(timestamp, temporalGranularity)]
        : [];
    });

    return Array.from(new Set(frameKeys)).sort((a, b) =>
      a.localeCompare(b)
    );
  }, [
    filteredObservations,
    temporalGranularity,
    temporalFieldName
  ]);

  const temporalFrameIndex =
    temporalFrameState.signature === temporalFrameSignature
      ? temporalFrameState.index
      : -1;

  const effectiveTemporalFrameIndex =
    temporalFrames.length === 0
      ? 0
      : temporalFrameIndex < 0
        ? temporalFrames.length - 1
        : Math.min(temporalFrameIndex, temporalFrames.length - 1);

  const activeTemporalFrame =
    temporalFrames[effectiveTemporalFrameIndex] ?? null;

  const firstTemporalFrame = temporalFrames[0] ?? null;
  const lastTemporalFrame =
    temporalFrames[temporalFrames.length - 1] ?? null;

  const temporalPlaying =
    temporalEnabled &&
    temporalFrames.length > 1 &&
    temporalPlaybackState.signature === temporalFrameSignature &&
    temporalPlaybackState.playing &&
    effectiveTemporalFrameIndex < temporalFrames.length - 1;

  const validTemporalTimestampCount = useMemo(
    () =>
      filteredObservations.filter((observation) =>
        getObservationTimestamp(observation, temporalFieldName)
      ).length,
    [filteredObservations, temporalFieldName]
  );

  /**
   * Reprodução progressiva com avanço temporal.
   */
  useEffect(() => {
    if (!temporalPlaying || temporalFrames.length <= 1) {
      return;
    }

    const signature = temporalFrameSignature;
    const frameCount = temporalFrames.length;

    const timeoutId = window.setTimeout(() => {
      setTemporalFrameState((current) => {
        const currentIndex =
          current.signature === signature
            ? current.index
            : -1;

        const resolvedIndex =
          currentIndex < 0
            ? frameCount - 1
            : Math.min(currentIndex, frameCount - 1);

        return {
          signature,
          index: Math.min(resolvedIndex + 1, frameCount - 1)
        };
      });
    }, TEMPORAL_FRAME_INTERVAL_MS);

    return () => {
      window.clearTimeout(timeoutId);
    };
  }, [
    temporalPlaying,
    temporalFrameSignature,
    temporalFrames.length,
    effectiveTemporalFrameIndex
  ]);

  /**
   * Pontos válidos nos eixos e canais numéricos ativos.
   *
   * A origem desta coleção já passou pelo filtro 9D.
   */
  const allScatterPoints = useMemo<ScatterPoint[]>(() => {
    const [xField, yField, zField] = axisFields;
    if (!xField || !yField || !zField) return [];

    return filteredObservations.flatMap((observation) => {
      const x = observation.values[xField.name];
      const y = observation.values[yField.name];
      const z = observation.values[zField.name];

      if (!isFiniteNumber(x) || !isFiniteNumber(y) || !isFiniteNumber(z)) {
        return [];
      }

      const rawSize = activeSizeField
        ? observation.values[activeSizeField.name]
        : null;

      if (activeSizeField && !isFiniteNumber(rawSize)) {
        return [];
      }

      const rawOpacity = activeOpacityField
        ? observation.values[activeOpacityField.name]
        : null;

      if (activeOpacityField && !isFiniteNumber(rawOpacity)) {
        return [];
      }

      const timestamp = getObservationTimestamp(
        observation,
        temporalFieldName
      );

      const timeKey = timestamp
        ? getTemporalFrameKey(timestamp, temporalGranularity)
        : null;

      return [
        {
          observation,
          x,
          y,
          z,
          colorValue: activeColorField
            ? observation.values[activeColorField.name]
            : null,
          sizeValue: isFiniteNumber(rawSize) ? rawSize : null,
          shapeValue: activeShapeField
            ? observation.values[activeShapeField.name]
            : null,
          opacityValue: isFiniteNumber(rawOpacity) ? rawOpacity : null,
          timestamp,
          timeKey
        }
      ];
    });
  }, [
    filteredObservations,
    axisFields,
    activeColorField,
    activeSizeField,
    activeShapeField,
    activeOpacityField,
    temporalGranularity,
    temporalFieldName
  ]);

  /**
   * A dimensão temporal funciona como filtro cumulativo.
   */
  const scatterPoints = useMemo<ScatterPoint[]>(() => {
    if (!temporalEnabled || !activeTemporalFrame) {
      return allScatterPoints;
    }

    return allScatterPoints.filter(
      (point) =>
        point.timeKey !== null &&
        point.timeKey <= activeTemporalFrame
    );
  }, [allScatterPoints, temporalEnabled, activeTemporalFrame]);

  /**
   * O mapa de simbolos e compartilhado pela legenda e pelo Scatter 3D.
   * Ele considera todas as categorias existentes apos o filtro 9D.
   */
  const shapeSymbolByCategory = useMemo<
    Map<string, ScatterMarkerSymbol>
  >(
    () =>
      activeShapeField
        ? createStableShapeSymbolMap(
            allScatterPoints.map((point) => point.shapeValue)
          )
        : new Map<string, ScatterMarkerSymbol>(),
    [activeShapeField, allScatterPoints]
  );

  /**
   * Legenda de formato calculada sobre todos os pontos filtrados.
   */
  const shapeLegend = useMemo<ShapeLegendItem[]>(() => {
    if (!activeShapeField) return [];

    const categories = new Map<string, unknown>();

    allScatterPoints.forEach((point) => {
      const value = point.shapeValue;

      if (value === null || value === undefined) return;

      const key = getShapeCategoryKey(value);

      if (!categories.has(key)) {
        categories.set(key, value);
      }
    });

    return Array.from(categories.entries())
      .map(([key, value]) => ({
        label: displayValue(value),
        symbol:
          shapeSymbolByCategory.get(key) ??
          getStableShapeSymbol(value)
      }))
      .sort((a, b) => a.label.localeCompare(b.label, "pt-BR"));
  }, [
    activeShapeField,
    allScatterPoints,
    shapeSymbolByCategory
  ]);

  /**
   * A faixa de opacidade é calculada sobre todo o conjunto filtrado.
   */
  const opacityRange = useMemo(
    () =>
      activeOpacityField
        ? getNumericRange(
            allScatterPoints
              .map((point) => point.opacityValue)
              .filter(isFiniteNumber)
          )
        : null,
    [activeOpacityField, allScatterPoints]
  );

  const opacityGroups = useMemo<OpacityGroup[]>(() => {
    if (!activeOpacityField || !opacityRange) {
      return [
        {
          opacity: 0.82,
          index: 2,
          points: scatterPoints
        }
      ];
    }

    return OPACITY_LEVELS.map((opacity, index) => ({
      opacity,
      index,
      points: scatterPoints.filter(
        (point) =>
          isFiniteNumber(point.opacityValue) &&
          getOpacityBin(point.opacityValue, opacityRange) === index
      )
    })).filter((group) => group.points.length > 0);
  }, [scatterPoints, activeOpacityField, opacityRange]);

  /**
   * Scatter 3D com realce da seleção coordenada.
   *
   * Quando existe seleção, cada faixa de opacidade é separada em dois
   * traces: observações selecionadas e não selecionadas.
   *
   * Isso permite destacar pontos sem depender do atributo selectedpoints,
   * cuja disponibilidade não é uniforme em traces 3D.
   */
  const scatterData = useMemo<PlotlyPlotProps["data"]>(() => {
    if (scatterPoints.length === 0) return [];

    const colorIsNumeric = activeColorField?.value_type === "numeric";
    const isCityColorField = activeColorField?.name === "city";

    const categoryLabels = activeColorField && !colorIsNumeric
      ? Array.from(
          new Set(
            allScatterPoints
              .map((point) => point.colorValue)
              .filter((value) => value !== null && value !== undefined)
              .map((value) => String(value))
          )
        ).sort((a, b) => {
          if (isCityColorField) {
            const colorDifference =
              getStableCityColorIndex(a) - getStableCityColorIndex(b);

            return colorDifference || a.localeCompare(b, "pt-BR");
          }

          return a.localeCompare(b, "pt-BR");
        })
      : [];

    const categoryIndexes = new Map(
      categoryLabels.map((label, index) => [label, index])
    );

    const sizeRange = activeSizeField
      ? getNumericRange(
          allScatterPoints
            .map((point) => point.sizeValue)
            .filter(isFiniteNumber)
        )
      : null;

    const numericColorRange = colorIsNumeric
      ? getNumericRange(
          allScatterPoints
            .map((point) => point.colorValue)
            .filter(isFiniteNumber)
        )
      : null;

    let numericColorMin: number | undefined;
    let numericColorMax: number | undefined;

    if (numericColorRange) {
      const [minimum, maximum] = numericColorRange;

      numericColorMin =
        minimum === maximum ? minimum - 0.5 : minimum;
      numericColorMax =
        minimum === maximum ? maximum + 0.5 : maximum;
    }

    let colorScaleShown = false;

    return opacityGroups.flatMap((group) => {
      const segments = hasCoordinatedSelection
        ? [
            {
              selected: false,
              points: group.points.filter(
                (point) =>
                  !coordinatedSelectionIds.has(
                    point.observation.observation_id
                  )
              )
            },
            {
              selected: true,
              points: group.points.filter((point) =>
                coordinatedSelectionIds.has(
                  point.observation.observation_id
                )
              )
            }
          ].filter((segment) => segment.points.length > 0)
        : [
            {
              selected: false,
              points: group.points
            }
          ];

      return segments.map((segment) => {
        const points = segment.points;

        let markerColorscale: [number, string][] | undefined;
        let markerCmin: number | undefined;
        let markerCmax: number | undefined;
        let markerColorbar: Record<string, unknown> | undefined;
        let markerColor: string | number | (number | null)[] =
          BRAND_COLORS.accent;

        if (activeColorField && colorIsNumeric) {
          markerColor = points.map((point) =>
            isFiniteNumber(point.colorValue) ? point.colorValue : null
          );

          markerColorscale = AURORA_COLORSCALE;
          markerCmin = numericColorMin;
          markerCmax = numericColorMax;

          markerColorbar = {
            title: { text: activeColorField.name },
            tickfont: { color: "#D4E1E7", size: 10 },
            outlinecolor: "#426276",
            bgcolor: BRAND_COLORS.secondary
          };
        } else if (activeColorField) {
          markerColor = points.map((point) => {
            if (
              point.colorValue === null ||
              point.colorValue === undefined
            ) {
              return null;
            }

            const label = String(point.colorValue);

            if (isCityColorField) {
              return getStableCityColorIndex(label);
            }

            return categoryIndexes.get(label) ?? null;
          });

          const colorScaleCategoryCount = isCityColorField
            ? CITY_COLOR_COUNT
            : categoryLabels.length;

          markerColorscale = createDiscreteColorScale(
            colorScaleCategoryCount
          );

          markerCmin = -0.5;
          markerCmax = isCityColorField
            ? CITY_COLOR_COUNT - 0.5
            : Math.max(0.5, categoryLabels.length - 0.5);

          markerColorbar = {
            title: { text: activeColorField.name },
            tickmode: "array",
            tickvals: categoryLabels.map((label, index) =>
              isCityColorField
                ? getStableCityColorIndex(label)
                : index
            ),
            ticktext: categoryLabels,
            tickfont: { color: "#D4E1E7", size: 10 },
            outlinecolor: "#426276",
            bgcolor: BRAND_COLORS.secondary
          };
        }

        /**
         * Tamanho dos pontos usa o intervalo global.
         * Os pontos selecionados recebem um pequeno incremento visual.
         */
        const baseMarkerSizes = activeSizeField && sizeRange
          ? points.map((point) => {
              const value = point.sizeValue;

              if (!isFiniteNumber(value)) {
                return DEFAULT_MARKER_SIZE;
              }

              const [minimum, maximum] = sizeRange;

              if (maximum === minimum) {
                return CONSTANT_MARKER_SIZE;
              }

              const normalized =
                (value - minimum) / (maximum - minimum);

              return (
                MIN_MARKER_SIZE +
                normalized * (MAX_MARKER_SIZE - MIN_MARKER_SIZE)
              );
            })
          : DEFAULT_MARKER_SIZE;

        const markerSizes = segment.selected
          ? Array.isArray(baseMarkerSizes)
            ? baseMarkerSizes.map((size) =>
                Math.min(
                  size + SELECTED_MARKER_SIZE_INCREMENT,
                  30
                )
              )
            : Math.min(
                baseMarkerSizes + SELECTED_MARKER_SIZE_INCREMENT,
                30
              )
          : baseMarkerSizes;

        const markerSymbols = activeShapeField
          ? points.map(
              (point) =>
                shapeSymbolByCategory.get(
                  getShapeCategoryKey(point.shapeValue)
                ) ?? getStableShapeSymbol(point.shapeValue)
            )
          : "circle";

        const [xField, yField, zField] = axisFields;

        if (!xField || !yField || !zField) return null;

        /**
         * Índices do customdata:
         * 0 = observation_id
         * 1 = variável de cor
         * 2 = variável de tamanho
         * 3 = variável de formato
         * 4 = variável de opacidade
         * 5 = timestamp
         * 6 = variável adicional 9D
         */
        const customdata = points.map((point) => [
          point.observation.observation_id,
          displayValue(point.colorValue),
          displayValue(point.sizeValue),
          displayValue(point.shapeValue),
          displayValue(point.opacityValue),
          point.timestamp ?? "Timestamp indisponível",
          displayValue(
            activeAdditionalFilterField
              ? point.observation.values[activeAdditionalFilterField.name]
              : null
          )
        ]);

        const colorHover = activeColorField
          ? `<br>${activeColorField.name}: %{customdata[1]}`
          : "";

        const sizeHover = activeSizeField
          ? `<br>${activeSizeField.name}: %{customdata[2]}`
          : "";

        const shapeHover = activeShapeField
          ? `<br>${activeShapeField.name}: %{customdata[3]}`
          : "";

        const opacityHover = activeOpacityField
          ? `<br>${activeOpacityField.name}: %{customdata[4]}`
          : "";

        const temporalHover = temporalEnabled
          ? "<br>Tempo: %{customdata[5]}"
          : "";

        const additionalFilterHover = activeAdditionalFilterField
          ? `<br>${activeAdditionalFilterField.name}: %{customdata[6]}`
          : "";

        const showColorScale =
          Boolean(activeColorField) && !colorScaleShown;

        if (showColorScale) {
          colorScaleShown = true;
        }

        const markerOpacity = hasCoordinatedSelection
          ? segment.selected
            ? Math.min(1, group.opacity + 0.12)
            : Math.max(0.08, group.opacity * 0.18)
          : group.opacity;

        const trace = {
          type: "scatter3d",
          mode: "markers",
          name: hasCoordinatedSelection
            ? segment.selected
              ? "Observações selecionadas"
              : "Demais observações"
            : activeOpacityField
              ? `Opacidade — faixa ${group.index + 1}`
              : "Observações do experimento",
          showlegend: false,
          x: points.map((point) => point.x),
          y: points.map((point) => point.y),
          z: points.map((point) => point.z),
          customdata,
          hovertemplate:
            "<b>%{customdata[0]}</b><br>" +
            `${xField.name}: %{x}<br>` +
            `${yField.name}: %{y}<br>` +
            `${zField.name}: %{z}` +
            colorHover +
            sizeHover +
            shapeHover +
            opacityHover +
            temporalHover +
            additionalFilterHover +
            "<extra></extra>",
          marker: {
            size: markerSizes,
            sizemode: "diameter",
            symbol: markerSymbols,
            opacity: markerOpacity,
            color: markerColor,
            ...(markerColorscale
              ? { colorscale: markerColorscale }
              : {}),
            ...(markerCmin !== undefined
              ? { cmin: markerCmin }
              : {}),
            ...(markerCmax !== undefined
              ? { cmax: markerCmax }
              : {}),
            cauto: false,
            showscale: showColorScale,
            ...(markerColorbar
              ? { colorbar: markerColorbar }
              : {})
          }
        };

        return trace;
      });
    }).filter((trace) => trace !== null);
  }, [
    scatterPoints,
    allScatterPoints,
    opacityGroups,
    activeColorField,
    activeSizeField,
    activeShapeField,
    shapeSymbolByCategory,
    activeOpacityField,
    activeAdditionalFilterField,
    axisFields,
    temporalEnabled,
    hasCoordinatedSelection,
    coordinatedSelectionIds
  ]);

  /**
   * Coordenadas Paralelas recebe exatamente a mesma coleção filtrada
   * utilizada pelo Scatter 3D.
   */
  const parallelRows = useMemo(() => {
    if (parallelFields.length < 2) return [];

    return filteredObservations.filter((observation) =>
      parallelFields.every((field) =>
        isFiniteNumber(observation.values[field.name])
      )
    );
  }, [filteredObservations, parallelFields]);

  /**
   * Dados das Coordenadas Paralelas com:
   * - IDs originais no trace;
   * - constraintrange persistido por dimensão;
   * - cor de linha indicando a seleção coordenada.
   */
  const parallelData = useMemo<PlotlyPlotProps["data"]>(() => {
    if (parallelFields.length < 2 || parallelRows.length === 0) return [];

    const dimensions = parallelFields.map((field) => {
      const values = parallelRows.map(
        (observation) => observation.values[field.name] as number
      );

      const range = getNumericRange(values);
      const constraint = parallelConstraints[field.name];

      return {
        label: fieldLabel(field),
        values,
        ...(range && range[0] !== range[1] ? { range } : {}),
        ...(constraint && constraint.length > 0
          ? {
              constraintrange:
                constraint.length === 1
                  ? constraint[0]
                  : constraint
            }
          : {})
      };
    });

    const line = hasCoordinatedSelection
      ? {
          color: parallelRows.map((observation) =>
            coordinatedSelectionIds.has(observation.observation_id)
              ? 1
              : 0
          ),
          colorscale: PARALLEL_SELECTION_COLORSCALE,
          cmin: 0,
          cmax: 1,
          cauto: false,
          showscale: false
        }
      : {
          color: BRAND_COLORS.accent,
          showscale: false
        };

    const trace = {
      type: "parcoords",
      ids: parallelRows.map(
        (observation) => observation.observation_id
      ),
      dimensions,
      line,
      labelfont: {
        color: "#E5EFF2",
        size: 11
      },
      tickfont: {
        color: "#B7C8D0",
        size: 10
      },
      rangefont: {
        color: "#B7C8D0",
        size: 10
      }
    };

    return [trace];
  }, [
    parallelFields,
    parallelRows,
    parallelConstraints,
    hasCoordinatedSelection,
    coordinatedSelectionIds
  ]);

  /**
   * Seleciona ou desmarca pontos no Scatter 3D.
   *
   * Cada clique alterna o estado do ID clicado. Cliques sucessivos
   * permitem formar uma seleção com várias observações.
   *
   * Uma seleção manual no Scatter substitui os intervalos anteriores
   * das Coordenadas Paralelas.
   */
  const handleScatterPointClick = useCallback(
    (event: unknown) => {
      const clickedIds = extractClickedObservationIds(event);

      if (clickedIds.length === 0) {
        return;
      }

      setParallelConstraintState({
        scopeSignature: coordinatedSelectionScopeSignature,
        byField: {}
      });

      setParallelResetRevision((current) => current + 1);

      setCoordinatedSelectionState((current) => {
        const selectedIds = new Set(
          current?.scopeSignature === coordinatedSelectionScopeSignature &&
            current.source === "scatter3d"
            ? current.observationIds
            : []
        );

        clickedIds.forEach((observationId) => {
          if (selectedIds.has(observationId)) {
            selectedIds.delete(observationId);
          } else {
            selectedIds.add(observationId);
          }
        });

        const observationIds = Array.from(selectedIds);

        if (observationIds.length === 0) {
          return null;
        }

        return {
          scopeSignature: coordinatedSelectionScopeSignature,
          source: "scatter3d",
          observationIds
        };
      });
    },
    [coordinatedSelectionScopeSignature]
  );

  /**
   * Interpreta o restyle das Coordenadas Paralelas.
   *
   * As faixas são convertidas em condições sobre os valores originais.
   * Os IDs correspondentes são enviados para a seleção compartilhada.
   */
  const handleParallelRestyle = useCallback(
    (event: unknown) => {
      const updates = extractParallelConstraintUpdates(event);

      if (updates.length === 0) {
        return;
      }

      const nextConstraints = { ...parallelConstraints };

      updates.forEach((update) => {
        const field = parallelFields[update.dimensionIndex];

        if (!field) {
          return;
        }

        if (!update.ranges || update.ranges.length === 0) {
          delete nextConstraints[field.name];
        } else {
          nextConstraints[field.name] = update.ranges;
        }
      });

      setParallelConstraintState({
        scopeSignature: coordinatedSelectionScopeSignature,
        byField: nextConstraints
      });

      if (Object.keys(nextConstraints).length === 0) {
        setCoordinatedSelectionState(null);
        return;
      }

      const selectedObservationIds = parallelRows
        .filter((observation) =>
          observationMatchesParallelConstraints(
            observation,
            nextConstraints
          )
        )
        .map((observation) => observation.observation_id);

      setCoordinatedSelectionState({
        scopeSignature: coordinatedSelectionScopeSignature,
        source: "parallel",
        observationIds: selectedObservationIds
      });
    },
    [
      parallelConstraints,
      parallelFields,
      parallelRows,
      coordinatedSelectionScopeSignature
    ]
  );

  /**
   * Limpa a seleção coordenada e as faixas de seleção dos eixos.
   */
  const handleClearCoordinatedSelection = useCallback(() => {
    setCoordinatedSelectionState(null);

    setParallelConstraintState({
      scopeSignature: coordinatedSelectionScopeSignature,
      byField: {}
    });

    setParallelResetRevision((current) => current + 1);
  }, [coordinatedSelectionScopeSignature]);

  const handleParallelFieldToggle = useCallback(
    (fieldName: string, checked: boolean) => {
      setParallelSelection((current) => {
        const selected =
          current ??
          numericFeatureFields
            .slice(0, MAX_PARALLEL_DIMENSIONS)
            .map((field) => field.name);

        if (checked) {
          if (
            selected.includes(fieldName) ||
            selected.length >= MAX_PARALLEL_DIMENSIONS
          ) {
            return selected;
          }

          return [...selected, fieldName];
        }

        return selected.filter((name) => name !== fieldName);
      });

      setCoordinatedSelectionState(null);

      setParallelConstraintState({
        scopeSignature: coordinatedSelectionScopeSignature,
        byField: {}
      });

      setParallelResetRevision((current) => current + 1);
    },
    [
      numericFeatureFields,
      coordinatedSelectionScopeSignature
    ]
  );

  const handleTemporalPlay = useCallback(() => {
    if (temporalFrames.length <= 1) return;

    setTemporalEnabled(true);
    setTemporalFrameState({
      signature: temporalFrameSignature,
      index: 0
    });
    setTemporalPlaybackState({
      signature: temporalFrameSignature,
      playing: true
    });
  }, [temporalFrames.length, temporalFrameSignature]);

  const handleTemporalPause = useCallback(() => {
    setTemporalPlaybackState({
      signature: temporalFrameSignature,
      playing: false
    });
  }, [temporalFrameSignature]);

  const handleTemporalRestart = useCallback(() => {
    setTemporalPlaybackState({
      signature: temporalFrameSignature,
      playing: false
    });

    setTemporalFrameState({
      signature: temporalFrameSignature,
      index: 0
    });
  }, [temporalFrameSignature]);

  const handleTemporalShowAll = useCallback(() => {
    setTemporalPlaybackState({
      signature: temporalFrameSignature,
      playing: false
    });

    setTemporalFrameState({
      signature: temporalFrameSignature,
      index: -1
    });
  }, [temporalFrameSignature]);

  const handleTemporalFrameChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      setTemporalPlaybackState({
        signature: temporalFrameSignature,
        playing: false
      });

      setTemporalFrameState({
        signature: temporalFrameSignature,
        index: Number(event.target.value)
      });
    },
    [temporalFrameSignature]
  );

  const handleTemporalEnabledChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const enabled = event.target.checked;

      setTemporalEnabled(enabled);

      setTemporalPlaybackState({
        signature: temporalFrameSignature,
        playing: false
      });

      if (enabled) {
        setTemporalFrameState({
          signature: temporalFrameSignature,
          index: -1
        });
      }
    },
    [temporalFrameSignature]
  );

  const handleAxisChange = useCallback(
    (axis: "x" | "y" | "z", value: string) => {
      setPlotError("");

      if (axis === "x") setRequestedX(value);
      if (axis === "y") setRequestedY(value);
      if (axis === "z") setRequestedZ(value);
    },
    []
  );

  const parallelUiRevision = useMemo(
    () =>
      JSON.stringify([
        experimentId,
        observationsRequestKey,
        activeAdditionalFilterField?.name ?? "__none__",
        additionalFilterMinimum,
        additionalFilterMaximum,
        additionalFilterCategories,
        parallelResetRevision
      ]),
    [
      experimentId,
      observationsRequestKey,
      activeAdditionalFilterField,
      additionalFilterMinimum,
      additionalFilterMaximum,
      additionalFilterCategories,
      parallelResetRevision
    ]
  );

  const scatterLayout = useMemo(
    () =>
      ({
        title: {
          text: temporalEnabled
            ? `Scatter 3D — evolução temporal por ${
                temporalGranularity === "hour" ? "hora" : "dia"
              }`
            : "Scatter 3D — observações reais do experimento",
          font: { color: "#E8F1F4", size: 15 }
        },
        autosize: true,
        height: PLOT_HEIGHT,
        margin: { l: 0, r: 20, t: 55, b: 0 },
        paper_bgcolor: BRAND_COLORS.primary,
        plot_bgcolor: BRAND_COLORS.primary,
        font: { color: "#D4E1E7" },
        showlegend: false,
        clickmode: "event",
        scene: {
          bgcolor: BRAND_COLORS.primary,
          dragmode: "orbit",
          xaxis: {
            title: {
              text: axisFields[0] ? fieldLabel(axisFields[0]) : "X"
            },
            gridcolor: "#294557",
            zerolinecolor: "#426276"
          },
          yaxis: {
            title: {
              text: axisFields[1] ? fieldLabel(axisFields[1]) : "Y"
            },
            gridcolor: "#294557",
            zerolinecolor: "#426276"
          },
          zaxis: {
            title: {
              text: axisFields[2] ? fieldLabel(axisFields[2]) : "Z"
            },
            gridcolor: "#294557",
            zerolinecolor: "#426276"
          }
        },
        uirevision: `${experimentId}-visual-analytics-3d`
      }) as NonNullable<PlotlyPlotProps["layout"]>,
    [axisFields, experimentId, temporalEnabled, temporalGranularity]
  );

  const parallelLayout = useMemo(
    () =>
      ({
        title: {
          text: "Coordenadas paralelas — variáveis quantitativas",
          font: { color: "#E8F1F4", size: 15 }
        },
        autosize: true,
        height: PLOT_HEIGHT,
        margin: { l: 75, r: 45, t: 55, b: 30 },
        paper_bgcolor: BRAND_COLORS.primary,
        plot_bgcolor: BRAND_COLORS.primary,
        font: { color: "#D4E1E7" },
        uirevision: `${experimentId}-visual-analytics-parallel-${parallelUiRevision}`
      }) as NonNullable<PlotlyPlotProps["layout"]>,
    [experimentId, parallelUiRevision]
  );

  const plotConfig = useMemo(
    () =>
      ({
        responsive: true,
        displaylogo: false,
        scrollZoom: true
      }) as PlotlyPlotProps["config"],
    []
  );

  const plotStyle = useMemo<CSSProperties>(
    () => ({ width: "100%", height: `${PLOT_HEIGHT}px` }),
    []
  );

  const handlePlotError = useCallback((error: Error) => {
    setPlotError(
      error.message || "Ocorreu um erro durante a renderização do gráfico."
    );
  }, []);

  const handleWebGlContextLost = useCallback(() => {
    setPlotError(
      "O contexto WebGL foi perdido. Recarregue a visualização ou reduza a quantidade de observações exibidas."
    );
  }, []);

  const pagination = observationsResponse?.pagination;
  const totalForSplit = pagination?.total ?? 0;

  const totalPages = useGlobalDailyObservations
    ? 1
    : Math.ceil(totalForSplit / PAGE_SIZE);

  const currentPage =
    totalForSplit > 0
      ? useGlobalDailyObservations
        ? 1
        : Math.floor(offset / PAGE_SIZE) + 1
      : 0;

  const startRecord =
    observations.length > 0 ? observationsOffset + 1 : 0;

  const endRecord = observationsOffset + observations.length;

  const scatterExcluded = Math.max(
    0,
    filteredObservations.length - allScatterPoints.length
  );

  const temporalPendingCount =
    temporalEnabled && activeTemporalFrame
      ? allScatterPoints.filter(
          (point) =>
            point.timeKey !== null &&
            point.timeKey > activeTemporalFrame
        ).length
      : 0;

  const temporalInvalidPointCount = temporalEnabled
    ? allScatterPoints.filter((point) => point.timeKey === null).length
    : 0;

  const parallelExcluded = Math.max(
    0,
    filteredObservations.length - parallelRows.length
  );

  const canRenderScatter =
    axisFields.every((field) => field !== null) &&
    scatterPoints.length > 0;

  const canRenderParallel =
    parallelFields.length >= 2 &&
    parallelRows.length > 0;

  const activeTemporalFrameLabel =
    activeTemporalFrame
      ? formatTemporalFrameLabel(
          activeTemporalFrame,
          temporalGranularity
        )
      : "Sem timestamp disponível";

  const firstTemporalFrameLabel =
    firstTemporalFrame
      ? formatTemporalFrameLabel(
          firstTemporalFrame,
          temporalGranularity
        )
      : "—";

  const lastTemporalFrameLabel =
    lastTemporalFrame
      ? formatTemporalFrameLabel(
          lastTemporalFrame,
          temporalGranularity
        )
      : "—";

  const scaleSourceLabel = useGlobalDailyObservations
    ? "conjunto carregado"
    : "página atual";

  const selectedObservationCount =
    activeCoordinatedSelection?.observationIds.length ?? 0;

  const selectedScatterVisibleCount = scatterPoints.filter(
    (point) =>
      coordinatedSelectionIds.has(point.observation.observation_id)
  ).length;

  const selectedParallelVisibleCount = parallelRows.filter(
    (observation) =>
      coordinatedSelectionIds.has(observation.observation_id)
  ).length;

  const hasParallelConstraints =
    Object.keys(parallelConstraints).length > 0;

  const canClearCoordinatedSelection =
    activeCoordinatedSelection !== null ||
    hasParallelConstraints;

  const coordinatedSelectionSourceLabel =
    activeCoordinatedSelection?.source === "scatter3d"
      ? "Seleção iniciada no Scatter 3D"
      : activeCoordinatedSelection?.source === "parallel"
        ? "Seleção iniciada nas Coordenadas Paralelas"
        : "Nenhuma seleção ativa";

  const temporalPlayingLabel = temporalPlaying
    ? "Reprodução em andamento..."
    : "Intervalo entre quadros: 900 ms";

  const declaredEvaluationSplit =
    getDeclaredEvaluationSplit(report);

  const temporalField =
    report && temporalFieldName
      ? report.fields.find((field) => field.name === temporalFieldName) ?? null
      : null;

  const datasetFingerprint =
    report?.dataset.fingerprint ?? "";

  const reportSha256 =
    report?.artifact.report_sha256 ?? "";

  return (
    <section className="space-y-5 rounded-xl border border-[#1B3445] bg-[#0B1118] p-5 md:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-[#35D6C3]">
            ML Visual Analytics · 13.5.5.6
          </p>
          <h2 className="mt-2 text-lg font-semibold text-white">
            Exploração multidimensional
          </h2>
          <p className="mt-2 max-w-3xl text-xs leading-6 text-zinc-500">
            Visualizações construídas a partir dos campos e das observações
            persistidos no relatório do experimento. Features de entrada,
            resultados de avaliação e variáveis de diagnóstico permanecem
            identificados por seus papéis originais.
          </p>
        </div>

        <span className="rounded-full border border-[#1B3445] bg-[#142B39] px-3 py-1.5 font-mono text-[10px] text-[#C2D2D9]">
          {experimentId}
        </span>
      </div>

      {reportLoading && (
        <div className="flex min-h-28 items-center gap-3 rounded-lg bg-[#142B39] p-4">
          <span className="h-4 w-4 animate-spin rounded-full border-2 border-[#35D6C3]/25 border-t-[#35D6C3]" />
          <div>
            <p className="text-xs font-medium text-zinc-300">
              Validando relatório do experimento...
            </p>
            <p className="mt-1 text-[10px] leading-5 text-zinc-500">
              Conferindo histórico, identidade do artefato e fingerprint do dataset.
            </p>
          </div>
        </div>
      )}

      {reportError && (
        <div className="rounded-lg border border-amber-500/20 bg-amber-500/[0.05] p-4">
          <p className="text-xs font-medium text-amber-300">
            Relatório visual indisponível ou incompatível
          </p>
          <p className="mt-2 text-xs leading-5 text-zinc-400">
            {reportError}
          </p>
          <p className="mt-2 text-[10px] leading-5 text-zinc-600">
            Nenhuma observação será exibida sem a validação da identidade
            do experimento e da proveniência do artefato.
          </p>
        </div>
      )}

      {report && (
        <>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Metric
              label="Observações no relatório"
              value={report.observation_count.toLocaleString("pt-BR")}
              detail="Total persistido antes dos filtros de divisão."
            />

            <Metric
              label="Features registradas"
              value={featureFields.length.toLocaleString("pt-BR")}
              detail="Variáveis identificadas como entradas do experimento."
            />

            <Metric
              label="Variáveis quantitativas elegíveis"
              value={numericFeatureFields.length.toLocaleString("pt-BR")}
              detail="Inclui campos de entrada e resultados de avaliação permitidos."
            />

            <Metric
              label="Observações carregadas"
              value={observations.length.toLocaleString("pt-BR")}
              detail={
                observationsLoading
                  ? "Atualizando a consulta."
                  : useGlobalDailyObservations
                    ? "Consulta global para a linha do tempo diária."
                    : `Página de até ${PAGE_SIZE} registros.`
              }
            />
          </div>

          <div className="space-y-3 rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-xs font-semibold text-zinc-200">
                Identidade e proveniência do relatório
              </p>

              <span className="rounded-full border border-[#29495A] bg-[#102531] px-3 py-1 text-[10px] text-[#35D6C3]">
                Artefato validado
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div>
                <p className="text-[10px] text-zinc-500">Dataset</p>
                <p className="mt-1 text-xs text-[#D4E1E7]">
                  {report.dataset.name}
                </p>
              </div>

              <div>
                <p className="text-[10px] text-zinc-500">Versão do dataset</p>
                <p className="mt-1 text-xs text-[#D4E1E7]">
                  {report.dataset.version ?? "Não informada"}
                </p>
              </div>

              <div>
                <p className="text-[10px] text-zinc-500">Divisão declarada</p>
                <p className="mt-1 text-xs text-[#D4E1E7]">
                  {declaredEvaluationSplit
                    ? SPLIT_OPTIONS.find(
                        (option) =>
                          option.value === declaredEvaluationSplit
                      )?.label ?? declaredEvaluationSplit
                    : "Não especificada"}
                </p>
              </div>

              <div>
                <p className="text-[10px] text-zinc-500">Criado em</p>
                <p className="mt-1 text-xs text-[#D4E1E7]">
                  {report.created_at}
                </p>
              </div>
            </div>

            <div className="border-t border-[#29495A] pt-3">
              <p className="text-[10px] text-zinc-500">
                Fingerprint SHA-256 do dataset
              </p>
              <code
                className="mt-1 block break-all text-[10px] leading-5 text-[#35D6C3]"
                title={datasetFingerprint}
              >
                {datasetFingerprint}
              </code>
            </div>

            <div>
              <p className="text-[10px] text-zinc-500">
                SHA-256 do relatório persistido
              </p>
              <code
                className="mt-1 block break-all text-[10px] leading-5 text-zinc-400"
                title={reportSha256}
              >
                {reportSha256}
              </code>
            </div>

            <p className="text-[10px] leading-5 text-zinc-600">
              O identificador do relatório, a versão e o fingerprint foram
              comparados com o histórico persistido do experimento antes
              da liberação das observações.
            </p>
          </div>

          {report.observation_count === 0 && (
            <div className="rounded-lg border border-amber-500/20 bg-amber-500/[0.05] p-4">
              <p className="text-xs font-medium text-amber-300">
                Relatório sem observações individuais
              </p>
              <p className="mt-2 text-[10px] leading-5 text-zinc-400">
                O artefato foi validado, mas não contém observações para
                construir as visualizações.
              </p>
            </div>
          )}

          <div className="flex flex-wrap items-end justify-between gap-3 rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
            <div className="min-w-48">
              <label
                htmlFor="ml-visual-split"
                className="mb-2 block text-[11px] font-medium text-[#D4E1E7]"
              >
                Divisão de avaliação
              </label>

              <select
                id="ml-visual-split"
                value={split}
                onChange={(event: ChangeEvent<HTMLSelectElement>) => {
                  setOffset(0);
                  setSplit(event.target.value as SplitFilter);
                  setCoordinatedSelectionState(null);
                  setParallelConstraintState(null);
                  setParallelResetRevision((current) => current + 1);
                }}
                className="w-full rounded-lg border border-[#29495A] bg-[#102531] px-3 py-2.5 text-xs text-zinc-200 outline-none focus:border-[#35D6C3]"
              >
                {availableSplitOptions.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>

              <p className="mt-2 text-[10px] leading-5 text-zinc-600">
                As opções respeitam a divisão declarada nos metadados
                do relatório. Quando há uma única divisão, as demais
                não são oferecidas.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <p className="mr-2 text-[10px] text-zinc-500">
                Total no filtro: {totalForSplit.toLocaleString("pt-BR")} observações
              </p>

              <button
                type="button"
                onClick={() =>
                  setOffset((current) => Math.max(0, current - PAGE_SIZE))
                }
                disabled={
                  observationsLoading ||
                  useGlobalDailyObservations ||
                  offset === 0
                }
                className="rounded-lg border border-[#29495A] px-3 py-2 text-[11px] text-[#D4E1E7] transition hover:bg-[#1B3445] disabled:cursor-not-allowed disabled:opacity-30"
              >
                ← Anterior
              </button>

              <button
                type="button"
                onClick={() => setOffset((current) => current + PAGE_SIZE)}
                disabled={
                  observationsLoading ||
                  useGlobalDailyObservations ||
                  !pagination?.has_more
                }
                className="rounded-lg border border-[#29495A] px-3 py-2 text-[11px] text-[#D4E1E7] transition hover:bg-[#1B3445] disabled:cursor-not-allowed disabled:opacity-30"
              >
                Próxima →
              </button>
            </div>

            <p className="w-full text-[10px] text-zinc-600">
              {observationsLoading
                ? "Carregando e validando observações..."
                : observationsError
                  ? "A consulta não pôde ser validada."
                  : totalForSplit === 0
                    ? "Nenhuma observação encontrada para este filtro."
                    : useGlobalDailyObservations
                      ? pagination?.has_more
                        ? `Conjunto parcial · exibindo ${startRecord.toLocaleString("pt-BR")}–${endRecord.toLocaleString("pt-BR")} de ${totalForSplit.toLocaleString("pt-BR")} observações`
                        : `Conjunto completo · exibindo ${startRecord.toLocaleString("pt-BR")}–${endRecord.toLocaleString("pt-BR")} de ${totalForSplit.toLocaleString("pt-BR")} observações`
                      : `Página ${currentPage} de ${totalPages} · exibindo ${startRecord.toLocaleString("pt-BR")}–${endRecord.toLocaleString("pt-BR")} de ${totalForSplit.toLocaleString("pt-BR")} observações`}
            </p>
          </div>

          {useGlobalDailyObservations && pagination?.has_more && (
            <div className="rounded-lg border border-amber-500/20 bg-amber-500/[0.05] p-3">
              <p className="text-xs font-medium text-amber-300">
                Linha do tempo parcialmente carregada
              </p>
              <p className="mt-2 text-[10px] leading-5 text-zinc-400">
                O conjunto possui mais de {TEMPORAL_DATASET_LIMIT.toLocaleString("pt-BR")} registros.
                A API retornou somente o primeiro bloco disponível; portanto,
                os quadros diários ainda não representam o conjunto completo.
              </p>
            </div>
          )}

          {observationsError && (
            <div className="rounded-lg border border-red-500/20 bg-red-500/[0.05] p-4">
              <p className="text-xs font-medium text-red-300">
                Observações indisponíveis ou incompatíveis
              </p>
              <p className="mt-2 text-[10px] leading-5 text-zinc-400">
                {observationsError}
              </p>
              <p className="mt-2 text-[10px] leading-5 text-zinc-600">
                Os dados dessa resposta não foram utilizados nas visualizações.
              </p>
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
            <div>
              <p className="text-xs font-medium text-zinc-200">
                Disponibilidade temporal das features
              </p>
              <p className="mt-1 text-[10px] leading-5 text-zinc-500">
                Por padrão, as features de entrada precisam estar classificadas
                como operacionais e possuir momento de disponibilidade registrado.
                Campos de avaliação são identificados separadamente.
              </p>
            </div>

            <label className="flex max-w-xl items-center gap-2 text-[11px] text-zinc-300">
              <input
                type="checkbox"
                checked={includeNonOperational}
                onChange={(event: ChangeEvent<HTMLInputElement>) =>
                  setIncludeNonOperational(event.target.checked)
                }
                className="accent-[#35D6C3]"
              />
              Incluir features não operacionais e metadados adicionais
            </label>

            {includeNonOperational && (
              <p className="w-full text-[10px] leading-5 text-amber-300">
                Atenção: a opção amplia a exploração com features condicionais,
                retrospectivas e metadados adicionais. A presença desses campos
                nos gráficos não significa que estavam disponíveis no momento
                da previsão ou que sejam adequados para uso operacional.
              </p>
            )}
          </div>

          {/* 9D — filtro adicional compartilhado entre as visualizações. */}
          <div className="space-y-4 rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-xs font-semibold text-[#35D6C3]">
                  Dimensão adicional · 9D
                </p>
                <p className="mt-1 max-w-3xl text-[10px] leading-5 text-zinc-500">
                  Selecione uma variável independente dos eixos e canais visuais.
                  O filtro será aplicado simultaneamente ao Scatter 3D,
                  à sequência temporal e às Coordenadas Paralelas.
                </p>
              </div>

              <span className="rounded-full border border-[#29495A] bg-[#102531] px-3 py-1.5 text-[10px] text-[#C2D2D9]">
                {activeAdditionalFilterField
                  ? `Ativo · ${activeAdditionalFilterField.name}`
                  : "Sem filtro adicional"}
              </span>
            </div>

            <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
              <FieldSelect
                id="ml-visual-additional-filter"
                label="Variável adicional · independente"
                value={activeAdditionalFilterField?.name ?? "__none__"}
                fields={additionalFilterFields}
                emptyLabel="Sem filtro adicional"
                onChange={handleAdditionalFilterFieldChange}
                disabled={additionalFilterFields.length === 0}
              />

              {activeAdditionalFilterField?.value_type === "numeric" &&
                additionalFilterNumericRange && (
                  <>
                    <div>
                      <label
                        htmlFor="ml-visual-additional-minimum"
                        className="mb-2 block text-[11px] font-medium text-[#D4E1E7]"
                      >
                        Valor mínimo
                      </label>

                      <input
                        id="ml-visual-additional-minimum"
                        type="number"
                        step="any"
                        min={additionalFilterNumericRange[0]}
                        max={additionalFilterNumericRange[1]}
                        value={
                          additionalFilterMinimum ??
                          additionalFilterNumericRange[0]
                        }
                        onChange={handleAdditionalFilterMinimumChange}
                        className="w-full rounded-lg border border-[#29495A] bg-[#102531] px-3 py-2.5 text-xs text-[#E5EFF2] outline-none transition focus:border-[#35D6C3]"
                      />
                    </div>

                    <div>
                      <label
                        htmlFor="ml-visual-additional-maximum"
                        className="mb-2 block text-[11px] font-medium text-[#D4E1E7]"
                      >
                        Valor máximo
                      </label>

                      <input
                        id="ml-visual-additional-maximum"
                        type="number"
                        step="any"
                        min={additionalFilterNumericRange[0]}
                        max={additionalFilterNumericRange[1]}
                        value={
                          additionalFilterMaximum ??
                          additionalFilterNumericRange[1]
                        }
                        onChange={handleAdditionalFilterMaximumChange}
                        className="w-full rounded-lg border border-[#29495A] bg-[#102531] px-3 py-2.5 text-xs text-[#E5EFF2] outline-none transition focus:border-[#35D6C3]"
                      />
                    </div>
                  </>
                )}
            </div>

            {activeAdditionalFilterField?.value_type === "numeric" &&
              additionalFilterNumericRange && (
                <div className="rounded-lg border border-[#29495A] bg-[#102531] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-[10px] font-medium text-[#D4E1E7]">
                      Intervalo disponível de {activeAdditionalFilterField.name}
                    </p>

                    <span className="text-[10px] tabular-nums text-zinc-500">
                      {displayValue(additionalFilterNumericRange[0])}
                      {" – "}
                      {displayValue(additionalFilterNumericRange[1])}
                    </span>
                  </div>

                  {additionalFilterRangeInvalid && (
                    <p className="mt-2 text-[10px] text-amber-300">
                      O valor mínimo não pode ser maior que o valor máximo.
                      Nenhuma observação será exibida até corrigir o intervalo.
                    </p>
                  )}

                  <p className="mt-2 text-[10px] leading-5 text-zinc-600">
                    O intervalo completo é selecionado inicialmente.
                    Ajuste os limites para restringir as observações exibidas.
                    Valores ausentes ou não numéricos não participam do filtro.
                  </p>
                </div>
              )}

            {activeAdditionalFilterField &&
              activeAdditionalFilterField.value_type !== "numeric" && (
                <div className="space-y-3 rounded-lg border border-[#29495A] bg-[#102531] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="text-[10px] font-medium text-[#D4E1E7]">
                        Seleção múltipla · {activeAdditionalFilterField.name}
                      </p>

                      <p className="mt-1 text-[10px] text-zinc-500">
                        {selectedCategoryCount.toLocaleString("pt-BR")} de{" "}
                        {additionalFilterCategoryOptions.length.toLocaleString("pt-BR")} categorias selecionadas.
                      </p>
                    </div>

                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={() => setAdditionalFilterCategories(null)}
                        className="rounded-md border border-[#29495A] px-2.5 py-1.5 text-[10px] text-[#D4E1E7] transition hover:bg-[#1B3445]"
                      >
                        Selecionar todas
                      </button>

                      <button
                        type="button"
                        onClick={() => setAdditionalFilterCategories([])}
                        className="rounded-md border border-[#29495A] px-2.5 py-1.5 text-[10px] text-[#D4E1E7] transition hover:bg-[#1B3445]"
                      >
                        Limpar seleção
                      </button>
                    </div>
                  </div>

                  <input
                    type="search"
                    value={additionalFilterCategorySearch}
                    onChange={(event: ChangeEvent<HTMLInputElement>) =>
                      setAdditionalFilterCategorySearch(event.target.value)
                    }
                    placeholder="Pesquisar categorias..."
                    className="w-full rounded-lg border border-[#29495A] bg-[#0B1118] px-3 py-2.5 text-xs text-[#E5EFF2] outline-none transition placeholder:text-zinc-600 focus:border-[#35D6C3]"
                  />

                  {additionalFilterCategoryOptions.length === 0 ? (
                    <p className="text-[10px] text-zinc-500">
                      Nenhuma categoria encontrada nas observações carregadas.
                    </p>
                  ) : visibleAdditionalFilterCategories.total === 0 ? (
                    <p className="text-[10px] text-zinc-500">
                      Nenhuma categoria corresponde à pesquisa.
                    </p>
                  ) : (
                    <div className="grid max-h-56 grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-3">
                      {visibleAdditionalFilterCategories.items.map((option) => (
                        <label
                          key={option.key}
                          className="flex min-w-0 items-center gap-2 rounded-md border border-[#29495A] bg-[#142B39] px-3 py-2 text-[10px] text-[#D4E1E7]"
                        >
                          <input
                            type="checkbox"
                            checked={
                              additionalFilterCategories === null ||
                              additionalFilterCategories.includes(option.key)
                            }
                            onChange={(event: ChangeEvent<HTMLInputElement>) =>
                              handleAdditionalFilterCategoryToggle(
                                option.key,
                                event.target.checked
                              )
                            }
                            className="accent-[#35D6C3]"
                          />

                          <span className="min-w-0 truncate" title={option.label}>
                            {option.label}
                          </span>
                        </label>
                      ))}
                    </div>
                  )}

                  {visibleAdditionalFilterCategories.total >
                    MAX_FILTER_CATEGORY_OPTIONS_RENDERED && (
                    <p className="text-[10px] leading-5 text-zinc-500">
                      Exibindo as primeiras{" "}
                      {MAX_FILTER_CATEGORY_OPTIONS_RENDERED} correspondências.
                      Refine a pesquisa para localizar outras categorias.
                    </p>
                  )}

                  <p className="text-[10px] leading-5 text-zinc-600">
                    Os valores originais são preservados. Categorias não
                    selecionadas deixam de participar das duas visualizações.
                  </p>
                </div>
              )}

            {activeAdditionalFilterField &&
              activeAdditionalFilterField.value_type === "numeric" &&
              !additionalFilterNumericRange && (
                <p className="text-[10px] text-amber-300">
                  Não existem valores quantitativos válidos para essa variável
                  nas observações carregadas.
                </p>
              )}

            {activeAdditionalFilterField &&
              !["numeric", "categorical", "boolean"].includes(
                activeAdditionalFilterField.value_type
              ) && (
                <p className="text-[10px] text-amber-300">
                  O tipo dessa variável não possui um controle de filtro compatível.
                </p>
              )}

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#29495A] pt-3">
              <p className="text-[10px] text-zinc-500">
                {activeAdditionalFilterField
                  ? `Filtro aplicado: ${activeAdditionalFilterField.name}`
                  : "Nenhum filtro adicional aplicado."}
              </p>

              <div className="flex flex-wrap items-center gap-3 text-[10px] tabular-nums">
                <span className="text-[#35D6C3]">
                  {filteredObservations.length.toLocaleString("pt-BR")} mantidas
                </span>

                <span className="text-zinc-500">
                  {additionalFilterExcludedCount.toLocaleString("pt-BR")} removidas
                </span>

                <span className="text-zinc-500">
                  de {observations.length.toLocaleString("pt-BR")} carregadas
                </span>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 border-b border-[#1B3445] pb-4">
            <button
              type="button"
              onClick={() => {
                setMode("scatter3d");
                setPlotError("");
              }}
              className={`rounded-lg px-3 py-2 text-xs font-medium transition ${
                mode === "scatter3d"
                  ? "bg-[#35D6C3] text-[#0B1118]"
                  : "border border-[#1B3445] bg-[#142B39] text-[#B7C8D0] hover:bg-[#1B3445]"
              }`}
            >
              Scatter 3D
            </button>

            <button
              type="button"
              onClick={() => {
                setMode("parallel");
                setPlotError("");
              }}
              className={`rounded-lg px-3 py-2 text-xs font-medium transition ${
                mode === "parallel"
                  ? "bg-[#35D6C3] text-[#0B1118]"
                  : "border border-[#1B3445] bg-[#142B39] text-[#B7C8D0] hover:bg-[#1B3445]"
              }`}
            >
              Coordenadas paralelas
            </button>
          </div>

          {/* 13.5.5.5 — painel permanente de seleção coordenada. */}
          <div className="space-y-3 rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-xs font-semibold text-[#35D6C3]">
                  Seleção coordenada · 13.5.5.5
                </p>

                <p className="mt-1 max-w-3xl text-[10px] leading-5 text-zinc-500">
                  Selecione observações em uma visualização para destacá-las
                  na outra. A correspondência utiliza o observation_id original.
                </p>
              </div>

              <button
                type="button"
                onClick={handleClearCoordinatedSelection}
                disabled={!canClearCoordinatedSelection}
                className="rounded-lg border border-[#29495A] px-3 py-2 text-[10px] text-[#D4E1E7] transition hover:bg-[#1B3445] disabled:cursor-not-allowed disabled:opacity-30"
              >
                Limpar seleção
              </button>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <Metric
                label="Observações selecionadas"
                value={selectedObservationCount.toLocaleString("pt-BR")}
                detail={coordinatedSelectionSourceLabel}
              />

              <Metric
                label="Visíveis no Scatter 3D"
                value={selectedScatterVisibleCount.toLocaleString("pt-BR")}
                detail="IDs selecionados presentes no quadro temporal atual."
              />

              <Metric
                label="Visíveis nas Coordenadas Paralelas"
                value={selectedParallelVisibleCount.toLocaleString("pt-BR")}
                detail="IDs selecionados presentes nas linhas completas."
              />
            </div>

            {activeCoordinatedSelection?.source === "scatter3d" && (
              <p className="rounded-md border border-[#29495A] bg-[#102531] p-3 text-[10px] leading-5 text-zinc-300">
                Seleção iniciada no Scatter 3D. Clique em outros pontos
                para adicioná-los; clique novamente em um ponto selecionado
                para removê-lo.
              </p>
            )}

            {activeCoordinatedSelection?.source === "parallel" && (
              <p className="rounded-md border border-[#29495A] bg-[#102531] p-3 text-[10px] leading-5 text-zinc-300">
                Seleção iniciada nas Coordenadas Paralelas. As faixas
                selecionadas em um mesmo eixo são combinadas por união;
                as condições de eixos diferentes são combinadas por interseção.
              </p>
            )}

            {!activeCoordinatedSelection && (
              <p className="rounded-md border border-[#29495A] bg-[#102531] p-3 text-[10px] leading-5 text-zinc-500">
                Nenhuma seleção ativa. No Scatter 3D, clique nos pontos.
                Nas Coordenadas Paralelas, arraste sobre um eixo para definir
                um intervalo.
              </p>
            )}

            <p className="text-[10px] leading-5 text-zinc-600">
              A seleção é independente do filtro 9D. Limpar a seleção não
              altera os filtros, as observações carregadas ou os dados persistidos.
              Na cena 3D, o arrasto continua reservado à rotação da visualização.
            </p>
          </div>

          {mode === "scatter3d" && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
                <FieldSelect
                  id="ml-visual-axis-x"
                  label="Eixo X · quantitativo"
                  value={xFieldName}
                  fields={numericFeatureFields}
                  disabledNames={[yFieldName, zFieldName]}
                  disabled={numericFeatureFields.length === 0}
                  onChange={(value) => handleAxisChange("x", value)}
                />

                <FieldSelect
                  id="ml-visual-axis-y"
                  label="Eixo Y · quantitativo"
                  value={yFieldName}
                  fields={numericFeatureFields}
                  disabledNames={[xFieldName, zFieldName]}
                  disabled={numericFeatureFields.length === 0}
                  onChange={(value) => handleAxisChange("y", value)}
                />

                <FieldSelect
                  id="ml-visual-axis-z"
                  label="Eixo Z · quantitativo"
                  value={zFieldName}
                  fields={numericFeatureFields}
                  disabledNames={[xFieldName, yFieldName]}
                  disabled={numericFeatureFields.length === 0}
                  onChange={(value) => handleAxisChange("z", value)}
                />

                <FieldSelect
                  id="ml-visual-color"
                  label="Cor · variável independente"
                  value={activeColorField?.name ?? "__none__"}
                  fields={colorFields}
                  emptyLabel="Sem codificação por cor"
                  onChange={setColorSelection}
                />

                <FieldSelect
                  id="ml-visual-size"
                  label="Tamanho · variável numérica"
                  value={activeSizeField?.name ?? "__none__"}
                  fields={sizeFields}
                  emptyLabel="Tamanho uniforme"
                  onChange={setSizeSelection}
                />

                <FieldSelect
                  id="ml-visual-shape"
                  label="Formato · variável categórica"
                  value={activeShapeField?.name ?? "__none__"}
                  fields={shapeFields}
                  emptyLabel="Formato uniforme"
                  onChange={setShapeSelection}
                />

                <FieldSelect
                  id="ml-visual-opacity"
                  label="Opacidade · variável numérica"
                  value={activeOpacityField?.name ?? "__none__"}
                  fields={opacityFields}
                  emptyLabel="Opacidade uniforme"
                  onChange={setOpacitySelection}
                />
              </div>

              {activeShapeField && shapeLegend.length > 0 && (
                <div className="rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
                  <p className="text-xs font-medium text-zinc-200">
                    Legenda de formato · {activeShapeField.name}
                  </p>

                  <p className="mt-1 text-[10px] leading-5 text-zinc-500">
                    Cada categoria recebe um símbolo determinístico.
                    Bicicleta, carro e motocicleta possuem símbolos
                    específicos para facilitar a identificação.
                    O valor original permanece disponível no tooltip.
                    A legenda considera todos os pontos após o filtro 9D.
                  </p>

                  <div className="mt-3 flex flex-wrap gap-2">
                    {shapeLegend.slice(0, 12).map((item) => (
                      <span
                        key={`${item.label}-${item.symbol}`}
                        className="inline-flex items-center gap-2 rounded-md border border-[#29495A] bg-[#102531] px-2.5 py-1.5 text-[10px] text-[#D4E1E7]"
                        title={`${item.label}: ${SHAPE_LABELS[item.symbol]}`}
                      >
                        <span
                          className="text-lg font-bold leading-none text-[#35D6C3]"
                          aria-hidden="true"
                        >
                          {SHAPE_GLYPHS[item.symbol]}
                        </span>

                        <span>{item.label}</span>

                        <span className="text-zinc-600">
                          {SHAPE_LABELS[item.symbol]}
                        </span>
                      </span>
                    ))}
                  </div>

                  {shapeLegend.length > 12 && (
                    <p className="mt-2 text-[10px] text-zinc-500">
                      Mais {shapeLegend.length - 12} categorias estão presentes
                      no conjunto filtrado. Seus valores continuam disponíveis
                      nos tooltips.
                    </p>
                  )}

                  <p className="mt-2 text-[10px] leading-5 text-zinc-600">
                    O Scatter 3D utiliza cinco símbolos. Categorias adicionais
                    podem compartilhar um símbolo; sua identidade textual
                    continua preservada.
                  </p>
                </div>
              )}

              {activeOpacityField && opacityRange && (
                <div className="rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="text-xs font-medium text-zinc-200">
                        Legenda de opacidade · {activeOpacityField.name}
                      </p>

                      <p className="mt-1 text-[10px] leading-5 text-zinc-500">
                        Valores menores representam pontos mais transparentes.
                        Valores maiores representam pontos mais opacos.
                        A associação entre valor e faixa permanece fixa durante
                        toda a animação temporal.
                      </p>
                    </div>

                    <span className="text-[10px] text-zinc-500">
                      Intervalo da {scaleSourceLabel}:{" "}
                      {displayValue(opacityRange[0])}
                      {" – "}
                      {displayValue(opacityRange[1])}
                    </span>
                  </div>

                  <div className="mt-4 grid grid-cols-5 gap-2">
                    {OPACITY_LEVELS.map((opacity, index) => (
                      <div
                        key={opacity}
                        className="flex flex-col items-center gap-1 rounded-md border border-[#29495A] bg-[#102531] px-2 py-3"
                      >
                        <span
                          className="text-2xl text-[#35D6C3]"
                          style={{ opacity }}
                          aria-hidden="true"
                        >
                          ●
                        </span>

                        <span className="text-[10px] text-[#D4E1E7]">
                          Faixa {index + 1}
                        </span>

                        <span className="text-[9px] tabular-nums text-zinc-500">
                          {Math.round(opacity * 100)}%
                        </span>
                      </div>
                    ))}
                  </div>

                  <p className="mt-3 text-[10px] leading-5 text-zinc-600">
                    A escala é calculada sobre os registros válidos da{" "}
                    {scaleSourceLabel}. Os pontos de cada quadro usam esse
                    mesmo intervalo, evitando que uma observação mude de
                    faixa apenas porque a animação avançou.
                  </p>
                </div>
              )}

              <div className="rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <p className="text-xs font-medium text-zinc-200">
                      Dimensão temporal · 8D
                    </p>

                    <p className="mt-1 max-w-3xl text-[10px] leading-5 text-zinc-500">
                      A evolução temporal utiliza o campo declarado pelo
                      relatório:{" "}
                      <code className="mx-1 text-[#35D6C3]">
                        {temporalFieldName ?? "timestamp"}
                      </code>
                      . Os valores originais são preservados sem atribuição
                      artificial de fuso horário.
                    </p>

                    {temporalField && (
                      <p className="mt-2 text-[10px] leading-5 text-zinc-600">
                        Origem: {temporalField.source}.{" "}
                        {temporalField.description}
                      </p>
                    )}
                  </div>

                  <label className="flex items-center gap-2 text-[11px] text-zinc-300">
                    <input
                      type="checkbox"
                      checked={temporalEnabled}
                      onChange={handleTemporalEnabledChange}
                      className="accent-[#35D6C3]"
                    />
                    Ativar dimensão temporal
                  </label>
                </div>

                <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  <div>
                    <label
                      htmlFor="ml-visual-temporal-granularity"
                      className="mb-2 block text-[11px] font-medium text-[#D4E1E7]"
                    >
                      Granularidade dos quadros
                    </label>

                    <select
                      id="ml-visual-temporal-granularity"
                      value={temporalGranularity}
                      onChange={(event: ChangeEvent<HTMLSelectElement>) =>
                        setTemporalGranularity(
                          event.target.value as TemporalGranularity
                        )
                      }
                      className="w-full rounded-lg border border-[#29495A] bg-[#102531] px-3 py-2.5 text-xs text-[#E5EFF2] outline-none transition focus:border-[#35D6C3]"
                    >
                      <option value="hour">Por hora</option>
                      <option value="day">Por dia</option>
                    </select>
                  </div>

                  <div className="rounded-lg border border-[#29495A] bg-[#102531] p-3">
                    <p className="text-[10px] text-zinc-500">
                      {useGlobalDailyObservations
                        ? "Quadros disponíveis no conjunto carregado"
                        : "Quadros disponíveis nesta página"}
                    </p>

                    <p className="mt-1 text-lg font-semibold text-[#E8F1F4]">
                      {temporalFrames.length.toLocaleString("pt-BR")}
                    </p>

                    <p className="mt-1 text-[10px] text-zinc-600">
                      {validTemporalTimestampCount.toLocaleString("pt-BR")} de{" "}
                      {filteredObservations.length.toLocaleString("pt-BR")} observações
                      filtradas possuem timestamp válido.
                    </p>
                  </div>

                  <div className="rounded-lg border border-[#29495A] bg-[#102531] p-3">
                    <p className="text-[10px] text-zinc-500">
                      Quadro selecionado
                    </p>

                    <p className="mt-1 text-sm font-semibold text-[#35D6C3]">
                      {temporalEnabled
                        ? activeTemporalFrameLabel
                        : "Todos os registros"}
                    </p>

                    <p className="mt-1 text-[10px] text-zinc-600">
                      {temporalEnabled
                        ? `${scatterPoints.length.toLocaleString("pt-BR")} pontos exibidos`
                        : `${allScatterPoints.length.toLocaleString("pt-BR")} pontos válidos`}
                    </p>
                  </div>
                </div>

                <div className="mt-4 rounded-lg border border-[#29495A] bg-[#102531] p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label
                      htmlFor="ml-visual-temporal-frame"
                      className="text-[11px] font-medium text-[#D4E1E7]"
                    >
                      Navegação temporal
                    </label>

                    <span className="font-mono text-[10px] text-[#35D6C3]">
                      {temporalFrames.length > 0
                        ? `${effectiveTemporalFrameIndex + 1} / ${temporalFrames.length}`
                        : "0 / 0"}
                    </span>
                  </div>

                  <input
                    id="ml-visual-temporal-frame"
                    type="range"
                    min={0}
                    max={Math.max(0, temporalFrames.length - 1)}
                    step={1}
                    value={effectiveTemporalFrameIndex}
                    onChange={handleTemporalFrameChange}
                    disabled={!temporalEnabled || temporalFrames.length <= 1}
                    className="mt-3 w-full cursor-pointer accent-[#35D6C3] disabled:cursor-not-allowed disabled:opacity-40"
                  />

                  <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[10px] text-zinc-500">
                    <span>Início: {firstTemporalFrameLabel}</span>
                    <span>Atual: {activeTemporalFrameLabel}</span>
                    <span>Fim: {lastTemporalFrameLabel}</span>
                  </div>
                </div>

                <div className="mt-3 flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={handleTemporalRestart}
                    disabled={!temporalEnabled || temporalFrames.length === 0}
                    className="rounded-lg border border-[#29495A] px-3 py-2 text-[11px] text-[#D4E1E7] transition hover:bg-[#1B3445] disabled:cursor-not-allowed disabled:opacity-30"
                  >
                    Reiniciar
                  </button>

                  <button
                    type="button"
                    onClick={handleTemporalPlay}
                    disabled={temporalFrames.length <= 1}
                    className="rounded-lg bg-[#35D6C3] px-3 py-2 text-[11px] font-semibold text-[#0B1118] transition hover:bg-[#64E5D5] disabled:cursor-not-allowed disabled:opacity-30"
                  >
                    Reproduzir
                  </button>

                  <button
                    type="button"
                    onClick={handleTemporalPause}
                    disabled={!temporalPlaying}
                    className="rounded-lg border border-[#29495A] px-3 py-2 text-[11px] text-[#D4E1E7] transition hover:bg-[#1B3445] disabled:cursor-not-allowed disabled:opacity-30"
                  >
                    Pausar
                  </button>

                  <button
                    type="button"
                    onClick={handleTemporalShowAll}
                    disabled={!temporalEnabled}
                    className="rounded-lg border border-[#29495A] px-3 py-2 text-[11px] text-[#D4E1E7] transition hover:bg-[#1B3445] disabled:cursor-not-allowed disabled:opacity-30"
                  >
                    Mostrar todos
                  </button>

                  <span className="ml-auto text-[10px] text-zinc-500">
                    {temporalPlayingLabel}
                  </span>
                </div>

                {temporalFrames.length === 0 && (
                  <p className="mt-3 rounded-lg border border-amber-500/20 bg-amber-500/[0.05] p-3 text-[10px] leading-5 text-amber-300">
                    {temporalFieldName
                      ? "Não há timestamps ISO válidos no campo temporal selecionado ou no timestamp da observação."
                      : "O relatório não declara um campo temporal compatível. A dimensão temporal não poderá animar esses registros."}
                  </p>
                )}

                {temporalInvalidPointCount > 0 && (
                  <p className="mt-3 rounded-lg border border-amber-500/20 bg-amber-500/[0.05] p-3 text-[10px] leading-5 text-amber-300">
                    {temporalInvalidPointCount.toLocaleString("pt-BR")} pontos
                    com timestamp inválido não participam da animação temporal.
                  </p>
                )}

                {useGlobalDailyObservations && pagination?.has_more && (
                  <p className="mt-3 rounded-lg border border-amber-500/20 bg-amber-500/[0.05] p-3 text-[10px] leading-5 text-amber-300">
                    A linha do tempo diária está limitada aos primeiros{" "}
                    {TEMPORAL_DATASET_LIMIT.toLocaleString("pt-BR")} registros.
                    Existem observações adicionais que não estão incluídas
                    nesta animação.
                  </p>
                )}

                <p className="mt-3 text-[10px] leading-5 text-zinc-600">
                  Por hora, a sequência utiliza a página atual de até{" "}
                  {PAGE_SIZE} observações. Por dia, a interface solicita até{" "}
                  {TEMPORAL_DATASET_LIMIT.toLocaleString("pt-BR")} observações
                  em uma consulta global, sem depender da página horária.
                  O filtro 9D é aplicado depois do carregamento. A ordenação
                  utiliza a representação ISO original, sem conversão de fuso.
                </p>
              </div>

              {numericFeatureFields.length < 3 && (
                <div className="rounded-lg border border-amber-500/20 bg-amber-500/[0.05] p-3">
                  <p className="text-xs text-amber-300">
                    O Scatter 3D exige pelo menos três variáveis quantitativas
                    distintas. Este relatório contém {numericFeatureFields.length}.
                  </p>
                </div>
              )}

              <div className="rounded-lg border border-[#1B3445] bg-[#0E1A23]">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B3445] px-4 py-3">
                  <div>
                    <p className="text-xs font-medium text-zinc-200">
                      Scatter tridimensional
                    </p>

                    <p className="mt-1 text-[10px] text-zinc-500">
                      X, Y e Z utilizam os valores quantitativos originais.
                      Os papéis dos campos permanecem identificados no seletor
                      e na tabela de proveniência.
                    </p>
                  </div>

                  <span className="text-[10px] text-zinc-500">
                    {scatterPoints.length.toLocaleString("pt-BR")} pontos válidos
                  </span>
                </div>

                {plotError && (
                  <p className="m-4 rounded-lg border border-red-500/20 bg-red-500/[0.05] p-3 text-xs text-red-300">
                    {plotError}
                  </p>
                )}

                {observationsLoading && observations.length === 0 ? (
                  <div className="flex min-h-[360px] items-center justify-center">
                    <p className="text-xs text-zinc-500">
                      Carregando observações...
                    </p>
                  </div>
                ) : observationsError ? (
                  <div className="flex min-h-[360px] items-center justify-center px-6">
                    <p className="max-w-lg text-center text-xs leading-6 text-red-300">
                      O gráfico não será atualizado porque as observações
                      retornadas não passaram pela validação.
                    </p>
                  </div>
                ) : canRenderScatter ? (
                  <div className="p-2 md:p-3">
                    <PlotComponent
                      data={scatterData}
                      layout={scatterLayout}
                      config={plotConfig}
                      useResizeHandler
                      style={plotStyle}
                      onClick={handleScatterPointClick}
                      onError={handlePlotError}
                      onWebGlContextLost={handleWebGlContextLost}
                    />
                  </div>
                ) : (
                  <div className="flex min-h-[360px] items-center justify-center px-6">
                    <p className="max-w-lg text-center text-xs leading-6 text-zinc-500">
                      Não há pontos suficientes com valores numéricos válidos
                      para os três eixos e os canais ativos nesta consulta.
                      Confira também o filtro adicional 9D.
                    </p>
                  </div>
                )}

                <div className="grid grid-cols-1 gap-2 border-t border-[#1B3445] p-4 sm:grid-cols-2 lg:grid-cols-6">
                  <Metric
                    label="Pontos renderizados"
                    value={scatterPoints.length.toLocaleString("pt-BR")}
                    detail="Observações visíveis no quadro temporal atual."
                  />

                  <Metric
                    label="Após filtro 9D"
                    value={filteredObservations.length.toLocaleString("pt-BR")}
                    detail="Observações mantidas pelo filtro adicional."
                  />

                  <Metric
                    label="Selecionados no Scatter"
                    value={selectedScatterVisibleCount.toLocaleString("pt-BR")}
                    detail="IDs destacados no quadro temporal atual."
                  />

                  <Metric
                    label="Excluídas dos eixos"
                    value={scatterExcluded.toLocaleString("pt-BR")}
                    detail="Sem valores válidos nos eixos ou canais numéricos ativos."
                  />

                  <Metric
                    label="Aguardando quadro"
                    value={temporalPendingCount.toLocaleString("pt-BR")}
                    detail="Observações posteriores ao instante selecionado."
                  />

                  <Metric
                    label="Codificação de formato"
                    value={activeShapeField ? activeShapeField.name : "Desativada"}
                    detail={
                      activeShapeField
                        ? `${shapeLegend.length} categorias após o filtro 9D.`
                        : "Todos os pontos usam a mesma forma."
                    }
                  />
                </div>
              </div>

              <div className="rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
                <p className="text-xs font-medium text-zinc-200">
                  Identidade das observações
                </p>

                <p className="mt-1 text-[10px] leading-5 text-zinc-500">
                  O identificador original é preservado no tooltip de cada
                  ponto. A tabela abaixo mostra uma amostra dos registros
                  efetivamente renderizados no quadro temporal atual.
                </p>

                {scatterPoints.length > 0 ? (
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full min-w-[900px] text-left text-[10px]">
                      <thead className="text-zinc-500">
                        <tr>
                          <th className="px-2 py-2 font-medium">Observation ID</th>

                          {temporalEnabled && (
                            <th className="px-2 py-2 font-medium">Tempo</th>
                          )}

                          <th className="px-2 py-2 font-medium">X</th>
                          <th className="px-2 py-2 font-medium">Y</th>
                          <th className="px-2 py-2 font-medium">Z</th>

                          {activeColorField && (
                            <th className="px-2 py-2 font-medium">Cor</th>
                          )}

                          {activeSizeField && (
                            <th className="px-2 py-2 font-medium">Tamanho</th>
                          )}

                          {activeShapeField && (
                            <th className="px-2 py-2 font-medium">Formato</th>
                          )}

                          {activeOpacityField && (
                            <th className="px-2 py-2 font-medium">Opacidade</th>
                          )}

                          {activeAdditionalFilterField && (
                            <th className="px-2 py-2 font-medium">Filtro 9D</th>
                          )}

                          <th className="px-2 py-2 font-medium">Seleção</th>
                        </tr>
                      </thead>

                      <tbody>
                        {scatterPoints.slice(0, 8).map((point) => {
                          const isSelected = coordinatedSelectionIds.has(
                            point.observation.observation_id
                          );

                          return (
                            <tr
                              key={point.observation.observation_id}
                              className="border-t border-[#29495A] text-[#D4E1E7]"
                            >
                              <td className="max-w-56 truncate px-2 py-2 font-mono">
                                {point.observation.observation_id}
                              </td>

                              {temporalEnabled && (
                                <td className="whitespace-nowrap px-2 py-2">
                                  {point.timestamp ?? "—"}
                                </td>
                              )}

                              <td className="px-2 py-2 tabular-nums">
                                {displayValue(point.x)}
                              </td>

                              <td className="px-2 py-2 tabular-nums">
                                {displayValue(point.y)}
                              </td>

                              <td className="px-2 py-2 tabular-nums">
                                {displayValue(point.z)}
                              </td>

                              {activeColorField && (
                                <td className="px-2 py-2">
                                  {displayValue(point.colorValue)}
                                </td>
                              )}

                              {activeSizeField && (
                                <td className="px-2 py-2 tabular-nums">
                                  {displayValue(point.sizeValue)}
                                </td>
                              )}

                              {activeShapeField && (
                                <td className="px-2 py-2">
                                  {displayValue(point.shapeValue)}
                                </td>
                              )}

                              {activeOpacityField && (
                                <td className="px-2 py-2 tabular-nums">
                                  {displayValue(point.opacityValue)}
                                </td>
                              )}

                              {activeAdditionalFilterField && (
                                <td className="px-2 py-2">
                                  {displayValue(
                                    point.observation.values[
                                      activeAdditionalFilterField.name
                                    ]
                                  )}
                                </td>
                              )}

                              <td className="px-2 py-2">
                                {isSelected ? "Selecionada" : "—"}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="mt-3 text-xs text-zinc-600">
                    Nenhuma observação válida para os eixos selecionados
                    no quadro temporal atual.
                  </p>
                )}
              </div>
            </div>
          )}

          {mode === "parallel" && (
            <div className="space-y-4">
              <div className="rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <p className="text-xs font-medium text-zinc-200">
                      Dimensões quantitativas
                    </p>

                    <p className="mt-1 text-[10px] leading-5 text-zinc-500">
                      Selecione de 2 a {MAX_PARALLEL_DIMENSIONS} variáveis
                      numéricas elegíveis. Categorias não são convertidas
                      em códigos ordinais para evitar sugerir distâncias artificiais.
                    </p>
                  </div>

                  <span className="text-[10px] text-zinc-500">
                    {parallelFields.length} selecionadas
                  </span>
                </div>

                {numericFeatureFields.length === 0 ? (
                  <p className="mt-4 text-xs text-zinc-500">
                    O relatório não contém variáveis quantitativas elegíveis.
                  </p>
                ) : (
                  <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                    {numericFeatureFields.map((field) => {
                      const checked = parallelFields.some(
                        (selected) => selected.name === field.name
                      );

                      const atLimit =
                        parallelFields.length >= MAX_PARALLEL_DIMENSIONS;

                      return (
                        <label
                          key={field.name}
                          className="flex items-center gap-2 rounded-md border border-[#29495A] bg-[#102531] px-3 py-2 text-[11px] text-zinc-300"
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={!checked && atLimit}
                            onChange={(event: ChangeEvent<HTMLInputElement>) =>
                              handleParallelFieldToggle(
                                field.name,
                                event.target.checked
                              )
                            }
                            className="accent-[#35D6C3]"
                          />

                          <span
                            className="min-w-0 truncate"
                            title={field.name}
                          >
                            {fieldOptionLabel(field)}
                          </span>
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="rounded-lg border border-[#1B3445] bg-[#0E1A23]">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B3445] px-4 py-3">
                  <div>
                    <p className="text-xs font-medium text-zinc-200">
                      Coordenadas paralelas
                    </p>

                    <p className="mt-1 text-[10px] text-zinc-500">
                      Arraste sobre os eixos para selecionar intervalos.
                      A seleção é conectada ao Scatter 3D pelos IDs originais.
                    </p>
                  </div>

                  <span className="text-[10px] text-zinc-500">
                    {parallelRows.length.toLocaleString("pt-BR")} linhas válidas
                  </span>
                </div>

                {observationsLoading && observations.length === 0 ? (
                  <div className="flex min-h-[360px] items-center justify-center">
                    <p className="text-xs text-zinc-500">
                      Carregando observações...
                    </p>
                  </div>
                ) : observationsError ? (
                  <div className="flex min-h-[360px] items-center justify-center px-6">
                    <p className="max-w-lg text-center text-xs leading-6 text-red-300">
                      As observações não passaram pela validação. As linhas
                      não serão utilizadas nesta visualização.
                    </p>
                  </div>
                ) : canRenderParallel ? (
                  <div className="p-2 md:p-3">
                    <PlotComponent
                      data={parallelData}
                      layout={parallelLayout}
                      config={plotConfig}
                      useResizeHandler
                      style={plotStyle}
                      onRestyle={handleParallelRestyle}
                      onError={handlePlotError}
                    />
                  </div>
                ) : (
                  <div className="flex min-h-[360px] items-center justify-center px-6">
                    <p className="max-w-lg text-center text-xs leading-6 text-zinc-500">
                      Selecione pelo menos duas variáveis quantitativas e
                      verifique se existem observações com valores válidos
                      em todas as dimensões e no filtro adicional 9D.
                    </p>
                  </div>
                )}

                <div className="grid grid-cols-1 gap-2 border-t border-[#1B3445] p-4 sm:grid-cols-2 lg:grid-cols-4">
                  <Metric
                    label="Observações após filtro 9D"
                    value={filteredObservations.length.toLocaleString("pt-BR")}
                    detail="Registros compartilhados com o Scatter 3D."
                  />

                  <Metric
                    label="Observações selecionadas"
                    value={selectedParallelVisibleCount.toLocaleString("pt-BR")}
                    detail="IDs selecionados presentes nas linhas completas."
                  />

                  <Metric
                    label="Observações incluídas"
                    value={parallelRows.length.toLocaleString("pt-BR")}
                    detail="Registros completos em todas as dimensões selecionadas."
                  />

                  <Metric
                    label="Observações excluídas"
                    value={parallelExcluded.toLocaleString("pt-BR")}
                    detail="Registros com valores ausentes ou não numéricos nas dimensões escolhidas."
                  />
                </div>
              </div>

              <div className="rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
                <p className="text-xs font-medium text-zinc-200">
                  Identidade das linhas
                </p>

                <p className="mt-1 text-[10px] leading-5 text-zinc-500">
                  O trace de coordenadas paralelas mantém os IDs originais
                  no vetor de identidade. Esta amostra permite conferir
                  a correspondência com as observações selecionadas.
                </p>

                {parallelRows.length > 0 ? (
                  <div className="mt-3 overflow-x-auto">
                    <table className="w-full min-w-[620px] text-left text-[10px]">
                      <thead className="text-zinc-500">
                        <tr>
                          <th className="px-2 py-2 font-medium">
                            Observation ID
                          </th>

                          <th className="px-2 py-2 font-medium">
                            Seleção
                          </th>

                          {parallelFields.slice(0, 5).map((field) => (
                            <th
                              key={field.name}
                              className="px-2 py-2 font-medium"
                            >
                              {field.name}
                            </th>
                          ))}
                        </tr>
                      </thead>

                      <tbody>
                        {parallelRows.slice(0, 8).map((observation) => {
                          const isSelected = coordinatedSelectionIds.has(
                            observation.observation_id
                          );

                          return (
                            <tr
                              key={observation.observation_id}
                              className="border-t border-[#29495A] text-[#D4E1E7]"
                            >
                              <td className="max-w-56 truncate px-2 py-2 font-mono">
                                {observation.observation_id}
                              </td>

                              <td className="px-2 py-2">
                                {isSelected ? "Selecionada" : "—"}
                              </td>

                              {parallelFields.slice(0, 5).map((field) => (
                                <td
                                  key={field.name}
                                  className="px-2 py-2 tabular-nums"
                                >
                                  {displayValue(observation.values[field.name])}
                                </td>
                              ))}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p className="mt-3 text-xs text-zinc-600">
                    Nenhuma observação completa nas dimensões selecionadas.
                  </p>
                )}
              </div>
            </div>
          )}

          <div className="rounded-lg border border-[#1B3445] bg-[#142B39] p-4">
            <p className="text-xs font-medium text-zinc-200">
              Campos registrados e proveniência
            </p>

            <p className="mt-1 text-[10px] leading-5 text-zinc-500">
              Os papéis, as origens e os metadados temporais são exibidos
              conforme persistidos no relatório. Campos de avaliação e
              diagnóstico não são apresentados como features de entrada.
            </p>

            {report.fields.length > 0 ? (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full min-w-[820px] text-left text-[10px]">
                  <thead className="text-zinc-500">
                    <tr>
                      <th className="px-2 py-2 font-medium">Campo</th>
                      <th className="px-2 py-2 font-medium">Papel</th>
                      <th className="px-2 py-2 font-medium">Tipo</th>
                      <th className="px-2 py-2 font-medium">Disponível em</th>
                      <th className="px-2 py-2 font-medium">Modo</th>
                      <th className="px-2 py-2 font-medium">Origem</th>
                    </tr>
                  </thead>

                  <tbody>
                    {report.fields.map((field) => (
                      <tr
                        key={field.name}
                        className="border-t border-[#29495A] text-[#D4E1E7]"
                      >
                        <td className="px-2 py-2 font-mono text-[#35D6C3]">
                          {field.name}
                        </td>

                        <td className="px-2 py-2">
                          {getFieldRoleLabel(field.role)}
                        </td>

                        <td className="px-2 py-2">
                          {field.value_type}
                        </td>

                        <td className="px-2 py-2">
                          {field.available_at ?? "Não informado"}
                        </td>

                        <td className="px-2 py-2">
                          {getAvailabilityLabel(field.availability_mode)}
                        </td>

                        <td className="px-2 py-2">
                          {field.source || "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="mt-3 text-xs text-zinc-500">
                Nenhum campo foi registrado no relatório.
              </p>
            )}
          </div>

          <p className="text-[10px] leading-5 text-zinc-600">
            Projeções como PCA, UMAP e t-SNE permanecem distintas das
            dimensões originais e não são utilizadas como substitutas
            dos eixos quantitativos. A dimensão horária utiliza páginas
            de até {PAGE_SIZE} observações; a dimensão diária solicita
            o conjunto global, limitado a{" "}
            {TEMPORAL_DATASET_LIMIT.toLocaleString("pt-BR")} registros
            por consulta. O filtro 9D e a seleção coordenada preservam
            a identidade das observações por observation_id.
            As escalas visuais permanecem estáveis durante a animação temporal.
          </p>
        </>
      )}
    </section>
  );
}

export default function MLVisualAnalytics({
  experimentId
}: {
  experimentId: string;
}) {
  return (
    <MLVisualAnalyticsContent
      key={experimentId}
      experimentId={experimentId}
    />
  );
}
