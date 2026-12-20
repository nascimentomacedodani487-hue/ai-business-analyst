const API_URL = process.env.NEXT_PUBLIC_API_URL;

export type MLExperimentType =
  | "cancellation_classification"
  | "delivery_duration_regression"
  | "preparation_time_regression";

export type MLExecutionStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed";

export type MLExperimentFeature = {
  name: string;
  source: string;
  available_at: string;
  availability_mode: string;
  description: string;
};

export type MLExperiment = {
  experiment_id: string;
  name: string;
  task_type: string;
  status: string;
  dataset: {
    name: string;
    version: string | null;
    fingerprint: string;
  };
  target: string;
  prediction_moment: string;
  features: MLExperimentFeature[];
  algorithm: string;
  random_seed: number;
  generator_version: string;
  code_version: string;
  hyperparameters: Record<string, unknown>;
  allow_retrospective_features: boolean;
  metrics: Record<string, unknown>;
  artifact_registered: boolean;
  error: string | null;
  created_at: string;
  updated_at: string;
  started_at: string | null;
  finished_at: string | null;
  is_terminal: boolean;
};

export type MLExperimentHistoryResponse = {
  items: MLExperiment[];
  pagination: {
    limit: number;
    offset: number;
    total: number;
    has_more: boolean;
  };
  filters?: {
    status: string | null;
    task_type: string | null;
  };
};

export type MLExperimentFilters = {
  limit?: number;
  offset?: number;
  status?: string;
  task_type?: string;
};

export type MLExecutionRecord = {
  experiment_id: string;
  experiment_type: MLExperimentType;
  status: MLExecutionStatus;
  random_seed: number;
  error_message?: string | null;

  // Os campos temporais são opcionais para manter compatibilidade
  // com diferentes versões do contrato de execução.
  created_at?: string | null;
  updated_at?: string | null;
  submitted_at?: string | null;
  started_at?: string | null;
  finished_at?: string | null;

  // Preserva eventuais metadados adicionais retornados pelo backend.
  [key: string]: unknown;
};

export type MLHealthResponse = {
  status: "available" | "degraded";
  checks: {
    dataset_file: "available" | "missing";
    history_store: "available" | "unavailable";
    ml_dependencies: "available" | "missing";
  };
  experiment_count: number | null;
};

export type MLExperimentSubmissionRequest = {
  experiment_type: MLExperimentType;
  random_seed?: number;
};

export type MLExperimentSubmissionResponse = {
  execution: MLExecutionRecord;
  status_url: string;
  experiment_url: string;
};

/**
 * Contratos de Visual Analytics.
 *
 * Os valores refletem os contratos serializados pelos endpoints
 * /visual-analytics, /observations e /projections/{name}/points.
 */

export type MLEvaluationSplit =
  | "train"
  | "validation"
  | "holdout"
  | "test"
  | "unknown";

export type MLVisualValueType =
  | "numeric"
  | "categorical"
  | "boolean"
  | "datetime";

export type MLVisualFieldRole =
  | "feature"
  | "target"
  | "prediction"
  | "residual"
  | "identifier"
  | "metadata";

export type MLFeatureAvailabilityMode =
  | "operational"
  | "conditional"
  | "retrospective";

export type MLVisualChannel =
  | "x"
  | "y"
  | "z"
  | "color"
  | "size"
  | "shape"
  | "opacity"
  | "time";

export type MLVisualProjectionMethod =
  | "pca"
  | "umap"
  | "tsne";

export type MLVisualField = {
  name: string;
  value_type: MLVisualValueType;
  role: MLVisualFieldRole;
  source: string;
  description: string;
  unit: string | null;
  available_at: string | null;
  availability_mode: MLFeatureAvailabilityMode | null;
};

export type MLVisualEncoding = {
  channels: Partial<Record<MLVisualChannel, string>>;
  coordinated_views: string[];
  encoded_dimensions: number;
};

export type MLVisualProjectionSummary = {
  name: string;
  method: MLVisualProjectionMethod;
  dimensions: number;
  point_count: number;
  parameters: Record<string, unknown>;
  explained_variance_ratio: number[] | null;
};

export type MLVisualDatasetIdentity = {
  name: string;
  version: string | null;
  fingerprint: string;
};

export type MLVisualArtifactMetadata = {
  schema_version: number;
  report_type: "visual_analytics";
  report_id: string;
  report_class: "VisualAnalyticsReport";
  dataset_version: string | null;
  dataset_fingerprint: string;
  report_sha256: string;
  report_size_bytes: number;
  created_at: string;
  environment: Record<string, unknown>;
};

export type MLVisualAnalyticsReport = {
  experiment_id: string;
  dataset: MLVisualDatasetIdentity;
  created_at: string;
  fields: MLVisualField[];
  encoding: MLVisualEncoding | null;
  projections: MLVisualProjectionSummary[];
  observation_count: number;
  metadata: Record<string, unknown>;
  artifact: MLVisualArtifactMetadata;
};

export type MLVisualObservation = {
  observation_id: string;
  split: MLEvaluationSplit;
  timestamp: string | null;
  values: Record<string, unknown>;
};

export type MLVisualProjectionPoint = {
  observation_id: string;
  coordinates: number[];
};

export type MLVisualPagination = {
  limit: number;
  offset: number;
  total: number;
  has_more: boolean;
};

export type MLVisualPaginationFilters = {
  limit?: number;
  offset?: number;
};

export type MLVisualObservationFilters =
  MLVisualPaginationFilters & {
    split?: MLEvaluationSplit;
  };

export type MLVisualObservationsResponse = {
  experiment_id: string;
  items: MLVisualObservation[];
  pagination: MLVisualPagination;
  filters: {
    split: MLEvaluationSplit | null;
  };
};

export type MLVisualProjectionPointsResponse = {
  experiment_id: string;
  projection: {
    name: string;
    method: MLVisualProjectionMethod;
    dimensions: number;
    parameters: Record<string, unknown>;
    explained_variance_ratio: number[] | null;
  };
  items: MLVisualProjectionPoint[];
  pagination: MLVisualPagination;
};

/**
 * Limites de paginação da API.
 *
 * O histórico e os pontos de projeção mantêm o limite de 100.
 * A consulta de observações do Visual Analytics aceita até 10.000
 * registros para suportar a linha do tempo diária global.
 *
 * Esses limites também são validados pelo backend.
 */
const MAX_STANDARD_VISUAL_PAGE_SIZE = 100;
const MAX_VISUAL_OBSERVATIONS_LIMIT = 10_000;

async function readJsonResponse(
  response: Response
): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

function getApiUrl(): string {
  if (!API_URL) {
    throw new Error(
      "A variável NEXT_PUBLIC_API_URL não está configurada."
    );
  }

  return API_URL.replace(/\/+$/, "");
}

function extractError(
  data: unknown,
  fallback: string
): string {
  if (!data || typeof data !== "object") {
    return fallback;
  }

  const detail = (data as { detail?: unknown }).detail;

  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }

  if (detail && typeof detail === "object") {
    const message = (detail as { message?: unknown }).message;

    if (typeof message === "string" && message.trim()) {
      return message;
    }
  }

  return fallback;
}

async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
  fallback = "Não foi possível concluir a operação."
): Promise<T> {
  const response = await fetch(`${getApiUrl()}${path}`, {
    ...options,
    headers: {
      ...(options.body
        ? { "Content-Type": "application/json" }
        : {}),
      ...options.headers
    },
    cache: "no-store"
  });

  const data = await readJsonResponse(response);

  if (!response.ok) {
    throw new Error(extractError(data, fallback));
  }

  return data as T;
}

function validateExperimentId(experimentId: string): string {
  const normalized = experimentId.trim();

  if (!normalized) {
    throw new Error(
      "O identificador do experimento não pode ser vazio."
    );
  }

  return encodeURIComponent(normalized);
}

function validateProjectionName(projectionName: string): string {
  const normalized = projectionName.trim();

  if (!normalized) {
    throw new Error(
      "O nome da projeção não pode ser vazio."
    );
  }

  return encodeURIComponent(normalized);
}

function validateRandomSeed(randomSeed: number): void {
  if (
    !Number.isSafeInteger(randomSeed) ||
    randomSeed < 0 ||
    randomSeed > 2 ** 32 - 1
  ) {
    throw new Error(
      "A semente aleatória deve ser um inteiro entre 0 e 4294967295."
    );
  }
}

/**
 * Leitura do campo "Random seed" do formulário de experimentos (B06).
 *
 * - omitted: texto vazio ou só com espaços. O formulário não envia
 *   random_seed, e o backend aplica o padrão (42).
 * - valid: inteiro decimal sem sinal, entre 0 e 4294967295. Espaços nas
 *   extremidades são descartados.
 * - invalid: qualquer outro texto, inclusive negativo, "-0", decimal,
 *   notação científica, texto e valores fora do intervalo. Nada é
 *   convertido: o formulário deve recusar o envio.
 *
 * Substitui Number(texto), que transformava texto vazio em 0.
 */
export type RandomSeedInput =
  | { status: "omitted" }
  | { status: "valid"; value: number }
  | { status: "invalid" };

export function parseRandomSeed(raw: string): RandomSeedInput {
  if (typeof raw !== "string") {
    return { status: "invalid" };
  }

  const text = raw.trim();

  if (!text) {
    return { status: "omitted" };
  }

  if (!/^[0-9]+$/.test(text)) {
    return { status: "invalid" };
  }

  const value = Number(text);

  if (!Number.isSafeInteger(value) || value > 2 ** 32 - 1) {
    return { status: "invalid" };
  }

  return { status: "valid", value };
}

/**
 * Constrói os parâmetros de paginação de uma consulta visual.
 *
 * Por padrão, mantém o limite convencional de 100 registros.
 * Consultas que precisam de um limite maior devem declará-lo
 * explicitamente no segundo argumento.
 */
function buildVisualPaginationParams(
  filters: MLVisualPaginationFilters = {},
  maximumLimit = MAX_STANDARD_VISUAL_PAGE_SIZE
): URLSearchParams {
  const limit = filters.limit ?? 50;
  const offset = filters.offset ?? 0;

  if (
    !Number.isInteger(limit) ||
    limit < 1 ||
    limit > maximumLimit
  ) {
    throw new Error(
      `O limite da página visual deve ser um inteiro entre 1 e ${maximumLimit.toLocaleString("pt-BR")}.`
    );
  }

  if (!Number.isInteger(offset) || offset < 0) {
    throw new Error(
      "O deslocamento da página visual deve ser um inteiro maior ou igual a zero."
    );
  }

  return new URLSearchParams({
    limit: String(limit),
    offset: String(offset)
  });
}

/**
 * Consulta a disponibilidade do subsistema ML.
 *
 * Verifica o arquivo do dataset, o histórico persistente
 * e a disponibilidade das dependências de Machine Learning.
 *
 * Não inicia experimentos nem carrega o dataset completo.
 */
export async function fetchMLHealth(): Promise<MLHealthResponse> {
  return apiRequest<MLHealthResponse>(
    "/ml/health",
    {},
    "Não foi possível consultar a disponibilidade do subsistema ML."
  );
}

/**
 * Lista experimentos persistidos no backend.
 *
 * Permite filtrar por status e tipo de tarefa,
 * além de controlar a paginação.
 */
export async function fetchMLExperiments(
  filters: MLExperimentFilters = {}
): Promise<MLExperimentHistoryResponse> {
  const limit = filters.limit ?? 20;
  const offset = filters.offset ?? 0;

  if (
    !Number.isInteger(limit) ||
    limit < 1 ||
    limit > MAX_STANDARD_VISUAL_PAGE_SIZE
  ) {
    throw new Error(
      "O limite deve ser um inteiro entre 1 e 100."
    );
  }

  if (!Number.isInteger(offset) || offset < 0) {
    throw new Error(
      "O deslocamento deve ser um inteiro maior ou igual a zero."
    );
  }

  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset)
  });

  if (filters.status?.trim()) {
    params.set("status", filters.status.trim());
  }

  if (filters.task_type?.trim()) {
    params.set("task_type", filters.task_type.trim());
  }

  return apiRequest<MLExperimentHistoryResponse>(
    `/ml/experiments?${params.toString()}`,
    {},
    "Não foi possível carregar o histórico de experimentos ML."
  );
}

/**
 * Recupera os detalhes persistentes de um experimento.
 *
 * A resposta contém configuração, métricas, informações
 * do dataset e dados de registro do artefato.
 */
export async function fetchMLExperimentDetail(
  experimentId: string
): Promise<MLExperiment> {
  const encodedId = validateExperimentId(experimentId);

  return apiRequest<MLExperiment>(
    `/ml/experiments/${encodedId}`,
    {},
    "Não foi possível recuperar os detalhes do experimento ML."
  );
}

/**
 * Recupera a estrutura e os metadados do relatório
 * de Visual Analytics de um experimento concluído.
 *
 * As observações e os pontos de projeção são consultados
 * separadamente para evitar respostas excessivamente grandes.
 */
export async function fetchMLVisualAnalytics(
  experimentId: string
): Promise<MLVisualAnalyticsReport> {
  const encodedId = validateExperimentId(experimentId);

  return apiRequest<MLVisualAnalyticsReport>(
    `/ml/experiments/${encodedId}/visual-analytics`,
    {},
    "Não foi possível recuperar o relatório de Visual Analytics."
  );
}

/**
 * Recupera observações do relatório visual com paginação.
 *
 * Permite filtrar por divisão de avaliação:
 * train, validation, holdout, test ou unknown.
 *
 * Aceita até 10.000 observações para permitir que a dimensão
 * temporal diária percorra o conjunto completo em uma consulta.
 */
export async function fetchMLVisualAnalyticsObservations(
  experimentId: string,
  filters: MLVisualObservationFilters = {}
): Promise<MLVisualObservationsResponse> {
  const encodedId = validateExperimentId(experimentId);

  const params = buildVisualPaginationParams(
    filters,
    MAX_VISUAL_OBSERVATIONS_LIMIT
  );

  if (filters.split) {
    params.set("split", filters.split);
  }

  return apiRequest<MLVisualObservationsResponse>(
    `/ml/experiments/${encodedId}/visual-analytics/observations?${params.toString()}`,
    {},
    "Não foi possível recuperar as observações do relatório visual."
  );
}

/**
 * Recupera os pontos de uma projeção específica com paginação.
 *
 * Cada ponto preserva seu observation_id para permitir
 * o relacionamento com as observações originais.
 *
 * Mantém o limite convencional de 100 registros.
 */
export async function fetchMLVisualProjectionPoints(
  experimentId: string,
  projectionName: string,
  filters: MLVisualPaginationFilters = {}
): Promise<MLVisualProjectionPointsResponse> {
  const encodedId = validateExperimentId(experimentId);
  const encodedProjectionName = validateProjectionName(projectionName);

  const params = buildVisualPaginationParams(filters);

  return apiRequest<MLVisualProjectionPointsResponse>(
    `/ml/experiments/${encodedId}/visual-analytics/projections/${encodedProjectionName}/points?${params.toString()}`,
    {},
    "Não foi possível recuperar os pontos da projeção visual."
  );
}

/**
 * Submete um experimento à fila de execução do backend.
 *
 * Os tipos autorizados são definidos no contrato ML.
 * O identificador é gerado pelo servidor.
 *
 * O backend aplica seus próprios limites de capacidade
 * e retorna HTTP 429 quando a fila está cheia.
 */
export async function submitMLExperiment(
  request: MLExperimentSubmissionRequest
): Promise<MLExperimentSubmissionResponse> {
  if (request.random_seed !== undefined) {
    validateRandomSeed(request.random_seed);
  }

  return apiRequest<MLExperimentSubmissionResponse>(
    "/ml/experiments",
    {
      method: "POST",
      body: JSON.stringify({
        experiment_type: request.experiment_type,
        ...(request.random_seed !== undefined
          ? { random_seed: request.random_seed }
          : {})
      })
    },
    "Não foi possível submeter o experimento ML."
  );
}

/**
 * Consulta o estado atual de uma execução.
 *
 * Os estados possíveis são:
 * queued, running, completed e failed.
 *
 * O acompanhamento é mantido em memória pelo processo da API.
 */
export async function fetchMLExecution(
  executionId: string
): Promise<MLExecutionRecord> {
  const encodedId = validateExperimentId(executionId);

  return apiRequest<MLExecutionRecord>(
    `/ml/executions/${encodedId}`,
    {},
    "Não foi possível consultar o estado da execução ML."
  );
}