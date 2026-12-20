import assert from "node:assert/strict";
import { after, test } from "node:test";

/*
 * Cliente ML de lib/ml.ts (A06, passo 4).
 *
 * Cobre o que é específico deste módulo: validações feitas antes da
 * requisição (identificadores, paginação e semente aleatória), montagem dos
 * caminhos e parâmetros e o corpo da submissão de experimentos.
 *
 * Ficam fora deste arquivo:
 * - o transporte comum (URL base, cache: "no-store", Content-Type,
 *   mensagens de erro HTTP, respostas sem JSON, repasse da resposta), já
 *   coberto por api-client-contract.test.mjs;
 * - parseRandomSeed, coberta por ml-random-seed.test.mjs.
 *
 * O módulo não converte respostas: todas as funções devolvem o JSON
 * recebido, o que já é verificado no contrato de transporte.
 */

const VARIAVEL = "NEXT_PUBLIC_API_URL";

// Domínio reservado (.invalid): nunca resolve.
const BASE = "http://ml.invalid";

const FETCH_ORIGINAL = globalThis.fetch;

/*
 * API_URL é lida no carregamento do módulo: a variável é definida antes do
 * import dinâmico e restaurada em seguida.
 */
const variavelExistia = Object.hasOwn(process.env, VARIAVEL);
const valorOriginal = process.env[VARIAVEL];

process.env[VARIAVEL] = BASE;

let ml;

try {
  ml = await import("../lib/ml.ts");
} finally {
  if (variavelExistia) {
    process.env[VARIAVEL] = valorOriginal;
  } else {
    delete process.env[VARIAVEL];
  }
}

const {
  fetchMLExperiments,
  fetchMLExperimentDetail,
  fetchMLVisualAnalytics,
  fetchMLVisualAnalyticsObservations,
  fetchMLVisualProjectionPoints,
  submitMLExperiment,
  fetchMLExecution
} = ml;

/* ------------------------------------------------------- fetch simulado */

/*
 * Substitui globalThis.fetch durante um teste. Cada item da lista é uma
 * função que cria a Response da próxima chamada. Chamadas além das
 * previstas falham. O mock do contexto do teste é restaurado ao fim do
 * teste, inclusive quando ele falha.
 */
function simularFetch(t, respostas) {
  const fila = [...respostas];

  return t.mock.method(globalThis, "fetch", async (url) => {
    const proxima = fila.shift();

    if (proxima === undefined) {
      throw new Error(`Chamada de fetch não prevista: ${String(url)}`);
    }

    return proxima();
  });
}

function chamada(fetchSimulado, indice = 0) {
  const [url, opcoes] = fetchSimulado.mock.calls[indice].arguments;
  return { url, opcoes };
}

const respostaJson = (corpo = {}) => () =>
  new Response(JSON.stringify(corpo), {
    status: 200,
    headers: { "Content-Type": "application/json" }
  });

/*
 * Executa cada caso esperando a rejeição com a mensagem informada e
 * confirma que nenhum deles chegou a chamar o fetch.
 */
async function rejeitaSemFetch(t, casos, mensagem) {
  const fetchSimulado = simularFetch(t, []);

  for (const [descricao, executar] of casos) {
    await assert.rejects(
      executar(),
      { name: "Error", message: mensagem },
      descricao
    );
  }

  assert.equal(fetchSimulado.mock.callCount(), 0);
}

after(() => {
  assert.equal(
    globalThis.fetch,
    FETCH_ORIGINAL,
    "globalThis.fetch não foi restaurado"
  );
});

/* -------------------------------------------------------------- Dados */

const MENSAGEM_ID_VAZIO = "O identificador do experimento não pode ser vazio.";
const MENSAGEM_PROJECAO_VAZIA = "O nome da projeção não pode ser vazio.";
const MENSAGEM_SEMENTE =
  "A semente aleatória deve ser um inteiro entre 0 e 4294967295.";
const MENSAGEM_LIMITE_HISTORICO = "O limite deve ser um inteiro entre 1 e 100.";
const MENSAGEM_DESLOCAMENTO_HISTORICO =
  "O deslocamento deve ser um inteiro maior ou igual a zero.";
const MENSAGEM_DESLOCAMENTO_VISUAL =
  "O deslocamento da página visual deve ser um inteiro maior ou igual a zero.";

// O limite máximo é formatado com toLocaleString("pt-BR").
const mensagemLimiteVisual = (maximo) =>
  `O limite da página visual deve ser um inteiro entre 1 e ${maximo}.`;

// Identificadores com espaços nas extremidades (removidos pelo cliente) e
// caracteres que exigem codificação no caminho.
const ID_ESPECIAL = "  exp/ç ?#%  ";
const ID_CODIFICADO = "exp%2F%C3%A7%20%3F%23%25";
const PROJECAO_ESPECIAL = " pca 2d/x ";
const PROJECAO_CODIFICADA = "pca%202d%2Fx";

const IDS_VAZIOS = ["", " ", "\t\n "];

const CAMINHO_OBSERVACOES = `/ml/experiments/${ID_CODIFICADO}/visual-analytics/observations`;
const CAMINHO_PONTOS = `/ml/experiments/${ID_CODIFICADO}/visual-analytics/projections/${PROJECAO_CODIFICADA}/points`;

/* -------------------------------------------------------- Exportações */

test("expoe exatamente as funcoes previstas", () => {
  assert.deepEqual(Object.keys(ml).sort(), [
    "fetchMLExecution",
    "fetchMLExperimentDetail",
    "fetchMLExperiments",
    "fetchMLHealth",
    "fetchMLVisualAnalytics",
    "fetchMLVisualAnalyticsObservations",
    "fetchMLVisualProjectionPoints",
    "parseRandomSeed",
    "submitMLExperiment"
  ]);
});

/* ------------------------------------------- Histórico de experimentos */

test("historico sem filtros usa limit 20 e offset 0, inclusive com null", async (t) => {
  const variantes = [undefined, {}, { limit: null, offset: null }];

  const fetchSimulado = simularFetch(
    t,
    variantes.map(() => respostaJson({ items: [] }))
  );

  for (const filtros of variantes) {
    await fetchMLExperiments(filtros);
  }

  assert.equal(fetchSimulado.mock.callCount(), variantes.length);

  variantes.forEach((filtros, indice) => {
    const { url, opcoes } = chamada(fetchSimulado, indice);

    assert.equal(
      url,
      `${BASE}/ml/experiments?limit=20&offset=0`,
      JSON.stringify(filtros)
    );
    assert.equal(opcoes.method, undefined);
    assert.equal(opcoes.body, undefined);
  });
});

test("historico usa limit e offset informados, inclusive nos limites", async (t) => {
  const casos = [
    [{ limit: 1, offset: 0 }, "limit=1&offset=0"],
    [{ limit: 100, offset: 5000 }, "limit=100&offset=5000"]
  ];

  const fetchSimulado = simularFetch(t, casos.map(() => respostaJson()));

  for (const [filtros] of casos) {
    await fetchMLExperiments(filtros);
  }

  casos.forEach(([, consulta], indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).url,
      `${BASE}/ml/experiments?${consulta}`
    );
  });
});

test("historico envia status e task_type aparados, na ordem e codificados", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson()]);

  await fetchMLExperiments({
    limit: 10,
    offset: 0,
    status: "  completed ",
    task_type: " classification & ç "
  });

  assert.equal(
    chamada(fetchSimulado).url,
    `${BASE}/ml/experiments?limit=10&offset=0` +
      "&status=completed" +
      "&task_type=classification+%26+%C3%A7"
  );
});

test("historico omite status e task_type ausentes, vazios ou so com espacos", async (t) => {
  const variantes = [
    { status: undefined, task_type: undefined },
    { status: "", task_type: "" },
    { status: "   ", task_type: "\t\n" }
  ];

  const fetchSimulado = simularFetch(t, variantes.map(() => respostaJson()));

  for (const filtros of variantes) {
    await fetchMLExperiments(filtros);
  }

  variantes.forEach((filtros, indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).url,
      `${BASE}/ml/experiments?limit=20&offset=0`,
      JSON.stringify(filtros)
    );
  });
});

test("historico rejeita limit invalido antes de chamar o fetch", async (t) => {
  const valores = [0, -1, 101, 1.5, Number.NaN, Infinity, "10", true];

  await rejeitaSemFetch(
    t,
    valores.map((limit) => [
      `limit ${String(limit)}`,
      () => fetchMLExperiments({ limit })
    ]),
    MENSAGEM_LIMITE_HISTORICO
  );
});

test("historico rejeita offset invalido antes de chamar o fetch", async (t) => {
  const valores = [-1, 1.5, Number.NaN, Infinity, "0"];

  await rejeitaSemFetch(
    t,
    valores.map((offset) => [
      `offset ${String(offset)}`,
      () => fetchMLExperiments({ offset })
    ]),
    MENSAGEM_DESLOCAMENTO_HISTORICO
  );
});

/* ----------------------------------- Consultas por identificador simples */

/*
 * Detalhe, relatório visual e execução: o identificador é aparado,
 * codificado no caminho e validado antes da requisição.
 */
const CONSULTAS_POR_ID = [
  {
    nome: "detalhe do experimento",
    executar: (id) => fetchMLExperimentDetail(id),
    caminho: `/ml/experiments/${ID_CODIFICADO}`
  },
  {
    nome: "relatorio de visual analytics",
    executar: (id) => fetchMLVisualAnalytics(id),
    caminho: `/ml/experiments/${ID_CODIFICADO}/visual-analytics`
  },
  {
    nome: "estado da execucao",
    executar: (id) => fetchMLExecution(id),
    caminho: `/ml/executions/${ID_CODIFICADO}`
  }
];

for (const consulta of CONSULTAS_POR_ID) {
  test(`${consulta.nome}: apara e codifica o identificador e usa GET`, async (t) => {
    const fetchSimulado = simularFetch(t, [respostaJson()]);

    await consulta.executar(ID_ESPECIAL);

    const { url, opcoes } = chamada(fetchSimulado);

    assert.equal(fetchSimulado.mock.callCount(), 1);
    assert.equal(url, `${BASE}${consulta.caminho}`);
    assert.equal(opcoes.method, undefined);
    assert.equal(opcoes.body, undefined);
  });

  test(`${consulta.nome}: identificador vazio rejeita antes de chamar o fetch`, async (t) => {
    await rejeitaSemFetch(
      t,
      IDS_VAZIOS.map((id) => [JSON.stringify(id), () => consulta.executar(id)]),
      MENSAGEM_ID_VAZIO
    );
  });
}

test("identificador vazio e validado antes da paginacao visual", async (t) => {
  await rejeitaSemFetch(
    t,
    [
      [
        "observacoes",
        () => fetchMLVisualAnalyticsObservations(" ", { limit: 0, offset: -1 })
      ],
      [
        "pontos de projecao",
        () => fetchMLVisualProjectionPoints(" ", " ", { limit: 0, offset: -1 })
      ]
    ],
    MENSAGEM_ID_VAZIO
  );
});

/* ------------------------------------------- Observações do relatório */

test("observacoes sem filtros usam limit 50 e offset 0, inclusive com null", async (t) => {
  const variantes = [undefined, {}, { limit: null, offset: null }];

  const fetchSimulado = simularFetch(t, variantes.map(() => respostaJson()));

  for (const filtros of variantes) {
    await fetchMLVisualAnalyticsObservations(ID_ESPECIAL, filtros);
  }

  assert.equal(fetchSimulado.mock.callCount(), variantes.length);

  variantes.forEach((filtros, indice) => {
    const { url, opcoes } = chamada(fetchSimulado, indice);

    assert.equal(
      url,
      `${BASE}${CAMINHO_OBSERVACOES}?limit=50&offset=0`,
      JSON.stringify(filtros)
    );
    assert.equal(opcoes.method, undefined);
    assert.equal(opcoes.body, undefined);
  });
});

test("observacoes aceitam limit ate 10000 e enviam split depois da paginacao", async (t) => {
  const casos = [
    [{ limit: 1, offset: 0 }, "limit=1&offset=0"],
    [{ limit: 10_000, offset: 20_000 }, "limit=10000&offset=20000"],
    [
      { limit: 100, offset: 0, split: "holdout" },
      "limit=100&offset=0&split=holdout"
    ]
  ];

  const fetchSimulado = simularFetch(t, casos.map(() => respostaJson()));

  for (const [filtros] of casos) {
    await fetchMLVisualAnalyticsObservations(ID_ESPECIAL, filtros);
  }

  casos.forEach(([, consulta], indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).url,
      `${BASE}${CAMINHO_OBSERVACOES}?${consulta}`
    );
  });
});

test("observacoes omitem split ausente ou vazio", async (t) => {
  const variantes = [{ split: undefined }, { split: "" }, { split: null }];

  const fetchSimulado = simularFetch(t, variantes.map(() => respostaJson()));

  for (const filtros of variantes) {
    await fetchMLVisualAnalyticsObservations(ID_ESPECIAL, filtros);
  }

  variantes.forEach((filtros, indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).url,
      `${BASE}${CAMINHO_OBSERVACOES}?limit=50&offset=0`,
      JSON.stringify(filtros)
    );
  });
});

test("observacoes rejeitam limit invalido antes de chamar o fetch", async (t) => {
  const valores = [0, -1, 10_001, 1.5, Number.NaN, Infinity, "50"];

  await rejeitaSemFetch(
    t,
    valores.map((limit) => [
      `limit ${String(limit)}`,
      () => fetchMLVisualAnalyticsObservations(ID_ESPECIAL, { limit })
    ]),
    mensagemLimiteVisual("10.000")
  );
});

test("observacoes rejeitam offset invalido antes de chamar o fetch", async (t) => {
  const valores = [-1, 0.5, Number.NaN, Infinity, "0"];

  await rejeitaSemFetch(
    t,
    valores.map((offset) => [
      `offset ${String(offset)}`,
      () => fetchMLVisualAnalyticsObservations(ID_ESPECIAL, { offset })
    ]),
    MENSAGEM_DESLOCAMENTO_VISUAL
  );
});

/* ----------------------------------------------- Pontos de projeção */

test("pontos de projecao aparam e codificam identificador e nome, com limit 50 e offset 0", async (t) => {
  const variantes = [undefined, {}, { limit: null, offset: null }];

  const fetchSimulado = simularFetch(t, variantes.map(() => respostaJson()));

  for (const filtros of variantes) {
    await fetchMLVisualProjectionPoints(ID_ESPECIAL, PROJECAO_ESPECIAL, filtros);
  }

  assert.equal(fetchSimulado.mock.callCount(), variantes.length);

  variantes.forEach((filtros, indice) => {
    const { url, opcoes } = chamada(fetchSimulado, indice);

    assert.equal(
      url,
      `${BASE}${CAMINHO_PONTOS}?limit=50&offset=0`,
      JSON.stringify(filtros)
    );
    assert.equal(opcoes.method, undefined);
    assert.equal(opcoes.body, undefined);
  });
});

test("pontos de projecao usam limit e offset informados, ate o limite de 100", async (t) => {
  const casos = [
    [{ limit: 1, offset: 0 }, "limit=1&offset=0"],
    [{ limit: 100, offset: 300 }, "limit=100&offset=300"]
  ];

  const fetchSimulado = simularFetch(t, casos.map(() => respostaJson()));

  for (const [filtros] of casos) {
    await fetchMLVisualProjectionPoints(ID_ESPECIAL, PROJECAO_ESPECIAL, filtros);
  }

  casos.forEach(([, consulta], indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).url,
      `${BASE}${CAMINHO_PONTOS}?${consulta}`
    );
  });
});

test("pontos de projecao rejeitam limit acima de 100 ou invalido", async (t) => {
  const valores = [0, -1, 101, 10_000, 1.5, Number.NaN, "50"];

  await rejeitaSemFetch(
    t,
    valores.map((limit) => [
      `limit ${String(limit)}`,
      () =>
        fetchMLVisualProjectionPoints(ID_ESPECIAL, PROJECAO_ESPECIAL, { limit })
    ]),
    mensagemLimiteVisual("100")
  );
});

test("pontos de projecao rejeitam offset invalido antes de chamar o fetch", async (t) => {
  const valores = [-1, 0.5, Number.NaN, "0"];

  await rejeitaSemFetch(
    t,
    valores.map((offset) => [
      `offset ${String(offset)}`,
      () =>
        fetchMLVisualProjectionPoints(ID_ESPECIAL, PROJECAO_ESPECIAL, { offset })
    ]),
    MENSAGEM_DESLOCAMENTO_VISUAL
  );
});

test("nome de projecao vazio rejeita antes da paginacao e do fetch", async (t) => {
  await rejeitaSemFetch(
    t,
    [
      ...IDS_VAZIOS.map((nome) => [
        JSON.stringify(nome),
        () => fetchMLVisualProjectionPoints(ID_ESPECIAL, nome)
      ]),
      [
        "nome vazio com paginacao invalida",
        () => fetchMLVisualProjectionPoints(ID_ESPECIAL, "", { limit: 0 })
      ]
    ],
    MENSAGEM_PROJECAO_VAZIA
  );
});

/* ------------------------------------------ Submissão de experimentos */

test("submissao sem semente envia somente experiment_type", async (t) => {
  const pedidos = [
    { experiment_type: "cancellation_classification" },
    { experiment_type: "delivery_duration_regression", random_seed: undefined }
  ];

  const fetchSimulado = simularFetch(t, pedidos.map(() => respostaJson()));

  for (const pedido of pedidos) {
    await submitMLExperiment(pedido);
  }

  assert.equal(fetchSimulado.mock.callCount(), 2);

  const primeira = chamada(fetchSimulado, 0);
  const segunda = chamada(fetchSimulado, 1);

  assert.equal(primeira.url, `${BASE}/ml/experiments`);
  assert.equal(primeira.opcoes.method, "POST");
  assert.equal(
    primeira.opcoes.body,
    '{"experiment_type":"cancellation_classification"}'
  );
  assert.equal(
    segunda.opcoes.body,
    '{"experiment_type":"delivery_duration_regression"}'
  );
});

test("submissao envia a semente valida, inclusive 0 e o limite superior", async (t) => {
  const sementes = [0, 42, 4294967295];

  const fetchSimulado = simularFetch(t, sementes.map(() => respostaJson()));

  for (const random_seed of sementes) {
    await submitMLExperiment({
      experiment_type: "preparation_time_regression",
      random_seed
    });
  }

  sementes.forEach((semente, indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).opcoes.body,
      `{"experiment_type":"preparation_time_regression","random_seed":${semente}}`
    );
  });
});

test("submissao descarta campos alem de experiment_type e random_seed", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson()]);

  await submitMLExperiment({
    experiment_type: "cancellation_classification",
    random_seed: 7,
    status: "completed",
    experiment_id: "exp-forjado",
    hyperparameters: { max_depth: 3 }
  });

  assert.equal(
    chamada(fetchSimulado).opcoes.body,
    '{"experiment_type":"cancellation_classification","random_seed":7}'
  );
});

test("submissao rejeita semente invalida antes de chamar o fetch", async (t) => {
  const valores = [
    -1,
    1.5,
    2 ** 32,
    Number.MAX_SAFE_INTEGER,
    Number.NaN,
    Infinity,
    null,
    "42"
  ];

  await rejeitaSemFetch(
    t,
    valores.map((random_seed) => [
      `random_seed ${String(random_seed)}`,
      () =>
        submitMLExperiment({
          experiment_type: "cancellation_classification",
          random_seed
        })
    ]),
    MENSAGEM_SEMENTE
  );
});
