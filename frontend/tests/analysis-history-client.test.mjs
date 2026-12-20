import assert from "node:assert/strict";
import { after, test } from "node:test";

/*
 * Cliente de histórico e projetos de lib/analysis-history.ts (A06, passo 3).
 *
 * Cobre a montagem das requisições (caminhos, parâmetros, codificação,
 * métodos e corpos) e a conversão das respostas feitas pelo próprio módulo:
 * mapHistoryRecord, total/has_more e a lista de projetos.
 *
 * Ficam fora deste arquivo:
 * - o transporte comum (URL base, cache: "no-store", Content-Type,
 *   mensagens de erro, respostas sem JSON), já coberto por
 *   api-client-contract.test.mjs;
 * - restoreAnalysis, coberta por restore-analysis.test.mjs.
 */

const VARIAVEL = "NEXT_PUBLIC_API_URL";

// Domínio reservado (.invalid): nunca resolve.
const BASE = "http://historico.invalid";

const FETCH_ORIGINAL = globalThis.fetch;

/*
 * API_URL é lida no carregamento do módulo: a variável é definida antes do
 * import dinâmico e restaurada em seguida.
 */
const variavelExistia = Object.hasOwn(process.env, VARIAVEL);
const valorOriginal = process.env[VARIAVEL];

process.env[VARIAVEL] = BASE;

let historico;

try {
  historico = await import("../lib/analysis-history.ts");
} finally {
  if (variavelExistia) {
    process.env[VARIAVEL] = valorOriginal;
  } else {
    delete process.env[VARIAVEL];
  }
}

const {
  fetchAnalysisHistory,
  fetchAnalysisDetail,
  renameAnalysis,
  setAnalysisPinned,
  setAnalysisLocked,
  setAnalysisArchived,
  moveAnalysisToProject,
  deleteAnalysis,
  fetchAnalysisProjects,
  createAnalysisProject,
  renameAnalysisProject,
  deleteAnalysisProject
} = historico;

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

const respostaJson = (corpo, status = 200) => () =>
  new Response(JSON.stringify(corpo), {
    status,
    headers: { "Content-Type": "application/json" }
  });

after(() => {
  assert.equal(
    globalThis.fetch,
    FETCH_ORIGINAL,
    "globalThis.fetch não foi restaurado"
  );
});

/* ------------------------------------------------------------- Dados */

// Sem fuso horário: interpretado e formatado no horário local, o que torna
// o resultado independente do fuso da máquina.
const CRIADO_EM = "2026-11-08T12:15:00";
const TIMESTAMP_ESPERADO = /^08\/11\/2026,? 12:15$/;

function registro(overrides = {}) {
  return {
    analysis_id: "analise-1",
    created_at: CRIADO_EM,
    question: "Qual foi a receita por cidade?",
    status: "success",
    total_time_ms: 1234,
    cache_hit: false,
    ...overrides
  };
}

function consulta(status, failureType = null) {
  return {
    id: `consulta-${status}`,
    objective: "Objetivo",
    question: "Pergunta",
    status,
    failure_type: failureType,
    sql: null,
    results: [],
    total_results: 0,
    chart: null,
    error: null,
    metrics: {}
  };
}

async function carregarPagina(t, corpo) {
  simularFetch(t, [respostaJson(corpo)]);
  return fetchAnalysisHistory();
}

// Identificador com caracteres que exigem codificação no caminho.
const ID_ESPECIAL = "id/ç ?#%";
const ID_CODIFICADO = "id%2F%C3%A7%20%3F%23%25";

/* ------------------------------------------------------- Exportações */

test("expoe exatamente as funcoes previstas", () => {
  assert.deepEqual(Object.keys(historico).sort(), [
    "createAnalysisProject",
    "deleteAnalysis",
    "deleteAnalysisProject",
    "fetchAnalysisDetail",
    "fetchAnalysisHistory",
    "fetchAnalysisProjects",
    "moveAnalysisToProject",
    "renameAnalysis",
    "renameAnalysisProject",
    "restoreAnalysis",
    "setAnalysisArchived",
    "setAnalysisLocked",
    "setAnalysisPinned"
  ]);
});

/* -------------------------------------- Histórico: montagem da consulta */

test("historico sem argumentos usa limit 50 e offset 0", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson({ items: [] })]);

  await fetchAnalysisHistory();

  const { url, opcoes } = chamada(fetchSimulado);

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(url, `${BASE}/analyses/history?limit=50&offset=0`);
  assert.equal(opcoes.method, undefined);
  assert.equal(opcoes.body, undefined);
});

test("historico usa o limit e o offset informados", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson({ items: [] })]);

  await fetchAnalysisHistory(10, 20);

  assert.equal(
    chamada(fetchSimulado).url,
    `${BASE}/analyses/history?limit=10&offset=20`
  );
});

test("historico envia todos os filtros, na ordem e codificados", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson({ items: [] })]);

  await fetchAnalysisHistory(10, 0, {
    status: "failure",
    search: "  receita São Paulo & 50%  ",
    include_archived: true,
    project_id: "proj/1 a"
  });

  assert.equal(
    chamada(fetchSimulado).url,
    `${BASE}/analyses/history?limit=10&offset=0` +
      "&status=failure" +
      "&search=receita+S%C3%A3o+Paulo+%26+50%25" +
      "&include_archived=true" +
      "&project_id=proj%2F1+a"
  );
});

test("historico omite filtros ausentes, vazios ou falsos", async (t) => {
  const variantes = [
    {},
    { status: undefined, search: undefined, project_id: undefined },
    { status: "", search: "", include_archived: false, project_id: "" },
    { search: "   \t ", include_archived: false, project_id: null }
  ];

  const fetchSimulado = simularFetch(
    t,
    variantes.map(() => respostaJson({ items: [] }))
  );

  for (const filtros of variantes) {
    await fetchAnalysisHistory(10, 0, filtros);
  }

  assert.equal(fetchSimulado.mock.callCount(), variantes.length);

  variantes.forEach((filtros, indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).url,
      `${BASE}/analyses/history?limit=10&offset=0`,
      JSON.stringify(filtros)
    );
  });
});

/* ----------------------------------- Histórico: conversão dos registros */

test("converte um registro completo para HistoryItem", async (t) => {
  const pagina = await carregarPagina(t, {
    items: [
      registro({
        title: "Receita por cidade",
        provider: "gemini",
        model: "gemini-2.5-flash",
        cache_hit: true,
        error_type: "mock_error",
        error_message: "Falha simulada",
        is_pinned: true,
        is_locked: true,
        is_archived: true,
        project_id: "proj-1",
        queries: [consulta("success"), consulta("failure")]
      })
    ],
    pagination: { total: 1, has_more: false }
  });

  assert.equal(pagina.items.length, 1);

  const { timestamp, ...resto } = pagina.items[0];

  assert.match(timestamp, TIMESTAMP_ESPERADO);
  assert.deepEqual(resto, {
    analysis_id: "analise-1",
    question: "Qual foi a receita por cidade?",
    title: "Receita por cidade",
    provider: "gemini",
    model: "gemini-2.5-flash",
    total_time_ms: 1234,
    cache_hit: true,
    status: "success",
    partial_success: true,
    error_type: "mock_error",
    error_message: "Falha simulada",
    is_pinned: true,
    is_locked: true,
    is_archived: true,
    project_id: "proj-1"
  });
});

test("registro antigo sem campos opcionais recebe nulos e falsos", async (t) => {
  const pagina = await carregarPagina(t, { items: [registro()] });

  const { timestamp, ...resto } = pagina.items[0];

  assert.match(timestamp, TIMESTAMP_ESPERADO);
  assert.deepEqual(resto, {
    analysis_id: "analise-1",
    question: "Qual foi a receita por cidade?",
    title: null,
    provider: null,
    model: null,
    total_time_ms: 1234,
    cache_hit: false,
    status: "success",
    partial_success: false,
    error_type: null,
    error_message: null,
    is_pinned: false,
    is_locked: false,
    is_archived: false,
    project_id: null
  });
});

test("converte fixado, bloqueado e arquivado para booleano", async (t) => {
  const valores = [true, false, undefined, null, 1, 0, "sim", ""];

  const pagina = await carregarPagina(t, {
    items: valores.map((valor) =>
      registro({ is_pinned: valor, is_locked: valor, is_archived: valor })
    )
  });

  valores.forEach((valor, indice) => {
    const item = pagina.items[indice];
    const esperado = Boolean(valor);

    assert.equal(item.is_pinned, esperado, `is_pinned: ${String(valor)}`);
    assert.equal(item.is_locked, esperado, `is_locked: ${String(valor)}`);
    assert.equal(item.is_archived, esperado, `is_archived: ${String(valor)}`);
  });
});

test("partial_success exige sucesso e falha ou consulta nao suportada", async (t) => {
  const casos = [
    ["sem consultas", undefined, false],
    ["consultas nulas", null, false],
    ["lista vazia", [], false],
    ["somente sucesso", [consulta("success"), consulta("success")], false],
    ["somente falhas", [consulta("failure"), consulta("failure")], false],
    ["sucesso e falha", [consulta("success"), consulta("failure")], true],
    [
      "sucesso e nao suportada",
      [consulta("success"), consulta("failure", "unsupported_capability")],
      true
    ],
    [
      "somente nao suportada",
      [consulta("failure", "unsupported_capability")],
      false
    ]
  ];

  const pagina = await carregarPagina(t, {
    items: casos.map(([, queries]) => registro({ queries }))
  });

  casos.forEach(([descricao, , esperado], indice) => {
    assert.equal(pagina.items[indice].partial_success, esperado, descricao);
  });
});

test("timestamp formatado em pt-BR e data invalida preservada", async (t) => {
  const pagina = await carregarPagina(t, {
    items: [
      registro(),
      registro({ created_at: "data-invalida" }),
      registro({ created_at: "" })
    ]
  });

  assert.match(pagina.items[0].timestamp, TIMESTAMP_ESPERADO);
  assert.equal(pagina.items[1].timestamp, "data-invalida");
  assert.equal(pagina.items[2].timestamp, "");
});

/* ------------------------------------- Histórico: total e has_more */

test("total e has_more de pagination tem prioridade", async (t) => {
  const pagina = await carregarPagina(t, {
    items: [registro(), registro({ analysis_id: "analise-2" })],
    pagination: { total: 0, has_more: false },
    total: 99,
    has_more: true
  });

  assert.equal(pagina.items.length, 2);
  assert.equal(pagina.total, 0);
  assert.equal(pagina.has_more, false);
});

test("sem pagination usa total e has_more do nivel superior", async (t) => {
  const pagina = await carregarPagina(t, {
    items: [registro()],
    total: 42,
    has_more: true
  });

  assert.equal(pagina.total, 42);
  assert.equal(pagina.has_more, true);
});

test("valores invalidos caem para o nivel superior e depois para a lista", async (t) => {
  const respostas = [
    {
      items: [registro()],
      pagination: { total: "10", has_more: "true" },
      total: 7,
      has_more: 1
    },
    {
      items: [registro(), registro()],
      pagination: { total: null, has_more: null }
    },
    {
      items: [registro(), registro(), registro()],
      total: "3",
      has_more: "nao"
    }
  ];

  const fetchSimulado = simularFetch(t, respostas.map((corpo) => respostaJson(corpo)));

  const primeira = await fetchAnalysisHistory();
  const segunda = await fetchAnalysisHistory();
  const terceira = await fetchAnalysisHistory();

  assert.equal(fetchSimulado.mock.callCount(), 3);

  // total textual em pagination é ignorado; has_more vem de Boolean(1).
  assert.equal(primeira.total, 7);
  assert.equal(primeira.has_more, true);

  // Sem totais numéricos: total é a quantidade de itens; has_more é false.
  assert.equal(segunda.total, 2);
  assert.equal(segunda.has_more, false);

  // total textual no nível superior também é ignorado; has_more vem de
  // Boolean("nao"), que é true.
  assert.equal(terceira.total, 3);
  assert.equal(terceira.has_more, true);
});

test("items ausente ou que nao e lista resulta em pagina vazia", async (t) => {
  const respostas = [{}, { items: null }, { items: {} }, { items: "registro" }];

  const fetchSimulado = simularFetch(t, respostas.map((corpo) => respostaJson(corpo)));

  for (const corpo of respostas) {
    const pagina = await fetchAnalysisHistory();

    assert.deepEqual(pagina, { items: [], total: 0, has_more: false }, JSON.stringify(corpo));
  }

  assert.equal(fetchSimulado.mock.callCount(), respostas.length);
});

/* ------------------------------------------------------------ Detalhe */

test("detalhe codifica o identificador no caminho e usa GET", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson(registro())]);

  await fetchAnalysisDetail(ID_ESPECIAL);

  const { url, opcoes } = chamada(fetchSimulado);

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(url, `${BASE}/analyses/history/${ID_CODIFICADO}`);
  assert.equal(opcoes.method, undefined);
  assert.equal(opcoes.body, undefined);
});

/* ----------------------------------------------------- Ações de análise */

/*
 * Cada ação: caminho com o identificador codificado, método e corpo exato.
 * Os valores do corpo são enviados como recebidos, sem aparar.
 */
const ACOES = [
  {
    descricao: "renomeia a analise sem aparar o titulo",
    executar: () => renameAnalysis(ID_ESPECIAL, "  Novo título  "),
    caminho: `/analyses/history/${ID_CODIFICADO}/title`,
    metodo: "PATCH",
    corpo: '{"title":"  Novo título  "}'
  },
  {
    descricao: "fixa a analise",
    executar: () => setAnalysisPinned(ID_ESPECIAL, true),
    caminho: `/analyses/history/${ID_CODIFICADO}/pin`,
    metodo: "PATCH",
    corpo: '{"enabled":true}'
  },
  {
    descricao: "desafixa a analise",
    executar: () => setAnalysisPinned(ID_ESPECIAL, false),
    caminho: `/analyses/history/${ID_CODIFICADO}/pin`,
    metodo: "PATCH",
    corpo: '{"enabled":false}'
  },
  {
    descricao: "bloqueia a analise",
    executar: () => setAnalysisLocked(ID_ESPECIAL, true),
    caminho: `/analyses/history/${ID_CODIFICADO}/lock`,
    metodo: "PATCH",
    corpo: '{"enabled":true}'
  },
  {
    descricao: "desbloqueia a analise",
    executar: () => setAnalysisLocked(ID_ESPECIAL, false),
    caminho: `/analyses/history/${ID_CODIFICADO}/lock`,
    metodo: "PATCH",
    corpo: '{"enabled":false}'
  },
  {
    descricao: "arquiva a analise",
    executar: () => setAnalysisArchived(ID_ESPECIAL, true),
    caminho: `/analyses/history/${ID_CODIFICADO}/archive`,
    metodo: "PATCH",
    corpo: '{"enabled":true}'
  },
  {
    descricao: "restaura a analise arquivada",
    executar: () => setAnalysisArchived(ID_ESPECIAL, false),
    caminho: `/analyses/history/${ID_CODIFICADO}/archive`,
    metodo: "PATCH",
    corpo: '{"enabled":false}'
  },
  {
    descricao: "move a analise para um projeto",
    executar: () => moveAnalysisToProject(ID_ESPECIAL, "proj/1"),
    caminho: `/analyses/history/${ID_CODIFICADO}/project`,
    metodo: "PATCH",
    corpo: '{"project_id":"proj/1"}'
  },
  {
    descricao: "remove a analise do projeto com null",
    executar: () => moveAnalysisToProject(ID_ESPECIAL, null),
    caminho: `/analyses/history/${ID_CODIFICADO}/project`,
    metodo: "PATCH",
    corpo: '{"project_id":null}'
  },
  {
    descricao: "exclui a analise sem corpo",
    executar: () => deleteAnalysis(ID_ESPECIAL),
    caminho: `/analyses/history/${ID_CODIFICADO}`,
    metodo: "DELETE",
    corpo: undefined
  }
];

for (const acao of ACOES) {
  test(`acao: ${acao.descricao}`, async (t) => {
    const fetchSimulado = simularFetch(t, [respostaJson({ message: "ok" })]);

    await acao.executar();

    const { url, opcoes } = chamada(fetchSimulado);

    assert.equal(fetchSimulado.mock.callCount(), 1);
    assert.equal(url, `${BASE}${acao.caminho}`);
    assert.equal(opcoes.method, acao.metodo);
    assert.equal(opcoes.body, acao.corpo);
  });
}

/* ------------------------------------------------------------ Projetos */

test("lista projetos com GET e devolve os itens recebidos", async (t) => {
  const itens = [
    {
      project_id: "proj-1",
      name: "Projeto A",
      description: "",
      created_at: CRIADO_EM,
      updated_at: null,
      analysis_count: 3
    },
    { project_id: "proj-2", name: "Projeto B", created_at: CRIADO_EM }
  ];

  const fetchSimulado = simularFetch(t, [respostaJson({ items: itens })]);

  const projetos = await fetchAnalysisProjects();

  const { url, opcoes } = chamada(fetchSimulado);

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(url, `${BASE}/analysis-projects`);
  assert.equal(opcoes.method, undefined);
  assert.equal(opcoes.body, undefined);
  assert.deepEqual(projetos, itens);
});

test("lista de projetos ausente ou que nao e lista resulta em lista vazia", async (t) => {
  const respostas = [{}, { items: null }, { items: {} }, { items: "proj-1" }];

  const fetchSimulado = simularFetch(t, respostas.map((corpo) => respostaJson(corpo)));

  for (const corpo of respostas) {
    assert.deepEqual(await fetchAnalysisProjects(), [], JSON.stringify(corpo));
  }

  assert.equal(fetchSimulado.mock.callCount(), respostas.length);
});

test("cria projeto com nome e descricao enviados sem aparar", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson({ project_id: "proj-novo" })]);

  await createAnalysisProject("  Projeto C  ", "  Descrição  ");

  const { url, opcoes } = chamada(fetchSimulado);

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(url, `${BASE}/analysis-projects`);
  assert.equal(opcoes.method, "POST");
  assert.equal(opcoes.body, '{"name":"  Projeto C  ","description":"  Descrição  "}');
});

test("cria projeto sem descricao enviando descricao vazia", async (t) => {
  const fetchSimulado = simularFetch(t, [
    respostaJson({ project_id: "proj-novo" }),
    respostaJson({ project_id: "proj-novo" })
  ]);

  await createAnalysisProject("Projeto D");
  await createAnalysisProject("Projeto D", undefined);

  assert.equal(fetchSimulado.mock.callCount(), 2);

  for (const indice of [0, 1]) {
    assert.equal(
      chamada(fetchSimulado, indice).opcoes.body,
      '{"name":"Projeto D","description":""}'
    );
  }
});

test("renomeia projeto codificando o identificador", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson({ message: "ok" })]);

  await renameAnalysisProject(ID_ESPECIAL, "  Projeto E  ");

  const { url, opcoes } = chamada(fetchSimulado);

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(url, `${BASE}/analysis-projects/${ID_CODIFICADO}`);
  assert.equal(opcoes.method, "PATCH");
  assert.equal(opcoes.body, '{"name":"  Projeto E  "}');
});

test("exclui projeto codificando o identificador e sem corpo", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson({ message: "ok" })]);

  await deleteAnalysisProject(ID_ESPECIAL);

  const { url, opcoes } = chamada(fetchSimulado);

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(url, `${BASE}/analysis-projects/${ID_CODIFICADO}`);
  assert.equal(opcoes.method, "DELETE");
  assert.equal(opcoes.body, undefined);
});
