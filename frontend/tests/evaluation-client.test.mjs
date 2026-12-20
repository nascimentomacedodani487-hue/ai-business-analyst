import assert from "node:assert/strict";
import { after, test } from "node:test";

/*
 * Cliente de avaliação de lib/evaluation.ts (A06, passo 5).
 *
 * Cobre o que é específico deste módulo: parâmetros do histórico de
 * benchmarks, codificação do identificador no detalhe, corpo da comparação
 * e as validações feitas antes da requisição.
 *
 * Fica fora deste arquivo o transporte comum (URL base, cache: "no-store",
 * Content-Type, mensagens de erro HTTP, respostas sem JSON, repasse da
 * resposta e o caminho e o método da comparação), já coberto por
 * api-client-contract.test.mjs.
 *
 * O módulo não converte respostas: as três funções devolvem o JSON recebido.
 */

const VARIAVEL = "NEXT_PUBLIC_API_URL";

// Domínio reservado (.invalid): nunca resolve.
const BASE = "http://avaliacao.invalid";

const FETCH_ORIGINAL = globalThis.fetch;

/*
 * API_URL é lida no carregamento do módulo: a variável é definida antes do
 * import dinâmico e restaurada em seguida.
 */
const variavelExistia = Object.hasOwn(process.env, VARIAVEL);
const valorOriginal = process.env[VARIAVEL];

process.env[VARIAVEL] = BASE;

let avaliacao;

try {
  avaliacao = await import("../lib/evaluation.ts");
} finally {
  if (variavelExistia) {
    process.env[VARIAVEL] = valorOriginal;
  } else {
    delete process.env[VARIAVEL];
  }
}

const { fetchBenchmarkHistory, fetchBenchmarkDetail, compareBenchmarks } =
  avaliacao;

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

after(() => {
  assert.equal(
    globalThis.fetch,
    FETCH_ORIGINAL,
    "globalThis.fetch não foi restaurado"
  );
});

/* -------------------------------------------------------------- Dados */

const MENSAGEM_ID_VAZIO = "O identificador do benchmark não pode ser vazio.";
const MENSAGEM_COMPARACAO_INCOMPLETA =
  "Selecione os dois benchmarks para comparação.";

const VAZIOS = ["", " ", "\t\n "];

/* -------------------------------------------------------- Exportações */

test("expoe exatamente as funcoes previstas", () => {
  assert.deepEqual(Object.keys(avaliacao).sort(), [
    "compareBenchmarks",
    "fetchBenchmarkDetail",
    "fetchBenchmarkHistory"
  ]);
});

/* -------------------------------------------- Histórico de benchmarks */

test("historico sem filtros usa limit 20 e offset 0, inclusive com null", async (t) => {
  const variantes = [undefined, {}, { limit: null, offset: null }];

  const fetchSimulado = simularFetch(
    t,
    variantes.map(() => respostaJson({ items: [] }))
  );

  for (const filtros of variantes) {
    await fetchBenchmarkHistory(filtros);
  }

  assert.equal(fetchSimulado.mock.callCount(), variantes.length);

  variantes.forEach((filtros, indice) => {
    const { url, opcoes } = chamada(fetchSimulado, indice);

    assert.equal(
      url,
      `${BASE}/evaluation/benchmarks?limit=20&offset=0`,
      JSON.stringify(filtros)
    );
    assert.equal(opcoes.method, undefined);
    assert.equal(opcoes.body, undefined);
  });
});

test("historico usa limit e offset informados", async (t) => {
  const casos = [
    [{ limit: 5, offset: 40 }, "limit=5&offset=40"],
    [{ limit: 100, offset: 0 }, "limit=100&offset=0"]
  ];

  const fetchSimulado = simularFetch(t, casos.map(() => respostaJson()));

  for (const [filtros] of casos) {
    await fetchBenchmarkHistory(filtros);
  }

  assert.equal(fetchSimulado.mock.callCount(), casos.length);

  casos.forEach(([, consulta], indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).url,
      `${BASE}/evaluation/benchmarks?${consulta}`
    );
  });
});

test("historico envia provider, model e dataset_sha256 aparados, na ordem e codificados", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson()]);

  await fetchBenchmarkHistory({
    limit: 10,
    offset: 0,
    provider: "  anthropic ",
    model: " modelo & ç ",
    dataset_sha256: "\tabc123def\n"
  });

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(
    chamada(fetchSimulado).url,
    `${BASE}/evaluation/benchmarks?limit=10&offset=0` +
      "&provider=anthropic" +
      "&model=modelo+%26+%C3%A7" +
      "&dataset_sha256=abc123def"
  );
});

test("historico omite filtros ausentes, vazios ou so com espacos", async (t) => {
  const variantes = [
    { provider: undefined, model: undefined, dataset_sha256: undefined },
    { provider: "", model: "", dataset_sha256: "" },
    { provider: "   ", model: "\t", dataset_sha256: "\n " }
  ];

  const fetchSimulado = simularFetch(t, variantes.map(() => respostaJson()));

  for (const filtros of variantes) {
    await fetchBenchmarkHistory(filtros);
  }

  assert.equal(fetchSimulado.mock.callCount(), variantes.length);

  variantes.forEach((filtros, indice) => {
    assert.equal(
      chamada(fetchSimulado, indice).url,
      `${BASE}/evaluation/benchmarks?limit=20&offset=0`,
      JSON.stringify(filtros)
    );
  });
});

/* ------------------------------------------------ Detalhe do benchmark */

test("detalhe codifica o identificador no caminho e usa GET", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson()]);

  // Sem espaços nas extremidades: o identificador é validado aparado, mas
  // enviado sem aparar. Esse comportamento está em aberto e não é fixado
  // aqui.
  await fetchBenchmarkDetail("bench/ç?#%1");

  const { url, opcoes } = chamada(fetchSimulado);

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(url, `${BASE}/evaluation/benchmarks/bench%2F%C3%A7%3F%23%251`);
  assert.equal(opcoes.method, undefined);
  assert.equal(opcoes.body, undefined);
});

test("detalhe com identificador vazio rejeita antes de chamar o fetch", async (t) => {
  const fetchSimulado = simularFetch(t, []);

  for (const id of VAZIOS) {
    await assert.rejects(
      fetchBenchmarkDetail(id),
      { name: "Error", message: MENSAGEM_ID_VAZIO },
      JSON.stringify(id)
    );
  }

  assert.equal(fetchSimulado.mock.callCount(), 0);
});

/* ------------------------------------------------ Comparação de benchmarks */

// Identificadores sem espaços nas extremidades, pelo mesmo motivo do
// detalhe: a validação apara, mas o corpo leva o valor original.
test("comparacao envia os dois identificadores no corpo, sem codificacao", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson()]);

  await compareBenchmarks({
    baseline_id: "bench/a-ç",
    candidate_id: "bench?b#2"
  });

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(
    chamada(fetchSimulado).opcoes.body,
    '{"baseline_id":"bench/a-ç","candidate_id":"bench?b#2"}'
  );
});

test("comparacao descarta campos alem de baseline_id e candidate_id", async (t) => {
  const fetchSimulado = simularFetch(t, [respostaJson()]);

  await compareBenchmarks({
    baseline_id: "bench-a",
    candidate_id: "bench-b",
    threshold: 0.5,
    providers: ["openai"]
  });

  assert.equal(fetchSimulado.mock.callCount(), 1);
  assert.equal(
    chamada(fetchSimulado).opcoes.body,
    '{"baseline_id":"bench-a","candidate_id":"bench-b"}'
  );
});

test("comparacao com identificador vazio rejeita antes de chamar o fetch", async (t) => {
  const casos = [
    ["ambos vazios", { baseline_id: "", candidate_id: "" }],
    ...VAZIOS.map((vazio) => [
      `baseline ${JSON.stringify(vazio)}`,
      { baseline_id: vazio, candidate_id: "bench-b" }
    ]),
    ...VAZIOS.map((vazio) => [
      `candidate ${JSON.stringify(vazio)}`,
      { baseline_id: "bench-a", candidate_id: vazio }
    ])
  ];

  const fetchSimulado = simularFetch(t, []);

  for (const [descricao, pedido] of casos) {
    await assert.rejects(
      compareBenchmarks(pedido),
      { name: "Error", message: MENSAGEM_COMPARACAO_INCOMPLETA },
      descricao
    );
  }

  assert.equal(fetchSimulado.mock.callCount(), 0);
});
