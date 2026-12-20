import assert from "node:assert/strict";
import { after, test } from "node:test";

/*
 * Contrato do transporte HTTP dos clientes de lib/ (A06, passo 2).
 *
 * lib/analysis-history.ts, lib/ml.ts e lib/evaluation.ts têm cada um a sua
 * cópia de getApiUrl, apiRequest, extractError e readJsonResponse. Estas
 * funções são privadas; o contrato é verificado pelas funções exportadas
 * que repassam a resposta de apiRequest sem conversão.
 *
 * Comportamento registrado a partir do código atual:
 * - URL base: NEXT_PUBLIC_API_URL, lida no carregamento do módulo; barras
 *   finais são removidas em cada chamada; variável ausente ou vazia lança
 *   erro antes de qualquer requisição.
 * - Opções do fetch: as do chamador, mais headers e cache: "no-store".
 *   Sem method explícito nas consultas (GET padrão do fetch).
 * - Content-Type: application/json somente quando há corpo.
 * - Status fora de 2xx: Error com detail (texto não vazio), senão
 *   detail.message (texto não vazio), senão a mensagem do chamador.
 *   O texto escolhido não é aparado.
 * - Corpo que não é JSON: tratado como null (sucesso devolve null; erro usa
 *   a mensagem do chamador).
 * - Falha do próprio fetch: propagada sem conversão.
 *
 * Filtros, caminhos, payloads e conversões de cada módulo ficam nos testes
 * específicos (passos 3, 4 e 5).
 */

const VARIAVEL = "NEXT_PUBLIC_API_URL";

// Domínio reservado (.invalid): nunca resolve, mesmo se o fetch simulado
// falhar em interceptar uma chamada.
const BASE_COM_BARRAS = "http://contrato-a.invalid/base//";
const BASE_NORMALIZADA = "http://contrato-a.invalid/base";
const BASE_SEM_BARRA = "http://contrato-b.invalid/base";

const MENSAGEM_SEM_URL = "A variável NEXT_PUBLIC_API_URL não está configurada.";

const FETCH_ORIGINAL = globalThis.fetch;

/*
 * Funções representativas de cada módulo. Todas repassam o resultado de
 * apiRequest sem conversão.
 */
const MODULOS = [
  {
    nome: "analysis-history",
    arquivo: "../lib/analysis-history.ts",
    consulta: {
      chamar: (modulo) => modulo.fetchAnalysisDetail("analise-1"),
      caminho: "/analyses/history/analise-1",
      mensagemPadrao: "Não foi possível recuperar os detalhes da análise."
    },
    comCorpo: {
      chamar: (modulo) => modulo.createAnalysisProject("Projeto contrato"),
      caminho: "/analysis-projects",
      metodo: "POST"
    },
    // Único módulo com método explícito sem corpo.
    metodoSemCorpo: {
      chamar: (modulo) => modulo.deleteAnalysisProject("projeto-1"),
      caminho: "/analysis-projects/projeto-1",
      metodo: "DELETE"
    }
  },
  {
    nome: "ml",
    arquivo: "../lib/ml.ts",
    consulta: {
      chamar: (modulo) => modulo.fetchMLHealth(),
      caminho: "/ml/health",
      mensagemPadrao:
        "Não foi possível consultar a disponibilidade do subsistema ML."
    },
    comCorpo: {
      chamar: (modulo) =>
        modulo.submitMLExperiment({
          experiment_type: "cancellation_classification"
        }),
      caminho: "/ml/experiments",
      metodo: "POST"
    }
  },
  {
    nome: "evaluation",
    arquivo: "../lib/evaluation.ts",
    consulta: {
      chamar: (modulo) => modulo.fetchBenchmarkDetail("benchmark-1"),
      caminho: "/evaluation/benchmarks/benchmark-1",
      mensagemPadrao: "Não foi possível recuperar os detalhes do benchmark."
    },
    comCorpo: {
      chamar: (modulo) =>
        modulo.compareBenchmarks({
          baseline_id: "benchmark-a",
          candidate_id: "benchmark-b"
        }),
      caminho: "/evaluation/benchmarks/compare",
      metodo: "POST"
    }
  }
];

/* ------------------------------------------------ Carga das instâncias */

/*
 * API_URL é lida uma única vez, no carregamento do módulo. Cada valor da
 * variável exige uma instância própria: o carregador ESM guarda os módulos
 * pela URL completa, e uma query string diferente produz outra instância.
 * O teste "carrega instancias independentes" confirma que isso ocorreu.
 */
async function carregarInstancia(arquivo, valor, instancia) {
  if (valor === undefined) {
    delete process.env[VARIAVEL];
  } else {
    process.env[VARIAVEL] = valor;
  }

  const url = new URL(arquivo, import.meta.url);
  url.searchParams.set("instancia", instancia);

  return import(url.href);
}

const variavelExistia = Object.hasOwn(process.env, VARIAVEL);
const valorOriginal = process.env[VARIAVEL];

try {
  for (const modulo of MODULOS) {
    modulo.comBarras = await carregarInstancia(
      modulo.arquivo,
      BASE_COM_BARRAS,
      "com-barras"
    );
    modulo.semBarra = await carregarInstancia(
      modulo.arquivo,
      BASE_SEM_BARRA,
      "sem-barra"
    );
    modulo.semUrl = await carregarInstancia(
      modulo.arquivo,
      undefined,
      "sem-url"
    );
    modulo.urlVazia = await carregarInstancia(
      modulo.arquivo,
      "",
      "url-vazia"
    );
  }
} finally {
  if (variavelExistia) {
    process.env[VARIAVEL] = valorOriginal;
  } else {
    delete process.env[VARIAVEL];
  }
}

/* ------------------------------------------------------- fetch simulado */

/*
 * Substitui globalThis.fetch durante um teste. Cada item da lista é uma
 * função que cria a Response da próxima chamada, ou um Error a lançar.
 * Chamadas além das previstas falham. O mock do contexto do teste é
 * restaurado ao fim do teste, inclusive quando ele falha.
 */
function simularFetch(t, respostas) {
  const fila = [...respostas];

  return t.mock.method(globalThis, "fetch", async (url) => {
    const proxima = fila.shift();

    if (proxima === undefined) {
      throw new Error(`Chamada de fetch não prevista: ${String(url)}`);
    }

    if (proxima instanceof Error) {
      throw proxima;
    }

    return proxima();
  });
}

function chamada(fetchSimulado, indice = 0) {
  const [url, opcoes] = fetchSimulado.mock.calls[indice].arguments;
  return { url, opcoes };
}

const respostaJson = (status, corpo) => () =>
  new Response(JSON.stringify(corpo), {
    status,
    headers: { "Content-Type": "application/json" }
  });

const respostaTexto = (status, corpo) => () =>
  new Response(corpo, { status });

after(() => {
  assert.equal(
    globalThis.fetch,
    FETCH_ORIGINAL,
    "globalThis.fetch não foi restaurado"
  );
});

/* -------------------------------------------------------------- Testes */

for (const modulo of MODULOS) {
  const { nome, consulta, comCorpo } = modulo;

  // Se as quatro cargas não fossem instâncias distintas, os testes de URL e
  // de variável ausente ou vazia perderiam o sentido; este teste torna isso
  // visível.
  test(`${nome}: carrega instancias independentes do modulo`, () => {
    const instancias = [
      modulo.comBarras,
      modulo.semBarra,
      modulo.semUrl,
      modulo.urlVazia
    ];

    for (let i = 0; i < instancias.length; i += 1) {
      for (let j = i + 1; j < instancias.length; j += 1) {
        assert.notEqual(instancias[i], instancias[j], `instancias ${i} e ${j}`);
      }
    }
  });

  test(`${nome}: remove as barras finais da URL base`, async (t) => {
    const fetchSimulado = simularFetch(t, [respostaJson(200, {})]);

    await consulta.chamar(modulo.comBarras);

    assert.equal(fetchSimulado.mock.callCount(), 1);
    assert.equal(
      chamada(fetchSimulado).url,
      `${BASE_NORMALIZADA}${consulta.caminho}`
    );
  });

  test(`${nome}: usa a URL base sem barra final como recebida`, async (t) => {
    const fetchSimulado = simularFetch(t, [respostaJson(200, {})]);

    await consulta.chamar(modulo.semBarra);

    assert.equal(fetchSimulado.mock.callCount(), 1);
    assert.equal(
      chamada(fetchSimulado).url,
      `${BASE_SEM_BARRA}${consulta.caminho}`
    );
  });

  test(`${nome}: variavel ausente ou vazia rejeita antes de chamar o fetch`, async (t) => {
    const fetchSimulado = simularFetch(t, []);

    const estados = [
      ["variavel ausente", modulo.semUrl],
      ["variavel vazia", modulo.urlVazia]
    ];

    for (const [estado, instancia] of estados) {
      await assert.rejects(
        consulta.chamar(instancia),
        { name: "Error", message: MENSAGEM_SEM_URL },
        `${estado}: consulta`
      );
      await assert.rejects(
        comCorpo.chamar(instancia),
        { name: "Error", message: MENSAGEM_SEM_URL },
        `${estado}: requisicao com corpo`
      );
    }

    assert.equal(fetchSimulado.mock.callCount(), 0);
  });

  test(`${nome}: consulta sem corpo usa GET padrao, sem Content-Type e com cache no-store`, async (t) => {
    const fetchSimulado = simularFetch(t, [respostaJson(200, {})]);

    await consulta.chamar(modulo.semBarra);

    const { opcoes } = chamada(fetchSimulado);

    assert.deepEqual(Object.keys(opcoes).sort(), ["cache", "headers"]);
    assert.equal(opcoes.method, undefined);
    assert.equal(opcoes.body, undefined);
    assert.deepEqual(opcoes.headers, {});
    assert.equal(opcoes.cache, "no-store");
  });

  test(`${nome}: requisicao com corpo envia Content-Type JSON e cache no-store`, async (t) => {
    const fetchSimulado = simularFetch(t, [respostaJson(200, {})]);

    await comCorpo.chamar(modulo.semBarra);

    const { url, opcoes } = chamada(fetchSimulado);

    assert.equal(fetchSimulado.mock.callCount(), 1);
    assert.equal(url, `${BASE_SEM_BARRA}${comCorpo.caminho}`);
    assert.deepEqual(Object.keys(opcoes).sort(), [
      "body",
      "cache",
      "headers",
      "method"
    ]);
    assert.equal(opcoes.method, comCorpo.metodo);
    assert.equal(typeof opcoes.body, "string");
    assert.deepEqual(opcoes.headers, { "Content-Type": "application/json" });
    assert.equal(opcoes.cache, "no-store");
  });

  if (modulo.metodoSemCorpo) {
    const { metodoSemCorpo } = modulo;

    test(`${nome}: metodo explicito sem corpo nao envia Content-Type`, async (t) => {
      const fetchSimulado = simularFetch(t, [respostaJson(200, {})]);

      await metodoSemCorpo.chamar(modulo.semBarra);

      const { url, opcoes } = chamada(fetchSimulado);

      assert.equal(url, `${BASE_SEM_BARRA}${metodoSemCorpo.caminho}`);
      assert.deepEqual(Object.keys(opcoes).sort(), [
        "cache",
        "headers",
        "method"
      ]);
      assert.equal(opcoes.method, metodoSemCorpo.metodo);
      assert.deepEqual(opcoes.headers, {});
      assert.equal(opcoes.cache, "no-store");
    });
  }

  test(`${nome}: sucesso devolve o JSON recebido sem conversao`, async (t) => {
    const corpo = { status: "ok", itens: [1, 2], aninhado: { valor: null } };
    simularFetch(t, [respostaJson(200, corpo)]);

    const resultado = await consulta.chamar(modulo.semBarra);

    assert.deepEqual(resultado, corpo);
  });

  test(`${nome}: sucesso com corpo vazio ou que nao e JSON devolve null`, async (t) => {
    const fetchSimulado = simularFetch(t, [
      () => new Response(null, { status: 204 }),
      respostaTexto(200, ""),
      respostaTexto(200, "ok")
    ]);

    assert.equal(await consulta.chamar(modulo.semBarra), null);
    assert.equal(await consulta.chamar(modulo.semBarra), null);
    assert.equal(await consulta.chamar(modulo.semBarra), null);
    assert.equal(fetchSimulado.mock.callCount(), 3);
  });

  test(`${nome}: status fora de 2xx usa detail em texto, sem aparar`, async (t) => {
    const status = [400, 404, 422, 429, 500, 503];
    const fetchSimulado = simularFetch(
      t,
      status.map((codigo) =>
        respostaJson(codigo, {
          detail: `  Falha ${codigo} simulada  `,
          message: "ignorada"
        })
      )
    );

    for (const codigo of status) {
      await assert.rejects(consulta.chamar(modulo.semBarra), {
        name: "Error",
        message: `  Falha ${codigo} simulada  `
      });
    }

    assert.equal(fetchSimulado.mock.callCount(), status.length);
  });

  test(`${nome}: detail em objeto usa detail.message`, async (t) => {
    simularFetch(t, [
      respostaJson(422, {
        detail: { message: "Mensagem estruturada", code: "invalid" }
      })
    ]);

    await assert.rejects(consulta.chamar(modulo.semBarra), {
      name: "Error",
      message: "Mensagem estruturada"
    });
  });

  test(`${nome}: sem detail utilizavel usa a mensagem do chamador`, async (t) => {
    const casos = [
      ["detail vazio", respostaJson(500, { detail: "" })],
      ["detail so com espacos", respostaJson(500, { detail: "   " })],
      ["detail.message vazio", respostaJson(500, { detail: { message: "" } })],
      ["detail.message so com espacos", respostaJson(500, { detail: { message: "  " } })],
      ["detail.message nao textual", respostaJson(500, { detail: { message: 42 } })],
      ["detail objeto sem message", respostaJson(500, { detail: {} })],
      ["detail lista", respostaJson(500, { detail: ["erro"] })],
      ["detail numerico", respostaJson(500, { detail: 42 })],
      ["detail nulo", respostaJson(500, { detail: null })],
      ["somente message no topo", respostaJson(500, { message: "no topo" })],
      ["objeto vazio", respostaJson(500, {})],
      ["JSON nulo", respostaJson(500, null)],
      ["texto que nao e JSON", respostaTexto(500, "Internal Server Error")],
      ["corpo vazio", respostaTexto(502, "")]
    ];

    const fetchSimulado = simularFetch(
      t,
      casos.map(([, resposta]) => resposta)
    );

    for (const [descricao] of casos) {
      await assert.rejects(
        consulta.chamar(modulo.semBarra),
        { name: "Error", message: consulta.mensagemPadrao },
        descricao
      );
    }

    assert.equal(fetchSimulado.mock.callCount(), casos.length);
  });

  test(`${nome}: falha do fetch e propagada sem conversao`, async (t) => {
    const falha = new TypeError("fetch failed");
    simularFetch(t, [falha]);

    await assert.rejects(consulta.chamar(modulo.semBarra), (erro) => {
      assert.equal(erro, falha);
      return true;
    });
  });
}
