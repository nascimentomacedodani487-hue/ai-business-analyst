import assert from "node:assert/strict";
import { test } from "node:test";

import { parseRandomSeed } from "../lib/ml.ts";

/*
 * Testes de parseRandomSeed (lib/ml.ts), correção B06.
 *
 * Regras do campo "Random seed" do formulário de experimentos ML:
 * - vazio ou só espaços: omitted (random_seed não é enviado; o backend
 *   aplica o padrão 42);
 * - inteiro decimal sem sinal entre 0 e 4294967295: valid, com o valor;
 * - qualquer outra entrada: invalid, sem conversão.
 */

const MAX_RANDOM_SEED = 4294967295;

const OMITTED = { status: "omitted" };
const INVALID = { status: "invalid" };
const valid = (value) => ({ status: "valid", value });

test("campo vazio ou so com espacos resulta em omitted, nunca em zero", () => {
  for (const raw of ["", " ", "   ", "\t", "\n", "\r\n", " \t\n "]) {
    assert.deepEqual(parseRandomSeed(raw), OMITTED, JSON.stringify(raw));
  }
});

test("zero explicito e valido e preservado como 0", () => {
  assert.deepEqual(parseRandomSeed("0"), valid(0));
  assert.deepEqual(parseRandomSeed("000"), valid(0));
});

test("aceita inteiros dentro do intervalo, inclusive o limite superior", () => {
  assert.deepEqual(parseRandomSeed("1"), valid(1));
  assert.deepEqual(parseRandomSeed("42"), valid(42));
  assert.deepEqual(parseRandomSeed("123456"), valid(123456));
  assert.deepEqual(
    parseRandomSeed("4294967295"),
    valid(MAX_RANDOM_SEED)
  );
});

test("remove espacos nas extremidades de um numero valido", () => {
  assert.deepEqual(parseRandomSeed(" 7 "), valid(7));
  assert.deepEqual(parseRandomSeed("\t42\n"), valid(42));
  assert.deepEqual(parseRandomSeed("  0  "), valid(0));
});

test("aceita zeros a esquerda", () => {
  assert.deepEqual(parseRandomSeed("007"), valid(7));
  assert.deepEqual(parseRandomSeed("0042"), valid(42));
  assert.deepEqual(
    parseRandomSeed("04294967295"),
    valid(MAX_RANDOM_SEED)
  );
});

test("rejeita sinais, inclusive -0 e +1", () => {
  for (const raw of ["-1", "-0", "+1", "+0", "-42"]) {
    assert.deepEqual(parseRandomSeed(raw), INVALID, raw);
  }
});

test("rejeita decimais e notacao cientifica, sem conversao", () => {
  for (const raw of ["1.0", "1.5", "0.0", ".5", "5.", "1e3", "1E3", "1e-3"]) {
    assert.deepEqual(parseRandomSeed(raw), INVALID, raw);
  }
});

test("rejeita texto, espacos internos e outras bases numericas", () => {
  for (const raw of ["abc", "42abc", "1 0", "4 2", "0x10", "0b1", "Infinity", "NaN"]) {
    assert.deepEqual(parseRandomSeed(raw), INVALID, raw);
  }
});

test("rejeita valores acima do limite, inclusive muito acima", () => {
  for (const raw of [
    "4294967296",
    "9007199254740991",
    "9007199254740993",
    "99999999999999999999",
    "1".repeat(400)
  ]) {
    assert.deepEqual(parseRandomSeed(raw), INVALID, raw.slice(0, 30));
  }
});

test("entrada nao textual em tempo de execucao resulta em invalid", () => {
  for (const raw of [undefined, null, 0, 42, true, {}, []]) {
    assert.deepEqual(parseRandomSeed(raw), INVALID, String(raw));
  }
});

test("retorna objetos novos e somente com os campos previstos", () => {
  const first = parseRandomSeed("42");
  const second = parseRandomSeed("42");

  assert.notEqual(first, second);
  assert.deepEqual(Object.keys(first).sort(), ["status", "value"]);
  assert.deepEqual(Object.keys(parseRandomSeed("")), ["status"]);
  assert.deepEqual(Object.keys(parseRandomSeed("abc")), ["status"]);
});
