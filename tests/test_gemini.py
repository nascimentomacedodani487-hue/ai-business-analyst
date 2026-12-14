from types import SimpleNamespace

import pytest

from ai_analyst.llm.base import (
    LLMError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from ai_analyst.llm.gemini import DEFAULT_MODEL, GeminiClient


class FakeHTTPError(Exception):
    """Simula um erro HTTP retornado pelo provedor."""

    def __init__(self, message, code=None, status_code=None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def create_gemini(monkeypatch, error=None, response_text=None):
    """Cria um GeminiClient com SDK simulado."""

    class FakeModels:
        def generate_content(self, **kwargs):
            if error is not None:
                raise error

            return SimpleNamespace(text=response_text)

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-api-key")

    monkeypatch.setattr(
        "ai_analyst.llm.gemini.genai.Client",
        FakeClient,
    )

    return GeminiClient()


def test_gemini_uses_gemini_35_flash_lite():
    """Verifica o modelo padrão definido para o cliente Gemini."""

    assert DEFAULT_MODEL == "gemini-3.5-flash-lite"


def test_gemini_connection(monkeypatch):
    """Testa a comunicação com o SDK sem chamar a API real."""

    calls = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.update(kwargs)

            return SimpleNamespace(text="Sou o AI Business Analyst.")

    class FakeClient:
        def __init__(self, api_key):
            calls["api_key"] = api_key
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-api-key")

    monkeypatch.setattr(
        "ai_analyst.llm.gemini.genai.Client",
        FakeClient,
    )

    gemini = GeminiClient()

    response = gemini.generate_response(
        user_prompt="Explique brevemente qual é sua função.",
        system_prompt="Você é um analista de negócios.",
    )

    assert isinstance(response, str)
    assert response == "Sou o AI Business Analyst."

    assert calls["api_key"] == "fake-api-key"
    assert calls["model"] == DEFAULT_MODEL
    assert calls["contents"] == ("Explique brevemente qual é sua função.")

    config = calls["config"]

    assert config.system_instruction == ("Você é um analista de negócios.")
    assert config.max_output_tokens == 512

    # Gemini 3.5 Flash-Lite utiliza os parâmetros padrão do modelo.
    assert config.temperature is None
    assert config.thinking_config is None


def test_gemini_rejects_missing_api_key(monkeypatch):
    """Verifica se o cliente rejeita uma chave ausente."""

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClient()


def test_gemini_rejects_empty_response(monkeypatch):
    """Verifica o tratamento de respostas vazias do Gemini."""

    gemini = create_gemini(
        monkeypatch,
        response_text=None,
    )

    with pytest.raises(LLMResponseError, match="resposta vazia"):
        gemini.generate_response(
            user_prompt="Teste",
            system_prompt="Instruções",
        )


def test_gemini_rejects_whitespace_response(monkeypatch):
    """Verifica se respostas contendo apenas espaços são rejeitadas."""

    gemini = create_gemini(
        monkeypatch,
        response_text="   ",
    )

    with pytest.raises(LLMResponseError, match="resposta vazia"):
        gemini.generate_response(
            user_prompt="Teste",
            system_prompt="Instruções",
        )


def test_gemini_maps_rate_limit_error(monkeypatch):
    """Converte HTTP 429 em erro padronizado de limite."""

    error = FakeHTTPError(
        "Quota exceeded",
        code=429,
    )

    gemini = create_gemini(monkeypatch, error=error)

    with pytest.raises(LLMRateLimitError) as captured:
        gemini.generate_response("Teste", "Instruções")

    assert captured.value.__cause__ is error


@pytest.mark.parametrize(
    "status_code",
    [500, 502, 503, 504],
)
def test_gemini_maps_server_errors(monkeypatch, status_code):
    """Converte erros temporários do servidor em erro do provedor."""

    error = FakeHTTPError(
        "Server unavailable",
        code=status_code,
    )

    gemini = create_gemini(monkeypatch, error=error)

    with pytest.raises(LLMProviderError) as captured:
        gemini.generate_response("Teste", "Instruções")

    assert not isinstance(captured.value, LLMRateLimitError)
    assert not isinstance(captured.value, LLMTimeoutError)
    assert captured.value.__cause__ is error


def test_gemini_maps_timeout_exception(monkeypatch):
    """Converte TimeoutError em erro padronizado de timeout."""

    error = TimeoutError("Connection timed out")

    gemini = create_gemini(monkeypatch, error=error)

    with pytest.raises(LLMTimeoutError) as captured:
        gemini.generate_response("Teste", "Instruções")

    assert captured.value.__cause__ is error


def test_gemini_maps_http_408_to_timeout(monkeypatch):
    """Converte HTTP 408 em erro padronizado de timeout."""

    error = FakeHTTPError(
        "Request timeout",
        status_code=408,
    )

    gemini = create_gemini(monkeypatch, error=error)

    with pytest.raises(LLMTimeoutError) as captured:
        gemini.generate_response("Teste", "Instruções")

    assert captured.value.__cause__ is error


def test_gemini_maps_unexpected_error(monkeypatch):
    """Converte erros desconhecidos em erro do provedor."""

    error = RuntimeError("Unexpected failure")

    gemini = create_gemini(monkeypatch, error=error)

    with pytest.raises(LLMProviderError) as captured:
        gemini.generate_response("Teste", "Instruções")

    assert captured.value.__cause__ is error


def test_gemini_preserves_standardized_errors(monkeypatch):
    """Não converte novamente erros já padronizados."""

    error = LLMResponseError("Resposta vazia")

    gemini = create_gemini(monkeypatch, error=error)

    with pytest.raises(LLMResponseError) as captured:
        gemini.generate_response("Teste", "Instruções")

    assert captured.value is error
    assert isinstance(captured.value, LLMError)


def test_gemini_generates_structured_json_response(monkeypatch):
    """Verifica se a chamada utiliza JSON Schema estruturado."""

    calls = {}

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.update(kwargs)
            return SimpleNamespace(text='{"objectives": []}')

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-api-key")

    monkeypatch.setattr(
        "ai_analyst.llm.gemini.genai.Client",
        FakeClient,
    )

    gemini = GeminiClient()

    schema = {
        "type": "object",
        "properties": {
            "objectives": {
                "type": "array",
                "items": {
                    "type": "object",
                },
            },
        },
        "required": ["objectives"],
    }

    response = gemini.generate_json_response(
        user_prompt="Planeje a análise.",
        system_prompt="Você é um planejador.",
        response_schema=schema,
        max_output_tokens=2048,
    )

    assert response == '{"objectives": []}'
    assert calls["model"] == DEFAULT_MODEL

    config = calls["config"]

    assert config.system_instruction == "Você é um planejador."
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == schema
    assert config.max_output_tokens == 2048
    assert config.temperature is None
    assert config.thinking_config is None
