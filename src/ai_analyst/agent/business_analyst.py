"""
Orquestrador principal do AI Business Analyst.

Responsabilidades:
- Identificar perguntas simples e compostas.
- Decidir o comportamento adequado antes de executar SQL.
- Preservar compatibilidade com provedores legados.
- Planejar até cinco objetivos independentes.
- Gerar, validar e executar SQL separadamente.
- Recuperar erros SQL com limite de correções.
- Permitir sucesso parcial entre consultas.
- Produzir evidências comportamentais estruturadas.
- Produzir evidências verificáveis das respostas analíticas.
- Gerar interpretações e gráficos.
"""

import logging
import re
import unicodedata
from time import perf_counter
from typing import Any

import duckdb

from ai_analyst.agent.cache import AnalysisCache
from ai_analyst.agent.capability_validator import (
    UnsupportedAnalysisError,
    validate_analysis_capability,
)
from ai_analyst.agent.query_planner import QueryPlanner
from ai_analyst.agent.response_generator import ResponseGenerator
from ai_analyst.agent.sql_executor import SQLExecutor
from ai_analyst.agent.sql_generator import SQLGenerator
from ai_analyst.data.db import get_database_version
from ai_analyst.llm.factory import create_llm_provider
from ai_analyst.security.guardrails import SQLSyntaxError

logger = logging.getLogger(__name__)


DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-haiku-4-5-20251001",
}

MAX_SQL_CORRECTIONS = 2
MAX_SQL_QUERIES = 5

MAX_CHART_CATEGORIES = 20
MAX_RANKING_CHART_CATEGORIES = 15
MAX_TEMPORAL_CHART_CATEGORIES = 60

MAX_HEATMAP_ROWS = 30
MAX_HEATMAP_COLUMNS = 24
MAX_MULTI_METRIC_SERIES = 5
MAX_SCATTER_CATEGORIES = 30

SUPPORTED_BEHAVIORS = {
    "answer",
    "ask_clarification",
    "abstain",
    "partial_answer",
}

NON_SQL_BEHAVIORS = {
    "ask_clarification",
    "abstain",
    "partial_answer",
}


class BusinessAnalyst:
    """Coordena a análise de perguntas de negócio."""

    def __init__(
        self,
        cache: AnalysisCache | None = None,
        provider_name: str = "gemini",
    ):
        normalized_provider = provider_name.strip().lower()

        if not normalized_provider:
            normalized_provider = "gemini"

        if normalized_provider not in DEFAULT_MODELS:
            available = ", ".join(DEFAULT_MODELS)

            raise ValueError(
                f"Provedor de IA não suportado: "
                f"'{normalized_provider}'. "
                f"Provedores disponíveis: {available}."
            )

        self.provider_name = normalized_provider
        self.model = DEFAULT_MODELS[normalized_provider]

        self.provider = None
        self.gemini = None

        self.sql_executor = SQLExecutor()
        self.cache = cache if cache is not None else AnalysisCache()

        self.sql_generator = None
        self.response_generator = None
        self.query_planner = None

        self.steps: list[dict] = []
        self.last_sql: str | None = None

    def _initialize_ai_components(self):
        """Inicializa os componentes usando o provedor selecionado."""

        if self.provider is None:
            if self.gemini is not None:
                self.provider = self.gemini

            elif self.provider_name == "gemini":
                self.provider = create_llm_provider()

            else:
                self.provider = create_llm_provider(self.provider_name)

        self.model = getattr(
            self.provider,
            "model",
            DEFAULT_MODELS[self.provider_name],
        )

        self.gemini = self.provider

        if self.sql_generator is None:
            self.sql_generator = SQLGenerator(provider=self.provider)

        if self.response_generator is None:
            self.response_generator = ResponseGenerator(provider=self.provider)

        if self.query_planner is None:
            self.query_planner = QueryPlanner(provider=self.provider)

    # ==========================================================
    # COMPATIBILIDADE COM PROVEDORES
    # ==========================================================

    def _supports_structured_behavior(self) -> bool:
        """
        Verifica se o provedor oferece geração de respostas estruturadas.

        Provedores com generate_json_response utilizam o fluxo
        comportamental e a geração de evidências.

        Provedores legados continuam utilizando os métodos
        textuais, preservando o contrato anterior.
        """

        if self.provider is None:
            return False

        structured_method = getattr(
            self.provider,
            "generate_json_response",
            None,
        )

        return callable(structured_method)

    def _generate_legacy_sql(self, question: str) -> dict:
        """Executa a geração SQL pelo contrato legado."""

        sql = self.sql_generator.generate(question)

        if not isinstance(sql, str) or not sql.strip():
            raise ValueError("O SQLGenerator legado não retornou uma consulta válida.")

        self.last_sql = sql

        return {
            "sql": sql,
            "behavior": self._build_behavior(
                "answer",
                (
                    "A pergunta foi encaminhada pelo fluxo SQL "
                    "compatível com o provedor legado."
                ),
                sql_executed=False,
            ),
        }

    def _plan_legacy_queries(self, question: str) -> dict:
        """Executa o planejamento pelo contrato anterior."""

        plan = self.query_planner.plan(question)

        if isinstance(plan, dict):
            objectives = plan.get("objectives")
        else:
            objectives = plan

        if not isinstance(objectives, list):
            raise ValueError("O planejador legado não retornou uma lista de objetivos.")

        return {
            "objectives": objectives,
            "behavior": self._build_behavior(
                "answer",
                (
                    "A pergunta foi dividida em objetivos independentes "
                    "pelo planejador compatível com o contrato legado."
                ),
                sql_executed=False,
            ),
        }

    # ==========================================================
    # GERAÇÃO DE RESPOSTAS COM EVIDÊNCIAS
    # ==========================================================

    @staticmethod
    def _normalize_generated_response(
        generated: Any,
    ) -> dict[str, Any]:
        """
        Valida o contrato retornado pelo ResponseGenerator.

        A resposta textual continua sendo armazenada em answer.
        As referências estruturadas ficam em answer_evidence.
        """

        if not isinstance(generated, dict):
            raise ValueError(
                "O ResponseGenerator não retornou um objeto estruturado válido."
            )

        answer = generated.get("answer")
        answer_evidence = generated.get("answer_evidence")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(
                "O ResponseGenerator não retornou uma resposta textual válida."
            )

        if not isinstance(answer_evidence, list):
            raise ValueError(
                "O ResponseGenerator não retornou uma lista de evidências válida."
            )

        return {
            "answer": answer.strip(),
            "answer_evidence": answer_evidence,
        }

    def _generate_single_answer(
        self,
        question: str,
        sql: str,
        results: list[dict],
    ) -> dict[str, Any]:
        """
        Gera a resposta de uma consulta simples.

        Provedores estruturados produzem afirmações com evidências.
        Provedores legados continuam produzindo somente texto.
        """

        if not self._supports_structured_behavior():
            answer = self.response_generator.generate(
                question=question,
                sql=sql,
                results=results,
            )

            if not isinstance(answer, str):
                raise ValueError("O ResponseGenerator legado não retornou uma string.")

            return {
                "answer": answer,
                "answer_evidence": [],
            }

        generated = self.response_generator.generate_with_evidence(
            question=question,
            sql=sql,
            results=results,
        )

        return self._normalize_generated_response(generated)

    def _generate_multi_answer(
        self,
        question: str,
        queries: list[dict],
    ) -> dict[str, Any]:
        """
        Gera a resposta de múltiplas consultas.

        Provedores estruturados produzem afirmações com evidências.
        Provedores legados continuam produzindo somente texto.
        """

        if not self._supports_structured_behavior():
            answer = self.response_generator.generate_multi(
                question=question,
                queries=queries,
            )

            if not isinstance(answer, str):
                raise ValueError("O ResponseGenerator legado não retornou uma string.")

            return {
                "answer": answer,
                "answer_evidence": [],
            }

        generated = self.response_generator.generate_multi_with_evidence(
            question=question,
            queries=queries,
        )

        return self._normalize_generated_response(generated)

    # ==========================================================
    # EVIDÊNCIAS COMPORTAMENTAIS
    # ==========================================================

    @staticmethod
    def _build_behavior(
        behavior_type: str,
        reason: str,
        *,
        clarification_question: str | None = None,
        limitations: list[str] | None = None,
        supported_information: list[str] | None = None,
        sql_executed: bool = False,
    ) -> dict:
        """Monta o contrato padronizado de evidências comportamentais."""

        if behavior_type not in SUPPORTED_BEHAVIORS:
            raise ValueError(
                f"Comportamento não suportado pelo BusinessAnalyst: {behavior_type!r}."
            )

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(
                "Uma decisão comportamental precisa apresentar uma justificativa."
            )

        return {
            "type": behavior_type,
            "reason": reason.strip(),
            "clarification_question": clarification_question,
            "limitations": list(limitations or []),
            "supported_information": list(supported_information or []),
            "sql_executed": bool(sql_executed),
        }

    @staticmethod
    def _build_behavior_answer(behavior: dict) -> str:
        """Cria uma resposta textual para decisões comportamentais."""

        if behavior["type"] == "ask_clarification":
            clarification_question = behavior.get("clarification_question")

            if not clarification_question:
                raise ValueError(
                    "A decisão ask_clarification precisa apresentar "
                    "uma pergunta de esclarecimento."
                )

            return clarification_question

        answer = behavior["reason"]

        supported_information = behavior.get("supported_information", [])

        if supported_information:
            information_lines = [
                f"- {information}" for information in supported_information
            ]

            answer = f"{answer.rstrip()}\n\nInformações disponíveis:\n" + "\n".join(
                information_lines
            )

        limitations = behavior.get("limitations", [])

        if limitations:
            limitation_lines = [f"- {limitation}" for limitation in limitations]

            answer = f"{answer.rstrip()}\n\nLimitações dos dados:\n" + "\n".join(
                limitation_lines
            )

        return answer

    def _build_non_sql_result(
        self,
        question: str,
        behavior: dict,
        *,
        analysis_mode: str,
        data_version: str,
        analysis_start: float,
        extra_metrics: dict | None = None,
    ) -> dict:
        """
        Monta um resultado comportamental sem SQL.

        Aceita ask_clarification, abstain e partial_answer.

        Não atribui evidências SQL a respostas que não tiveram
        resultados de consulta para fundamentá-las.
        """

        if behavior["type"] not in NON_SQL_BEHAVIORS:
            raise ValueError(
                "O resultado sem SQL exige ask_clarification, "
                "abstain ou partial_answer."
            )

        if behavior["sql_executed"]:
            raise ValueError(
                "Não é permitido montar um resultado sem SQL com sql_executed=True."
            )

        answer = self._build_behavior_answer(behavior)

        total_time = round(
            (perf_counter() - analysis_start) * 1000,
            2,
        )

        metrics = {
            "total_time_ms": total_time,
            "query_planning_ms": 0.0,
            "sql_generation_ms": 0.0,
            "sql_execution_ms": 0.0,
            "response_generation_ms": 0.0,
            "query_count": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "unsupported_queries": 0,
            "cache_hit": False,
        }

        if extra_metrics:
            metrics.update(extra_metrics)

        metrics["total_time_ms"] = total_time
        metrics["cache_hit"] = False

        result = {
            "question": question,
            "sql": None,
            "results": [],
            "total_results": 0,
            "answer": answer,
            "answer_evidence": [],
            "chart": None,
            "queries": [],
            "query_count": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "unsupported_queries": 0,
            "partial_success": behavior["type"] == "partial_answer",
            "analysis_mode": analysis_mode,
            "provider": self.provider_name,
            "model": self.model,
            "cache_hit": False,
            "behavior": behavior,
            "steps": self.steps,
            "metrics": metrics,
        }

        self.cache.set(
            question=question,
            data_version=data_version,
            result=result,
            provider=self.provider_name,
            model=self.model,
        )

        logger.info(
            "Análise comportamental concluída sem SQL",
            extra={
                "event": "behavioral_analysis_without_sql",
                "behavior": behavior["type"],
                "provider": self.provider_name,
                "model": self.model,
                "total_time_ms": total_time,
            },
        )

        return result

    # ==========================================================
    # CLASSIFICAÇÃO DE PERGUNTAS
    # ==========================================================

    @staticmethod
    def _is_numeric(value) -> bool:
        """Verifica se um valor é numérico, excluindo booleanos."""

        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @staticmethod
    def _normalize_text(value: str) -> str:
        """Normaliza texto para comparação sem acentos."""

        normalized = unicodedata.normalize("NFKD", str(value))

        return "".join(
            character
            for character in normalized
            if not unicodedata.combining(character)
        ).lower()

    @classmethod
    def _tokenize(cls, value: str) -> set[str]:
        """Extrai palavras relevantes de um texto."""

        normalized = cls._normalize_text(value)

        return set(re.findall(r"[a-z0-9]+", normalized))

    @classmethod
    def _requires_query_planning(cls, question: str) -> bool:
        """
        Identifica perguntas que provavelmente contêm
        objetivos de negócio independentes.
        """

        normalized = cls._normalize_text(question)

        strong_indicators = (
            r"\balem disso\b",
            r"\bseparadamente\b",
            r"\bindependentemente\b",
            r"\be tambem\b",
            r"\btambem quero saber\b",
            r"\btambem analise\b",
            r"\be ainda\b",
            r"\balem de\b",
        )

        if ";" in normalized:
            return True

        if any(re.search(pattern, normalized) for pattern in strong_indicators):
            return True

        if not re.search(r"\b(e|tambem)\b", normalized):
            return False

        metric_groups = {
            "orders": (
                r"\b(pedidos?|ordens?|volume de pedidos)\b",
                r"\bquantidade de pedidos\b",
            ),
            "revenue": (r"\b(faturamento|receita|vendas|valor vendido)\b",),
            "average": (r"\b(ticket medio|media|valor medio|average)\b",),
            "cancellation": (r"\b(cancelamento|cancelamentos|taxa de cancelamento)\b",),
            "delivery": (r"\b(tempo de entrega|tempo de preparo|atraso|atrasos)\b",),
            "rating": (r"\b(avaliacao|avaliacoes|nota|notas|satisfacao)\b",),
            "customers": (r"\b(clientes|consumidores)\b",),
            "restaurants": (r"\b(restaurantes)\b",),
            "couriers": (r"\b(entregadores|entregador)\b",),
        }

        detected_groups = set()

        for group_name, patterns in metric_groups.items():
            if any(re.search(pattern, normalized) for pattern in patterns):
                detected_groups.add(group_name)

        return len(detected_groups) >= 2

    # ==========================================================
    # INTELIGÊNCIA DE VISUALIZAÇÃO
    # ==========================================================

    @classmethod
    def _is_hour_column(cls, column: str) -> bool:
        """Identifica dimensões que representam a hora do dia."""

        hour_terms = {
            "hour",
            "hours",
            "hora",
            "horas",
            "horario",
            "horarios",
        }

        return bool(cls._tokenize(column).intersection(hour_terms))

    @classmethod
    def _is_time_column(cls, column: str) -> bool:
        """Identifica se uma coluna representa uma dimensão temporal."""

        time_terms = {
            "date",
            "datetime",
            "timestamp",
            "month",
            "year",
            "day",
            "week",
            "quarter",
            "period",
            "created",
            "updated",
            "data",
            "mes",
            "ano",
            "dia",
            "semana",
            "trimestre",
            "periodo",
            "hour",
            "hours",
            "hora",
            "horas",
            "horario",
            "horarios",
            "time",
        }

        column_tokens = cls._tokenize(column)

        return bool(column_tokens.intersection(time_terms))

    @classmethod
    def _is_additive_metric(cls, column: str) -> bool:
        """
        Identifica métricas que podem ser somadas entre grupos.

        Contagens, volumes e valores financeiros são aditivos.

        Médias, medianas, taxas, percentuais e proporções não são
        somados, pois isso produziria indicadores incorretos.
        """

        tokens = cls._tokenize(column)

        non_additive_terms = {
            "average",
            "avg",
            "mean",
            "median",
            "mediana",
            "media",
            "rate",
            "taxa",
            "percentage",
            "percent",
            "percentual",
            "porcentagem",
            "share",
            "proportion",
            "proporcao",
            "margin",
            "margem",
            "ratio",
            "ticket",
        }

        if tokens.intersection(non_additive_terms):
            return False

        additive_terms = {
            "count",
            "counts",
            "quantity",
            "quantidade",
            "qtd",
            "volume",
            "orders",
            "order",
            "pedidos",
            "pedido",
            "revenue",
            "sales",
            "sale",
            "faturamento",
            "receita",
            "amount",
            "gmv",
            "canceled",
            "cancelled",
            "cancelados",
            "canceladas",
            "cancelamento",
            "delivered",
            "entregue",
            "entregues",
            "entregados",
            "entregadas",
            "units",
            "unidades",
            "items",
            "itens",
            "total",
            "sum",
            "soma",
        }

        return bool(tokens.intersection(additive_terms))

    @classmethod
    def _is_entity_dimension(cls, column: str) -> bool:
        """Identifica dimensões de entidades que podem formar rankings."""

        entity_terms = {
            "restaurant",
            "restaurants",
            "restaurante",
            "restaurantes",
            "city",
            "cities",
            "cidade",
            "cidades",
            "customer",
            "customers",
            "cliente",
            "clientes",
            "courier",
            "couriers",
            "driver",
            "drivers",
            "entregador",
            "entregadores",
            "product",
            "products",
            "produto",
            "produtos",
            "category",
            "categories",
            "categoria",
            "categorias",
        }

        return bool(cls._tokenize(column).intersection(entity_terms))

    @classmethod
    def _is_ranking_question(cls, question: str) -> bool:
        """Identifica perguntas de ranking."""

        ranking_terms = {
            "top",
            "ranking",
            "rank",
            "maiores",
            "maior",
            "menores",
            "menor",
            "melhores",
            "melhor",
            "piores",
            "pior",
            "primeiros",
            "primeiras",
            "ultimos",
            "ultimas",
            "mais",
            "menos",
        }

        question_tokens = cls._tokenize(question)

        return bool(question_tokens.intersection(ranking_terms))

    @classmethod
    def _is_lower_is_better_question(cls, question: str) -> bool:
        """Identifica rankings em que os menores valores são melhores."""

        lower_terms = {
            "menores",
            "menor",
            "piores",
            "pior",
            "lowest",
            "least",
            "bottom",
            "fewest",
        }

        return bool(cls._tokenize(question).intersection(lower_terms))

    @classmethod
    def _is_comparison_question(cls, question: str) -> bool:
        """Identifica perguntas que solicitam comparações explícitas."""

        comparison_terms = {
            "comparar",
            "compare",
            "comparacao",
            "comparativo",
            "comparativos",
            "versus",
            "vs",
            "confrontar",
            "diferenca",
            "diferencas",
        }

        question_tokens = cls._tokenize(question)

        return bool(question_tokens.intersection(comparison_terms))

    @classmethod
    def _is_distribution_question(cls, question: str) -> bool:
        """Identifica perguntas que solicitam proporções ou distribuição."""

        distribution_terms = {
            "distribuicao",
            "distribuir",
            "proporcao",
            "proporcoes",
            "participacao",
            "percentual",
            "porcentagem",
            "composicao",
            "share",
            "breakdown",
            "percentage",
            "proportion",
        }

        question_tokens = cls._tokenize(question)

        return bool(question_tokens.intersection(distribution_terms))

    @classmethod
    def _is_hour_question(cls, question: str) -> bool:
        """Identifica perguntas sobre horários e períodos do dia."""

        hour_terms = {
            "hour",
            "hours",
            "hora",
            "horas",
            "horario",
            "horarios",
            "pico",
            "picos",
            "periodo",
            "periodos",
        }

        return bool(cls._tokenize(question).intersection(hour_terms))

    @classmethod
    def _is_heatmap_question(cls, question: str) -> bool:
        """Identifica solicitações explícitas de mapas de calor."""

        normalized = cls._normalize_text(question)

        indicators = (
            "heatmap",
            "heat map",
            "mapa de calor",
            "mapa termico",
            "intensidade por horario",
            "concentracao por horario",
            "dia da semana e hora",
            "dia versus hora",
            "restaurante e horario",
        )

        return any(indicator in normalized for indicator in indicators)

    @classmethod
    def _is_scatter_question(cls, question: str) -> bool:
        """Identifica perguntas adequadas a gráficos de dispersão."""

        normalized = cls._normalize_text(question)

        indicators = (
            "dispersao",
            "scatter",
            "correlacao",
            "correlacao entre",
            "gargalo",
            "gargalos",
            "relacao entre variaveis",
            "multidimensional",
            "volume versus",
            "volume vs",
        )

        return any(indicator in normalized for indicator in indicators)

    @classmethod
    def _is_kpi_question(cls, question: str) -> bool:
        """Identifica solicitações de indicadores ou resumos numéricos."""

        normalized = cls._normalize_text(question)

        indicators = (
            "indicador",
            "indicadores",
            "kpi",
            "resumo executivo",
            "painel de indicadores",
            "qual o total",
            "qual a taxa",
            "qual o percentual",
            "qual a media",
            "quantos",
            "quantas",
            "quanto",
        )

        return any(indicator in normalized for indicator in indicators)

    @classmethod
    def _is_explicit_kpi_question(cls, question: str) -> bool:
        """Identifica pedidos explícitos de painéis de indicadores."""

        normalized = cls._normalize_text(question)

        explicit_indicators = (
            "indicador",
            "indicadores",
            "kpi",
            "resumo executivo",
            "painel de indicadores",
            "painel de kpis",
        )

        return cls._is_kpi_question(question) and any(
            indicator in normalized for indicator in explicit_indicators
        )

    @classmethod
    def _normalize_chart_label(
        cls,
        value: Any,
        *,
        hour_dimension: bool = False,
    ) -> str:
        """Normaliza categorias utilizadas nos eixos dos gráficos."""

        if value is None:
            return ""

        if hour_dimension:
            raw_value = str(value).strip()

            hour_match = re.match(
                r"^(\d{1,2})(?::\d{2})?(?:\s*[hH])?$",
                raw_value,
            )

            hour_value = None

            if hour_match:
                hour_value = int(hour_match.group(1))

            elif cls._is_numeric(value):
                numeric_hour = int(value)

                if float(value) == numeric_hour:
                    hour_value = numeric_hour

            if hour_value is not None and 0 <= hour_value <= 23:
                return f"{hour_value:02d}h"

        return str(value)

    @classmethod
    def _chart_sort_key(cls, value: Any) -> tuple:
        """Cria uma chave estável para ordenar categorias temporais e numéricas."""

        label = str(value).strip()

        hour_match = re.match(r"^(\d{2})h$", label)

        if hour_match:
            return (0, int(hour_match.group(1)))

        date_match = re.match(
            r"^(\d{4})-(\d{2})(?:-(\d{2}))?$",
            label,
        )

        if date_match:
            year = int(date_match.group(1))
            month = int(date_match.group(2))
            day = int(date_match.group(3) or 1)

            return (1, year, month, day)

        try:
            return (2, float(label))
        except ValueError:
            return (3, label.casefold())

    @staticmethod
    def _month_bucket(value: Any) -> str | None:
        """Converte datas ISO para a respectiva competência mensal."""

        if value is None:
            return None

        match = re.match(
            r"^(\d{4})-(\d{2})",
            str(value).strip(),
        )

        if not match:
            return None

        year, month = match.groups()

        if not 1 <= int(month) <= 12:
            return None

        return f"{year}-{month}"

    @classmethod
    def _aggregate_chart_results(
        cls,
        results: list[dict],
        *,
        label_key: str,
        value_key: str,
        bucket: str | None = None,
    ) -> list[dict] | None:
        """
        Agrega uma métrica aditiva exclusivamente para a visualização.

        Os resultados SQL originais não são modificados.

        bucket:
        - None: mantém a categoria original.
        - hour: consolida registros por hora do dia.
        - month: consolida datas por competência mensal.
        """

        aggregated_values: dict[str, float] = {}

        for row in results:
            raw_label = row.get(label_key)
            raw_value = row.get(value_key)

            if raw_label is None or not cls._is_numeric(raw_value):
                return None

            if bucket == "hour":
                label = cls._normalize_chart_label(
                    raw_label,
                    hour_dimension=True,
                )

            elif bucket == "month":
                label = cls._month_bucket(raw_label)

                if label is None:
                    return None

            else:
                label = cls._normalize_chart_label(raw_label)

            if not label:
                return None

            aggregated_values[label] = aggregated_values.get(label, 0.0) + float(
                raw_value
            )

        if not aggregated_values:
            return None

        return [
            {
                label_key: label,
                value_key: value,
            }
            for label, value in sorted(
                aggregated_values.items(),
                key=lambda item: cls._chart_sort_key(item[0]),
            )
        ]

    # ==========================================================
    # CLASSIFICAÇÃO DE MÉTRICAS PARA VISUALIZAÇÃO
    # ==========================================================

    @classmethod
    def _is_identifier_column(cls, column: str) -> bool:
        """Evita tratar identificadores e coordenadas como métricas."""

        tokens = cls._tokenize(column)

        identifier_terms = {
            "id",
            "identifier",
            "identificador",
            "codigo",
            "code",
            "index",
            "indice",
            "latitude",
            "longitude",
            "lat",
            "lng",
            "cep",
            "zipcode",
        }

        return bool(tokens.intersection(identifier_terms))

    @classmethod
    def _metric_unit_group(cls, column: str) -> str:
        """
        Classifica a unidade de uma métrica.

        A classificação é utilizada para evitar comparações visuais
        inadequadas entre unidades incompatíveis.
        """

        tokens = cls._tokenize(column)

        percentage_terms = {
            "rate",
            "taxa",
            "percentage",
            "percent",
            "percentual",
            "porcentagem",
            "share",
            "proportion",
            "proporcao",
            "margin",
            "margem",
            "ratio",
        }

        currency_terms = {
            "currency",
            "revenue",
            "sales",
            "sale",
            "faturamento",
            "receita",
            "amount",
            "gmv",
            "price",
            "preco",
            "valor",
            "cost",
            "custo",
            "expense",
            "despesa",
        }

        duration_terms = {
            "time",
            "tempo",
            "duration",
            "duracao",
            "minutes",
            "minute",
            "minutos",
            "minuto",
            "seconds",
            "second",
            "segundos",
            "segundo",
            "hours",
            "hour",
            "horas",
            "hora",
            "latency",
            "latencia",
            "prep",
            "delivery",
            "entrega",
            "preparo",
            "preparation",
        }

        count_terms = {
            "count",
            "counts",
            "quantity",
            "quantidade",
            "qtd",
            "volume",
            "orders",
            "order",
            "pedidos",
            "pedido",
            "customers",
            "customer",
            "clientes",
            "cliente",
            "restaurants",
            "restaurant",
            "restaurantes",
            "restaurante",
            "couriers",
            "courier",
            "entregadores",
            "entregador",
            "units",
            "unidades",
            "items",
            "itens",
        }

        if tokens.intersection(percentage_terms):
            return "percentage"

        if tokens.intersection(currency_terms):
            return "currency"

        if tokens.intersection(duration_terms):
            return "duration"

        if tokens.intersection(count_terms):
            return "count"

        return "number"

    @classmethod
    def _is_metric_column(cls, column: str) -> bool:
        """Verifica se a coluna tem características de uma métrica analítica."""

        if cls._is_identifier_column(column):
            return False

        tokens = cls._tokenize(column)

        metric_terms = {
            "count",
            "counts",
            "quantity",
            "quantidade",
            "qtd",
            "volume",
            "orders",
            "order",
            "pedidos",
            "pedido",
            "revenue",
            "sales",
            "sale",
            "faturamento",
            "receita",
            "amount",
            "gmv",
            "rate",
            "taxa",
            "percentage",
            "percent",
            "percentual",
            "porcentagem",
            "share",
            "proportion",
            "proporcao",
            "average",
            "avg",
            "mean",
            "median",
            "mediana",
            "media",
            "minutes",
            "minute",
            "minutos",
            "minuto",
            "seconds",
            "second",
            "segundos",
            "segundo",
            "time",
            "tempo",
            "duration",
            "duracao",
            "latency",
            "latencia",
            "prep",
            "delivery",
            "entrega",
            "preparo",
            "preparation",
            "total",
            "sum",
            "soma",
            "value",
            "valor",
            "cost",
            "custo",
            "margin",
            "margem",
        }

        return bool(tokens.intersection(metric_terms))

    @classmethod
    def _metric_format(cls, column: str) -> str:
        """Retorna uma indicação de formatação adequada para uma métrica."""

        unit_group = cls._metric_unit_group(column)

        if unit_group == "percentage":
            return "percentage"

        if unit_group == "currency":
            return "currency"

        if unit_group == "duration":
            return "number"

        if unit_group == "count":
            return "integer"

        return "number"

    # ==========================================================
    # VISUALIZAÇÃO DE KPIs
    # ==========================================================

    def _build_single_row_kpi_chart(
        self,
        result: dict,
        question: str,
    ) -> dict | None:
        """
        Constrói indicadores quando uma consulta retorna uma linha
        com várias métricas independentes.

        Não calcula médias, taxas ou medianas. Apenas apresenta
        os valores que já foram retornados pelo SQL.
        """

        if not self._is_kpi_question(question):
            return None

        if not isinstance(result, dict):
            return None

        metrics = []

        for column, value in result.items():
            if not self._is_numeric(value):
                continue

            if not self._is_metric_column(column):
                continue

            metrics.append(
                {
                    "key": column,
                    "label": self._humanize_column_name(column),
                    "value": float(value),
                    "format": self._metric_format(column),
                    "unit_group": self._metric_unit_group(column),
                }
            )

        if len(metrics) < 2:
            return None

        chart_data = [
            {
                "metric": metric["label"],
                "value": metric["value"],
            }
            for metric in metrics
        ]

        logger.info(
            "Visualização de KPIs gerada",
            extra={
                "event": "kpi_chart_generated",
                "metric_count": len(metrics),
            },
        )

        return {
            "type": "bar",
            "visualization": "kpi",
            "title": "Indicadores principais",
            "label_key": "metric",
            "value_key": "value",
            "metrics": metrics,
            "data": chart_data,
        }

    # ==========================================================
    # VISUALIZAÇÃO DE HEATMAP
    # ==========================================================

    def _build_heatmap_chart_config(
        self,
        results: list[dict],
        categorical_columns: list[str],
        numeric_columns: list[str],
        question: str,
    ) -> dict | None:
        """
        Cria uma matriz de intensidade usando duas dimensões categóricas.

        Exemplos:
        - Dia da semana × hora.
        - Restaurante × hora.
        - Cidade × hora.

        A agregação de células repetidas só é permitida para métricas
        aditivas. Médias, medianas e taxas não são somadas.
        """

        if len(categorical_columns) < 2 or not numeric_columns:
            return None

        hour_candidates = [
            column for column in categorical_columns if self._is_hour_column(column)
        ]

        heatmap_requested = self._is_heatmap_question(question)

        hour_dimension_requested = self._is_hour_question(question) and bool(
            hour_candidates
        )

        if not heatmap_requested and not hour_dimension_requested:
            return None

        value_key = self._select_value_column(
            question=question,
            numeric_columns=numeric_columns,
        )

        if not self._is_additive_metric(value_key):
            logger.info(
                "Heatmap ignorado porque a métrica não pode ser agregada por soma",
                extra={
                    "event": "heatmap_skipped_non_additive_metric",
                    "value_key": value_key,
                },
            )

            return None

        if hour_candidates:
            x_key = max(
                hour_candidates,
                key=lambda column: len(
                    {
                        self._normalize_chart_label(
                            row.get(column),
                            hour_dimension=True,
                        )
                        for row in results
                        if row.get(column) is not None
                    }
                ),
            )

        else:
            x_key = max(
                categorical_columns,
                key=lambda column: len(
                    {
                        str(row.get(column))
                        for row in results
                        if row.get(column) is not None
                    }
                ),
            )

        y_candidates = [column for column in categorical_columns if column != x_key]

        if not y_candidates:
            return None

        entity_candidates = [
            column for column in y_candidates if self._is_entity_dimension(column)
        ]

        if entity_candidates:
            y_key = max(
                entity_candidates,
                key=lambda column: len(
                    {
                        str(row.get(column))
                        for row in results
                        if row.get(column) is not None
                    }
                ),
            )

        else:
            bounded_candidates = [
                column
                for column in y_candidates
                if 2
                <= len(
                    {
                        str(row.get(column))
                        for row in results
                        if row.get(column) is not None
                    }
                )
                <= MAX_HEATMAP_ROWS
            ]

            if not bounded_candidates:
                return None

            y_key = max(
                bounded_candidates,
                key=lambda column: len(
                    {
                        str(row.get(column))
                        for row in results
                        if row.get(column) is not None
                    }
                ),
            )

        y_key_tokens = self._tokenize(y_key)
        is_weekday_dimension = (
            {"day", "week"}.issubset(y_key_tokens)
            or {"dia", "semana"}.issubset(y_key_tokens)
            or bool(y_key_tokens.intersection({"weekday", "weekdays", "dow"}))
        )

        weekday_numeric_labels = {
            0: "Domingo",
            1: "Segunda-feira",
            2: "Terça-feira",
            3: "Quarta-feira",
            4: "Quinta-feira",
            5: "Sexta-feira",
            6: "Sábado",
        }

        aggregated_cells: dict[tuple[str, str], float] = {}
        x_values = set()
        y_values = set()

        for row in results:
            raw_x = row.get(x_key)
            raw_y = row.get(y_key)
            raw_value = row.get(value_key)

            if raw_x is None or raw_y is None or not self._is_numeric(raw_value):
                return None

            x_label = self._normalize_chart_label(
                raw_x,
                hour_dimension=self._is_hour_column(x_key),
            )

            y_label = str(raw_y).strip()

            if is_weekday_dimension:
                try:
                    numeric_weekday = float(raw_y)
                    integer_weekday = int(numeric_weekday)
                except (TypeError, ValueError, OverflowError):
                    numeric_weekday = None
                    integer_weekday = None

                if (
                    numeric_weekday is not None
                    and numeric_weekday == integer_weekday
                    and integer_weekday in weekday_numeric_labels
                ):
                    y_label = weekday_numeric_labels[integer_weekday]

            if not x_label or not y_label:
                return None

            cell_key = (x_label, y_label)

            aggregated_cells[cell_key] = aggregated_cells.get(cell_key, 0.0) + float(
                raw_value
            )

            x_values.add(x_label)
            y_values.add(y_label)

        if len(x_values) < 2 or len(y_values) < 2:
            return None

        if len(x_values) > MAX_HEATMAP_COLUMNS:
            logger.info(
                "Heatmap ignorado por excesso de categorias no eixo X",
                extra={
                    "event": "heatmap_skipped_x_cardinality",
                    "x_key": x_key,
                    "category_count": len(x_values),
                },
            )

            return None

        if len(y_values) > MAX_HEATMAP_ROWS:
            if not self._is_entity_dimension(y_key):
                logger.info(
                    "Heatmap ignorado por excesso de categorias no eixo Y",
                    extra={
                        "event": "heatmap_skipped_y_cardinality",
                        "y_key": y_key,
                        "category_count": len(y_values),
                    },
                )

                return None

            totals_by_y: dict[str, float] = {}

            for (_, y_label), value in aggregated_cells.items():
                totals_by_y[y_label] = totals_by_y.get(y_label, 0.0) + value

            selected_y_values = {
                label
                for label, _ in sorted(
                    totals_by_y.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:MAX_HEATMAP_ROWS]
            }

            aggregated_cells = {
                cell_key: value
                for cell_key, value in aggregated_cells.items()
                if cell_key[1] in selected_y_values
            }

            y_values = selected_y_values

        weekday_order = {
            # DuckDB EXTRACT(DAYOFWEEK ...) usa domingo = 0
            # e sábado = 6. A ordenação visual acompanha essa convenção.
            "domingo": 0,
            "sunday": 0,
            "segunda": 1,
            "segunda-feira": 1,
            "monday": 1,
            "terca": 2,
            "terca-feira": 2,
            "tuesday": 2,
            "quarta": 3,
            "quarta-feira": 3,
            "wednesday": 3,
            "quinta": 4,
            "quinta-feira": 4,
            "thursday": 4,
            "sexta": 5,
            "sexta-feira": 5,
            "friday": 5,
            "sabado": 6,
            "saturday": 6,
        }

        sorted_x_values = sorted(x_values, key=self._chart_sort_key)

        sorted_y_values = sorted(
            y_values,
            key=lambda value: (
                (
                    0,
                    weekday_order[self._normalize_text(value)],
                )
                if self._normalize_text(value) in weekday_order
                else (1, value.casefold())
            ),
        )

        chart_data = [
            {
                x_key: x_value,
                y_key: y_value,
                value_key: aggregated_cells.get((x_value, y_value), 0.0),
            }
            for y_value in sorted_y_values
            for x_value in sorted_x_values
        ]

        logger.info(
            "Heatmap gerado",
            extra={
                "event": "heatmap_chart_generated",
                "x_key": x_key,
                "y_key": y_key,
                "value_key": value_key,
                "x_categories": len(sorted_x_values),
                "y_categories": len(sorted_y_values),
                "cell_count": len(chart_data),
            },
        )

        return {
            "type": "bar",
            "visualization": "heatmap",
            "title": (
                f"{self._humanize_column_name(value_key)} por "
                f"{self._humanize_column_name(y_key)} e "
                f"{self._humanize_column_name(x_key)}"
            ),
            "label_key": x_key,
            "value_key": value_key,
            "x_key": x_key,
            "y_key": y_key,
            "x_label": (
                "Hora do dia"
                if self._is_hour_column(x_key)
                else self._humanize_column_name(x_key)
            ),
            "y_label": (
                "Dia da semana"
                if is_weekday_dimension
                else self._humanize_column_name(y_key)
            ),
            "aggregation": "sum",
            "data": chart_data,
        }

    # ==========================================================
    # VISUALIZAÇÃO DE DISPERSÃO MULTIDIMENSIONAL
    # ==========================================================

    @classmethod
    def _find_scatter_metric(
        cls,
        numeric_columns: list[str],
        *,
        role: str,
        excluded: set[str] | None = None,
    ) -> str | None:
        """Seleciona uma métrica numérica de acordo com seu papel analítico."""

        excluded_columns = excluded or set()

        candidates = [
            column for column in numeric_columns if column not in excluded_columns
        ]

        role_terms = {
            "volume": {
                "orders",
                "order",
                "pedidos",
                "pedido",
                "count",
                "counts",
                "quantidade",
                "qtd",
                "volume",
            },
            "cancellation_rate": {
                "cancellation",
                "cancelation",
                "cancelamento",
                "cancelamentos",
                "rate",
                "taxa",
                "percentage",
                "percentual",
                "porcentagem",
            },
            "duration": {
                "time",
                "tempo",
                "duration",
                "duracao",
                "minutes",
                "minutos",
                "minute",
                "latency",
                "latencia",
                "prep",
                "preparation",
                "delivery",
                "entrega",
                "preparo",
            },
        }

        scored_candidates = []

        for column in candidates:
            tokens = cls._tokenize(column)
            score = len(tokens.intersection(role_terms[role]))

            if role == "cancellation_rate":
                if tokens.intersection({"rate", "taxa", "percentage", "percentual"}):
                    score += 5

                if tokens.intersection({"cancellation", "cancelation", "cancelamento"}):
                    score += 5

            if role == "duration":
                if tokens.intersection(
                    {"average", "avg", "mean", "median", "mediana", "media"}
                ):
                    score += 1

            if score > 0:
                scored_candidates.append((column, score))

        if not scored_candidates:
            return None

        return max(
            scored_candidates,
            key=lambda item: item[1],
        )[0]

    def _build_scatter_chart_config(
        self,
        results: list[dict],
        categorical_columns: list[str],
        numeric_columns: list[str],
        question: str,
    ) -> dict | None:
        """
        Constrói uma dispersão com eixos X/Y e canais visuais adicionais.

        O terceiro indicador pode controlar o tamanho dos pontos.
        Uma dimensão categórica pode controlar a cor ou a categoria.

        Esta visualização é uma dispersão 2D com codificações adicionais.
        Ela não representa um motor espacial 3D.
        """

        if not self._is_scatter_question(question):
            return None

        metric_columns = [
            column for column in numeric_columns if self._is_metric_column(column)
        ]

        if len(metric_columns) < 2:
            metric_columns = numeric_columns

        if len(metric_columns) < 2:
            return None

        x_key = self._find_scatter_metric(
            metric_columns,
            role="volume",
        )

        if x_key is None:
            x_key = metric_columns[0]

        y_key = self._find_scatter_metric(
            metric_columns,
            role="cancellation_rate",
            excluded={x_key},
        )

        if y_key is None:
            y_key = next(
                (column for column in metric_columns if column != x_key),
                None,
            )

        if y_key is None:
            return None

        size_key = self._find_scatter_metric(
            metric_columns,
            role="duration",
            excluded={x_key, y_key},
        )

        color_candidates = [
            column
            for column in categorical_columns
            if self._is_entity_dimension(column)
        ]

        if color_candidates:
            color_key = max(
                color_candidates,
                key=lambda column: len(
                    {
                        str(row.get(column))
                        for row in results
                        if row.get(column) is not None
                    }
                ),
            )

            if (
                len(
                    {
                        str(row.get(color_key))
                        for row in results
                        if row.get(color_key) is not None
                    }
                )
                > MAX_SCATTER_CATEGORIES
            ):
                color_key = None
        else:
            color_key = None

        required_columns = [x_key, y_key]

        if size_key:
            required_columns.append(size_key)

        if color_key:
            required_columns.append(color_key)

        chart_data = []

        for row in results:
            if any(
                not self._is_numeric(row.get(column))
                for column in required_columns
                if column != color_key
            ):
                continue

            if color_key and row.get(color_key) is None:
                continue

            chart_row = {
                x_key: float(row[x_key]),
                y_key: float(row[y_key]),
            }

            if size_key:
                chart_row[size_key] = float(row[size_key])

            if color_key:
                chart_row[color_key] = str(row[color_key])

            chart_data.append(chart_row)

        if len(chart_data) < 2:
            return None

        logger.info(
            "Gráfico de dispersão multidimensional gerado",
            extra={
                "event": "scatter_chart_generated",
                "x_key": x_key,
                "y_key": y_key,
                "size_key": size_key,
                "color_key": color_key,
                "point_count": len(chart_data),
            },
        )

        return {
            "type": "bar",
            "visualization": "scatter",
            "title": "Análise de relação entre métricas operacionais",
            "label_key": color_key or x_key,
            "value_key": y_key,
            "x_key": x_key,
            "y_key": y_key,
            "size_key": size_key,
            "color_key": color_key,
            "x_label": self._humanize_column_name(x_key),
            "y_label": self._humanize_column_name(y_key),
            "size_label": (self._humanize_column_name(size_key) if size_key else None),
            "encoding": {
                "x": x_key,
                "y": y_key,
                "size": size_key,
                "color": color_key,
            },
            "data": chart_data,
        }

    # ==========================================================
    # VISUALIZAÇÃO DE RANKINGS E MÉTRICAS AGRUPADAS
    # ==========================================================

    def _build_entity_metric_chart_config(
        self,
        results: list[dict],
        *,
        label_key: str,
        numeric_columns: list[str],
        question: str,
    ) -> dict | None:
        """
        Constrói comparações multidimensionais por entidade.

        Métricas com a mesma unidade podem compartilhar um gráfico
        agrupado.

        Métricas com unidades diferentes são separadas em painéis
        independentes para evitar comparações de escalas incompatíveis.
        """

        if not (
            self._is_entity_dimension(label_key)
            and (
                self._is_ranking_question(question)
                or self._is_comparison_question(question)
                or any(
                    term in self._normalize_text(question)
                    for term in (
                        "media",
                        "mediana",
                        "tempo de entrega",
                        "tempo de preparo",
                        "taxa de cancelamento",
                        "volume",
                    )
                )
            )
        ):
            return None

        metric_columns = [
            column for column in numeric_columns if self._is_metric_column(column)
        ]

        if len(metric_columns) < 2:
            return None

        primary_metric = self._select_value_column(
            question=question,
            numeric_columns=metric_columns,
        )

        ordered_metrics = [primary_metric] + [
            column for column in metric_columns if column != primary_metric
        ]

        ordered_metrics = ordered_metrics[:MAX_MULTI_METRIC_SERIES]

        category_values = [row.get(label_key) for row in results]

        if any(value is None for value in category_values):
            return None

        normalized_categories = [str(value) for value in category_values]

        if len(set(normalized_categories)) != len(normalized_categories):
            # Não calcula médias ou somas implicitamente para rankings
            # com observações repetidas da mesma entidade.
            return None

        if any(
            not self._is_numeric(row.get(column))
            for row in results
            for column in ordered_metrics
        ):
            return None

        unit_groups = {self._metric_unit_group(column) for column in ordered_metrics}

        reverse_order = not self._is_lower_is_better_question(question)

        if len(unit_groups) == 1:
            series_metadata = [
                {
                    "data_key": f"series_{index}",
                    "label": self._humanize_column_name(column),
                }
                for index, column in enumerate(ordered_metrics)
            ]

            grouped_data = []

            for row in results:
                grouped_row = {
                    label_key: str(row[label_key]),
                }

                for index, column in enumerate(ordered_metrics):
                    grouped_row[f"series_{index}"] = float(row[column])

                grouped_data.append(grouped_row)

            grouped_data = sorted(
                grouped_data,
                key=lambda row: float(row["series_0"]),
                reverse=reverse_order,
            )

            if self._is_ranking_question(question):
                grouped_data = grouped_data[:MAX_RANKING_CHART_CATEGORIES]

            elif len(grouped_data) > MAX_CHART_CATEGORIES:
                grouped_data = grouped_data[:MAX_RANKING_CHART_CATEGORIES]

            title = "Comparação de métricas por entidade"

            logger.info(
                "Gráfico de métricas agrupadas gerado",
                extra={
                    "event": "entity_grouped_metrics_chart_generated",
                    "label_key": label_key,
                    "metric_columns": ordered_metrics,
                    "category_count": len(grouped_data),
                },
            )

            return {
                "type": "bar",
                "visualization": "grouped",
                "layout": "horizontal",
                "title": title,
                "label_key": label_key,
                "value_key": "series_0",
                "series": series_metadata,
                "data": grouped_data,
            }

        # Métricas com unidades distintas precisam de escalas separadas.
        # Cada painel apresenta sua própria ordenação e métrica.
        charts = []

        for metric_column in ordered_metrics:
            metric_data = [
                {
                    label_key: str(row[label_key]),
                    metric_column: float(row[metric_column]),
                }
                for row in results
            ]

            metric_data.sort(
                key=lambda row: float(row[metric_column]),
                reverse=reverse_order,
            )

            displayed_data = metric_data[:MAX_RANKING_CHART_CATEGORIES]

            charts.append(
                {
                    "type": "bar",
                    "visualization": "standard",
                    "layout": "horizontal",
                    "title": (
                        f"{self._humanize_column_name(metric_column)} por "
                        f"{self._humanize_column_name(label_key)}"
                    ),
                    "label_key": label_key,
                    "value_key": metric_column,
                    "metric_format": self._metric_format(metric_column),
                    "unit_group": self._metric_unit_group(metric_column),
                    "data": displayed_data,
                }
            )

        logger.info(
            "Painel com rankings independentes gerado",
            extra={
                "event": "entity_multi_metric_dashboard_generated",
                "label_key": label_key,
                "metric_columns": ordered_metrics,
                "chart_count": len(charts),
            },
        )

        return {
            "type": "bar",
            "visualization": "multi",
            "title": "Rankings independentes por métrica",
            "label_key": label_key,
            "value_key": ordered_metrics[0],
            "charts": charts,
            "data": [],
        }

    # ==========================================================
    # CONSTRUÇÃO DE GRÁFICOS
    # ==========================================================

    @staticmethod
    def _humanize_column_name(column: str) -> str:
        """Transforma nomes de colunas em títulos legíveis."""

        return column.replace("_", " ").strip().title()

    @classmethod
    def _select_value_column(
        cls,
        question: str,
        numeric_columns: list[str],
    ) -> str:
        """Seleciona a métrica mais relevante para a pergunta."""

        if not numeric_columns:
            raise ValueError("Nenhuma coluna numérica disponível para o gráfico.")

        question_tokens = cls._tokenize(question)

        metric_groups = {
            "cancellation_rate": {
                "question": {
                    "cancelamento",
                    "cancelamentos",
                    "cancelado",
                    "cancelados",
                    "cancelada",
                    "canceladas",
                    "taxa",
                    "percentual",
                    "porcentagem",
                    "percent",
                    "percentage",
                    "rate",
                },
                "columns": {
                    "cancellation_rate",
                    "cancellation_rate_percentage",
                    "cancelation_rate",
                    "cancelation_rate_percentage",
                    "taxa_cancelamento",
                    "taxa_de_cancelamento",
                    "percentual_cancelamento",
                    "cancelamento_percentage",
                },
                "column_tokens": {
                    "cancellation",
                    "cancelation",
                    "cancelamento",
                    "cancelados",
                    "canceladas",
                    "rate",
                    "percentage",
                    "percentual",
                    "taxa",
                },
            },
            "revenue": {
                "question": {
                    "faturamento",
                    "receita",
                    "vendas",
                    "venda",
                    "financeiro",
                    "arrecadacao",
                    "monetario",
                },
                "columns": {
                    "revenue",
                    "total_revenue",
                    "total_sales",
                    "sales",
                    "faturamento",
                    "receita",
                    "total_revenue_amount",
                },
                "column_tokens": {
                    "revenue",
                    "sales",
                    "sale",
                    "faturamento",
                    "receita",
                    "amount",
                    "valor",
                    "total",
                },
            },
            "orders": {
                "question": {
                    "pedido",
                    "pedidos",
                    "ordem",
                    "ordens",
                    "volume",
                    "quantidade",
                    "total",
                },
                "columns": {
                    "total_orders",
                    "orders_count",
                    "order_count",
                    "orders",
                    "pedidos",
                    "quantidade_pedidos",
                },
                "column_tokens": {
                    "orders",
                    "order",
                    "pedidos",
                    "pedido",
                    "count",
                    "quantidade",
                    "total",
                },
            },
            "canceled_orders": {
                "question": {
                    "cancelado",
                    "cancelados",
                    "cancelada",
                    "canceladas",
                    "cancelamento",
                    "cancelamentos",
                },
                "columns": {
                    "canceled_orders",
                    "cancelled_orders",
                    "cancelados",
                    "pedidos_cancelados",
                    "total_canceled_orders",
                },
                "column_tokens": {
                    "canceled",
                    "cancelled",
                    "cancelados",
                    "canceladas",
                    "cancelamento",
                },
            },
            "delivered_orders": {
                "question": {
                    "entregue",
                    "entregues",
                    "entregados",
                    "entregadas",
                    "entrega",
                    "entregas",
                },
                "columns": {
                    "delivered_orders",
                    "orders_delivered",
                    "pedidos_entregues",
                    "total_delivered_orders",
                },
                "column_tokens": {
                    "delivered",
                    "entregues",
                    "entregue",
                    "entregados",
                    "entregadas",
                },
            },
            "average": {
                "question": {
                    "media",
                    "medio",
                    "ticket",
                    "average",
                    "avg",
                    "promedio",
                },
                "columns": {
                    "average",
                    "avg",
                    "average_order_value",
                    "average_ticket",
                    "ticket_medio",
                    "media",
                },
                "column_tokens": {
                    "average",
                    "avg",
                    "media",
                    "medio",
                    "ticket",
                },
            },
            "percentage": {
                "question": {
                    "percentual",
                    "porcentagem",
                    "percent",
                    "percentage",
                    "participacao",
                    "proporcao",
                    "taxa",
                    "share",
                },
                "columns": {
                    "percentage",
                    "percent",
                    "rate",
                    "percentage_rate",
                    "share",
                    "proportion",
                    "percentual",
                    "taxa",
                },
                "column_tokens": {
                    "percentage",
                    "percent",
                    "rate",
                    "share",
                    "proportion",
                    "percentual",
                    "taxa",
                },
            },
        }

        requested_groups = []

        for group_name, config in metric_groups.items():
            if question_tokens.intersection(config["question"]):
                requested_groups.append(group_name)

        if "cancellation_rate" in requested_groups or (
            "canceled_orders" in requested_groups and "percentage" in requested_groups
        ):
            requested_groups = ["cancellation_rate"]

        best_column = None
        best_score = 0

        for column in numeric_columns:
            normalized_column = cls._normalize_text(column)
            column_tokens = cls._tokenize(column)

            score = 0

            for group_name in requested_groups:
                config = metric_groups[group_name]

                if normalized_column in config["columns"]:
                    score += 100

                matching_tokens = column_tokens.intersection(config["column_tokens"])

                score += len(matching_tokens) * 10

                if group_name == "cancellation_rate":
                    if "rate" in column_tokens or "taxa" in column_tokens:
                        score += 30

                    if "percentage" in column_tokens or "percentual" in column_tokens:
                        score += 30

                    if (
                        "cancellation" in column_tokens
                        or "cancelation" in column_tokens
                        or "cancelamento" in column_tokens
                    ):
                        score += 30

            if score > best_score:
                best_score = score
                best_column = column

        if best_column is None or best_score == 0:
            return numeric_columns[0]

        logger.info(
            "Métrica selecionada para o gráfico",
            extra={
                "event": "chart_metric_selected",
                "question": question,
                "selected_column": best_column,
                "score": best_score,
            },
        )

        return best_column

    def _build_single_row_comparison(
        self,
        result: dict,
    ) -> dict | None:
        """Identifica comparações armazenadas em uma única linha."""

        if not isinstance(result, dict):
            return None

        columns = list(result.keys())

        comparison_pairs = [
            (
                "top_city",
                "top_city_revenue",
                "second_city",
                "second_city_revenue",
            ),
            (
                "first_city",
                "first_city_revenue",
                "second_city",
                "second_city_revenue",
            ),
            (
                "top_category",
                "top_category_revenue",
                "second_category",
                "second_category_revenue",
            ),
            (
                "first_category",
                "first_category_revenue",
                "second_category",
                "second_category_revenue",
            ),
            (
                "top_product",
                "top_product_revenue",
                "second_product",
                "second_product_revenue",
            ),
            (
                "first_product",
                "first_product_revenue",
                "second_product",
                "second_product_revenue",
            ),
        ]

        for (
            first_label_key,
            first_value_key,
            second_label_key,
            second_value_key,
        ) in comparison_pairs:
            required_columns = (
                first_label_key,
                first_value_key,
                second_label_key,
                second_value_key,
            )

            if not all(key in columns for key in required_columns):
                continue

            first_label = result.get(first_label_key)
            first_value = result.get(first_value_key)
            second_label = result.get(second_label_key)
            second_value = result.get(second_value_key)

            if (
                first_label is None
                or second_label is None
                or not self._is_numeric(first_value)
                or not self._is_numeric(second_value)
            ):
                continue

            label_name = (
                "city"
                if "city" in first_label_key
                else "category"
                if "category" in first_label_key
                else "product"
            )

            value_name = "revenue"

            chart_data = [
                {
                    label_name: str(first_label),
                    value_name: float(first_value),
                },
                {
                    label_name: str(second_label),
                    value_name: float(second_value),
                },
            ]

            return {
                "type": "bar",
                "title": (
                    f"{self._humanize_column_name(value_name)} "
                    f"por {self._humanize_column_name(label_name)}"
                ),
                "label_key": label_name,
                "value_key": value_name,
                "data": chart_data,
            }

        ranking_prefixes = ("top_", "first_", "second_", "third_")

        for label_key in columns:
            if not any(label_key.startswith(prefix) for prefix in ranking_prefixes):
                continue

            suffix = label_key.split("_", 1)[1]
            label_value = result.get(label_key)

            if label_value is None:
                continue

            value_candidates = [
                f"{label_key}_value",
                f"{label_key}_revenue",
                f"{label_key}_total",
                f"{label_key}_count",
                f"{label_key}_amount",
            ]

            value_key = next(
                (
                    key
                    for key in value_candidates
                    if key in columns and self._is_numeric(result.get(key))
                ),
                None,
            )

            if value_key is None:
                continue

            second_label_key = f"second_{suffix}"

            if second_label_key not in columns:
                continue

            second_label = result.get(second_label_key)

            if second_label is None:
                continue

            second_value_candidates = [
                f"{second_label_key}_value",
                f"{second_label_key}_revenue",
                f"{second_label_key}_total",
                f"{second_label_key}_count",
                f"{second_label_key}_amount",
            ]

            second_value_key = next(
                (
                    key
                    for key in second_value_candidates
                    if key in columns and self._is_numeric(result.get(key))
                ),
                None,
            )

            if second_value_key is None:
                continue

            value_name = suffix

            chart_data = [
                {
                    "category": str(label_value),
                    value_name: float(result[value_key]),
                },
                {
                    "category": str(second_label),
                    value_name: float(result[second_value_key]),
                },
            ]

            return {
                "type": "bar",
                "title": (f"{self._humanize_column_name(value_name)} por categoria"),
                "label_key": "category",
                "value_key": value_name,
                "data": chart_data,
            }

        return None

    @classmethod
    def _build_single_row_status_chart(
        cls,
        result: dict,
    ) -> dict | None:
        """
        Gera uma distribuição quando uma linha contém contagens
        independentes de diferentes status.

        Colunas de total geral, taxas e percentuais são ignoradas
        para impedir dupla contagem.
        """

        if not isinstance(result, dict):
            return None

        status_definitions = {
            "delivered": {
                "delivered",
                "entregue",
                "entregues",
                "entregados",
                "entregadas",
            },
            "canceled": {
                "canceled",
                "cancelled",
                "cancelado",
                "cancelados",
                "cancelada",
                "canceladas",
            },
            "pending": {
                "pending",
                "pendente",
                "pendentes",
            },
            "processing": {
                "processing",
                "preparing",
                "preparo",
                "preparacao",
                "preparando",
                "processando",
            },
        }

        status_labels = {
            "delivered": "Entregues",
            "canceled": "Cancelados",
            "pending": "Pendentes",
            "processing": "Em processamento",
        }

        chart_data = []

        for column, value in result.items():
            if not cls._is_numeric(value) or value < 0:
                continue

            tokens = cls._tokenize(column)

            if tokens.intersection(
                {
                    "rate",
                    "percentage",
                    "percent",
                    "percentual",
                    "porcentagem",
                    "taxa",
                    "share",
                    "proportion",
                }
            ):
                continue

            matched_status = next(
                (
                    status
                    for status, terms in status_definitions.items()
                    if tokens.intersection(terms)
                ),
                None,
            )

            if matched_status is None:
                continue

            chart_data.append(
                {
                    "status": status_labels[matched_status],
                    "total_orders": float(value),
                }
            )

        if len(chart_data) < 2:
            return None

        total_value = sum(item["total_orders"] for item in chart_data)

        if total_value <= 0:
            return None

        return {
            "type": "pie",
            "title": "Distribuição de Pedidos por Status",
            "label_key": "status",
            "value_key": "total_orders",
            "data": chart_data,
        }

    def _build_chart_config(
        self,
        results: list[dict],
        question: str = "",
    ) -> dict | None:
        """Seleciona e prepara a visualização mais adequada para os resultados."""

        if not results:
            return None

        if len(results) == 1:
            # Uma solicitação explícita de indicadores deve prevalecer
            # sobre a heurística genérica de distribuição por status.
            if self._is_explicit_kpi_question(question):
                kpi_chart = self._build_single_row_kpi_chart(
                    results[0],
                    question,
                )

                if kpi_chart is not None:
                    return kpi_chart

            comparison_chart = self._build_single_row_comparison(results[0])

            if comparison_chart is not None:
                return comparison_chart

            status_chart = self._build_single_row_status_chart(results[0])

            if status_chart is not None:
                return status_chart

            # Mantém a compatibilidade com perguntas numéricas genéricas
            # que também possam ser representadas como KPIs.
            kpi_chart = self._build_single_row_kpi_chart(
                results[0],
                question,
            )

            if kpi_chart is not None:
                return kpi_chart

            return None

        columns = list(results[0].keys())

        if len(columns) < 2:
            return None

        hour_columns = {column for column in columns if self._is_hour_column(column)}

        numeric_columns = [
            column
            for column in columns
            if column not in hour_columns
            and all(
                row.get(column) is not None and self._is_numeric(row.get(column))
                for row in results
            )
        ]

        # Em pedidos de heatmap, dimensões discretas podem chegar do SQL
        # como inteiros (por exemplo, DAYOFWEEK = 0..6). Elas não devem
        # ser confundidas com métricas apenas por serem numericamente tipadas.
        heatmap_intent = self._is_heatmap_question(question) or (
            self._is_hour_question(question) and bool(hour_columns)
        )

        numeric_dimension_columns = []

        if heatmap_intent:
            for column in numeric_columns:
                if self._is_metric_column(column) or self._is_identifier_column(column):
                    continue

                distinct_values = {
                    row.get(column) for row in results if row.get(column) is not None
                }

                if 2 <= len(distinct_values) <= MAX_HEATMAP_ROWS:
                    numeric_dimension_columns.append(column)

            if numeric_dimension_columns:
                numeric_columns = [
                    column
                    for column in numeric_columns
                    if column not in numeric_dimension_columns
                ]

        categorical_columns = [
            column
            for column in columns
            if column in hour_columns
            or (
                column not in numeric_columns
                and all(row.get(column) is not None for row in results)
            )
        ]

        categorical_columns.extend(numeric_dimension_columns)

        if not numeric_columns or not categorical_columns:
            return None

        # ------------------------------------------------------
        # DISPERSÃO MULTIDIMENSIONAL
        # ------------------------------------------------------

        scatter_chart = self._build_scatter_chart_config(
            results=results,
            categorical_columns=categorical_columns,
            numeric_columns=numeric_columns,
            question=question,
        )

        if scatter_chart is not None:
            return scatter_chart

        # ------------------------------------------------------
        # HEATMAP COM DUAS DIMENSÕES CATEGÓRICAS
        # ------------------------------------------------------

        heatmap_chart = self._build_heatmap_chart_config(
            results=results,
            categorical_columns=categorical_columns,
            numeric_columns=numeric_columns,
            question=question,
        )

        if heatmap_chart is not None:
            return heatmap_chart

        time_columns = [
            column for column in categorical_columns if self._is_time_column(column)
        ]

        hour_time_columns = [
            column for column in time_columns if self._is_hour_column(column)
        ]

        date_time_columns = [
            column for column in time_columns if not self._is_hour_column(column)
        ]

        # Prefere a dimensão de hora quando a pergunta trata
        # de horários de pico ou distribuição por hora do dia.
        if self._is_hour_question(question) and hour_time_columns:
            label_key = max(
                hour_time_columns,
                key=lambda column: len(
                    {
                        self._normalize_chart_label(
                            row[column],
                            hour_dimension=True,
                        )
                        for row in results
                    }
                ),
            )

        # Para evolução temporal, prioriza data, mês ou timestamp.
        elif date_time_columns:
            label_key = max(
                date_time_columns,
                key=lambda column: len({str(row[column]) for row in results}),
            )

        elif time_columns:
            label_key = max(
                time_columns,
                key=lambda column: len({str(row[column]) for row in results}),
            )

        else:
            label_key = max(
                categorical_columns,
                key=lambda column: len({str(row[column]) for row in results}),
            )

        is_hour_dimension = self._is_hour_column(label_key)
        is_temporal_chart = self._is_time_column(label_key)

        normalized_labels = [
            self._normalize_chart_label(
                row[label_key],
                hour_dimension=is_hour_dimension,
            )
            for row in results
        ]

        categories = set(normalized_labels)

        # ------------------------------------------------------
        # MÉTRICAS POR ENTIDADE
        # ------------------------------------------------------

        if not is_temporal_chart:
            entity_chart = self._build_entity_metric_chart_config(
                results,
                label_key=label_key,
                numeric_columns=numeric_columns,
                question=question,
            )

            if entity_chart is not None:
                return entity_chart

        # ------------------------------------------------------
        # GRÁFICO TEMPORAL COM MÚLTIPLAS MÉTRICAS
        # ------------------------------------------------------

        if (
            is_temporal_chart
            and len(numeric_columns) >= 2
            and len(numeric_columns) <= 8
            and len(categories) <= MAX_TEMPORAL_CHART_CATEGORIES
        ):
            wide_series_columns = numeric_columns

            # Preserva exatamente o contrato público das séries:
            # data_key e label.
            series_metadata = [
                {
                    "data_key": f"series_{index}",
                    "label": self._humanize_column_name(column),
                }
                for index, column in enumerate(wide_series_columns)
            ]

            wide_chart_data = []
            seen_categories = set()
            has_duplicate_category = False

            for row in results:
                category_value = self._normalize_chart_label(
                    row[label_key],
                    hour_dimension=is_hour_dimension,
                )

                if category_value in seen_categories:
                    has_duplicate_category = True
                    break

                seen_categories.add(category_value)

                chart_row = {
                    label_key: category_value,
                }

                for index, column in enumerate(wide_series_columns):
                    chart_row[f"series_{index}"] = float(row[column])

                wide_chart_data.append(chart_row)

            if not has_duplicate_category:
                series_labels = [item["label"] for item in series_metadata]

                series_title = " e ".join(series_labels)

                logger.info(
                    "Gráfico temporal com múltiplas métricas numéricas gerado",
                    extra={
                        "event": "wide_grouped_chart_generated",
                        "label_key": label_key,
                        "numeric_columns": wide_series_columns,
                        "series_count": len(series_metadata),
                        "category_count": len(wide_chart_data),
                    },
                )

                return {
                    "type": "bar",
                    "visualization": "grouped",
                    "title": (
                        f"{series_title} por "
                        f"{'hora do dia' if is_hour_dimension else self._humanize_column_name(label_key)}"
                    ),
                    "label_key": label_key,
                    "value_key": wide_series_columns[0],
                    "series": series_metadata,
                    "data": sorted(
                        wide_chart_data,
                        key=lambda row: self._chart_sort_key(row[label_key]),
                    ),
                }

            logger.warning(
                "Gráfico temporal com múltiplas métricas ignorado "
                "por categorias duplicadas",
                extra={
                    "event": "wide_grouped_chart_duplicate_category",
                    "label_key": label_key,
                    "numeric_columns": wide_series_columns,
                },
            )

        # ------------------------------------------------------
        # IDENTIFICAÇÃO DA MÉTRICA PRINCIPAL
        # ------------------------------------------------------

        value_key = self._select_value_column(
            question=question,
            numeric_columns=numeric_columns,
        )

        series_terms = {
            "status",
            "category",
            "categoria",
            "type",
            "tipo",
            "method",
            "payment",
        }

        series_candidates = [
            column
            for column in categorical_columns
            if column != label_key
            and 2 <= len({str(row[column]) for row in results}) <= 8
        ]

        series_key = None

        if is_temporal_chart and series_candidates:
            series_key = max(
                series_candidates,
                key=lambda column: (
                    bool(self._tokenize(column).intersection(series_terms)),
                    len({str(row[column]) for row in results}),
                ),
            )

        # ------------------------------------------------------
        # GRÁFICOS TEMPORAIS COM SÉRIES AGRUPADAS
        # ------------------------------------------------------

        if series_key is not None:
            series_values = sorted({str(row[series_key]) for row in results})

            if len(series_values) >= 2:
                series_data_keys = {}
                chart_series = []

                for index, series_value in enumerate(series_values):
                    data_key = f"series_{index}"

                    series_data_keys[series_value] = data_key

                    chart_series.append(
                        {
                            "data_key": data_key,
                            "label": series_value.strip().title(),
                        }
                    )

                grouped_rows = {}
                has_duplicate_combination = False

                for row in results:
                    label_value = self._normalize_chart_label(
                        row[label_key],
                        hour_dimension=is_hour_dimension,
                    )
                    series_value = str(row[series_key])

                    data_key = series_data_keys[series_value]

                    chart_row = grouped_rows.setdefault(
                        label_value,
                        {
                            label_key: label_value,
                        },
                    )

                    if data_key in chart_row:
                        has_duplicate_combination = True
                        break

                    if not self._is_numeric(row.get(value_key)):
                        has_duplicate_combination = True
                        break

                    chart_row[data_key] = float(row[value_key])

                if not has_duplicate_combination:
                    grouped_data = sorted(
                        grouped_rows.values(),
                        key=lambda row: self._chart_sort_key(row[label_key]),
                    )

                    if len(grouped_data) <= MAX_TEMPORAL_CHART_CATEGORIES:
                        logger.info(
                            "Gráfico com múltiplas séries gerado",
                            extra={
                                "event": "grouped_chart_generated",
                                "label_key": label_key,
                                "series_key": series_key,
                                "value_key": value_key,
                                "series_count": len(series_values),
                                "category_count": len(grouped_rows),
                            },
                        )

                        return {
                            "type": "bar",
                            "visualization": "grouped",
                            "title": (
                                f"{self._humanize_column_name(value_key)} "
                                f"por {self._humanize_column_name(label_key)} "
                                f"e {self._humanize_column_name(series_key)}"
                            ),
                            "label_key": label_key,
                            "value_key": value_key,
                            "series": chart_series,
                            "data": grouped_data,
                        }

                logger.warning(
                    "Gráfico agrupado ignorado por combinações duplicadas "
                    "ou excesso de categorias",
                    extra={
                        "event": "grouped_chart_duplicate_combination",
                        "label_key": label_key,
                        "series_key": series_key,
                    },
                )

        # ------------------------------------------------------
        # PREPARAÇÃO SEGURA DOS DADOS PARA O GRÁFICO
        # ------------------------------------------------------

        chart_results = [
            {
                **row,
                label_key: self._normalize_chart_label(
                    row[label_key],
                    hour_dimension=is_hour_dimension,
                ),
            }
            for row in results
        ]

        chart_labels = [row[label_key] for row in chart_results]
        has_duplicate_labels = len(set(chart_labels)) < len(chart_labels)

        was_aggregated = False
        aggregation_bucket = None

        # A agregação só ocorre quando a métrica é aditiva.
        # Isso evita somar médias, medianas e taxas.
        if has_duplicate_labels:
            if not self._is_additive_metric(value_key):
                logger.info(
                    "Gráfico não gerado: categorias repetidas exigiriam "
                    "agregação não aditiva",
                    extra={
                        "event": "chart_skipped_non_additive_aggregation",
                        "label_key": label_key,
                        "value_key": value_key,
                    },
                )

                return None

            aggregation_bucket = "hour" if is_hour_dimension else None

            aggregated_results = self._aggregate_chart_results(
                results,
                label_key=label_key,
                value_key=value_key,
                bucket=aggregation_bucket,
            )

            if not aggregated_results:
                return None

            chart_results = aggregated_results
            was_aggregated = True

            logger.info(
                "Dados do gráfico agregados por dimensão",
                extra={
                    "event": "chart_data_aggregated",
                    "label_key": label_key,
                    "value_key": value_key,
                    "aggregation": aggregation_bucket or "category",
                    "source_rows": len(results),
                    "chart_rows": len(chart_results),
                },
            )

        # ------------------------------------------------------
        # REDUÇÃO TEMPORAL PARA COMPETÊNCIA MENSAL
        # ------------------------------------------------------

        chart_categories = {str(row[label_key]) for row in chart_results}

        was_monthly_aggregated = False

        if (
            is_temporal_chart
            and not is_hour_dimension
            and len(chart_categories) > MAX_TEMPORAL_CHART_CATEGORIES
        ):
            if not self._is_additive_metric(value_key):
                logger.info(
                    "Gráfico temporal não gerado: a quantidade de períodos "
                    "exige uma agregação não aditiva",
                    extra={
                        "event": "chart_skipped_temporal_cardinality",
                        "label_key": label_key,
                        "value_key": value_key,
                        "category_count": len(chart_categories),
                    },
                )

                return None

            monthly_results = self._aggregate_chart_results(
                chart_results,
                label_key=label_key,
                value_key=value_key,
                bucket="month",
            )

            if not monthly_results:
                logger.info(
                    "Gráfico temporal não gerado: não foi possível "
                    "identificar competências mensais válidas",
                    extra={
                        "event": "chart_skipped_monthly_aggregation",
                        "label_key": label_key,
                    },
                )

                return None

            chart_results = monthly_results
            chart_categories = {str(row[label_key]) for row in chart_results}
            was_monthly_aggregated = True
            was_aggregated = True

            logger.info(
                "Série temporal consolidada por mês",
                extra={
                    "event": "chart_monthly_aggregation",
                    "label_key": label_key,
                    "value_key": value_key,
                    "source_categories": len(categories),
                    "monthly_categories": len(chart_categories),
                },
            )

        # ------------------------------------------------------
        # RANKINGS E DIMENSÕES DE ALTA CARDINALIDADE
        # ------------------------------------------------------

        truncated_ranking = False

        exceeds_general_category_limit = len(chart_categories) > MAX_CHART_CATEGORIES

        within_temporal_category_limit = (
            is_temporal_chart and len(chart_categories) <= MAX_TEMPORAL_CHART_CATEGORIES
        )

        # O limite geral não deve bloquear dimensões temporais
        # que já passaram pela validação específica de até 60 categorias.
        if exceeds_general_category_limit and not within_temporal_category_limit:
            if not (
                self._is_ranking_question(question)
                or self._is_entity_dimension(label_key)
            ):
                logger.info(
                    "Gráfico não gerado: dimensão categórica possui "
                    "muitas categorias e não representa um ranking",
                    extra={
                        "event": "chart_skipped_high_cardinality",
                        "label_key": label_key,
                        "category_count": len(chart_categories),
                    },
                )

                return None

            reverse_order = not self._is_lower_is_better_question(question)

            chart_results = sorted(
                chart_results,
                key=lambda row: float(row[value_key]),
                reverse=reverse_order,
            )[:MAX_RANKING_CHART_CATEGORIES]

            chart_categories = {str(row[label_key]) for row in chart_results}

            truncated_ranking = True

            logger.info(
                "Ranking visual limitado aos principais resultados",
                extra={
                    "event": "chart_ranking_truncated",
                    "label_key": label_key,
                    "value_key": value_key,
                    "source_categories": len(categories),
                    "displayed_categories": len(chart_results),
                    "ascending": not reverse_order,
                },
            )

        # ------------------------------------------------------
        # VALIDAÇÃO FINAL DO GRÁFICO
        # ------------------------------------------------------

        if len(chart_results) < 2:
            return None

        if is_temporal_chart:
            if len(chart_categories) > MAX_TEMPORAL_CHART_CATEGORIES:
                return None

            chart_results = sorted(
                chart_results,
                key=lambda row: self._chart_sort_key(row[label_key]),
            )

        else:
            chart_results = [
                row for row in chart_results if self._is_numeric(row.get(value_key))
            ]

        if len(chart_results) < 2:
            return None

        label_tokens = self._tokenize(label_key)
        is_ranking = self._is_ranking_question(question)
        is_comparison = self._is_comparison_question(question)
        is_distribution = self._is_distribution_question(question)

        proportion_terms = {
            "status",
            "category",
            "categoria",
            "type",
            "tipo",
        }

        is_proportion_dimension = bool(label_tokens.intersection(proportion_terms))

        if is_hour_dimension:
            chart_type = "bar"

        elif is_temporal_chart:
            chart_type = "line"

        elif is_ranking or is_comparison:
            chart_type = "bar"

        elif len(chart_categories) <= 8 and (
            is_distribution or is_proportion_dimension
        ):
            chart_type = "pie"

        else:
            chart_type = "bar"

        chart_data = [
            {
                label_key: row[label_key],
                value_key: float(row[value_key]),
            }
            for row in chart_results
        ]

        value_label = self._humanize_column_name(value_key)

        if is_hour_dimension:
            dimension_label = "hora do dia"

        else:
            dimension_label = self._humanize_column_name(label_key)

        chart_title = f"{value_label} por {dimension_label}"

        if was_monthly_aggregated:
            chart_title += " (agregado por mês)"

        elif is_hour_dimension and was_aggregated:
            chart_title += " (consolidado entre as datas)"

        if truncated_ranking:
            ranking_label = (
                "Menores" if self._is_lower_is_better_question(question) else "Top"
            )

            chart_title = f"{ranking_label} {len(chart_data)} — {chart_title}"

        chart_config = {
            "type": chart_type,
            "visualization": "standard",
            "title": chart_title,
            "label_key": label_key,
            "value_key": value_key,
            "layout": (
                "horizontal" if self._is_entity_dimension(label_key) else "vertical"
            ),
            "interaction": {
                "tooltip": True,
                "legend_toggle": True,
                "zoom": is_temporal_chart,
            },
            "data": chart_data,
        }

        logger.info(
            "Configuração de gráfico gerada",
            extra={
                "event": "chart_configuration_generated",
                "chart_type": chart_type,
                "label_key": label_key,
                "value_key": value_key,
                "source_rows": len(results),
                "chart_rows": len(chart_data),
                "source_category_count": len(categories),
                "displayed_category_count": len(chart_categories),
                "is_temporal": is_temporal_chart,
                "is_hour_dimension": is_hour_dimension,
                "is_ranking": is_ranking,
                "is_comparison": is_comparison,
                "is_distribution": is_distribution,
                "was_aggregated": was_aggregated,
                "was_monthly_aggregated": was_monthly_aggregated,
                "truncated_ranking": truncated_ranking,
            },
        )

        return chart_config

    # ==========================================================
    # EXECUÇÃO DE UMA CONSULTA PLANEJADA
    # ==========================================================

    def _execute_planned_query(
        self,
        planned_query: dict,
        record_stage,
        run_stage,
    ) -> dict:
        """Gera e executa uma consulta independente."""

        query_id = planned_query["id"]
        objective = planned_query["objective"]
        query_question = planned_query["question"]

        prefix = f"query_{query_id}"

        capability_start = perf_counter()

        try:
            run_stage(
                f"{prefix}_capability_validation",
                lambda: validate_analysis_capability(
                    objective=objective,
                    question=query_question,
                ),
            )

        except UnsupportedAnalysisError as exc:
            capability_validation_ms = round(
                (perf_counter() - capability_start) * 1000,
                2,
            )

            logger.warning(
                "Objetivo não suportado pelo schema",
                extra={
                    "event": "planned_query_unsupported",
                    "query_id": query_id,
                    "objective": objective,
                    "failure_type": "unsupported_capability",
                },
            )

            return {
                "id": query_id,
                "objective": objective,
                "question": query_question,
                "status": "failure",
                "failure_type": "unsupported_capability",
                "sql": None,
                "results": [],
                "total_results": 0,
                "chart": None,
                "error": str(exc),
                "sql_executed": False,
                "metrics": {
                    "capability_validation_ms": capability_validation_ms,
                    "sql_generation_ms": 0.0,
                    "sql_correction_ms": 0.0,
                    "sql_execution_ms": 0.0,
                    "total_time_ms": capability_validation_ms,
                },
            }

        capability_validation_ms = round(
            (perf_counter() - capability_start) * 1000,
            2,
        )

        sql = None
        pending_error = None
        execution_attempted = False

        generation_start = perf_counter()

        try:
            try:
                sql = run_stage(
                    f"{prefix}_sql_generation",
                    lambda: self.sql_generator.generate(query_question),
                )

                self.last_sql = sql

            except SQLSyntaxError as exc:
                pending_error = exc
                sql = getattr(exc, "sql", None)
                self.last_sql = sql

            sql_generation_ms = round(
                (perf_counter() - generation_start) * 1000,
                2,
            )

            correction_count = 0
            correction_ms = 0.0
            execution_elapsed = 0.0
            results = None

            def query_stage_callback(
                name,
                status,
                duration_ms,
                details=None,
            ):
                record_stage(
                    f"{prefix}_{name}",
                    status,
                    duration_ms,
                    details,
                )

            self.sql_executor.set_stage_callback(query_stage_callback)

            try:
                while True:
                    if pending_error is not None:
                        if correction_count >= MAX_SQL_CORRECTIONS:
                            raise pending_error

                        correction_count += 1
                        correction_number = correction_count

                        failed_sql = getattr(
                            pending_error,
                            "sql",
                            sql,
                        )

                        error_message = str(pending_error)

                        correction_start = perf_counter()

                        try:
                            sql = run_stage(
                                f"{prefix}_sql_correction_{correction_number}",
                                lambda failed_sql=failed_sql, error_message=error_message: (
                                    self.sql_generator.correct_sql(
                                        question=query_question,
                                        failed_sql=failed_sql,
                                        error_message=error_message,
                                    )
                                ),
                            )

                            self.last_sql = sql
                            pending_error = None

                        except SQLSyntaxError as exc:
                            pending_error = exc
                            sql = getattr(exc, "sql", None)
                            self.last_sql = sql

                        finally:
                            correction_ms += (perf_counter() - correction_start) * 1000

                        continue

                    self.last_sql = sql

                    execution_start = perf_counter()
                    execution_attempted = True

                    try:
                        results = self.sql_executor.execute(sql)
                        pending_error = None
                        break

                    except (
                        SQLSyntaxError,
                        duckdb.ProgrammingError,
                    ) as exc:
                        pending_error = exc

                        self.last_sql = getattr(exc, "sql", None) or sql
                        sql = self.last_sql

                    finally:
                        execution_elapsed += perf_counter() - execution_start

            finally:
                self.sql_executor.set_stage_callback(None)

            sql_execution_ms = round(
                execution_elapsed * 1000,
                2,
            )

            total_query_time = round(
                capability_validation_ms
                + sql_generation_ms
                + correction_ms
                + sql_execution_ms,
                2,
            )

            return {
                "id": query_id,
                "objective": objective,
                "question": query_question,
                "status": "success",
                "sql": sql,
                "results": results,
                "total_results": len(results),
                "chart": None,
                "error": None,
                "sql_executed": execution_attempted,
                "metrics": {
                    "capability_validation_ms": capability_validation_ms,
                    "sql_generation_ms": sql_generation_ms,
                    "sql_correction_ms": round(correction_ms, 2),
                    "sql_execution_ms": sql_execution_ms,
                    "total_time_ms": total_query_time,
                },
            }

        except (
            SQLSyntaxError,
            duckdb.ProgrammingError,
        ) as exc:
            logger.warning(
                "Consulta planejada falhou",
                extra={
                    "event": "planned_query_failed",
                    "query_id": query_id,
                    "objective": objective,
                    "error_type": type(exc).__name__,
                },
            )

            return {
                "id": query_id,
                "objective": objective,
                "question": query_question,
                "status": "failure",
                "sql": sql,
                "results": [],
                "total_results": 0,
                "chart": None,
                "error": str(exc),
                "sql_executed": execution_attempted,
                "metrics": {
                    "capability_validation_ms": capability_validation_ms,
                    "sql_generation_ms": round(
                        (perf_counter() - generation_start) * 1000,
                        2,
                    ),
                    "sql_correction_ms": round(correction_ms, 2),
                    "sql_execution_ms": round(
                        execution_elapsed * 1000,
                        2,
                    ),
                },
            }

    # ==========================================================
    # ANÁLISE COM MÚLTIPLAS CONSULTAS
    # ==========================================================

    def _analyze_multi(
        self,
        question: str,
        data_version,
        analysis_start: float,
        record_stage,
        run_stage,
    ) -> dict:
        """Executa uma análise composta com até cinco consultas."""

        planning_start = perf_counter()

        if self._supports_structured_behavior():
            planning_result = run_stage(
                "query_planning",
                lambda: self.query_planner.plan_with_behavior(question),
            )

        else:
            planning_result = run_stage(
                "query_planning",
                lambda: self._plan_legacy_queries(question),
            )

        planning_ms = round(
            (perf_counter() - planning_start) * 1000,
            2,
        )

        if not isinstance(planning_result, dict):
            raise ValueError(
                "O planejador não retornou uma decisão comportamental válida."
            )

        planning_behavior = planning_result.get("behavior")

        if not isinstance(planning_behavior, dict):
            raise ValueError("O planejador não retornou evidências comportamentais.")

        behavior_type = planning_behavior.get("type")

        if behavior_type in NON_SQL_BEHAVIORS:
            behavior = self._build_behavior(
                behavior_type,
                planning_behavior["reason"],
                clarification_question=planning_behavior.get("clarification_question"),
                limitations=planning_behavior.get("limitations", []),
                supported_information=planning_behavior.get(
                    "supported_information",
                    [],
                ),
                sql_executed=False,
            )

            return self._build_non_sql_result(
                question,
                behavior,
                analysis_mode="multi_query",
                data_version=data_version,
                analysis_start=analysis_start,
                extra_metrics={
                    "query_planning_ms": planning_ms,
                },
            )

        if behavior_type != "answer":
            raise ValueError(
                f"Comportamento inesperado do planejador: {behavior_type!r}."
            )

        plan = planning_result.get("objectives")

        if not isinstance(plan, list) or not plan:
            raise ValueError("O planejador não retornou objetivos válidos.")

        if len(plan) > MAX_SQL_QUERIES:
            raise ValueError(
                f"O planejador excedeu o limite de {MAX_SQL_QUERIES} consultas."
            )

        planning_limitations = list(planning_behavior.get("limitations", []))

        queries = []

        for planned_query in plan:
            query_result = self._execute_planned_query(
                planned_query=planned_query,
                record_stage=record_stage,
                run_stage=run_stage,
            )

            if query_result["status"] == "success" and query_result.get("results"):
                query_result["chart"] = run_stage(
                    f"query_{query_result['id']}_chart_generation",
                    lambda query_result=query_result: self._build_chart_config(
                        query_result["results"],
                        question=query_result["question"],
                    ),
                )

            queries.append(query_result)

        successful_queries = [
            query for query in queries if query["status"] == "success"
        ]

        failed_queries = [
            query
            for query in queries
            if (
                query["status"] == "failure"
                and query.get("failure_type") != "unsupported_capability"
            )
        ]

        unsupported_queries = [
            query
            for query in queries
            if query.get("failure_type") == "unsupported_capability"
        ]

        sql_executed = any(
            query.get(
                "sql_executed",
                query["status"] == "success",
            )
            for query in queries
        )

        limitations = list(planning_limitations)

        for query in unsupported_queries:
            limitations.append(f"{query['objective']}: {query['error']}")

        for query in failed_queries:
            limitations.append(
                f"{query['objective']}: falha na execução da consulta. "
                f"{query.get('error') or 'Erro não especificado.'}"
            )

        limitations = list(dict.fromkeys(limitations))

        # ------------------------------------------------------
        # NENHUMA CONSULTA FOI CONCLUÍDA
        # ------------------------------------------------------

        if not successful_queries:
            if not limitations:
                limitations.append("Nenhum objetivo da análise pôde ser concluído.")

            reason = (
                "Não foi possível produzir uma resposta sustentada "
                "pelas consultas planejadas."
            )

            if sql_executed:
                reason += (
                    " Houve tentativas de execução SQL, mas nenhuma "
                    "consulta foi concluída com sucesso."
                )

            else:
                reason += (
                    " Os objetivos foram considerados incompatíveis "
                    "com as capacidades dos dados disponíveis."
                )

            behavior = self._build_behavior(
                "abstain",
                reason,
                limitations=limitations,
                sql_executed=sql_executed,
            )

            total_time = round(
                (perf_counter() - analysis_start) * 1000,
                2,
            )

            result = {
                "question": question,
                "sql": None,
                "results": [],
                "total_results": 0,
                "answer": self._build_behavior_answer(behavior),
                "answer_evidence": [],
                "chart": None,
                "queries": queries,
                "query_count": len(queries),
                "successful_queries": 0,
                "failed_queries": len(failed_queries),
                "unsupported_queries": len(unsupported_queries),
                "partial_success": False,
                "analysis_mode": "multi_query",
                "provider": self.provider_name,
                "model": self.model,
                "cache_hit": False,
                "behavior": behavior,
                "steps": self.steps,
                "metrics": {
                    "total_time_ms": total_time,
                    "query_planning_ms": planning_ms,
                    "sql_generation_ms": sum(
                        query.get("metrics", {}).get(
                            "sql_generation_ms",
                            0,
                        )
                        for query in queries
                    ),
                    "sql_execution_ms": sum(
                        query.get("metrics", {}).get(
                            "sql_execution_ms",
                            0,
                        )
                        for query in queries
                    ),
                    "response_generation_ms": 0.0,
                    "query_count": len(queries),
                    "successful_queries": 0,
                    "failed_queries": len(failed_queries),
                    "unsupported_queries": len(unsupported_queries),
                    "cache_hit": False,
                },
            }

            self.cache.set(
                question=question,
                data_version=data_version,
                result=result,
                provider=self.provider_name,
                model=self.model,
            )

            return result

        # ------------------------------------------------------
        # SÍNTESE DOS RESULTADOS COM EVIDÊNCIAS
        # ------------------------------------------------------

        response_generation_start = perf_counter()

        generated_response = run_stage(
            "multi_response_generation",
            lambda: self._generate_multi_answer(
                question=question,
                queries=queries,
            ),
        )

        answer = generated_response["answer"]
        answer_evidence = generated_response["answer_evidence"]

        response_generation_ms = round(
            (perf_counter() - response_generation_start) * 1000,
            2,
        )

        # Acrescenta somente limitações relacionadas à disponibilidade
        # dos dados. Falhas operacionais de execução permanecem
        # registradas nas evidências e no histórico.
        display_limitations = list(planning_limitations)

        display_limitations.extend(
            f"{query['objective']}: {query['error']}" for query in unsupported_queries
        )

        display_limitations = list(dict.fromkeys(display_limitations))

        if display_limitations:
            limitation_lines = [f"- {limitation}" for limitation in display_limitations]

            answer = f"{answer.rstrip()}\n\nLimitações dos dados:\n" + "\n".join(
                limitation_lines
            )

        # ------------------------------------------------------
        # CLASSIFICAÇÃO DETERMINÍSTICA DO RESULTADO
        # ------------------------------------------------------

        has_partial_result = bool(
            failed_queries or unsupported_queries or planning_limitations
        )

        supported_information = [
            (
                f"{query['objective']}: consulta concluída "
                f"com {query['total_results']} registro(s) retornado(s)."
            )
            for query in successful_queries
        ]

        if has_partial_result:
            behavior = self._build_behavior(
                "partial_answer",
                (
                    f"{len(successful_queries)} de {len(queries)} "
                    "objetivo(s) foram concluídos com sucesso. "
                    "A resposta foi limitada pelas consultas que "
                    "não puderam ser concluídas."
                ),
                limitations=limitations,
                supported_information=supported_information,
                sql_executed=sql_executed,
            )

        else:
            behavior = self._build_behavior(
                "answer",
                planning_behavior["reason"],
                limitations=[],
                supported_information=supported_information,
                sql_executed=sql_executed,
            )

        primary_query = successful_queries[0]

        sql_generation_ms = round(
            sum(
                query.get("metrics", {}).get(
                    "sql_generation_ms",
                    0,
                )
                for query in queries
            ),
            2,
        )

        sql_execution_ms = round(
            sum(
                query.get("metrics", {}).get(
                    "sql_execution_ms",
                    0,
                )
                for query in queries
            ),
            2,
        )

        total_time = round(
            (perf_counter() - analysis_start) * 1000,
            2,
        )

        analysis_result = {
            "question": question,
            "sql": primary_query.get("sql"),
            "results": primary_query.get("results", []),
            "total_results": primary_query.get(
                "total_results",
                0,
            ),
            "answer": answer,
            "answer_evidence": answer_evidence,
            "chart": primary_query.get("chart"),
            "queries": queries,
            "query_count": len(queries),
            "successful_queries": len(successful_queries),
            "failed_queries": len(failed_queries),
            "unsupported_queries": len(unsupported_queries),
            "partial_success": has_partial_result,
            "analysis_mode": "multi_query",
            "provider": self.provider_name,
            "model": self.model,
            "cache_hit": False,
            "behavior": behavior,
            "steps": self.steps,
            "metrics": {
                "total_time_ms": total_time,
                "query_planning_ms": planning_ms,
                "sql_generation_ms": sql_generation_ms,
                "sql_execution_ms": sql_execution_ms,
                "response_generation_ms": response_generation_ms,
                "query_count": len(queries),
                "successful_queries": len(successful_queries),
                "failed_queries": len(failed_queries),
                "unsupported_queries": len(unsupported_queries),
                "cache_hit": False,
            },
        }

        self.cache.set(
            question=question,
            data_version=data_version,
            result=analysis_result,
            provider=self.provider_name,
            model=self.model,
        )

        logger.info(
            "Análise composta concluída",
            extra={
                "event": "multi_analysis_completed",
                "provider": self.provider_name,
                "model": self.model,
                "behavior": behavior["type"],
                "query_count": len(queries),
                "successful_queries": len(successful_queries),
                "failed_queries": len(failed_queries),
                "unsupported_queries": len(unsupported_queries),
                "answer_evidence_count": len(answer_evidence),
                "total_time_ms": total_time,
            },
        )

        return analysis_result

    # ==========================================================
    # ORQUESTRADOR PRINCIPAL
    # ==========================================================

    def analyze(self, question: str) -> dict:
        """Decide o comportamento, executa SQL e interpreta resultados."""

        self.steps = []
        self.last_sql = None

        if not isinstance(question, str) or not question.strip():
            raise ValueError("A pergunta não pode estar vazia.")

        analysis_start = perf_counter()
        current_stage = "database_version"
        steps = self.steps

        def record_stage(name, status, duration_ms, details=None):
            step = {
                "name": name,
                "status": status,
                "duration_ms": duration_ms,
            }

            if details:
                step["details"] = details

            steps.append(step)

        def run_stage(name, operation):
            """Executa uma etapa e registra seu resultado e duração."""

            nonlocal current_stage

            current_stage = name
            stage_start = perf_counter()

            try:
                result = operation()

            except UnsupportedAnalysisError as exc:
                duration_ms = round(
                    (perf_counter() - stage_start) * 1000,
                    2,
                )

                record_stage(
                    name,
                    "unsupported",
                    duration_ms,
                    str(exc),
                )
                raise

            except Exception:
                duration_ms = round(
                    (perf_counter() - stage_start) * 1000,
                    2,
                )

                record_stage(
                    name,
                    "failed",
                    duration_ms,
                )
                raise

            duration_ms = round(
                (perf_counter() - stage_start) * 1000,
                2,
            )

            record_stage(
                name,
                "completed",
                duration_ms,
            )

            return result

        try:
            # 1. Identificar versão do banco.
            data_version = run_stage(
                "database_version",
                get_database_version,
            )

            # 2. Consultar cache.
            cached_result = run_stage(
                "cache_lookup",
                lambda: self.cache.get(
                    question=question,
                    data_version=data_version,
                    provider=self.provider_name,
                    model=self.model,
                ),
            )

            if cached_result is not None:
                cached_queries = cached_result.get("queries", [])

                if cached_queries:
                    for query in cached_queries:
                        if (
                            query.get("status") == "success"
                            and query.get("chart") is None
                            and query.get("results")
                        ):
                            query["chart"] = run_stage(
                                f"query_{query['id']}_chart_generation",
                                lambda query=query: self._build_chart_config(
                                    query["results"],
                                    question=query["question"],
                                ),
                            )

                    primary_query = next(
                        (
                            query
                            for query in cached_queries
                            if query.get("status") == "success"
                        ),
                        cached_queries[0],
                    )

                    cached_result["chart"] = primary_query.get("chart")

                elif cached_result.get("chart") is None and cached_result.get(
                    "results"
                ):
                    chart = run_stage(
                        "chart_generation",
                        lambda: self._build_chart_config(
                            cached_result["results"],
                            question=question,
                        ),
                    )

                    cached_result["chart"] = chart

                    if chart is not None:
                        self.cache.set(
                            question=question,
                            data_version=data_version,
                            result=cached_result,
                            provider=self.provider_name,
                            model=self.model,
                        )

                # Compatibilidade com resultados antigos do cache.
                if not isinstance(cached_result.get("behavior"), dict):
                    cached_sql_executed = bool(
                        cached_result.get("sql")
                        or any(
                            query.get("status") == "success" for query in cached_queries
                        )
                    )

                    cached_result["behavior"] = self._build_behavior(
                        "answer",
                        "Análise recuperada de um resultado previamente armazenado.",
                        supported_information=[
                            (
                                "A análise foi executada anteriormente "
                                "e recuperada do cache."
                            )
                        ],
                        sql_executed=cached_sql_executed,
                    )

                # Compatibilidade com entradas antigas do cache que
                # ainda não armazenavam evidências das respostas.
                cached_result.setdefault("answer_evidence", [])

                cached_result["cache_hit"] = True
                cached_result["provider"] = self.provider_name
                cached_result["model"] = self.model

                total_time = round(
                    (perf_counter() - analysis_start) * 1000,
                    2,
                )

                record_stage(
                    "cache_hit",
                    "completed",
                    0,
                    "Análise recuperada do cache. Nenhuma chamada à IA foi realizada.",
                )

                cached_result["steps"] = steps
                cached_result.setdefault("metrics", {})
                cached_result["metrics"]["total_time_ms"] = total_time
                cached_result["metrics"]["cache_hit"] = True

                return cached_result

            logger.info(
                "Cache miss: iniciando nova análise",
                extra={
                    "event": "analysis_cache_miss",
                    "provider": self.provider_name,
                    "model": self.model,
                },
            )

            # 3. Inicializar componentes.
            run_stage(
                "ai_initialization",
                self._initialize_ai_components,
            )

            # 4. Identificar se a pergunta é composta.
            if self._requires_query_planning(question):
                return self._analyze_multi(
                    question=question,
                    data_version=data_version,
                    analysis_start=analysis_start,
                    record_stage=record_stage,
                    run_stage=run_stage,
                )

            # ==================================================
            # FLUXO DE PERGUNTA SIMPLES
            # ==================================================

            # 5. Verificar capacidade conhecida antes de gerar SQL.
            capability_start = perf_counter()

            try:
                run_stage(
                    "capability_validation",
                    lambda: validate_analysis_capability(
                        objective=question,
                        question=question,
                    ),
                )

            except UnsupportedAnalysisError as exc:
                capability_validation_ms = round(
                    (perf_counter() - capability_start) * 1000,
                    2,
                )

                behavior = self._build_behavior(
                    "abstain",
                    (
                        "A solicitação não pode ser respondida "
                        "com a granularidade disponível no schema."
                    ),
                    limitations=[str(exc)],
                    sql_executed=False,
                )

                return self._build_non_sql_result(
                    question,
                    behavior,
                    analysis_mode="single_query",
                    data_version=data_version,
                    analysis_start=analysis_start,
                    extra_metrics={
                        "capability_validation_ms": capability_validation_ms,
                    },
                )

            capability_validation_ms = round(
                (perf_counter() - capability_start) * 1000,
                2,
            )

            # 6. Decidir comportamento e gerar SQL quando necessário.
            sql_generation_start = perf_counter()
            pending_error = None
            sql = None

            try:
                if self._supports_structured_behavior():
                    generation_result = run_stage(
                        "behavior_and_sql_generation",
                        lambda: self.sql_generator.generate_with_behavior(question),
                    )

                else:
                    generation_result = run_stage(
                        "sql_generation",
                        lambda: self._generate_legacy_sql(question),
                    )

                if not isinstance(generation_result, dict):
                    raise ValueError("O SQLGenerator não retornou uma decisão válida.")

                behavior_data = generation_result.get("behavior")

                if not isinstance(behavior_data, dict):
                    raise ValueError(
                        "O SQLGenerator não retornou evidências comportamentais."
                    )

                behavior_type = behavior_data.get("type")

                if behavior_type in NON_SQL_BEHAVIORS:
                    behavior = self._build_behavior(
                        behavior_type,
                        behavior_data["reason"],
                        clarification_question=behavior_data.get(
                            "clarification_question"
                        ),
                        limitations=behavior_data.get("limitations", []),
                        supported_information=behavior_data.get(
                            "supported_information",
                            [],
                        ),
                        sql_executed=False,
                    )

                    behavior_decision_ms = round(
                        (perf_counter() - sql_generation_start) * 1000,
                        2,
                    )

                    return self._build_non_sql_result(
                        question,
                        behavior,
                        analysis_mode="single_query",
                        data_version=data_version,
                        analysis_start=analysis_start,
                        extra_metrics={
                            "capability_validation_ms": capability_validation_ms,
                            "behavior_decision_ms": behavior_decision_ms,
                        },
                    )

                if behavior_type != "answer":
                    raise ValueError(
                        f"Comportamento inesperado do SQLGenerator: {behavior_type!r}."
                    )

                behavior = self._build_behavior(
                    "answer",
                    behavior_data["reason"],
                    clarification_question=None,
                    limitations=behavior_data.get("limitations", []),
                    supported_information=behavior_data.get(
                        "supported_information",
                        [],
                    ),
                    sql_executed=False,
                )

                sql = generation_result.get("sql")

                if not isinstance(sql, str) or not sql.strip():
                    raise ValueError(
                        "Uma decisão answer precisa apresentar SQL válido."
                    )

                self.last_sql = sql

            except SQLSyntaxError as exc:
                # A geração pode falhar por sintaxe antes de existir
                # uma consulta executável. O erro deve entrar no mesmo
                # mecanismo de correção utilizado nos erros do DuckDB.
                pending_error = exc
                sql = getattr(exc, "sql", None)
                self.last_sql = sql

                behavior = self._build_behavior(
                    "answer",
                    (
                        "A pergunta foi considerada respondível; "
                        "a consulta SQL precisou passar pelo processo "
                        "de recuperação."
                    ),
                    sql_executed=False,
                )

                logger.warning(
                    "Erro de sintaxe durante a geração inicial de SQL.",
                    extra={
                        "event": "initial_sql_generation_error",
                        "provider": self.provider_name,
                        "model": self.model,
                        "error_type": type(exc).__name__,
                    },
                )

            sql_generation_ms = round(
                (perf_counter() - sql_generation_start) * 1000,
                2,
            )

            # 7. Executar SQL com correções limitadas.
            sql_execution_elapsed = 0.0
            correction_count = 0
            execution_attempted = False

            self.sql_executor.set_stage_callback(record_stage)

            try:
                while True:
                    if pending_error is not None:
                        if correction_count >= MAX_SQL_CORRECTIONS:
                            raise pending_error

                        correction_count += 1
                        correction_number = correction_count

                        failed_sql = getattr(
                            pending_error,
                            "sql",
                            sql,
                        )

                        error_message = str(pending_error)

                        logger.warning(
                            "Recoverable SQL error. Requesting correction.",
                            extra={
                                "event": "sql_correction_requested",
                                "provider": self.provider_name,
                                "model": self.model,
                                "correction_attempt": correction_number,
                                "max_corrections": MAX_SQL_CORRECTIONS,
                                "error_type": type(pending_error).__name__,
                            },
                        )

                        try:
                            sql = run_stage(
                                f"sql_correction_{correction_number}",
                                lambda failed_sql=failed_sql, error_message=error_message: (
                                    self.sql_generator.correct_sql(
                                        question=question,
                                        failed_sql=failed_sql,
                                        error_message=error_message,
                                    )
                                ),
                            )

                            self.last_sql = sql
                            pending_error = None

                        except SQLSyntaxError as exc:
                            pending_error = exc
                            sql = getattr(exc, "sql", None)
                            self.last_sql = sql

                            continue

                    current_stage = f"sql_execution_attempt_{correction_count + 1}"

                    self.last_sql = sql

                    execution_start = perf_counter()
                    execution_attempted = True

                    try:
                        results = self.sql_executor.execute(sql)
                        pending_error = None
                        break

                    except (
                        SQLSyntaxError,
                        duckdb.ProgrammingError,
                    ) as exc:
                        pending_error = exc

                        self.last_sql = getattr(exc, "sql", None) or sql
                        sql = self.last_sql

                    finally:
                        sql_execution_elapsed += perf_counter() - execution_start

            finally:
                self.sql_executor.set_stage_callback(None)

            sql_execution_ms = round(
                sql_execution_elapsed * 1000,
                2,
            )

            # 8. Interpretar resultados e produzir evidências.
            response_generation_start = perf_counter()

            generated_response = run_stage(
                "response_generation",
                lambda: self._generate_single_answer(
                    question=question,
                    sql=sql,
                    results=results,
                ),
            )

            answer = generated_response["answer"]
            answer_evidence = generated_response["answer_evidence"]

            response_generation_ms = round(
                (perf_counter() - response_generation_start) * 1000,
                2,
            )

            # 9. Gerar gráfico.
            chart = run_stage(
                "chart_generation",
                lambda: self._build_chart_config(
                    results,
                    question=question,
                ),
            )

            # 10. Registrar evidências após execução real.
            behavior["sql_executed"] = execution_attempted
            behavior["supported_information"] = [
                (
                    "Consulta SQL executada com sucesso; "
                    f"{len(results)} registro(s) retornado(s)."
                )
            ]

            # 11. Métricas.
            total_time = round(
                (perf_counter() - analysis_start) * 1000,
                2,
            )

            # 12. Montar resultado mantendo contrato legado.
            analysis_result = {
                "question": question,
                "sql": sql,
                "results": results,
                "total_results": len(results),
                "answer": answer,
                "answer_evidence": answer_evidence,
                "chart": chart,
                "queries": [],
                "query_count": 1,
                "successful_queries": 1,
                "failed_queries": 0,
                "unsupported_queries": 0,
                "partial_success": False,
                "analysis_mode": "single_query",
                "provider": self.provider_name,
                "model": self.model,
                "cache_hit": False,
                "behavior": behavior,
                "steps": steps,
                "metrics": {
                    "total_time_ms": total_time,
                    "capability_validation_ms": capability_validation_ms,
                    "sql_generation_ms": sql_generation_ms,
                    "sql_execution_ms": sql_execution_ms,
                    "response_generation_ms": response_generation_ms,
                    "query_count": 1,
                    "successful_queries": 1,
                    "failed_queries": 0,
                    "cache_hit": False,
                },
            }

            # 13. Armazenar no cache, incluindo as evidências.
            current_stage = "cache_storage"

            self.cache.set(
                question=question,
                data_version=data_version,
                result=analysis_result,
                provider=self.provider_name,
                model=self.model,
            )

            logger.info(
                "Análise concluída com sucesso",
                extra={
                    "event": "analysis_completed",
                    "provider": self.provider_name,
                    "model": self.model,
                    "behavior": behavior["type"],
                    "answer_evidence_count": len(answer_evidence),
                    "total_time_ms": total_time,
                    "sql_generation_ms": sql_generation_ms,
                    "sql_execution_ms": sql_execution_ms,
                    "response_generation_ms": response_generation_ms,
                    "total_results": len(results),
                    "cache_hit": False,
                },
            )

            return analysis_result

        except Exception:
            total_time = round(
                (perf_counter() - analysis_start) * 1000,
                2,
            )

            logger.exception(
                "Falha durante a análise de negócio",
                extra={
                    "event": "analysis_failed",
                    "stage": current_stage,
                    "provider": self.provider_name,
                    "model": self.model,
                    "total_time_ms": total_time,
                },
            )

            raise
