"""Генерация ответов строго по выбранному подграфу семантической модели."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import cast

from semantic_knowledge.domain.models import (
    AnswerResult,
    AnswerStatus,
    SemanticGraph,
)
from semantic_knowledge.graph.subgraph_selector import SubgraphSelection
from semantic_knowledge.graph.validator import GraphValidator

from .errors import AnswerGenerationError, LLMInvalidResponseError
from .gateway import GenerationParams, LLMGateway
from .prompt_registry import PromptRegistry
from .structured import generate_structured

type SelectedSubgraph = SemanticGraph | SubgraphSelection


class AnswerGenerator:
    """Формирует проверенный ответ по одному выбранному подграфу."""

    def __init__(
        self,
        gateway: LLMGateway,
        prompt_registry: PromptRegistry,
        params: GenerationParams,
    ) -> None:
        self._gateway = gateway
        self._prompt_registry = prompt_registry
        self._params = params

    def generate(self, question: str, subgraph: SelectedSubgraph) -> AnswerResult:
        """Ответить на вопрос, не передавая LLM ничего за пределами подграфа.

        Пустой подграф обрабатывается локально. Для ответа от LLM выполняется
        строгая JSON-проверка, затем каждый возвращённый ID сверяется с теми
        узлами и связями, которые действительно были переданы модели.
        """

        if not isinstance(question, str):
            raise TypeError("question должен быть строкой")
        if not question.strip():
            raise ValueError("question должен быть непустой строкой")

        graph, context = _selected_context(subgraph)
        GraphValidator().validate_or_raise(graph)

        if not graph.nodes and not graph.edges:
            return AnswerResult(
                status=AnswerStatus.INSUFFICIENT_CONTEXT,
                answer="В выбранном подграфе недостаточно сведений для ответа.",
            )

        schema = json.loads(
            files("semantic_knowledge.llm")
            .joinpath("schemas", "answer-result.schema.json")
            .read_text(encoding="utf-8")
        )
        request = self._prompt_registry.build_request(
            "answer.generate",
            variables={"question": question, "context": context},
            response_schema=schema,
            params=self._params,
        )
        try:
            data = generate_structured(self._gateway, request)
        except LLMInvalidResponseError as error:
            raise AnswerGenerationError(str(error)) from None

        try:
            result = AnswerResult(
                contract_version=cast(str, data["contract_version"]),
                status=cast(AnswerStatus, data["status"]),
                answer=cast(str, data["answer"]),
                used_node_ids=tuple(cast(list[str], data["used_node_ids"])),
                used_edge_ids=tuple(cast(list[str], data["used_edge_ids"])),
            )
        except (KeyError, TypeError, ValueError):
            raise AnswerGenerationError(
                "Ответ LLM нарушает доменную модель AnswerResult"
            ) from None

        node_ids = {node.id for node in graph.nodes}
        edge_ids = {edge.id for edge in graph.edges}
        if not set(result.used_node_ids).issubset(node_ids):
            raise AnswerGenerationError(
                "Ответ LLM ссылается на узлы, отсутствующие в переданном подграфе"
            )
        if not set(result.used_edge_ids).issubset(edge_ids):
            raise AnswerGenerationError(
                "Ответ LLM ссылается на связи, отсутствующие в переданном подграфе"
            )
        return result


def _selected_context(subgraph: SelectedSubgraph) -> tuple[SemanticGraph, dict[str, object]]:
    if isinstance(subgraph, SubgraphSelection):
        return subgraph.graph, subgraph.to_llm_context()
    if isinstance(subgraph, SemanticGraph):
        return subgraph, _serialize_graph(subgraph)
    raise TypeError(
        "subgraph должен быть SemanticGraph или SubgraphSelection: "
        f"{subgraph!r}"
    )


def _serialize_graph(graph: SemanticGraph) -> dict[str, object]:
    """Сериализовать только поля графа, разрешённые контрактом answer.generate."""

    nodes: list[dict[str, object]] = []
    for node in graph.nodes:
        node_payload: dict[str, object] = {
            "id": node.id,
            "name": node.name,
            "type": node.type.value,
        }
        if node.aliases:
            node_payload["aliases"] = list(node.aliases)
        if node.description:
            node_payload["description"] = node.description
        if node.value_kind is not None:
            node_payload["value_kind"] = node.value_kind.value
        if node.value is not None:
            node_payload["value"] = node.value
        nodes.append(node_payload)

    edges: list[dict[str, object]] = []
    for edge in graph.edges:
        edge_payload: dict[str, object] = {
            "id": edge.id,
            "source_node_id": edge.source_node_id,
            "target_node_id": edge.target_node_id,
            "relation": edge.relation,
        }
        if edge.evidence:
            edge_payload["evidence"] = edge.evidence
        if edge.source_ref:
            edge_payload["source_ref"] = edge.source_ref
        if edge.confidence is not None:
            edge_payload["confidence"] = edge.confidence
        edges.append(edge_payload)

    return {
        "schema_version": graph.schema_version,
        "revision": graph.revision,
        "nodes": nodes,
        "edges": edges,
    }
