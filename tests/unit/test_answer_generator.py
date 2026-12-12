"""Генерация ответов по подграфу с проверкой контракта без сети."""

from __future__ import annotations

import json
from typing import Any

import pytest

from semantic_knowledge.domain.models import (
    AnswerResult,
    AnswerStatus,
    NodeType,
    SemanticEdge,
    SemanticGraph,
    SemanticNode,
)
from semantic_knowledge.graph.subgraph_selector import (
    SelectionOutcome,
    SubgraphSelection,
)
from semantic_knowledge.graph.validator import GraphValidationError
from semantic_knowledge.llm import (
    AnswerGenerationError,
    AnswerGenerator,
    FakeLLMGateway,
    GenerationParams,
    LLMResponse,
    PromptRegistry,
)

PARAMS = GenerationParams(model="fake", max_output_tokens=4096)
QUESTION = "В каком году была основана компания «Север»?"


def make_graph(*, include_unrelated: bool = False) -> SemanticGraph:
    nodes = [
        SemanticNode(
            id="org_sever",
            name="Компания «Север»",
            type=NodeType.ORGANIZATION,
            aliases=("Север",),
        ),
        SemanticNode(
            id="event_foundation",
            name="Основание компании «Север»",
            type=NodeType.EVENT,
        ),
        SemanticNode(
            id="value_year_2018",
            name="2018 год",
            type=NodeType.VALUE,
            value_kind="year",
            value="2018",
        ),
    ]
    edges = [
        SemanticEdge(
            id="edge_sever_has_foundation",
            source_node_id="org_sever",
            target_node_id="event_foundation",
            relation="has_event",
            evidence="Компания «Север» основана в 2018 году.",
            source_ref="doc_001",
        ),
        SemanticEdge(
            id="edge_foundation_year",
            source_node_id="event_foundation",
            target_node_id="value_year_2018",
            relation="occurred_in",
        ),
    ]
    if include_unrelated:
        nodes.append(
            SemanticNode(
                id="org_other",
                name="Компания «Юг»",
                type=NodeType.ORGANIZATION,
            )
        )
    return SemanticGraph(revision=3, nodes=tuple(nodes), edges=tuple(edges))


def answer_payload(**changes: Any) -> dict[str, Any]:
    return {
        "contract_version": "1",
        "status": "ANSWERED",
        "answer": "Компания «Север» была основана в 2018 году.",
        "used_node_ids": ["org_sever", "value_year_2018"],
        "used_edge_ids": ["edge_sever_has_foundation", "edge_foundation_year"],
        **changes,
    }


def prepare(
    data: dict[str, Any] | str,
    *,
    finish_reason: str | None = "stop",
) -> tuple[AnswerGenerator, FakeLLMGateway]:
    gateway = FakeLLMGateway()
    content = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
    gateway.enqueue(
        "answer.generate",
        LLMResponse(content=content, model="fake", finish_reason=finish_reason),
    )
    return AnswerGenerator(gateway, PromptRegistry(), PARAMS), gateway


def test_answer_generator_returns_answer_and_uses_selected_context_only() -> None:
    full_graph = make_graph(include_unrelated=True)
    selected_graph = SemanticGraph(
        schema_version=full_graph.schema_version,
        revision=full_graph.revision,
        nodes=full_graph.nodes[:3],
        edges=full_graph.edges,
    )
    selection = SubgraphSelection(
        graph=selected_graph,
        outcome=SelectionOutcome.MATCHED,
    )
    generator, gateway = prepare(answer_payload())

    result = generator.generate(QUESTION, selection)

    assert isinstance(result, AnswerResult)
    assert result.status is AnswerStatus.ANSWERED
    assert result.answer == "Компания «Север» была основана в 2018 году."
    assert result.used_node_ids == ("org_sever", "value_year_2018")
    assert result.used_edge_ids == ("edge_sever_has_foundation", "edge_foundation_year")
    assert result.contract_version == "1"

    request, = gateway.calls
    assert request.operation == "answer.generate"
    assert request.prompt_version == "1"
    assert request.params == PARAMS
    assert request.messages[0].role == "system"
    assert request.messages[1].role == "user"
    payload = json.loads(request.messages[1].content.splitlines()[-1])
    assert payload == {"question": QUESTION, "context": selection.to_llm_context()}
    assert [node["id"] for node in payload["context"]["nodes"]] == [
        "org_sever",
        "event_foundation",
        "value_year_2018",
    ]
    assert "org_other" not in json.dumps(payload, ensure_ascii=False)
    gateway.assert_all_consumed()


def test_answer_generator_supports_question_about_relation() -> None:
    graph = SemanticGraph(
        nodes=(
            SemanticNode("person_anna", "Анна Смирнова", NodeType.PERSON),
            SemanticNode("org_sever", "Компания «Север»", NodeType.ORGANIZATION),
        ),
        edges=(
            SemanticEdge(
                "edge_founded_by",
                "org_sever",
                "person_anna",
                "founded_by",
                evidence="Компания «Север» основана Анной Смирновой.",
            ),
        ),
    )
    data = answer_payload(
        answer="Компанию «Север» основала Анна Смирнова.",
        used_node_ids=["person_anna", "org_sever"],
        used_edge_ids=["edge_founded_by"],
    )
    generator, _gateway = prepare(data)

    result = generator.generate("Кто основал компанию «Север»?", graph)

    assert result.status is AnswerStatus.ANSWERED
    assert result.used_edge_ids == ("edge_founded_by",)
    assert result.used_node_ids == ("person_anna", "org_sever")


def test_answer_generator_returns_insufficient_context_when_llm_cannot_answer() -> None:
    generator, gateway = prepare(
        {
            "contract_version": "1",
            "status": "INSUFFICIENT_CONTEXT",
            "answer": "В модели недостаточно информации, чтобы определить адрес компании.",
            "used_node_ids": [],
            "used_edge_ids": [],
        }
    )

    result = generator.generate("Где находится компания «Север»?", make_graph())

    assert result.status is AnswerStatus.INSUFFICIENT_CONTEXT
    assert result.used_node_ids == ()
    assert result.used_edge_ids == ()
    gateway.assert_all_consumed()


def test_empty_subgraph_returns_local_insufficient_result_without_llm_call() -> None:
    gateway = FakeLLMGateway()
    generator = AnswerGenerator(gateway, PromptRegistry(), PARAMS)

    result = generator.generate("Что известно?", SemanticGraph())

    assert result.status is AnswerStatus.INSUFFICIENT_CONTEXT
    assert "недостаточно" in result.answer.casefold()
    assert result.used_node_ids == ()
    assert result.used_edge_ids == ()
    assert gateway.calls == []


def test_answer_generator_rejects_node_id_outside_selected_subgraph() -> None:
    generator, _gateway = prepare(answer_payload(used_node_ids=["org_missing"]))

    with pytest.raises(AnswerGenerationError, match="узлы.*отсутствующие"):
        generator.generate(QUESTION, make_graph())


def test_answer_generator_rejects_edge_id_outside_selected_subgraph() -> None:
    generator, _gateway = prepare(answer_payload(used_edge_ids=["edge_missing"]))

    with pytest.raises(AnswerGenerationError, match="связи.*отсутствующие"):
        generator.generate(QUESTION, make_graph())


@pytest.mark.parametrize(
    "data",
    [
        "not json",
        {
            "contract_version": "1",
            "status": "ANSWERED",
            "answer": "Ответ без опорных элементов.",
            "used_node_ids": [],
            "used_edge_ids": [],
        },
        {
            "contract_version": "1",
            "status": "INSUFFICIENT_CONTEXT",
            "answer": "Недостаточно данных.",
            "used_node_ids": ["org_sever"],
            "used_edge_ids": [],
        },
    ],
)
def test_answer_generator_rejects_invalid_llm_result(data: dict[str, Any] | str) -> None:
    generator, _gateway = prepare(data)

    with pytest.raises(AnswerGenerationError):
        generator.generate(QUESTION, make_graph())


def test_answer_generator_rejects_truncated_response() -> None:
    generator, _gateway = prepare(answer_payload(), finish_reason="length")

    with pytest.raises(AnswerGenerationError, match="усечением"):
        generator.generate(QUESTION, make_graph())


def test_answer_generator_validates_subgraph_before_llm_call() -> None:
    invalid_graph = SemanticGraph(
        nodes=(SemanticNode("org_sever", "Север", NodeType.ORGANIZATION),),
        edges=(SemanticEdge("edge_bad", "org_sever", "missing", "related_to"),),
    )
    gateway = FakeLLMGateway()
    generator = AnswerGenerator(gateway, PromptRegistry(), PARAMS)

    with pytest.raises(GraphValidationError):
        generator.generate(QUESTION, invalid_graph)
    assert gateway.calls == []


def test_answer_generator_rejects_empty_question_before_llm_call() -> None:
    gateway = FakeLLMGateway()
    generator = AnswerGenerator(gateway, PromptRegistry(), PARAMS)

    with pytest.raises(ValueError, match="question"):
        generator.generate("   ", make_graph())
    assert gateway.calls == []


def test_answer_result_enforces_status_and_reference_invariants() -> None:
    with pytest.raises(ValueError, match="хотя бы один"):
        AnswerResult(status=AnswerStatus.ANSWERED, answer="Есть ответ")
    with pytest.raises(ValueError, match="должны быть пусты"):
        AnswerResult(
            status=AnswerStatus.INSUFFICIENT_CONTEXT,
            answer="Недостаточно данных.",
            used_node_ids=("org_sever",),
        )
    with pytest.raises(ValueError, match="повтор"):
        AnswerResult(
            status=AnswerStatus.ANSWERED,
            answer="Есть ответ",
            used_node_ids=("org_sever", "org_sever"),
        )
