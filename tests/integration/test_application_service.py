"""Маршрутизация запросов через реальные компоненты и FakeLLMGateway."""

import json

import pytest

from semantic_knowledge.application.service import ApplicationService, ProcessingRequest
from semantic_knowledge.domain.models import (
    AnswerStatus,
    IntentCategory,
    SemanticGraph,
    SemanticNode,
)
from semantic_knowledge.domain.patches import UpdateNode
from semantic_knowledge.graph.patch_applier import PatchApplier
from semantic_knowledge.graph.patch_planner import PatchPlanner
from semantic_knowledge.graph.subgraph_selector import SubgraphSelector
from semantic_knowledge.llm import (
    AnswerGenerator,
    ChangeExplainer,
    FakeLLMGateway,
    GenerationParams,
    IntentClassifier,
    LLMResponse,
    LLMTimeoutError,
    PromptRegistry,
    SemanticExtractor,
)


@pytest.fixture
def gateway_and_service() -> tuple[FakeLLMGateway, ApplicationService]:
    gateway = FakeLLMGateway()
    registry = PromptRegistry()
    params = GenerationParams(model="fake", max_output_tokens=4096)
    return gateway, ApplicationService(
        classifier=IntentClassifier(gateway, registry, params),
        selector=SubgraphSelector(),
        answer_generator=AnswerGenerator(gateway, registry, params),
        change_explainer=ChangeExplainer(gateway, registry, params),
        extractor=SemanticExtractor(gateway, registry, params),
        planner=PatchPlanner(),
        applier=PatchApplier(),
    )


def extraction(*entities: dict[str, str]) -> LLMResponse:
    payload = {"contract_version": "1", "entities": entities, "relations": [], "warnings": []}
    return LLMResponse(json.dumps(payload), "fake", finish_reason="stop")


@pytest.mark.parametrize("confirmation", [None, False, True])
def test_ingest_confirms_validated_changes(gateway_and_service, confirmation) -> None:
    gateway, service = gateway_and_service
    gateway.enqueue(
        "knowledge.extract",
        extraction({"local_id": "e1", "name": "Анна", "type": "person", "mention": "Анна"}),
    )
    graph = SemanticGraph()
    callback = None if confirmation is None else lambda preview: confirmation
    result = service.process(ProcessingRequest("ingest", "Анна"), graph, confirm=callback)

    gateway.assert_all_consumed()
    assert result.intent is IntentCategory.INGEST
    assert result.decision is None
    assert result.confirmation_required is (confirmation is None)
    assert result.patch_result is not None
    assert result.patch_result.graph.nodes[0].name == "Анна"
    assert result.changed is (confirmation is True)
    assert result.graph.revision == int(confirmation is True)
    assert graph.nodes == ()


def test_update_applies_explicit_edit_within_context(gateway_and_service) -> None:
    gateway, service = gateway_and_service
    graph = SemanticGraph(nodes=(SemanticNode("person", "Анна", "person"),))
    request = ProcessingRequest(
        "update", "Анна", explicit_changes=(UpdateNode("person", {"label": "Анна Орлова"}),)
    )
    result = service.process(request, graph, confirm=lambda preview: True)

    assert gateway.calls == []
    assert result.changed
    assert result.graph.node("person").name == "Анна Орлова"
    assert graph.node("person").name == "Анна"


def test_automatic_question_classifies_then_handles_empty_context(gateway_and_service) -> None:
    gateway, service = gateway_and_service
    gateway.enqueue(
        "intent.classify",
        LLMResponse(
            '{"contract_version":"1","category":"QUESTION","confidence":1,'
            '"reason":"Это вопрос.","needs_clarification":false}',
            "fake",
            finish_reason="stop",
        ),
    )
    graph = SemanticGraph()
    result = service.process(ProcessingRequest("process", "Где работает Анна?"), graph)

    gateway.assert_all_consumed()
    assert result.intent is IntentCategory.QUESTION
    assert result.decision is not None
    assert result.answer is not None
    assert result.answer.status is AnswerStatus.INSUFFICIENT_CONTEXT
    assert result.graph is graph


def test_empty_automatic_input_does_not_call_gateway(gateway_and_service) -> None:
    gateway, service = gateway_and_service
    result = service.process(ProcessingRequest("process", " "), SemanticGraph())

    assert result.intent is IntentCategory.UNKNOWN
    assert gateway.calls == []


def test_no_facts_never_requests_confirmation(gateway_and_service) -> None:
    gateway, service = gateway_and_service
    gateway.enqueue("knowledge.extract", extraction())
    graph = SemanticGraph()

    def unexpected_confirmation(_preview):
        pytest.fail("Запрошено подтверждение пустого изменения")

    result = service.process(
        ProcessingRequest("ingest", "Привет"), graph, confirm=unexpected_confirmation
    )
    assert result.message == "Без изменений."
    assert result.graph is graph


def test_component_error_keeps_its_type_and_code(gateway_and_service) -> None:
    gateway, service = gateway_and_service
    timeout = LLMTimeoutError("timeout")
    gateway.enqueue("knowledge.extract", timeout)

    with pytest.raises(LLMTimeoutError) as error:
        service.process(ProcessingRequest("ingest", "Анна"), SemanticGraph())

    assert error.value is timeout
