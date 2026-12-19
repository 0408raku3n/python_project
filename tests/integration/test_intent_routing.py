"""Интеграция правил разрешения намерений с ApplicationService и CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from semantic_knowledge.application.intent_resolution import IntentSource, RoutingStatus
from semantic_knowledge.application.service import ApplicationService, ProcessingRequest
from semantic_knowledge.cli.main import app
from semantic_knowledge.domain.models import IntentCategory, SemanticGraph, SemanticNode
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
from semantic_knowledge.storage.graph_repository import GraphRepository

LONG_QUESTION = (
    "Я готовлю описание проекта «Орбита» и хочу сверить последовательность событий "
    "с уже сохранённой семантической моделью. В черновике отдельно сказано, что "
    "команда сначала обсудила задачи анализа документов, затем согласовала план "
    "исследований, потом подготовила прототип, после этого провела встречи с "
    "заказчиками и уточнила требования. Мне не нужно сохранять этот черновик или "
    "добавлять из него факты. Пожалуйста, перечисли только события, которые уже "
    "связаны с «Орбитой» в графе, и укажи, какие их даты известны."
)


def build_service(
    gateway: FakeLLMGateway,
    *,
    min_read_confidence: float = 0.60,
    min_write_intent_confidence: float = 0.80,
) -> ApplicationService:
    registry = PromptRegistry()
    params = GenerationParams(model="fake", max_output_tokens=4096)
    return ApplicationService(
        classifier=IntentClassifier(gateway, registry, params),
        selector=SubgraphSelector(),
        answer_generator=AnswerGenerator(gateway, registry, params),
        change_explainer=ChangeExplainer(gateway, registry, params),
        extractor=SemanticExtractor(gateway, registry, params),
        planner=PatchPlanner(),
        applier=PatchApplier(),
        min_read_confidence=min_read_confidence,
        min_write_intent_confidence=min_write_intent_confidence,
    )


def decision_payload(
    category: str,
    confidence: float,
    *,
    clarification_question: str | None = None,
) -> LLMResponse:
    data: dict[str, Any] = {
        "contract_version": "1",
        "category": category,
        "confidence": confidence,
        "reason": "Тестовое решение классификатора.",
        "needs_clarification": category == "CLARIFICATION_REQUIRED",
    }
    if category == "CLARIFICATION_REQUIRED":
        data["clarification_question"] = clarification_question or "Какой объект изменить?"
    return LLMResponse(json.dumps(data, ensure_ascii=False), "fake", finish_reason="stop")


def extraction_payload(*names: str) -> LLMResponse:
    data = {
        "contract_version": "1",
        "entities": [
            {
                "local_id": f"e{index}",
                "name": name,
                "type": "person",
                "mention": name,
            }
            for index, name in enumerate(names, start=1)
        ],
        "relations": [],
        "warnings": [],
    }
    return LLMResponse(json.dumps(data, ensure_ascii=False), "fake", finish_reason="stop")


def test_explicit_update_wins_over_conflicting_question_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    graph = SemanticGraph(nodes=(SemanticNode("person", "Анна", "person"),))
    request = ProcessingRequest(
        "update",
        "Кто такая Анна?",
        explicit_changes=(UpdateNode("person", {"label": "Анна Орлова"}),),
    )
    monkeypatch.setattr(
        IntentClassifier,
        "classify",
        lambda *args, **kwargs: pytest.fail("Явная команда не должна вызывать классификатор"),
    )

    result = service.process(request, graph, confirm=lambda _preview: True)

    assert result.intent is IntentCategory.UPDATE
    assert result.intent_source is IntentSource.EXPLICIT_COMMAND
    assert result.explicit_intent is IntentCategory.UPDATE
    assert result.decision is None
    assert result.confidence_threshold is None
    assert result.routing_status is RoutingStatus.ROUTED
    assert result.changed
    assert result.graph.node("person").name == "Анна Орлова"
    assert gateway.calls == []
    gateway.assert_all_consumed()


def test_explicit_ask_document_text_is_not_reclassified_or_rewritten() -> None:
    gateway = FakeLLMGateway()
    service = build_service(gateway)

    result = service.process(
        ProcessingRequest(
            "ask",
            "Компания «Север» основана в 2018 году. В 2021 году выпущен продукт «Орбита».",
        ),
        SemanticGraph(),
    )

    assert result.intent is IntentCategory.QUESTION
    assert result.intent_source is IntentSource.EXPLICIT_COMMAND
    assert result.explicit_intent is IntentCategory.QUESTION
    assert result.decision is None
    assert result.confidence_threshold is None
    assert result.routing_status is RoutingStatus.ROUTED
    assert result.answer is not None
    assert gateway.calls == []


@pytest.mark.parametrize("mode", ["process", "automatic", "ask", "ingest"])
def test_explicit_changes_conflict_with_non_update_mode_without_classifier_call(
    mode: str,
) -> None:
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    request = ProcessingRequest(
        mode,  # type: ignore[arg-type]
        "Обнови данные",
        explicit_changes=(UpdateNode("person", {"label": "Анна Орлова"}),),
    )

    with pytest.raises(ValueError, match="обновлении"):
        service.process(request, SemanticGraph())

    assert gateway.calls == []


@pytest.mark.parametrize(
    ("category", "confidence", "threshold"),
    [
        ("QUESTION", 0.59, 0.60),
        ("UPDATE", 0.79, 0.80),
        ("INGEST", 0.79, 0.80),
    ],
)
def test_low_confidence_automatic_intent_never_writes_and_preserves_decision(
    tmp_path: Path,
    category: str,
    confidence: float,
    threshold: float,
) -> None:
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    before = model.read_bytes()
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    gateway.enqueue("intent.classify", decision_payload(category, confidence))

    def unexpected_confirmation(_preview: object) -> bool:
        pytest.fail("Небезопасный автоматический маршрут не должен предлагать запись")

    result = service.process_file(
        ProcessingRequest("process", "Текст запроса"),
        model,
        confirm=unexpected_confirmation,
    )

    assert result.intent is IntentCategory.CLARIFICATION_REQUIRED
    assert result.intent_source is IntentSource.AUTOMATIC_CLASSIFIER
    assert result.explicit_intent is None
    assert result.decision is not None
    assert result.decision.category is IntentCategory(category)
    assert result.decision.confidence == confidence
    assert result.confidence_threshold == threshold
    assert result.routing_status is RoutingStatus.LOW_CONFIDENCE
    assert result.message is not None and "Недостаточная уверенность" in result.message
    assert not result.changed
    assert result.patch_result is None
    assert result.answer is None
    assert result.save_status == "not_needed"
    assert model.read_bytes() == before
    gateway.assert_all_consumed()


def test_confidence_at_threshold_is_routed() -> None:
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    gateway.enqueue("intent.classify", decision_payload("QUESTION", 0.60))

    result = service.process(ProcessingRequest("process", "Кто работает в отделе?"), SemanticGraph())

    assert result.intent is IntentCategory.QUESTION
    assert result.intent_source is IntentSource.AUTOMATIC_CLASSIFIER
    assert result.decision is not None
    assert result.decision.confidence == 0.60
    assert result.confidence_threshold == 0.60
    assert result.routing_status is RoutingStatus.ROUTED
    assert result.answer is not None
    gateway.assert_all_consumed()


def test_confidence_at_write_threshold_allows_automatic_ingest_planning() -> None:
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    gateway.enqueue("intent.classify", decision_payload("INGEST", 0.80))
    gateway.enqueue("knowledge.extract", extraction_payload("Анна"))

    result = service.process(
        ProcessingRequest("process", "Анна"),
        SemanticGraph(),
        confirm=lambda _preview: True,
    )

    assert result.intent is IntentCategory.INGEST
    assert result.intent_source is IntentSource.AUTOMATIC_CLASSIFIER
    assert result.decision is not None
    assert result.decision.category is IntentCategory.INGEST
    assert result.confidence_threshold == 0.80
    assert result.routing_status is RoutingStatus.ROUTED
    assert result.changed
    assert result.graph.nodes[0].name == "Анна"
    gateway.assert_all_consumed()


def test_custom_thresholds_are_applied_by_application_service() -> None:
    gateway = FakeLLMGateway()
    service = build_service(
        gateway,
        min_read_confidence=0.95,
        min_write_intent_confidence=0.99,
    )
    gateway.enqueue("intent.classify", decision_payload("QUESTION", 0.90))

    result = service.process(ProcessingRequest("process", "Кто работает?"), SemanticGraph())

    assert result.intent is IntentCategory.CLARIFICATION_REQUIRED
    assert result.routing_status is RoutingStatus.LOW_CONFIDENCE
    assert result.confidence_threshold == 0.95
    assert result.answer is None
    gateway.assert_all_consumed()


def test_long_question_classified_as_ingest_requires_clarification_and_no_write(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    before = model.read_bytes()
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    gateway.enqueue("intent.classify", decision_payload("INGEST", 0.95))

    result = service.process_file(
        ProcessingRequest("process", LONG_QUESTION),
        model,
        confirm=lambda _preview: pytest.fail("Документ с вопросом не должен автоматически загружаться"),
    )

    assert result.intent is IntentCategory.CLARIFICATION_REQUIRED
    assert result.routing_status is RoutingStatus.QUESTION_IN_INGEST
    assert result.decision is not None
    assert result.decision.category is IntentCategory.INGEST
    assert result.save_status == "not_needed"
    assert not result.changed
    assert model.read_bytes() == before
    gateway.assert_all_consumed()


@pytest.mark.parametrize(
    "text",
    [
        "Можешь ли рассказать, какие события связаны с проектом",
        "Можно ли узнать, какие события связаны с проектом",
        "Подскажете, кто руководит лабораторией",
    ],
)
def test_unpunctuated_question_classified_as_ingest_stops_before_extraction(
    tmp_path: Path, text: str
) -> None:
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    before = model.read_bytes()
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    gateway.enqueue("intent.classify", decision_payload("INGEST", 0.95))

    result = service.process_file(
        ProcessingRequest(
            "process",
            text,
        ),
        model,
        confirm=lambda _preview: pytest.fail("Вопрос не должен предлагаться к записи"),
    )

    assert result.intent is IntentCategory.CLARIFICATION_REQUIRED
    assert result.routing_status is RoutingStatus.QUESTION_IN_INGEST
    assert result.save_status == "not_needed"
    assert [call.operation for call in gateway.calls] == ["intent.classify"]
    assert model.read_bytes() == before
    gateway.assert_all_consumed()


def test_invalid_intent_response_is_reported_and_does_not_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    before = model.read_bytes()
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    monkeypatch.setattr("semantic_knowledge.cli.main._build_service", lambda: service)
    gateway.enqueue(
        "intent.classify",
        LLMResponse("not a json", "fake", finish_reason="stop"),
    )

    result = CliRunner().invoke(app, ["--model", str(model), "process", "Кто работает?"])

    assert result.exit_code == 3, result.output
    assert "[INVALID_INTENT_RESPONSE]" in result.stderr
    assert model.read_bytes() == before
    gateway.assert_all_consumed()


def test_intent_transport_error_is_propagated_without_write(tmp_path: Path) -> None:
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    before = model.read_bytes()
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    error = LLMTimeoutError("Истекло время ожидания.")
    gateway.enqueue("intent.classify", error)

    with pytest.raises(LLMTimeoutError) as caught:
        service.process_file(ProcessingRequest("process", "Кто работает?"), model)

    assert caught.value is error
    assert model.read_bytes() == before
    gateway.assert_all_consumed()


def test_cli_low_confidence_requires_clarification_without_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    before = model.read_bytes()
    gateway = FakeLLMGateway()
    service = build_service(gateway)
    monkeypatch.setattr("semantic_knowledge.cli.main._build_service", lambda: service)
    gateway.enqueue("intent.classify", decision_payload("UPDATE", 0.50))

    result = CliRunner().invoke(
        app,
        ["--model", str(model), "process", "Обнови данные"],
        input="да\n",
    )

    assert result.exit_code == 0, result.output
    assert "Намерение: CLARIFICATION_REQUIRED" in result.stdout
    assert "Недостаточная уверенность" in result.stdout
    assert "Сохранено:" not in result.stdout
    assert model.read_bytes() == before
    gateway.assert_all_consumed()
