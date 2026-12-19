"""Политика разделения явного и автоматического намерения."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from semantic_knowledge.application.intent_resolution import (
    IntentSource,
    RoutingStatus,
    contains_direct_question,
    resolve_intent_route,
)
from semantic_knowledge.application.service import ProcessingResult
from semantic_knowledge.domain.models import IntentCategory, SemanticGraph
from semantic_knowledge.llm import (
    FakeLLMGateway,
    GenerationParams,
    IntentClassifier,
    LLMResponse,
    PromptRegistry,
)

PARAMS = GenerationParams(model="fake")
QUESTION_TEXT = "Кто основал компанию «Север»?"
DOCUMENT_TEXT = "Компания «Север» основана в 2018 году."
ROOT = Path(__file__).resolve().parents[2]
INTENT_CASES = json.loads(
    (ROOT / "tests/fixtures/intent_cases.json").read_text(encoding="utf-8")
)["cases"]


def test_processing_result_has_neutral_default_for_intent_source() -> None:
    result = ProcessingResult(intent=IntentCategory.UNKNOWN, graph=SemanticGraph())

    assert result.intent_source is None


def payload(
    category: str = "QUESTION",
    confidence: float = 0.9,
    *,
    clarification_question: str | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "contract_version": "1",
        "category": category,
        "confidence": confidence,
        "reason": "Тестовое основание.",
        "needs_clarification": category == "CLARIFICATION_REQUIRED",
    }
    if category == "CLARIFICATION_REQUIRED":
        data["clarification_question"] = clarification_question or "Что именно изменить?"
    return data


def classifier_for(
    decision: dict[str, Any] | None = None,
) -> tuple[IntentClassifier, FakeLLMGateway]:
    gateway = FakeLLMGateway()
    if decision is not None:
        gateway.enqueue(
            "intent.classify",
            LLMResponse(json.dumps(decision, ensure_ascii=False), "fake", finish_reason="stop"),
        )
    classifier = IntentClassifier(gateway, PromptRegistry(), PARAMS)
    return classifier, gateway


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("ask", IntentCategory.QUESTION),
        ("update", IntentCategory.UPDATE),
        ("ingest", IntentCategory.INGEST),
    ],
)
@pytest.mark.parametrize("text", [QUESTION_TEXT, DOCUMENT_TEXT])
def test_explicit_command_wins_without_classifier(
    mode: str,
    expected: IntentCategory,
    text: str,
) -> None:
    classifier, gateway = classifier_for()

    route = resolve_intent_route(text, mode=mode, classifier=classifier)

    assert route.intent is expected
    assert route.source is IntentSource.EXPLICIT_COMMAND
    assert route.explicit_intent is expected
    assert route.decision is None
    assert route.confidence_threshold is None
    assert route.status is RoutingStatus.ROUTED
    assert route.message is None
    assert gateway.calls == []


@pytest.mark.parametrize(
    ("category", "confidence", "expected_intent", "expected_status", "threshold"),
    [
        ("QUESTION", 0.60, IntentCategory.QUESTION, RoutingStatus.ROUTED, 0.60),
        (
            "QUESTION",
            0.59,
            IntentCategory.CLARIFICATION_REQUIRED,
            RoutingStatus.LOW_CONFIDENCE,
            0.60,
        ),
        ("UPDATE", 0.80, IntentCategory.UPDATE, RoutingStatus.ROUTED, 0.80),
        (
            "UPDATE",
            0.79,
            IntentCategory.CLARIFICATION_REQUIRED,
            RoutingStatus.LOW_CONFIDENCE,
            0.80,
        ),
        ("INGEST", 0.80, IntentCategory.INGEST, RoutingStatus.ROUTED, 0.80),
        (
            "INGEST",
            0.79,
            IntentCategory.CLARIFICATION_REQUIRED,
            RoutingStatus.LOW_CONFIDENCE,
            0.80,
        ),
    ],
)
def test_automatic_confidence_boundaries(
    category: str,
    confidence: float,
    expected_intent: IntentCategory,
    expected_status: RoutingStatus,
    threshold: float,
) -> None:
    classifier, gateway = classifier_for(payload(category, confidence))
    text = QUESTION_TEXT if category == "QUESTION" else DOCUMENT_TEXT

    route = resolve_intent_route(text, mode="process", classifier=classifier)

    assert route.intent is expected_intent
    assert route.source is IntentSource.AUTOMATIC_CLASSIFIER
    assert route.explicit_intent is None
    assert route.decision is not None
    assert route.decision.category is IntentCategory(category)
    assert route.decision.confidence == confidence
    assert route.confidence_threshold == threshold
    assert route.status is expected_status
    if expected_status is RoutingStatus.LOW_CONFIDENCE:
        assert route.message is not None
        assert "Недостаточная уверенность" in route.message
    gateway.assert_all_consumed()


def test_automatic_clarification_and_unknown_preserve_diagnostics() -> None:
    clarification, clarification_gateway = classifier_for(
        payload("CLARIFICATION_REQUIRED", 0.55, clarification_question="Какой объект изменить?")
    )
    clarified = resolve_intent_route("Измени это", mode="process", classifier=clarification)
    assert clarified.intent is IntentCategory.CLARIFICATION_REQUIRED
    assert clarified.status is RoutingStatus.CLARIFICATION_REQUIRED
    assert clarified.decision is not None
    assert clarified.decision.confidence == 0.55
    assert clarified.message == "Какой объект изменить?"
    assert clarified.confidence_threshold is None
    clarification_gateway.assert_all_consumed()

    unknown, unknown_gateway = classifier_for(payload("UNKNOWN", 0.2))
    unknown_route = resolve_intent_route("Привет", mode="automatic", classifier=unknown)
    assert unknown_route.intent is IntentCategory.UNKNOWN
    assert unknown_route.status is RoutingStatus.UNKNOWN
    assert unknown_route.decision is not None
    assert unknown_route.decision.confidence == 0.2
    assert unknown_route.message == "Запрос не распознан. Выберите ask, update или ingest."
    unknown_gateway.assert_all_consumed()


def test_automatic_ingest_with_direct_question_requires_clarification() -> None:
    classifier, gateway = classifier_for(payload("INGEST", 0.95))
    text = (
        "Я готовлю описание проекта «Орбита» и хочу сверить события с моделью. "
        "Мне не нужно сохранять черновик. Пожалуйста, перечисли события проекта "
        "и укажи известные даты."
    )

    route = resolve_intent_route(text, mode="process", classifier=classifier)

    assert route.intent is IntentCategory.CLARIFICATION_REQUIRED
    assert route.status is RoutingStatus.QUESTION_IN_INGEST
    assert route.decision is not None
    assert route.decision.category is IntentCategory.INGEST
    assert route.confidence_threshold == 0.80
    assert route.message is not None and "содержит вопрос" in route.message
    gateway.assert_all_consumed()


def test_question_inside_quoted_source_does_not_block_automatic_ingest() -> None:
    classifier, gateway = classifier_for(payload("INGEST", 0.95))
    text = (
        "Загрузи источник: «На совещании спросили: „Кто отвечает за выпуск?“ "
        "Анна ответила, что команда «Орбиты». Решение зафиксировали»."
    )

    route = resolve_intent_route(text, mode="process", classifier=classifier)

    assert route.intent is IntentCategory.INGEST
    assert route.status is RoutingStatus.ROUTED
    assert route.decision is not None
    gateway.assert_all_consumed()


def test_explicit_ingest_with_question_is_not_blocked() -> None:
    classifier, gateway = classifier_for()

    route = resolve_intent_route(
        "Почему продукт назвали «Орбита»?",
        mode="ingest",
        classifier=classifier,
    )

    assert route.intent is IntentCategory.INGEST
    assert route.status is RoutingStatus.ROUTED
    assert route.source is IntentSource.EXPLICIT_COMMAND
    assert gateway.calls == []


def test_custom_confidence_thresholds_are_configurable() -> None:
    classifier, gateway = classifier_for(payload("QUESTION", 0.40))

    route = resolve_intent_route(
        QUESTION_TEXT,
        mode="process",
        classifier=classifier,
        min_read_confidence=0.30,
        min_write_intent_confidence=0.90,
    )

    assert route.intent is IntentCategory.QUESTION
    assert route.confidence_threshold == 0.30
    assert route.status is RoutingStatus.ROUTED
    gateway.assert_all_consumed()


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_confidence_threshold_is_rejected(value: float) -> None:
    classifier, gateway = classifier_for()
    with pytest.raises(ValueError, match="min_read_confidence"):
        resolve_intent_route(
            QUESTION_TEXT,
            mode="process",
            classifier=classifier,
            min_read_confidence=value,
        )
    assert gateway.calls == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Кто основал компанию?", True),
        ("Пожалуйста, перечисли события проекта.", True),
        ("Можешь ли рассказать, какие события связаны с проектом", True),
        ("Можешь рассказать, какие события связаны с проектом", True),
        ("Можно ли узнать, какие события связаны с проектом", True),
        ("Подскажете, кто руководит лабораторией", True),
        ("Расскажете, кто руководит лабораторией", True),
        ("Could you tell me who founded the company", True),
        ("Мне интересно, кто руководит лабораторией", True),
        ("Which person founded the project?", True),
        ("Загрузи текст: «Кто отвечает за выпуск?» Анна ответила.", False),
        ("Загрузи заметку: 'Who founded the company?' The report continues.", False),
        ("Загрузи заметку: 'The company's founder asked who led the team?'", False),
        ("Загрузи заметку: ‘Кто создал проект?’ В документе есть ответ.", False),
        ("Компания «Север» основана в 2018 году.", False),
        ("The company's product launched in 2024.", False),
    ],
)
def test_detects_direct_question_outside_quotes(text: str, expected: bool) -> None:
    assert contains_direct_question(text) is expected


@pytest.mark.parametrize(
    "case",
    [
        case
        for case in INTENT_CASES
        if case["mode"] == "automatic"
        and case["expected_category"] in {"QUESTION", "INGEST"}
    ],
    ids=lambda case: case["id"],
)
def test_direct_question_guard_is_consistent_with_fixture_cases(case: dict[str, Any]) -> None:
    expected = case["expected_category"] == "QUESTION"
    assert contains_direct_question(case["text"]) is expected
