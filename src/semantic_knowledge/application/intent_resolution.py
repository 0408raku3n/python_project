"""Граница явного и автоматического выбора намерения и политика маршрутизации."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum

from semantic_knowledge.domain.models import IntentCategory, IntentDecision
from semantic_knowledge.llm.intent_classifier import IntentClassifier

DEFAULT_MIN_READ_CONFIDENCE = 0.60
DEFAULT_MIN_WRITE_INTENT_CONFIDENCE = 0.80

_EXPLICIT_INTENTS = {
    "ask": IntentCategory.QUESTION,
    "update": IntentCategory.UPDATE,
    "ingest": IntentCategory.INGEST,
}

_QUOTE_PAIRS = {
    "«": "»",
    "“": "”",
    "„": "“",
    "‘": "’",
    '"': '"',
    "'": "'",
}

_QUESTION_REQUEST = re.compile(
    r"(?<!\w)(?:"
    r"скажи(?:те)?|расскажи(?:те)?|покажи(?:те)?|объясни(?:те)?|"
    r"перечисли(?:те)?|сравни(?:те)?|ответь(?:те)?|подскажи(?:те)?|"
    r"уточни(?:те)?|скажет(?:е)?|расскажете|покажете|ответите|подскажете|"
    r"explain|list|show|tell|compare|describe"
    r")(?!\w)",
    re.IGNORECASE,
)

_QUESTION_MODAL = re.compile(
    r"(?<!\w)(?:"
    r"(?:можешь|можете|могли|могла|могло)(?:\s+(?:ли|бы|ты|вы))*"
    r"|можно\s+ли"
    r"|(?:can|could|would|will)\s+you(?:\s+please)?"
    r")(?:\s+)"
    r"(?:узнать|сказать|сообщить|рассказать|показать|объяснить|перечислить|"
    r"сравнить|ответить|подсказать|уточнить|пояснить|tell|explain|show|list|"
    r"compare|describe)"
    r"(?!\w)",
    re.IGNORECASE,
)

_QUESTION_SEEKING = re.compile(
    r"(?<!\w)(?:"
    r"мне интересно|интересно узнать|хочу узнать|хотел(?:а|и)? бы узнать|"
    r"подскажите|подскажете|расскажете|уточните|i want to know|i'd like to know|i am wondering|"
    r"i'm wondering|tell me"
    r")(?!\w)",
    re.IGNORECASE,
)

_QUESTION_START = re.compile(
    r"(?:^|[.!?]\s+|\n+)\s*(?:"
    r"кто|что|какой|какая|какое|какие|какого|каком|какую|каких|"
    r"где|когда|почему|зачем|сколько|чей|чья|чьё|чьи|как|"
    r"who|what|which|where|when|why|how|whose"
    r")(?!\w)",
    re.IGNORECASE | re.MULTILINE,
)


class IntentSource(StrEnum):
    """Источник выбранного намерения."""

    EXPLICIT_COMMAND = "explicit_command"
    AUTOMATIC_CLASSIFIER = "automatic_classifier"


class RoutingStatus(StrEnum):
    """Итог применения политики маршрутизации к намерению."""

    ROUTED = "routed"
    LOW_CONFIDENCE = "low_confidence"
    CLARIFICATION_REQUIRED = "clarification_required"
    QUESTION_IN_INGEST = "question_in_ingest"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class IntentRoute:
    """Эффективный маршрут и сведения о принятом решении."""

    intent: IntentCategory
    source: IntentSource
    decision: IntentDecision | None = None
    explicit_intent: IntentCategory | None = None
    confidence_threshold: float | None = None
    status: RoutingStatus = RoutingStatus.ROUTED
    message: str | None = None


def validate_confidence_threshold(value: object, field: str) -> float:
    """Проверить настраиваемый порог уверенности в диапазоне 0.0..1.0."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} должен быть числом: {value!r}")
    threshold = float(value)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{field} должен быть в диапазоне 0.0..1.0: {threshold!r}")
    return threshold


def explicit_intent_for_mode(mode: str) -> IntentCategory | None:
    """Вернуть явную категорию команды CLI или None для автоматического режима."""

    return _EXPLICIT_INTENTS.get(mode)


def resolve_intent(
    text: str | None,
    *,
    mode: str,
    classifier: IntentClassifier,
) -> IntentCategory | IntentDecision:
    """Для явной команды вернуть категорию без выдуманной уверенности LLM.

    Для process (automatic) вернуть исходное проверенное решение классификатора.
    Остальные команды CLI обслуживаются вне этого интерфейса.
    """
    explicit = explicit_intent_for_mode(mode)
    if explicit is not None:
        return explicit
    if mode in ("process", "automatic"):
        return classifier.classify(text)
    raise ValueError("Режим не поддерживает определение намерения")


def _strip_quoted_spans(text: str) -> str:
    """Убрать содержимое цитат, чтобы не считать вопросом вопрос внутри документа."""

    result: list[str] = []
    closers: list[str] = []
    for index, char in enumerate(text):
        apostrophe = (
            char in {"'", "’"}
            and index > 0
            and index + 1 < len(text)
            and text[index - 1].isalnum()
            and text[index + 1].isalnum()
        )
        if apostrophe:
            if not closers:
                result.append(char)
            continue
        if closers:
            if char == closers[-1]:
                closers.pop()
            elif char in _QUOTE_PAIRS:
                closers.append(_QUOTE_PAIRS[char])
            continue
        if char in _QUOTE_PAIRS:
            closers.append(_QUOTE_PAIRS[char])
            continue
        result.append(char)
    if closers:
        return text
    return "".join(result)


def contains_direct_question(text: str) -> bool:
    """Проверить наличие вопроса пользователя вне цитируемых фрагментов."""

    unquoted = _strip_quoted_spans(text)
    return (
        "?" in unquoted
        or _QUESTION_REQUEST.search(unquoted) is not None
        or _QUESTION_MODAL.search(unquoted) is not None
        or _QUESTION_SEEKING.search(unquoted) is not None
        or _QUESTION_START.search(unquoted) is not None
    )


def resolve_intent_route(
    text: str | None,
    *,
    mode: str,
    classifier: IntentClassifier,
    min_read_confidence: float = DEFAULT_MIN_READ_CONFIDENCE,
    min_write_intent_confidence: float = DEFAULT_MIN_WRITE_INTENT_CONFIDENCE,
) -> IntentRoute:
    """Разделить явное и автоматическое намерение и применить безопасные пороги."""
    read_threshold = validate_confidence_threshold(
        min_read_confidence, "min_read_confidence"
    )
    write_threshold = validate_confidence_threshold(
        min_write_intent_confidence, "min_write_intent_confidence"
    )

    explicit = explicit_intent_for_mode(mode)
    if explicit is not None:
        return IntentRoute(
            intent=explicit,
            source=IntentSource.EXPLICIT_COMMAND,
            explicit_intent=explicit,
        )
    if mode not in ("process", "automatic"):
        raise ValueError("Режим не поддерживает определение намерения")

    decision = classifier.classify(text)
    if decision.category is IntentCategory.CLARIFICATION_REQUIRED:
        return IntentRoute(
            intent=IntentCategory.CLARIFICATION_REQUIRED,
            source=IntentSource.AUTOMATIC_CLASSIFIER,
            decision=decision,
            status=RoutingStatus.CLARIFICATION_REQUIRED,
            message=decision.clarification_question,
        )
    if decision.category is IntentCategory.UNKNOWN:
        return IntentRoute(
            intent=IntentCategory.UNKNOWN,
            source=IntentSource.AUTOMATIC_CLASSIFIER,
            decision=decision,
            status=RoutingStatus.UNKNOWN,
            message="Запрос не распознан. Выберите ask, update или ingest.",
        )

    threshold = (
        read_threshold
        if decision.category is IntentCategory.QUESTION
        else write_threshold
    )
    if decision.confidence < threshold:
        return IntentRoute(
            intent=IntentCategory.CLARIFICATION_REQUIRED,
            source=IntentSource.AUTOMATIC_CLASSIFIER,
            decision=decision,
            confidence_threshold=threshold,
            status=RoutingStatus.LOW_CONFIDENCE,
            message=(
                "Недостаточная уверенность классификатора для автоматического "
                f"сценария {decision.category.value}. Уточните запрос или используйте "
                "явную команду ask, update или ingest."
            ),
        )

    if decision.category is IntentCategory.INGEST and contains_direct_question(text or ""):
        return IntentRoute(
            intent=IntentCategory.CLARIFICATION_REQUIRED,
            source=IntentSource.AUTOMATIC_CLASSIFIER,
            decision=decision,
            confidence_threshold=threshold,
            status=RoutingStatus.QUESTION_IN_INGEST,
            message=(
                "Текст содержит вопрос. Уточните, нужно ли загрузить его как документ "
                "или ответить на вопрос, либо используйте явную команду."
            ),
        )

    return IntentRoute(
        intent=decision.category,
        source=IntentSource.AUTOMATIC_CLASSIFIER,
        decision=decision,
        confidence_threshold=threshold,
    )
