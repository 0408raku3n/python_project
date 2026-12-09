"""Граница явного и автоматического выбора намерения до маршрутизации."""

from __future__ import annotations

from semantic_knowledge.domain.models import IntentCategory, IntentDecision
from semantic_knowledge.llm.intent_classifier import IntentClassifier

_EXPLICIT_INTENTS = {
    "ask": IntentCategory.QUESTION,
    "update": IntentCategory.UPDATE,
    "ingest": IntentCategory.INGEST,
}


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
    if mode in _EXPLICIT_INTENTS:
        return _EXPLICIT_INTENTS[mode]
    if mode in ("process", "automatic"):
        return classifier.classify(text)
    raise ValueError("Режим не поддерживает определение намерения")
