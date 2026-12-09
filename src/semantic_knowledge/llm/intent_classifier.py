"""Классификация одного сообщения без доступа к семантическому графу."""

from __future__ import annotations

import json
from importlib.resources import files

from pydantic import TypeAdapter, ValidationError

from semantic_knowledge.domain.models import IntentCategory, IntentDecision

from .errors import InvalidIntentResponseError, LLMInvalidResponseError
from .gateway import GenerationParams, LLMGateway
from .prompt_registry import PromptRegistry
from .structured import generate_structured

_DECISION_ADAPTER: TypeAdapter[IntentDecision] = TypeAdapter(IntentDecision)


class IntentClassifier:
    """Определяет намерение только в автоматическом режиме."""

    def __init__(
        self,
        gateway: LLMGateway,
        prompt_registry: PromptRegistry,
        params: GenerationParams,
    ) -> None:
        self._gateway = gateway
        self._prompt_registry = prompt_registry
        self._params = params

    def classify(self, text: str | None) -> IntentDecision:
        """Вернуть проверенное решение; отсутствие текста обрабатывается локально."""
        if text is not None and not isinstance(text, str):
            raise TypeError("text должен быть строкой или None")
        if text is None or not text.strip():
            return IntentDecision(
                category=IntentCategory.UNKNOWN,
                confidence=1.0,
                reason="Пустое сообщение.",
                needs_clarification=False,
            )

        schema = json.loads(
            files("semantic_knowledge.llm").joinpath(
                "schemas", "intent-decision.schema.json"
            ).read_text(encoding="utf-8")
        )
        request = self._prompt_registry.build_request(
            "intent.classify",
            variables={"text": text},
            response_schema=schema,
            params=self._params,
        )
        try:
            data = generate_structured(self._gateway, request)
        except LLMInvalidResponseError as exc:
            raise InvalidIntentResponseError(str(exc)) from None
        try:
            # Схема исключает приведение неверных JSON-типов, а адаптер
            # дополнительно проверяет доменные инварианты IntentDecision.
            return _DECISION_ADAPTER.validate_python(data)
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_context=False)[0]
            path = ".".join(str(part) for part in error["loc"]) or "IntentDecision"
            raise InvalidIntentResponseError(f"Нарушение доменной модели: {path}") from None
