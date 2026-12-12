"""Типизированные ошибки транспортного/форматного уровня LLM."""


class LLMError(Exception):
    code = "LLM_ERROR"


class LLMTimeoutError(LLMError):
    code = "LLM_TIMEOUT"


class LLMUnavailableError(LLMError):
    code = "LLM_UNAVAILABLE"


class LLMRateLimitError(LLMUnavailableError):
    code = "LLM_RATE_LIMIT"


class LLMConfigurationError(LLMError):
    code = "LLM_CONFIG_ERROR"


class LLMInvalidResponseError(LLMError):
    code = "LLM_INVALID_RESPONSE"


class PromptTemplateError(LLMConfigurationError):
    """Неверный шаблон, манифест или набор переменных промпта."""

    code = "PROMPT_TEMPLATE_ERROR"


class ExtractionInvalidError(LLMInvalidResponseError):
    """Ответ извлечения нарушает контракт или ограничения источника."""

    code = "EXTRACTION_INVALID"


class InvalidIntentResponseError(LLMInvalidResponseError):
    """Ответ классификации не соответствует контракту IntentDecision."""

    code = "INVALID_INTENT_RESPONSE"


class AnswerGenerationError(LLMInvalidResponseError):
    """Ответ LLM не прошёл семантическую проверку относительно подграфа."""
