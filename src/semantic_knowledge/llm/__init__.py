"""Порт LLM, OpenAI-адаптер, сценарный тестовый провайдер и конфигурация."""

from semantic_knowledge.domain.models import (
    AnswerResult,
    AnswerStatus,
    ChangeExplanation,
    ChangeExplanationItem,
    ChangeExplanationStatus,
    ChangeKind,
)

from .answer_generator import AnswerGenerator
from .change_explainer import ChangeExplainer
from .config import LLMSettings, create_llm_gateway
from .errors import (
    AnswerGenerationError,
    ExtractionInvalidError,
    InvalidIntentResponseError,
    LLMConfigurationError,
    LLMError,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMUnavailableError,
    PromptTemplateError,
)
from .fake import ExpectedLLMCall, FakeLLMGateway
from .gateway import (
    GenerationParams,
    LLMGateway,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    OperationName,
)
from .intent_classifier import IntentClassifier
from .openai_gateway import OpenAILLMGateway
from .prompt_registry import PromptDefinition, PromptRegistry, RenderedPrompt
from .semantic_extractor import SemanticExtractor
from .structured import generate_structured, parse_structured_response

__all__ = [
    "AnswerGenerationError",
    "AnswerGenerator",
    "AnswerResult",
    "AnswerStatus",
    "ChangeExplainer",
    "ChangeExplanation",
    "ChangeExplanationItem",
    "ChangeExplanationStatus",
    "ChangeKind",
    "ExpectedLLMCall",
    "ExtractionInvalidError",
    "FakeLLMGateway",
    "GenerationParams",
    "IntentClassifier",
    "InvalidIntentResponseError",
    "LLMConfigurationError",
    "LLMError",
    "LLMGateway",
    "LLMInvalidResponseError",
    "LLMMessage",
    "LLMRateLimitError",
    "LLMRequest",
    "LLMResponse",
    "LLMSettings",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "OpenAILLMGateway",
    "OperationName",
    "PromptDefinition",
    "PromptRegistry",
    "PromptTemplateError",
    "RenderedPrompt",
    "SemanticExtractor",
    "create_llm_gateway",
    "generate_structured",
    "parse_structured_response",
]
