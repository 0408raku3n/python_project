"""Извлечение кандидатных знаний без доступа к графу и его хранилищу."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib.resources import files

from pydantic import TypeAdapter, ValidationError

from semantic_knowledge.domain.models import ExtractedEntity, ExtractedRelation, ExtractionResult

from .errors import ExtractionInvalidError, LLMInvalidResponseError
from .gateway import GenerationParams, LLMGateway
from .prompt_registry import PromptRegistry
from .structured import generate_structured

_RESULT_ADAPTER: TypeAdapter[ExtractionResult] = TypeAdapter(ExtractionResult)


class SemanticExtractor:
    """Преобразует один текстовый источник в проверенные кандидатные знания."""

    def __init__(
        self,
        gateway: LLMGateway,
        prompt_registry: PromptRegistry,
        params: GenerationParams,
    ) -> None:
        self._gateway = gateway
        self._prompt_registry = prompt_registry
        self._params = params

    def extract(self, text: str, *, source_ref: str) -> ExtractionResult:
        """Извлечь факты; source_ref назначает вызывающий код, а не LLM.

        Пустой текст не требует вызова LLM. Любое нарушение контракта
        отклоняет весь ответ; предупреждения LLM сохраняются в результате.
        """
        if not isinstance(text, str):
            raise TypeError("text должен быть строкой")
        if not isinstance(source_ref, str) or not source_ref.strip():
            raise ValueError("source_ref должен быть непустой строкой")
        if not text.strip():
            return ExtractionResult(source_ref=source_ref)

        schema = json.loads(
            files("semantic_knowledge.llm").joinpath(
                "schemas", "extraction-result.schema.json"
            ).read_text(encoding="utf-8")
        )
        request = self._prompt_registry.build_request(
            "knowledge.extract",
            variables={"source_ref": source_ref, "text": text},
            response_schema=schema,
            params=self._params,
        )
        try:
            data = generate_structured(self._gateway, request)
        except LLMInvalidResponseError as exc:
            raise ExtractionInvalidError(str(exc)) from None
        try:
            # JSON Schema уже исключила неизвестные поля, null и неверные типы.
            # Pydantic повторно проверяет типы и запускает доменные инварианты.
            result = _RESULT_ADAPTER.validate_python(data)
        except ValidationError as exc:
            error = exc.errors(include_input=False, include_context=False)[0]
            path = ".".join(str(part) for part in error["loc"])
            if not path:
                path = "entities/relations (уникальность local_id и ссылки)"
            raise ExtractionInvalidError(f"Нарушение доменной модели: {path}") from None

        for index, entity in enumerate(result.entities):
            if entity.mention not in text:
                raise ExtractionInvalidError(f"entities.{index}.mention отсутствует в источнике")
        for index, relation in enumerate(result.relations):
            if relation.evidence not in text:
                raise ExtractionInvalidError(f"relations.{index}.evidence отсутствует в источнике")

        return _deduplicate(result, text, source_ref)


def _deduplicate(result: ExtractionResult, text: str, source_ref: str) -> ExtractionResult:
    """Объединять только однозначные повторы, сохраняя порядок и подтверждения."""
    entities: list[ExtractedEntity] = []
    local_id_map: dict[str, str] = {}
    seen_entities: dict[ExtractedEntity, str] = {}
    warnings = list(result.warnings)
    for entity in result.entities:
        # Одно имя (даже с совпавшим типом) не является доказательством тождества.
        # Полное совпадение полей и единственное вхождение mention в текст —
        # консервативный признак повторного описания одного упоминания.
        key = replace(entity, local_id="duplicate")
        position = text.find(entity.mention)
        unique_mention = text.find(entity.mention, position + 1) == -1
        if unique_mention and key in seen_entities:
            local_id_map[entity.local_id] = seen_entities[key]
            warnings.append("DUPLICATE_ENTITY: удалён повтор кандидата")
            continue
        if unique_mention:
            seen_entities[key] = entity.local_id
        local_id_map[entity.local_id] = entity.local_id
        entities.append(entity)

    relations: list[ExtractedRelation] = []
    seen_relations: dict[tuple[str, str, str, str], int] = {}
    for relation in result.relations:
        candidate = replace(
            relation,
            source_local_id=local_id_map[relation.source_local_id],
            target_local_id=local_id_map[relation.target_local_id],
            source_ref=source_ref,
        )
        # Различные цитаты оставляем как параллельные связи: модель v1
        # содержит одну evidence на связь, терять остальные нельзя.
        relation_key = (
            candidate.source_local_id, candidate.target_local_id,
            candidate.relation, candidate.evidence,
        )
        if relation_key not in seen_relations:
            seen_relations[relation_key] = len(relations)
            relations.append(candidate)
            continue
        previous_index = seen_relations[relation_key]
        previous = relations[previous_index]
        if candidate.confidence is not None and (
            previous.confidence is None or candidate.confidence > previous.confidence
        ):
            relations[previous_index] = replace(previous, confidence=candidate.confidence)
        warnings.append("DUPLICATE_RELATION: удалён повтор утверждения")

    return ExtractionResult(
        entities=tuple(entities),
        relations=tuple(relations),
        warnings=tuple(warnings),
        contract_version=result.contract_version,
        source_ref=source_ref,
    )
