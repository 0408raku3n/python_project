"""Сопоставление извлечённых сущностей с существующим графом.

``EntityResolver`` не изменяет граф. Он возвращает решение по каждой
извлечённой сущности: использовать существующий ID, создать новый ID или
запросить уточнение из-за нескольких подходящих кандидатов.

Правила сопоставления намеренно консервативны:

* имена и алиасы сравниваются после Unicode NFKC, ``casefold`` и нормализации
  пробелов;
* тип узла должен совпадать;
* ровно один кандидат — существующая сущность;
* несколько кандидатов — неоднозначность, автоматическое слияние запрещено;
* при отсутствии кандидатов назначается новый ID с префиксом типа.

Алиасы — только поисковый признак. Совпадение по алиасу с несколькими узлами
не выбирает один из них автоматически. Повторяющиеся сущности с одинаковыми
нормализованными именем, алиасами и типом в одном результате извлечения
получают одно решение, чтобы не создавать два узла для одного кандидата.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from semantic_knowledge.domain.models import (
    ExtractedEntity,
    ExtractionResult,
    NodeType,
    SemanticGraph,
)
from semantic_knowledge.domain.normalization import normalize_name


class ResolutionStatus(StrEnum):
    """Результат сопоставления одной извлечённой сущности."""

    EXISTING = "EXISTING"
    NEW = "NEW"
    AMBIGUOUS = "AMBIGUOUS"


class EntityResolutionError(ValueError):
    """Ошибка входных данных EntityResolver с кодом ``INVALID_ENTITY``."""

    code = "INVALID_ENTITY"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.code}: {message}")


def normalize_entity_name(value: str) -> str:
    """Нормализовать имя или алиас для поиска совпадений."""

    if not isinstance(value, str):
        raise TypeError(f"имя сущности должно быть строкой: {value!r}")
    return normalize_name(value)


@dataclass(frozen=True, slots=True)
class EntityMatch:
    """Решение по одной извлечённой сущности."""

    local_id: str
    status: ResolutionStatus
    node_id: str | None = None
    candidates: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.local_id, str) or not self.local_id.strip():
            raise ValueError("local_id должен быть непустой строкой")
        if not isinstance(self.status, ResolutionStatus):
            raise TypeError(f"status должен быть ResolutionStatus: {self.status!r}")

        candidates = tuple(self.candidates)
        if any(not isinstance(item, str) or not item for item in candidates):
            raise ValueError("candidates должен содержать непустые строки")
        if len(set(candidates)) != len(candidates):
            raise ValueError("candidates не должен содержать повторов")
        object.__setattr__(self, "candidates", tuple(sorted(candidates)))

        if self.status is ResolutionStatus.AMBIGUOUS:
            if self.node_id is not None:
                raise ValueError("для неоднозначности node_id должен быть None")
            if len(candidates) < 2:
                raise ValueError("для неоднозначности нужно минимум два кандидата")
            return

        if not isinstance(self.node_id, str) or not self.node_id:
            raise ValueError("для существующей или новой сущности нужен node_id")
        if candidates:
            raise ValueError("candidates допустим только для неоднозначности")


@dataclass(frozen=True, slots=True)
class EntityResolution:
    """Полный результат сопоставления набора извлечённых сущностей."""

    matches: tuple[EntityMatch, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.matches, (str, bytes)):
            raise TypeError("matches должен быть коллекцией EntityMatch")
        try:
            matches = tuple(self.matches)
        except TypeError as error:
            raise TypeError("matches должен быть коллекцией EntityMatch") from error
        for match in matches:
            if not isinstance(match, EntityMatch):
                raise TypeError(f"matches может содержать только EntityMatch: {match!r}")

        local_ids = [match.local_id for match in matches]
        if len(set(local_ids)) != len(local_ids):
            raise ValueError("matches не должен содержать повторяющиеся local_id")
        object.__setattr__(self, "matches", matches)

    @property
    def existing(self) -> tuple[EntityMatch, ...]:
        """Совпадения с уже существующими узлами."""

        return tuple(match for match in self.matches if match.status is ResolutionStatus.EXISTING)

    @property
    def new(self) -> tuple[EntityMatch, ...]:
        """Сущности, для которых назначены новые ID."""

        return tuple(match for match in self.matches if match.status is ResolutionStatus.NEW)

    @property
    def ambiguities(self) -> tuple[EntityMatch, ...]:
        """Случаи, требующие уточнения и не участвующие в автоматическом слиянии."""

        return tuple(match for match in self.matches if match.status is ResolutionStatus.AMBIGUOUS)

    @property
    def has_ambiguities(self) -> bool:
        """Есть ли среди результатов неоднозначные случаи."""

        return any(match.status is ResolutionStatus.AMBIGUOUS for match in self.matches)

    @property
    def resolved_ids(self) -> Mapping[str, str]:
        """Отображение ``local_id`` в существующий или новый ID узла.

        Неоднозначные сущности в отображение не попадают.
        """

        resolved: dict[str, str] = {}
        for match in self.matches:
            if match.node_id is not None:
                resolved[match.local_id] = match.node_id
        return MappingProxyType(resolved)

    def match(self, local_id: str) -> EntityMatch:
        """Вернуть решение для указанного ``local_id``."""

        for match in self.matches:
            if match.local_id == local_id:
                return match
        raise KeyError(f"решение для local_id не найдено: {local_id!r}")


class EntityResolver:
    """Сопоставляет извлечённые сущности с узлами графа без его изменения."""

    def resolve(
        self,
        graph: SemanticGraph,
        extraction: ExtractionResult,
    ) -> EntityResolution:
        """Сопоставить все сущности из ``ExtractionResult`` с графом."""

        if not isinstance(graph, SemanticGraph):
            raise EntityResolutionError("граф должен быть SemanticGraph")
        if not isinstance(extraction, ExtractionResult):
            raise EntityResolutionError("извлечение должно быть ExtractionResult")

        entities = self._validated_entities(extraction.entities)
        nodes_by_key = self._index_nodes(graph)
        id_counters = self._id_counters(graph)
        used_ids = {node.id for node in graph.nodes}

        decisions: dict[tuple[NodeType, str, tuple[str, ...]], EntityMatch] = {}
        matches: list[EntityMatch] = []

        for entity in entities:
            normalized_aliases = tuple(
                normalize_entity_name(alias) for alias in entity.aliases
            )
            key = (
                entity.type,
                normalize_entity_name(entity.name),
                normalized_aliases,
            )
            decision = decisions.get(key)
            if decision is None:
                candidate_ids: set[str] = set()
                for feature in (entity.name, *entity.aliases):
                    candidate_ids.update(
                        nodes_by_key.get((entity.type, normalize_entity_name(feature)), set())
                    )
                candidates = tuple(sorted(candidate_ids))
                if len(candidates) == 1:
                    decision = EntityMatch(
                        local_id=entity.local_id,
                        status=ResolutionStatus.EXISTING,
                        node_id=candidates[0],
                    )
                elif candidates:
                    decision = EntityMatch(
                        local_id=entity.local_id,
                        status=ResolutionStatus.AMBIGUOUS,
                        candidates=candidates,
                    )
                else:
                    node_id = self._next_node_id(entity.type, id_counters, used_ids)
                    decision = EntityMatch(
                        local_id=entity.local_id,
                        status=ResolutionStatus.NEW,
                        node_id=node_id,
                    )
                decisions[key] = decision

            matches.append(
                EntityMatch(
                    local_id=entity.local_id,
                    status=decision.status,
                    node_id=decision.node_id,
                    candidates=decision.candidates,
                )
            )

        return EntityResolution(tuple(matches))

    def resolve_entities(
        self,
        graph: SemanticGraph,
        entities: Iterable[ExtractedEntity],
    ) -> EntityResolution:
        """Сопоставить произвольную коллекцию извлечённых сущностей."""

        if not isinstance(graph, SemanticGraph):
            raise EntityResolutionError("граф должен быть SemanticGraph")
        if isinstance(entities, (str, bytes)):
            raise EntityResolutionError("entities должен быть коллекцией ExtractedEntity")
        try:
            entity_tuple = tuple(entities)
        except TypeError as error:
            raise EntityResolutionError(
                "entities должен быть коллекцией ExtractedEntity"
            ) from error

        try:
            extraction = ExtractionResult(entities=entity_tuple)
        except (TypeError, ValueError) as error:
            raise EntityResolutionError(f"некорректный набор сущностей: {error}") from error
        return self.resolve(graph, extraction)

    @staticmethod
    def _validated_entities(
        entities: Iterable[ExtractedEntity],
    ) -> tuple[ExtractedEntity, ...]:
        validated: list[ExtractedEntity] = []
        seen_local_ids: set[str] = set()

        for entity in entities:
            if not isinstance(entity, ExtractedEntity):
                raise EntityResolutionError(f"ожидался ExtractedEntity: {entity!r}")
            try:
                canonical = ExtractedEntity(
                    local_id=entity.local_id,
                    name=entity.name,
                    type=entity.type,
                    mention=entity.mention,
                    description=entity.description,
                    value_kind=entity.value_kind,
                    value=entity.value,
                    aliases=entity.aliases,
                )
            except (TypeError, ValueError) as error:
                raise EntityResolutionError(
                    f"некорректная сущность {entity.local_id!r}: {error}"
                ) from error

            if canonical.local_id in seen_local_ids:
                raise EntityResolutionError(f"повтор local_id сущности: {canonical.local_id!r}")
            seen_local_ids.add(canonical.local_id)
            validated.append(canonical)

        return tuple(validated)

    @staticmethod
    def _index_nodes(
        graph: SemanticGraph,
    ) -> dict[tuple[NodeType, str], set[str]]:
        index: dict[tuple[NodeType, str], set[str]] = {}
        for node in graph.nodes:
            for feature in (node.name, *node.aliases):
                key = (node.type, normalize_entity_name(feature))
                index.setdefault(key, set()).add(node.id)
        return index

    @staticmethod
    def _id_counters(graph: SemanticGraph) -> dict[NodeType, int]:
        counters: dict[NodeType, int] = {}
        for node in graph.nodes:
            prefix = f"{node.type.value}_"
            if not node.id.startswith(prefix):
                continue
            suffix = node.id[len(prefix) :]
            if suffix.isdigit():
                counters[node.type] = max(counters.get(node.type, 0), int(suffix))
        return counters

    @staticmethod
    def _next_node_id(
        node_type: NodeType,
        counters: dict[NodeType, int],
        used_ids: set[str],
    ) -> str:
        suffix = counters.get(node_type, 0) + 1
        node_id = f"{node_type.value}_{suffix}"
        while node_id in used_ids:
            suffix += 1
            node_id = f"{node_type.value}_{suffix}"
        counters[node_type] = suffix
        used_ids.add(node_id)
        return node_id
