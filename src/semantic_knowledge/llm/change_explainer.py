"""Объяснение только подтверждённых изменений сохранённого графа."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from importlib.resources import files
from typing import cast

from semantic_knowledge.domain.models import (
    ChangeExplanation,
    ChangeExplanationItem,
    ChangeExplanationStatus,
    ChangeKind,
    SemanticEdge,
    SemanticGraph,
    SemanticNode,
)
from semantic_knowledge.domain.patches import (
    AddEdge,
    AddNode,
    DeleteEdge,
    DeleteNode,
    GraphPatch,
    UpdateNode,
)

from .errors import LLMError, LLMInvalidResponseError
from .gateway import GenerationParams, LLMGateway
from .prompt_registry import PromptRegistry
from .structured import generate_structured

logger = logging.getLogger(__name__)

type GraphElement = SemanticNode | SemanticEdge
type ElementKey = tuple[str, str]

_KIND_LABELS = {
    ChangeKind.ADDED: "Добавлено",
    ChangeKind.UPDATED: "Изменено",
    ChangeKind.DELETED: "Удалено",
}


@dataclass(frozen=True, slots=True)
class AppliedChange:
    """Запись журнала, построенная Python из двух состояний графа."""

    change_id: str
    kind: ChangeKind
    object_kind: str
    object_id: str
    before: GraphElement | None
    after: GraphElement | None

    def to_payload(self) -> dict[str, object]:
        return {
            "change_id": self.change_id,
            "kind": self.kind.value,
            "object_kind": self.object_kind,
            "object_id": self.object_id,
            "before": _snapshot(self.before),
            "after": _snapshot(self.after),
        }


def _snapshot(element: GraphElement | None) -> dict[str, object] | None:
    if element is None:
        return None
    return {
        key: value for key, value in asdict(element).items() if value is not None and value != ()
    }


def _elements(graph: SemanticGraph) -> dict[ElementKey, GraphElement]:
    elements: dict[ElementKey, GraphElement] = {("node", node.id): node for node in graph.nodes}
    elements.update({("edge", edge.id): edge for edge in graph.edges})
    return elements


def build_applied_changes(
    before: SemanticGraph, patch: GraphPatch | None, saved_graph: SemanticGraph
) -> tuple[AppliedChange, ...]:
    """Сверить патч с итоговым состоянием; исключить операции без изменения.

    None обозначает отсутствие патча (GraphPatch запрещает пустой operations).
    Вызывающий код обязан передавать итог только после успешного сохранения.
    """
    if patch is not None and patch.base_revision != before.revision:
        raise ValueError("Исходная ревизия не соответствует патчу")
    old, new = _elements(before), _elements(saved_graph)
    actual = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    if saved_graph.revision != before.revision + bool(actual):
        raise ValueError("Ревизия результата не соответствует фактическим изменениям")

    changes: list[AppliedChange] = []
    for index, op in enumerate(patch.operations if patch is not None else ()):
        object_kind = "node" if isinstance(op, (AddNode, UpdateNode, DeleteNode)) else "edge"
        key = (object_kind, op.id)
        previous, current = old.get(key), new.get(key)
        if isinstance(op, (AddNode, AddEdge)):
            kind = ChangeKind.ADDED
            valid = previous is None and current is not None
        elif isinstance(op, (DeleteNode, DeleteEdge)):
            kind = ChangeKind.DELETED
            valid = previous is not None and current is None
        else:
            kind = ChangeKind.UPDATED
            valid = previous is not None and current is not None
        if not valid:
            raise ValueError("Результат не соответствует применённой операции патча")
        if previous == current:
            continue
        if key not in actual:
            raise ValueError("Повторная операция над изменённым объектом")
        actual.remove(key)
        changes.append(AppliedChange(f"c{index}", kind, object_kind, op.id, previous, current))
    if actual:
        raise ValueError("В сохранённом графе есть изменения вне применённого патча")
    return tuple(changes)


class ChangeExplainer:
    """Формирует структурированное объяснение без изменения графа и файлов."""

    def __init__(
        self,
        gateway: LLMGateway,
        prompt_registry: PromptRegistry,
        params: GenerationParams,
    ) -> None:
        self._gateway = gateway
        self._prompt_registry = prompt_registry
        self._params = params

    def explain(
        self, before: SemanticGraph, patch: GraphPatch | None, saved_graph: SemanticGraph
    ) -> ChangeExplanation:
        """Объяснить изменения после подтверждённого сохранения, иначе локально."""
        changes = build_applied_changes(before, patch, saved_graph)
        if not changes:
            return ChangeExplanation(
                status=ChangeExplanationStatus.NO_CHANGES,
                message="Семантическая модель не изменилась.",
            )

        try:
            schema = json.loads(
                files("semantic_knowledge.llm")
                .joinpath("schemas", "change-explanation.schema.json")
                .read_text(encoding="utf-8")
            )
            request = self._prompt_registry.build_request(
                "changes.explain",
                variables={
                    "base_revision": before.revision,
                    "saved_revision": saved_graph.revision,
                    "applied_changes": [change.to_payload() for change in changes],
                },
                response_schema=schema,
                params=self._params,
            )
            result = _parse_explanation(generate_structured(self._gateway, request), changes)
        except (LLMError, OSError):
            # Не записываем в логи содержимое графа и сырые ответы провайдера.
            logger.warning("EXPLANATION_FAILED: используется локальное объяснение")
            return _fallback(changes)
        return result


def _parse_explanation(
    data: dict[str, object], changes: tuple[AppliedChange, ...]
) -> ChangeExplanation:
    try:
        items = tuple(
            ChangeExplanationItem(
                change_id=cast(str, item["change_id"]),
                kind=ChangeKind(cast(str, item["kind"])),
                text=cast(str, item["text"]),
            )
            for item in cast(list[dict[str, object]], data["items"])
        )
        result = ChangeExplanation(
            status=ChangeExplanationStatus(cast(str, data["status"])),
            message=cast(str, data["message"]),
            items=items,
            contract_version=cast(str, data["contract_version"]),
        )
    except (KeyError, TypeError, ValueError):
        raise LLMInvalidResponseError("Некорректная модель ChangeExplanation") from None
    expected = {change.change_id: change.kind for change in changes}
    if (
        result.status is not ChangeExplanationStatus.EXPLAINED
        or {item.change_id: item.kind for item in items} != expected
    ):
        raise LLMInvalidResponseError("Объяснение не соответствует подтверждённому журналу")
    return result


def _format_value(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _describe_change(change: AppliedChange) -> str:
    old = _snapshot(change.before)
    new = _snapshot(change.after)
    element = new if new is not None else old
    assert element is not None
    if change.object_kind == "node":
        label = f"узел «{element['name']}» ({change.object_id})"
    else:
        label = (
            f"связь {element['source_node_id']} — {element['relation']} — "
            f"{element['target_node_id']} ({change.object_id})"
        )
    if old is not None and new is not None:
        fields = [
            f"{key}: {_format_value(old.get(key))} → {_format_value(new.get(key))}"
            for key in sorted(old.keys() | new.keys())
            if old.get(key) != new.get(key)
        ]
    else:
        identity_fields = {"id", "name", "source_node_id", "relation", "target_node_id"}
        fields = [
            f"{key}: {_format_value(value)}"
            for key, value in element.items()
            if key not in identity_fields
        ]
    details = f" ({'; '.join(fields)})" if fields else ""
    return f"{_KIND_LABELS[change.kind]}: {label}{details}."


def _fallback(changes: tuple[AppliedChange, ...]) -> ChangeExplanation:
    items = tuple(
        ChangeExplanationItem(change.change_id, change.kind, _describe_change(change))
        for change in changes
    )
    sections = [
        f"{label}:\n" + "\n".join(f"• {item.text}" for item in items if item.kind is kind)
        for kind, label in _KIND_LABELS.items()
        if any(item.kind is kind for item in items)
    ]
    return ChangeExplanation(
        status=ChangeExplanationStatus.EXPLAINED,
        message="Изменения сохранены.\n" + "\n".join(sections),
        items=items,
    )
