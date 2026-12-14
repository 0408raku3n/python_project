"""Проверка последовательности операций патча."""

from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from semantic_knowledge.domain.models import SemanticGraph
from semantic_knowledge.domain.patches import (
    AddEdge,
    AddNode,
    DeleteEdge,
    DeleteNode,
    GraphPatch,
    UpdateEdge,
    UpdateNode,
)
from semantic_knowledge.graph.validator import GraphValidationError, GraphValidator


@dataclass(frozen=True, slots=True)
class PatchDiagnostic:
    code: str
    message: str
    operation_index: int | None = None
    object_id: str | None = None


class PatchValidationError(ValueError):
    def __init__(self, diagnostic: PatchDiagnostic) -> None:
        self.diagnostic = diagnostic
        super().__init__(f"{diagnostic.code}: {diagnostic.message}")


def _operation_error(
    index: int, object_id: str, code: str, message: str
) -> PatchValidationError:
    return PatchValidationError(PatchDiagnostic(code, message, index, object_id))


class PatchValidator:
    """Проверяет патч на независимой копии графа."""

    def validate(self, patch: GraphPatch, graph: SemanticGraph) -> list[PatchDiagnostic]:
        """Возвращает первую диагностику или пустой список."""
        try:
            self.validate_or_raise(patch, graph)
        except PatchValidationError as error:
            return [error.diagnostic]
        return []

    def validate_or_raise(self, patch: GraphPatch, graph: SemanticGraph) -> SemanticGraph:
        """Возвращает проверенный результат предварительного применения."""
        validator = GraphValidator()
        if patch.base_revision != graph.revision:
            raise PatchValidationError(PatchDiagnostic("REVISION_MISMATCH", "Ревизии различаются"))
        try:
            validator.validate_or_raise(graph)
        except GraphValidationError as error:
            raise PatchValidationError(PatchDiagnostic("INVALID_GRAPH", str(error))) from error
        nodes = {node.id: node for node in graph.nodes}
        edges = {edge.id: edge for edge in graph.edges}
        seen: set[tuple[bool, str]] = set()
        for index, op in enumerate(patch.operations):
            is_node = isinstance(op, (AddNode, UpdateNode, DeleteNode))
            key = (is_node, op.id)

            fail = partial(_operation_error, index, op.id)
            if key in seen:
                raise fail("DUPLICATE_OPERATION", "Повторная операция над объектом")
            seen.add(key)
            exists = op.id in (nodes if is_node else edges)
            if isinstance(op, (AddNode, AddEdge)):
                if exists:
                    raise fail("OBJECT_EXISTS", "Объект уже существует")
            elif not exists:
                raise fail("MISSING_OBJECT", "Объект не найден")

            try:
                if isinstance(op, AddNode):
                    nodes[op.id] = op.to_node()
                elif isinstance(op, AddEdge):
                    if op.source not in nodes or op.target not in nodes:
                        raise fail("MISSING_NODE", "Оба конца связи должны существовать")
                    edges[op.id] = op.to_edge()
                elif isinstance(op, DeleteNode):
                    if any(
                        op.id in (edge.source_node_id, edge.target_node_id)
                        for edge in edges.values()
                    ):
                        raise fail("NODE_HAS_EDGES", "Сначала удалите связи узла")
                    del nodes[op.id]
                elif isinstance(op, DeleteEdge):
                    del edges[op.id]
                elif isinstance(op, UpdateNode):
                    node = nodes[op.id]
                    # UpdateNode проверяет поля, конструктор узла проверяет их сочетание.
                    attrs: dict[str, Any] = dict(op.attributes)
                    if attrs.get("type", node.type) != node.type:
                        raise fail("INVALID_ATTRIBUTE", "Смена типа узла запрещена")
                    if "label" in attrs:
                        attrs["name"] = attrs.pop("label")
                    nodes[op.id] = replace(node, **attrs)
                elif isinstance(op, UpdateEdge):
                    attrs = dict(op.attributes)
                    if "label" in attrs:
                        attrs["relation"] = attrs.pop("label")
                    edges[op.id] = replace(edges[op.id], **attrs)
            except PatchValidationError:
                raise
            except (TypeError, ValueError) as error:
                raise fail("INVALID_ATTRIBUTE", str(error)) from error

        preview = replace(graph, nodes=tuple(nodes.values()), edges=tuple(edges.values()))
        try:
            validator.validate_or_raise(preview)
        except GraphValidationError as error:
            raise PatchValidationError(PatchDiagnostic("INVALID_GRAPH", str(error))) from error
        return preview
