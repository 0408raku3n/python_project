"""Атомарное применение патча к графу в памяти."""

from dataclasses import dataclass, replace

from semantic_knowledge.domain.models import SemanticEdge, SemanticGraph, SemanticNode
from semantic_knowledge.domain.patches import (
    AddNode,
    DeleteNode,
    GraphPatch,
    PatchOperation,
    UpdateNode,
)
from semantic_knowledge.graph.patch_validator import (
    PatchDiagnostic,
    PatchValidationError,
    PatchValidator,
)


@dataclass(frozen=True, slots=True)
class PatchChange:
    """Операция и снимки её объекта до и после применения."""

    operation: PatchOperation
    before: SemanticNode | SemanticEdge | None
    after: SemanticNode | SemanticEdge | None


@dataclass(frozen=True, slots=True)
class PatchApplyResult:
    """Итоговый граф и журнал операций в порядке патча."""

    graph: SemanticGraph
    base_revision: int
    changes: tuple[PatchChange, ...]
    changed: bool


class PatchApplyError(PatchValidationError):
    """Патч нельзя применить к переданному состоянию графа."""


class PatchApplier:
    """Возвращает проверенный граф с новой ревизией при наличии изменений."""

    def apply(self, graph: SemanticGraph, patch: GraphPatch) -> PatchApplyResult:
        """Применяет патч целиком и возвращает снимки затронутых объектов."""
        try:
            preview = PatchValidator().validate_or_raise(patch, graph)
        except PatchValidationError as error:
            diagnostic = error.diagnostic
            raise PatchApplyError(
                PatchDiagnostic(
                    code="APPLY_CONFLICT",
                    message=str(error),
                    operation_index=diagnostic.operation_index,
                    object_id=diagnostic.object_id,
                )
            ) from error

        nodes_before = {node.id: node for node in graph.nodes}
        nodes_after = {node.id: node for node in preview.nodes}
        edges_before = {edge.id: edge for edge in graph.edges}
        edges_after = {edge.id: edge for edge in preview.edges}
        changes = tuple(
            PatchChange(op, nodes_before.get(op.id), nodes_after.get(op.id))
            if isinstance(op, (AddNode, UpdateNode, DeleteNode))
            else PatchChange(op, edges_before.get(op.id), edges_after.get(op.id))
            for op in patch.operations
        )
        changed = any(change.before != change.after for change in changes)
        result_graph = replace(preview, revision=graph.revision + 1) if changed else preview
        return PatchApplyResult(result_graph, graph.revision, changes, changed)
