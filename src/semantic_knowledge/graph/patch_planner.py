"""Формирование проверенного патча из извлечённых фактов и явных правок."""

from collections.abc import Sequence
from itertools import count

from semantic_knowledge.domain.models import ExtractionResult, SemanticGraph, validate_aliases
from semantic_knowledge.domain.normalization import normalize_name
from semantic_knowledge.domain.patches import (
    AddEdge,
    AddNode,
    DeleteEdge,
    DeleteNode,
    GraphPatch,
    PatchOperation,
    UpdateEdge,
    UpdateNode,
)
from semantic_knowledge.graph.entity_resolver import EntityResolver
from semantic_knowledge.graph.patch_validator import PatchValidator
from semantic_knowledge.graph.subgraph_selector import SubgraphSelection

type ExplicitChange = UpdateNode | UpdateEdge | DeleteNode | DeleteEdge


class PatchPlanningError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class PatchPlanner:
    """Готовит патч для текущей ревизии графа."""

    def __init__(self) -> None:
        self._resolver = EntityResolver()
        self._validator = PatchValidator()

    def plan(
        self,
        graph: SemanticGraph,
        subgraph: SemanticGraph | SubgraphSelection,
        extraction: ExtractionResult,
        *,
        explicit_changes: Sequence[ExplicitChange] = (),
    ) -> GraphPatch:
        """Проверяет область явных правок и возвращает готовый к применению патч."""
        if isinstance(subgraph, SubgraphSelection):
            if explicit_changes:
                # Явная типизированная операция ссылается на объект по ID;
                # текстовый поиск не должен отменять это указание пользователя.
                # Существование ID проверит PatchValidator в полном графе.
                subgraph = graph
                scoped_changes: Sequence[ExplicitChange] = ()
            elif subgraph.ambiguous:
                raise PatchPlanningError("AMBIGUOUS_ENTITY", "Уточните выбор подграфа")
            else:
                subgraph = subgraph.graph
                scoped_changes = ()
        else:
            scoped_changes = explicit_changes
        self._check_scope(graph, subgraph, scoped_changes)

        resolution = self._resolver.resolve(graph, extraction)
        if resolution.has_ambiguities:
            details = ", ".join(
                f"{match.local_id}: {' / '.join(match.candidates)}"
                for match in resolution.ambiguities
            )
            raise PatchPlanningError("AMBIGUOUS_ENTITY", f"Уточните соответствия: {details}")

        operations: list[PatchOperation] = list(explicit_changes)
        entities = {entity.local_id: entity for entity in extraction.entities}
        nodes = {node.id: node for node in graph.nodes}
        explicit_node_update_indexes = {
            change.id: index
            for index, change in enumerate(operations)
            if isinstance(change, UpdateNode)
        }
        aliases_to_update: dict[str, tuple[str, ...]] = {}
        resolved_ids = resolution.resolved_ids
        for match in resolution.matches:
            node_id = resolved_ids[match.local_id]
            entity = entities[match.local_id]
            node = nodes.get(node_id)
            if node is None:
                addition = AddNode(
                    id=node_id,
                    label=entity.name,
                    type=entity.type,
                    description=entity.description,
                    value_kind=entity.value_kind,
                    value=entity.value,
                    aliases=entity.aliases,
                )
                nodes[node_id] = addition.to_node()
                operations.append(addition)
            elif (node.value_kind, node.value) != (entity.value_kind, entity.value):
                raise PatchPlanningError(
                    "AMBIGUOUS_ENTITY", f"Уточните значение сущности {entity.local_id}"
                )
            elif (
                entity.aliases
                and normalize_name(entity.name) == normalize_name(node.name)
            ):
                existing_aliases = aliases_to_update.get(node_id, node.aliases)
                aliases_to_update[node_id] = _merge_aliases(
                    node.name, existing_aliases, entity.aliases
                )

        for node_id, aliases in aliases_to_update.items():
            if aliases == nodes[node_id].aliases:
                continue
            explicit_index = explicit_node_update_indexes.get(node_id)
            if explicit_index is None:
                operations.append(UpdateNode(node_id, {"aliases": aliases}))
                continue
            explicit_update = operations[explicit_index]
            assert isinstance(explicit_update, UpdateNode)
            if "aliases" in explicit_update.attributes:
                continue
            attributes = dict(explicit_update.attributes)
            attributes["aliases"] = aliases
            operations[explicit_index] = UpdateNode(node_id, attributes)

        known_facts = {
            (edge.source_node_id, edge.target_node_id, edge.relation) for edge in graph.edges
        }
        used_edge_ids = {edge.id for edge in graph.edges}
        # Учитываем и явное переименование отношения в том же патче.
        edges = {edge.id: edge for edge in graph.edges}
        for change in explicit_changes:
            if isinstance(change, UpdateEdge) and isinstance(
                label := change.attributes.get("label"), str
            ):
                edge = edges.get(change.id)
                if edge is not None:
                    known_facts.add((edge.source_node_id, edge.target_node_id, label))

        edge_numbers = count(1)
        for relation in extraction.relations:
            source = resolved_ids[relation.source_local_id]
            target = resolved_ids[relation.target_local_id]
            key = (source, target, relation.relation)
            if key in known_facts:
                continue
            known_facts.add(key)
            edge_id = f"edge_{next(edge_numbers)}"
            while edge_id in used_edge_ids:
                edge_id = f"edge_{next(edge_numbers)}"
            operations.append(
                AddEdge(
                    id=edge_id,
                    source=source,
                    target=target,
                    label=relation.relation,
                    evidence=relation.evidence,
                    source_ref=relation.source_ref or extraction.source_ref,
                    confidence=relation.confidence,
                )
            )

        if not operations:
            raise PatchPlanningError("NO_CHANGES", "Новых фактов и явных правок нет")
        patch = GraphPatch(graph.revision, tuple(operations))
        self._validator.validate_or_raise(patch, graph)
        return patch

    @staticmethod
    def _check_scope(
        graph: SemanticGraph, subgraph: SemanticGraph, changes: Sequence[ExplicitChange]
    ) -> None:
        if (
            subgraph.revision != graph.revision
            or subgraph.schema_version != graph.schema_version
            or not set(subgraph.nodes).issubset(graph.nodes)
            or not set(subgraph.edges).issubset(graph.edges)
        ):
            raise PatchPlanningError("PATCH_PLANNING_FAILED", "Подграф не соответствует графу")

        node_ids = {node.id for node in subgraph.nodes}
        edge_ids = {edge.id for edge in subgraph.edges}
        for change in changes:
            if isinstance(change, (UpdateNode, DeleteNode)):
                allowed_ids = node_ids
            elif isinstance(change, (UpdateEdge, DeleteEdge)):
                allowed_ids = edge_ids
            else:
                raise PatchPlanningError("PATCH_PLANNING_FAILED", "Неизвестная явная правка")
            if change.id not in allowed_ids:
                raise PatchPlanningError(
                    "PATCH_PLANNING_FAILED", f"Объект {change.id} вне релевантного подграфа"
                )


def _merge_aliases(
    primary_name: str,
    existing: tuple[str, ...],
    extracted: tuple[str, ...],
) -> tuple[str, ...]:
    """Append new aliases without replacing spelling or duplicating normalized forms."""

    merged = list(existing)
    seen = {normalize_name(alias) for alias in existing}
    for alias in extracted:
        normalized = normalize_name(alias)
        if normalized not in seen:
            merged.append(alias)
            seen.add(normalized)
    try:
        return validate_aliases(merged, primary_name=primary_name)
    except (TypeError, ValueError) as error:
        raise PatchPlanningError(
            "PATCH_PLANNING_FAILED",
            f"Не удалось объединить алиасы узла: {error}",
        ) from error
