"""Проверки атомарности, ревизий и журнала применения патча."""

import pytest

from semantic_knowledge.domain.models import SemanticEdge, SemanticGraph, SemanticNode
from semantic_knowledge.domain.patches import (
    AddEdge,
    AddNode,
    DeleteEdge,
    DeleteNode,
    GraphPatch,
    UpdateEdge,
    UpdateNode,
)
from semantic_knowledge.graph.patch_applier import PatchApplier, PatchApplyError, PatchChange


@pytest.fixture
def graph() -> SemanticGraph:
    return SemanticGraph(
        revision=4,
        nodes=(
            SemanticNode("person", "Анна", "person"),
            SemanticNode("team", "Отдел", "organization"),
            SemanticNode("old", "Старый проект", "object"),
        ),
        edges=(
            SemanticEdge("current", "person", "team", "works_in"),
            SemanticEdge("obsolete", "person", "old", "participates_in"),
        ),
    )


def test_apply_records_all_operations_and_advances_revision_once(graph: SemanticGraph) -> None:
    operations = (
        DeleteEdge("obsolete"),
        DeleteNode("old"),
        AddNode("project", "Новый проект", "object"),
        AddEdge("membership", "person", "project", "participates_in"),
        UpdateNode("person", {"label": "Анна Орлова"}),
        UpdateEdge("current", {"label": "leads"}),
    )
    result = PatchApplier().apply(graph, GraphPatch(4, operations))
    updated = result.graph

    assert result.changed is True
    assert (result.base_revision, updated.revision) == (4, 5)
    assert result.changes == (
        PatchChange(operations[0], graph.edge("obsolete"), None),
        PatchChange(operations[1], graph.node("old"), None),
        PatchChange(operations[2], None, updated.node("project")),
        PatchChange(operations[3], None, updated.edge("membership")),
        PatchChange(operations[4], graph.node("person"), updated.node("person")),
        PatchChange(operations[5], graph.edge("current"), updated.edge("current")),
    )
    assert updated.node("team") == graph.node("team")
    assert updated.node("person").name == "Анна Орлова"
    assert updated.edge("current").relation == "leads"
    assert updated.edge("membership").target_node_id == "project"
    assert not updated.has_node("old")
    assert not updated.has_edge("obsolete")
    assert graph.node("person").name == "Анна"
    assert graph.edge("current").relation == "works_in"


def test_apply_keeps_revision_for_noop(graph: SemanticGraph) -> None:
    operation = UpdateNode("person", {"label": "Анна"})
    result = PatchApplier().apply(graph, GraphPatch(4, (operation,)))

    assert result.changed is False
    assert result.graph == graph
    assert result.changes == (PatchChange(operation, graph.node("person"), graph.node("person")),)


def test_failed_operation_does_not_publish_partial_graph(graph: SemanticGraph) -> None:
    add_node = AddNode("project", "Новый проект", "object")
    bad_edge = AddEdge("bad", "project", "missing", "participates_in")

    with pytest.raises(PatchApplyError, match="APPLY_CONFLICT.*MISSING_NODE") as info:
        PatchApplier().apply(graph, GraphPatch(4, (add_node, bad_edge)))

    assert info.value.diagnostic.operation_index == 1
    assert info.value.diagnostic.object_id == "bad"
    assert graph.revision == 4
    assert not graph.has_node("project")


def test_reapplying_changed_patch_rejects_stale_revision(graph: SemanticGraph) -> None:
    patch = GraphPatch(4, (UpdateEdge("current", {"label": "leads"}),))
    applier = PatchApplier()
    updated = applier.apply(graph, patch).graph

    with pytest.raises(PatchApplyError, match="APPLY_CONFLICT.*REVISION_MISMATCH"):
        applier.apply(updated, patch)
