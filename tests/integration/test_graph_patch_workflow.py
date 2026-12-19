"""Интеграция планирования, применения и сохранения патчей."""

from pathlib import Path

import pytest

from semantic_knowledge.domain.models import (
    ExtractedEntity,
    ExtractedRelation,
    ExtractionResult,
    NodeType,
    SemanticGraph,
)
from semantic_knowledge.domain.patches import AddEdge, AddNode, GraphPatch
from semantic_knowledge.graph.patch_applier import PatchApplier, PatchApplyError
from semantic_knowledge.graph.patch_planner import PatchPlanner, PatchPlanningError
from semantic_knowledge.storage.graph_repository import GraphRepository


@pytest.fixture
def saved_graph(tmp_path: Path) -> tuple[GraphRepository, Path, SemanticGraph]:
    repository = GraphRepository()
    path = tmp_path / "model.dot"
    source = Path(__file__).resolve().parents[2] / "examples" / "dot" / "valid.dot"
    path.write_bytes(source.read_bytes())
    return repository, path, repository.load(path)


def test_plan_apply_save_and_reload(
    saved_graph: tuple[GraphRepository, Path, SemanticGraph],
) -> None:
    repository, path, original = saved_graph
    original_bytes = path.read_bytes()
    person = original.node("person_1")
    extraction = ExtractionResult(
        entities=(
            ExtractedEntity("author", person.name, NodeType.PERSON, person.name),
            ExtractedEntity("project", "Орбита", NodeType.OBJECT, "Орбита"),
        ),
        relations=(
            ExtractedRelation(
                "fact", "author", "project", "participates_in", "Анна участвует в проекте «Орбита»"
            ),
        ),
        source_ref="project.txt",
    )
    patch = PatchPlanner().plan(original, original, extraction)
    result = PatchApplier().apply(original, patch)

    assert result.changed
    assert path.read_bytes() == original_bytes
    repository.save(path, result.graph)
    restored = GraphRepository().load(path)

    assert restored.revision == original.revision + 1
    assert len(restored.nodes) == len(original.nodes) + 1
    assert len(restored.edges) == len(original.edges) + 1
    assert all(restored.node(node.id) == node for node in original.nodes)
    assert all(restored.edge(edge.id) == edge for edge in original.edges)
    (project,) = (node for node in restored.nodes if not original.has_node(node.id))
    (edge,) = (edge for edge in restored.edges if not original.has_edge(edge.id))
    assert project.name == "Орбита"
    assert (edge.source_node_id, edge.target_node_id, edge.relation) == (
        person.id,
        project.id,
        "participates_in",
    )
    assert edge.source_ref == "project.txt"
    assert edge.evidence == extraction.relations[0].evidence

    with pytest.raises(PatchApplyError, match="REVISION_MISMATCH"):
        PatchApplier().apply(restored, patch)


def test_new_alias_for_existing_primary_name_is_saved_and_repeat_is_noop(
    saved_graph: tuple[GraphRepository, Path, SemanticGraph],
) -> None:
    repository, path, original = saved_graph
    person = original.node("person_1")
    extraction = ExtractionResult(
        entities=(
            ExtractedEntity(
                "person",
                person.name,
                NodeType.PERSON,
                person.name,
                aliases=("Аня",),
            ),
        ),
        source_ref="source-001",
    )

    patch = PatchPlanner().plan(original, original, extraction)
    applied = PatchApplier().apply(original, patch)
    repository.save(path, applied.graph)
    restored = repository.load(path)

    assert restored.revision == original.revision + 1
    assert restored.node(person.id).aliases == ("Аня",)
    with pytest.raises(PatchPlanningError, match="NO_CHANGES"):
        PatchPlanner().plan(restored, restored, extraction)


def test_invalid_patch_leaves_saved_graph_intact(
    saved_graph: tuple[GraphRepository, Path, SemanticGraph],
) -> None:
    repository, path, original = saved_graph
    original_bytes = path.read_bytes()
    patch = GraphPatch(
        original.revision,
        (
            AddNode("project", "Орбита", "object"),
            AddEdge("new_edge", "project", "missing", "related_to"),
        ),
    )
    with pytest.raises(PatchApplyError, match="MISSING_NODE") as error:
        result = PatchApplier().apply(original, patch)
        repository.save(path, result.graph)

    assert error.value.diagnostic.operation_index == 1
    assert path.read_bytes() == original_bytes
    assert repository.load(path) == original
    assert not original.has_node("project")


def test_failed_save_preserves_previous_revision(
    saved_graph: tuple[GraphRepository, Path, SemanticGraph],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository, path, original = saved_graph
    original_bytes = path.read_bytes()
    patch = GraphPatch(original.revision, (AddNode("project", "Орбита", "object"),))
    result = PatchApplier().apply(original, patch)

    def deny_replace(_source: Path, _destination: Path) -> None:
        raise PermissionError("test: cannot replace model.dot")

    monkeypatch.setattr("semantic_knowledge.storage.graph_repository.os.replace", deny_replace)
    with pytest.raises(PermissionError, match="cannot replace"):
        repository.save(path, result.graph)

    assert result.graph.revision == original.revision + 1
    assert path.read_bytes() == original_bytes
    assert repository.load(path) == original
    assert list(path.parent.iterdir()) == [path]
