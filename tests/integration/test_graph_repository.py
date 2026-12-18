from pathlib import Path

import pytest

from semantic_knowledge.domain.models import NodeType, SemanticGraph, SemanticNode
from semantic_knowledge.graph.validator import GraphValidationError
from semantic_knowledge.storage.graph_repository import (
    GraphContentError,
    GraphRepository,
    GraphRevisionConflictError,
)


def test_create_save_and_load(tmp_path: Path) -> None:
    repo = GraphRepository()
    path = tmp_path / "nested" / "graph.dot"
    assert repo.create(path) == repo.load(path) == SemanticGraph()
    graph = SemanticGraph(
        revision=2, nodes=(SemanticNode(id="a", name="Анна", type=NodeType.PERSON),)
    )
    repo.save(path, graph)
    assert repo.load(path) == graph
    assert "Анна" in path.read_text(encoding="utf-8")


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        GraphRepository().load(tmp_path / "missing.dot")


@pytest.mark.parametrize("data", [b"broken DOT", b"\xff"])
def test_invalid_content(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "graph.dot"
    path.write_bytes(data)
    with pytest.raises(GraphContentError):
        GraphRepository().load(path)


def test_create_refuses_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "graph.dot"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        GraphRepository().create(path)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_validation_failure_preserves_file(tmp_path: Path) -> None:
    path = tmp_path / "graph.dot"
    repo = GraphRepository()
    repo.create(path)
    original = path.read_bytes()
    node = SemanticNode(id="a", name="Анна", type=NodeType.PERSON)
    with pytest.raises(GraphValidationError):
        repo.save(path, SemanticGraph(nodes=(node, node)))
    assert path.read_bytes() == original


def test_replace_failure_preserves_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "graph.dot"
    repo = GraphRepository()
    repo.create(path)
    original = path.read_bytes()

    def deny(_source: Path, _destination: Path) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr("semantic_knowledge.storage.graph_repository.os.replace", deny)
    with pytest.raises(PermissionError):
        repo.save(path, SemanticGraph(revision=1))
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_save_rejects_snapshot_changed_before_final_check(tmp_path: Path) -> None:
    path = tmp_path / "graph.dot"
    repo = GraphRepository()
    repo.create(path)
    _, original_bytes = repo.load_snapshot(path)
    external = SemanticGraph(
        revision=1,
        nodes=(SemanticNode("external", "Ручная правка", NodeType.OBJECT),),
    )
    repo.save(path, external)
    external_bytes = path.read_bytes()

    with pytest.raises(GraphRevisionConflictError):
        repo.save(path, SemanticGraph(revision=2), expected_bytes=original_bytes)

    assert path.read_bytes() == external_bytes
    assert repo.load(path) == external
