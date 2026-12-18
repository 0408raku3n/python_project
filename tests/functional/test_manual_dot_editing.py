import json

import pytest

from semantic_knowledge.application.service import ProcessingRequest
from semantic_knowledge.domain.models import SemanticEdge, SemanticGraph, SemanticNode
from semantic_knowledge.llm import LLMResponse, LLMUnavailableError
from semantic_knowledge.storage.graph_repository import GraphContentError, GraphRepository


def test_renaming_and_describing_a_node_preserves_ids(tmp_path) -> None:
    path = tmp_path / "model.dot"
    repo = GraphRepository()
    repo.save(
        path,
        SemanticGraph(
            nodes=(SemanticNode("person_1", "Анна", "person", description="Старое описание"),),
            edges=(SemanticEdge("edge_1", "person_1", "person_1", "knows"),),
        ),
    )
    edited = path.read_text(encoding="utf-8").replace('"Анна"', '"Анна Орлова"')
    edited = edited.replace("Старое описание", r"Первая строка\nВторая строка")
    edited = edited.replace('revision="0"', 'revision="1"')
    path.write_text(edited, encoding="utf-8")

    graph = repo.load(path)

    assert graph.revision == 1
    assert graph.node("person_1").name == "Анна Орлова"
    assert graph.node("person_1").description == "Первая строка\nВторая строка"
    assert graph.edges == (SemanticEdge("edge_1", "person_1", "person_1", "knows"),)


def _add_manual_facts(path) -> None:
    original = path.read_text(encoding="utf-8")
    header, end = original.rsplit("}", 1)
    header = header.replace(
        'graph [revision="0", schema_version="1"];',
        'graph [schema_version = "1", /* состояние модели */ revision = "1"];',
    )
    body = '''
    // Проект и руководитель добавлены вручную
    "person_1"  [type = "person", description="Руководитель проекта", label="Анна"];
    "project_1" [type = "object", label="Архив"];

    "person_1" -> "project_1" [label = "leads", id = "edge_1"]; // Связь из заметок
'''
    path.write_text(header + body + "}" + end, encoding="utf-8", newline="\r\n")


def test_loads_manually_added_facts_with_comments_and_reordered_attributes(tmp_path) -> None:
    path = tmp_path / "model.dot"
    repo = GraphRepository()
    repo.create(path)
    _add_manual_facts(path)

    graph = repo.load(path)

    assert graph.revision == 1
    assert graph.node("person_1").description == "Руководитель проекта"
    assert graph.node("project_1").name == "Архив"
    assert graph.edges == (SemanticEdge("edge_1", "person_1", "project_1", "leads"),)


def test_next_request_keeps_manual_facts(tmp_path, make_application) -> None:
    path = tmp_path / "model.dot"
    repo = GraphRepository()
    repo.create(path)
    _add_manual_facts(path)
    manual = repo.load(path)
    gateway, service = make_application()
    extraction = {
        "contract_version": "1",
        "entities": [{"local_id": "e1", "name": "Борис", "type": "person", "mention": "Борис"}],
        "relations": [],
        "warnings": [],
    }
    gateway.enqueue(
        "knowledge.extract", LLMResponse(json.dumps(extraction), "fake", finish_reason="stop")
    )
    gateway.enqueue("changes.explain", LLMUnavailableError("offline"))

    result = service.process_file(ProcessingRequest("ingest", "Борис"), path, confirm=lambda _: True)
    reloaded = repo.load(path)

    assert result.save_status == "saved"
    assert reloaded.revision == 2
    assert reloaded.node("person_1") == manual.node("person_1")
    assert reloaded.node("project_1") == manual.node("project_1")
    assert reloaded.edges == manual.edges
    assert {node.name for node in reloaded.nodes} == {"Анна", "Архив", "Борис"}
    gateway.assert_all_consumed()


@pytest.mark.parametrize("damage", ["missing_node", "broken_syntax"])
def test_processing_rejects_a_damaged_manual_file(tmp_path, make_application, damage) -> None:
    path = tmp_path / "model.dot"
    GraphRepository().create(path)
    _add_manual_facts(path)
    edited = path.read_text(encoding="utf-8")
    if damage == "missing_node":
        edited = "\n".join(line for line in edited.splitlines() if ' [type = "object"' not in line)
        diagnostic = "MISSING_NODE:.*edge_1.*project_1"
    else:
        edited = edited.rsplit("}", 1)[0]
        diagnostic = "INVALID_DOT"
    path.write_text(edited, encoding="utf-8")
    before = path.read_bytes()
    gateway, service = make_application()

    with pytest.raises(GraphContentError, match=diagnostic) as error:
        service.process_file(ProcessingRequest("ingest", "Борис"), path, confirm=lambda _: True)

    assert str(path) in str(error.value)
    assert path.read_bytes() == before
    assert gateway.calls == []
