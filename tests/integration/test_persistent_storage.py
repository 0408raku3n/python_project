import json

import pytest

from semantic_knowledge.application.service import ProcessingRequest
from semantic_knowledge.domain.patches import AddNode, GraphPatch, UpdateNode
from semantic_knowledge.graph.patch_applier import PatchApplyError
from semantic_knowledge.graph.patch_planner import PatchPlanner
from semantic_knowledge.llm import LLMResponse, LLMUnavailableError
from semantic_knowledge.storage.graph_repository import GraphRepository


def _enqueue_extraction(gateway, *names: str) -> None:
    entities = [
        {"local_id": f"e{i}", "name": name, "type": "person", "mention": name}
        for i, name in enumerate(names)
    ]
    payload = {"contract_version": "1", "entities": entities, "relations": [], "warnings": []}
    gateway.enqueue(
        "knowledge.extract", LLMResponse(json.dumps(payload), "fake", finish_reason="stop")
    )


def _unexpected_write(*_args):
    pytest.fail("Запрос без изменений попытался записать DOT")


def test_independent_services_update_same_file(tmp_path, make_application) -> None:
    path = tmp_path / "graph.dot"
    repo = GraphRepository()
    repo.create(path)

    for revision, name in enumerate(("Анна", "Борис"), start=1):
        gateway, service = make_application()
        _enqueue_extraction(gateway, name)
        gateway.enqueue("changes.explain", LLMUnavailableError("offline"))
        result = service.process_file(ProcessingRequest("ingest", name), path, confirm=lambda _: True)

        assert result.save_status == "saved"
        assert result.explanation is not None
        assert "Изменения сохранены." in result.explanation.message
        assert result.changed
        assert repo.load(path) == result.graph
        assert result.graph.revision == revision
        gateway.assert_all_consumed()

    assert {node.name for node in repo.load(path).nodes} == {"Анна", "Борис"}


def test_question_does_not_write(tmp_path, make_application, monkeypatch) -> None:
    path = tmp_path / "graph.dot"
    graph = GraphRepository().create(path)
    before = path.read_bytes()
    monkeypatch.setattr(GraphRepository, "save", _unexpected_write)
    _, service = make_application()

    result = service.process_file(ProcessingRequest("ask", "Кого мы знаем?"), path)

    assert result.answer is not None
    assert result.save_status == "not_needed"
    assert result.graph == graph
    assert path.read_bytes() == before


@pytest.mark.parametrize("case", ["duplicate", "empty", "same_value", "declined"])
def test_ingest_or_update_without_effect_does_not_write(
    tmp_path, make_application, monkeypatch, case
) -> None:
    path = tmp_path / "graph.dot"
    GraphRepository().create(path)
    gateway, service = make_application()
    _enqueue_extraction(gateway, "Анна")
    gateway.enqueue("changes.explain", LLMUnavailableError("offline"))
    initial = service.process_file(
        ProcessingRequest("ingest", "Анна"), path, confirm=lambda _: True
    ).graph
    before = path.read_bytes()
    monkeypatch.setattr(GraphRepository, "save", _unexpected_write)

    if case == "same_value":
        request = ProcessingRequest(
            "update",
            "Анна",
            explicit_changes=(UpdateNode(initial.nodes[0].id, {"label": "Анна"}),),
        )
    else:
        names = {"duplicate": ("Анна",), "empty": (), "declined": ("Борис",)}[case]
        _enqueue_extraction(gateway, *names)
        request = ProcessingRequest("ingest", " ".join(names) or "Новые сведения")

    result = service.process_file(request, path, confirm=lambda _: case != "declined")

    assert result.save_status == "not_needed"
    assert not result.changed
    assert result.graph == initial
    assert path.read_bytes() == before
    gateway.assert_all_consumed()


def test_invalid_patch_leaves_file_intact(tmp_path, make_application, monkeypatch) -> None:
    path = tmp_path / "graph.dot"
    GraphRepository().create(path)
    before = path.read_bytes()
    gateway, service = make_application()
    _enqueue_extraction(gateway, "Анна")
    bad_patch = GraphPatch(1, (AddNode("person_1", "Анна", "person"),))
    monkeypatch.setattr(PatchPlanner, "plan", lambda *args, **kwargs: bad_patch)
    monkeypatch.setattr(GraphRepository, "save", _unexpected_write)

    with pytest.raises(PatchApplyError):
        service.process_file(ProcessingRequest("ingest", "Анна"), path, confirm=lambda _: True)

    assert path.read_bytes() == before


def test_failed_atomic_replace_reports_failure_and_keeps_file(
    tmp_path, make_application, monkeypatch
) -> None:
    path = tmp_path / "graph.dot"
    initial = GraphRepository().create(path)
    before = path.read_bytes()
    gateway, service = make_application()
    _enqueue_extraction(gateway, "Анна")

    def denied(_source, destination):
        assert destination == path
        raise PermissionError("Отказано в доступе")

    with monkeypatch.context() as patch:
        patch.setattr("semantic_knowledge.storage.graph_repository.os.replace", denied)
        result = service.process_file(
            ProcessingRequest("ingest", "Анна"), path, confirm=lambda _: True
        )

    assert result.save_status == "failed"
    assert not result.changed
    assert result.patch_result is None
    assert result.graph == initial
    assert result.message is not None and "Отказано в доступе" in result.message
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
