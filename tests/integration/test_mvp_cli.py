"""Приёмочные сценарии CLI с настоящим DOT-хранилищем и сценарным LLM."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_knowledge.application.service import ApplicationService
from semantic_knowledge.cli.main import app
from semantic_knowledge.domain.models import SemanticGraph, SemanticNode
from semantic_knowledge.graph.patch_applier import PatchApplyResult
from semantic_knowledge.llm import (
    FakeLLMGateway,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
)
from semantic_knowledge.storage.graph_repository import GraphRepository

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "graph_build"


@pytest.fixture
def gateway(
    make_application: Callable[[], tuple[FakeLLMGateway, ApplicationService]],
    monkeypatch: pytest.MonkeyPatch,
) -> FakeLLMGateway:
    fake, service = make_application()
    monkeypatch.setattr("semantic_knowledge.cli.main._build_service", lambda: service)
    return fake


def reply(data: dict[str, object]) -> LLMResponse:
    return LLMResponse(json.dumps(data, ensure_ascii=False), "fake", finish_reason="stop")


def queue_extraction(gateway: FakeLLMGateway, case: str = "team") -> None:
    data = (FIXTURES / case / "extraction.json").read_text(encoding="utf-8")
    gateway.enqueue("knowledge.extract", LLMResponse(data, "fake", finish_reason="stop"))


def queue_explanation_fallback(gateway: FakeLLMGateway) -> None:
    gateway.enqueue("changes.explain", LLMUnavailableError("offline"))


def test_import_question_and_update_survive_reopening(
    tmp_path: Path, gateway: FakeLLMGateway, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    model = tmp_path / "model.dot"
    source = FIXTURES / "team" / "input.txt"
    args = ["--model", str(model)]
    assert runner.invoke(app, [*args, "init"]).exit_code == 0
    generate = gateway.generate

    def assert_saved_before_explanation(request: LLMRequest) -> LLMResponse:
        if request.operation == "changes.explain":
            persisted = GraphRepository().load(model)
            assert persisted.revision > 0
        return generate(request)

    monkeypatch.setattr(gateway, "generate", assert_saved_before_explanation)

    queue_extraction(gateway)
    queue_explanation_fallback(gateway)
    imported = runner.invoke(app, [*args, "ingest", str(source)], input=" ДА \n")
    assert imported.exit_code == 0, imported.output
    assert "Применить изменения?" in imported.stderr
    assert "ревизия 0 -> 1" in imported.stdout
    assert "Изменения сохранены." in imported.stdout
    assert imported.stdout.index("Сохранено:") < imported.stdout.index("Изменения сохранены.")
    graph = GraphRepository().load(model)
    (person,) = (node for node in graph.nodes if node.name == "Анна Орлова")
    (lab,) = (node for node in graph.nodes if node.name == "Лаборатория «Спектр»")
    (relation,) = graph.edges
    assert person.aliases == ("Аня",)
    assert (relation.source_node_id, relation.target_node_id, relation.relation) == (
        person.id,
        lab.id,
        "leads",
    )
    assert relation.source_ref == source.name
    extraction_request = next(
        call for call in gateway.calls if call.operation == "knowledge.extract"
    )
    assert json.loads(extraction_request.messages[1].content.splitlines()[-1]) == {
        "text": source.read_text(encoding="utf-8")
    }
    assert str(source) not in "\n".join(message.content for message in extraction_request.messages)

    gateway.enqueue(
        "answer.generate",
        reply(
            {
                "contract_version": "1",
                "status": "ANSWERED",
                "answer": "Лабораторией руководит Анна Орлова.",
                "used_node_ids": [person.id, lab.id],
                "used_edge_ids": [relation.id],
            }
        ),
    )
    before_question = model.read_bytes()
    answer = runner.invoke(app, [*args, "ask", "Кто руководит лабораторией «Спектр»?"])
    assert answer.exit_code == 0, answer.output
    assert relation.id in answer.stdout
    assert model.read_bytes() == before_question

    queue_explanation_fallback(gateway)
    updated = runner.invoke(
        app,
        [
            *args,
            "update",
            "Лаборатория «Спектр»",
            "--node-id",
            lab.id,
            "--label",
            "Лаборатория «Спектр-М»",
        ],
        input="да\n",
    )
    assert updated.exit_code == 0, updated.output
    assert "ревизия 1 -> 2" in updated.stdout
    stored = GraphRepository().load(model)
    assert stored.revision == 2
    assert stored.node(lab.id).name == "Лаборатория «Спектр-М»"
    assert stored.edges == graph.edges
    assert runner.invoke(app, [*args, "validate"]).exit_code == 0
    assert "Спектр-М" in runner.invoke(app, [*args, "show"]).stdout
    gateway.assert_all_consumed()


@pytest.mark.parametrize("confirmation", ["нет\n", "\n", ""])
def test_declined_import_preserves_model(
    tmp_path: Path, gateway: FakeLLMGateway, confirmation: str
) -> None:
    runner = CliRunner()
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    before = model.read_bytes()
    queue_extraction(gateway)
    result = runner.invoke(
        app,
        ["--model", str(model), "ingest", str(FIXTURES / "team" / "input.txt")],
        input=confirmation,
    )
    assert result.exit_code == 0, result.output
    assert "Отменено." in result.stdout
    assert model.read_bytes() == before
    gateway.assert_all_consumed()


@pytest.mark.parametrize(
    ("category", "code", "message"),
    [
        ("INGEST", 0, "ревизия 0 -> 1"),
        ("UPDATE", 0, "ревизия 0 -> 1"),
        ("QUESTION", 0, "Недостаточно данных"),
        ("CLARIFICATION_REQUIRED", 0, "Какой объект изменить?"),
        ("UNKNOWN", 0, "Запрос не распознан"),
    ],
)
def test_process_routes_each_intent(
    tmp_path: Path, gateway: FakeLLMGateway, category: str, code: int, message: str
) -> None:
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    clarification = category == "CLARIFICATION_REQUIRED"
    payload: dict[str, object] = {
        "contract_version": "1",
        "category": category,
        "confidence": 1,
        "reason": "Тестовый сценарий.",
        "needs_clarification": clarification,
    }
    if clarification:
        payload["clarification_question"] = "Какой объект изменить?"
    gateway.enqueue("intent.classify", reply(payload))
    writes = category in {"INGEST", "UPDATE"}
    if writes:
        queue_extraction(gateway)
        queue_explanation_fallback(gateway)
    text = (FIXTURES / "team" / "input.txt").read_text(encoding="utf-8")
    result = CliRunner().invoke(app, ["--model", str(model), "process", text], input="да\n")

    assert result.exit_code == code, result.output
    assert f"Намерение: {category}" in result.stdout
    assert message in result.stdout
    assert GraphRepository().load(model).revision == int(writes)
    gateway.assert_all_consumed()


@pytest.mark.parametrize(
    ("failure", "exit_code", "message"),
    [
        ("empty", 2, "[INVALID_INPUT]"),
        ("no_facts", 0, "Без изменений."),
        ("timeout", 3, "[LLM_TIMEOUT]"),
        ("save", 4, "[IO_ERROR]"),
    ],
)
def test_import_failure_or_noop_preserves_file(
    tmp_path: Path,
    gateway: FakeLLMGateway,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    exit_code: int,
    message: str,
) -> None:
    model = tmp_path / "model.dot"
    GraphRepository().create(model)
    before = model.read_bytes()
    source = FIXTURES / "team" / "input.txt"
    if failure == "empty":
        source = tmp_path / "empty.txt"
        source.write_text(" ", encoding="utf-8")
    elif failure == "timeout":
        gateway.enqueue("knowledge.extract", LLMTimeoutError("timeout"))
    else:
        queue_extraction(gateway, "no_facts" if failure == "no_facts" else "team")

    if failure == "save":

        def deny_replace(_source: Path, _destination: Path) -> None:
            raise PermissionError("test: запись запрещена")

        monkeypatch.setattr("semantic_knowledge.storage.graph_repository.os.replace", deny_replace)

    result = CliRunner().invoke(app, ["--model", str(model), "ingest", str(source)], input="да\n")

    assert result.exit_code == exit_code, result.output
    assert message in result.output
    assert "Сохранено:" not in result.stdout
    assert model.read_bytes() == before
    gateway.assert_all_consumed()


def test_import_second_document_and_repeat_without_duplicates(
    tmp_path: Path, gateway: FakeLLMGateway
) -> None:
    runner = CliRunner()
    model = tmp_path / "model.dot"
    source = tmp_path / "research.txt"
    source.write_text("Проект «Орбита» изучает оптику.", encoding="utf-8")
    args = ["--model", str(model)]
    assert runner.invoke(app, [*args, "init"]).exit_code == 0
    queue_extraction(gateway)
    queue_explanation_fallback(gateway)
    first = runner.invoke(
        app, [*args, "ingest", str(FIXTURES / "team" / "input.txt")], input="да\n"
    )
    assert first.exit_code == 0, first.output
    original = GraphRepository().load(model)

    facts = {
        "contract_version": "1",
        "entities": [
            {
                "local_id": "project",
                "name": "Проект «Орбита»",
                "mention": "Проект «Орбита»",
                "type": "object",
            }
        ],
        "relations": [],
        "warnings": [],
    }
    gateway.enqueue("knowledge.extract", reply(facts))
    queue_explanation_fallback(gateway)
    result = runner.invoke(app, [*args, "ingest", str(source)], input="да\n")
    assert result.exit_code == 0, result.output
    updated = GraphRepository().load(model)
    assert updated.revision == 2
    assert len(updated.nodes) == len(original.nodes) + 1
    assert updated.edges == original.edges
    before_repeat = model.read_bytes()

    gateway.enqueue("knowledge.extract", reply(facts))
    repeated = runner.invoke(app, [*args, "ingest", str(source)])
    assert repeated.exit_code == 0, repeated.output
    assert "Без изменений." in repeated.stdout
    assert "Применить изменения?" not in repeated.stderr
    assert model.read_bytes() == before_repeat
    gateway.assert_all_consumed()


@pytest.mark.parametrize("external_revision", [0, 1, None])
def test_external_edit_before_confirmation_prevents_overwrite(
    tmp_path: Path,
    gateway: FakeLLMGateway,
    monkeypatch: pytest.MonkeyPatch,
    external_revision: int | None,
) -> None:
    model = tmp_path / "model.dot"
    source = FIXTURES / "team" / "input.txt"
    repository = GraphRepository()
    repository.create(model)
    queue_extraction(gateway)
    external_bytes: bytes | None = None

    def change_file_then_confirm(_preview: PatchApplyResult) -> bool:
        nonlocal external_bytes
        if external_revision is None:
            model.unlink()
        else:
            edited = SemanticGraph(
                revision=external_revision,
                nodes=(SemanticNode("external", "Ручная правка", "object"),),
            )
            repository.save(model, edited)
            external_bytes = model.read_bytes()
        return True

    monkeypatch.setattr("semantic_knowledge.cli.main._confirm", change_file_then_confirm)
    result = CliRunner().invoke(app, ["--model", str(model), "ingest", str(source)])

    assert result.exit_code == 4, result.output
    assert "[REVISION_CONFLICT]" in result.stderr
    assert "Сохранено:" not in result.stdout
    if external_revision is None:
        assert not model.exists()
    else:
        assert model.read_bytes() == external_bytes
        assert repository.load(model).revision == external_revision
    assert list(tmp_path.iterdir()) == ([model] if model.exists() else [])
    gateway.assert_all_consumed()
