"""Проверка команд CLI на временных файлах DOT."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from semantic_knowledge.cli.main import app
from semantic_knowledge.domain.models import NodeType, SemanticGraph, SemanticNode
from semantic_knowledge.llm import FakeLLMGateway, LLMResponse, LLMTimeoutError
from semantic_knowledge.storage.graph_repository import GraphRepository

runner = CliRunner()


def test_create_show_validate_and_refuse_overwrite(tmp_path: Path) -> None:
    model = tmp_path / "model.dot"
    args = ["--model", str(model)]

    created = runner.invoke(app, [*args, "init"])
    assert created.exit_code == 0
    assert f"Создано: {model}, ревизия 0" in created.stdout
    original = model.read_bytes()

    repeated = runner.invoke(app, [*args, "init"])
    assert repeated.exit_code == 4
    assert "[FILE_EXISTS]" in repeated.stderr

    shown = runner.invoke(app, [*args, "show"])
    assert shown.exit_code == 0
    assert shown.stdout.splitlines() == ["Ревизия: 0", "Узлы:", "Связи:"]

    checked = runner.invoke(app, [*args, "validate"])
    assert checked.exit_code == 0
    assert f"Модель корректна: {model}, ревизия 0" in checked.stdout
    assert model.read_bytes() == original


def test_show_attributes_and_report_invalid_model(tmp_path: Path) -> None:
    examples = Path(__file__).resolve().parents[2] / "examples" / "dot"
    model = tmp_path / "model.dot"
    args = ["--model", str(model)]

    model.write_bytes((examples / "valid.dot").read_bytes())
    original = model.read_bytes()
    shown = runner.invoke(app, [*args, "show"])
    assert shown.exit_code == 0
    assert '"source_node_id": "person_1"' in shown.stdout
    assert '"target_node_id": "team_1"' in shown.stdout
    assert '"relation": "works_in"' in shown.stdout
    assert model.read_bytes() == original

    invalid = (examples / "missing-node.dot").read_bytes()
    model.write_bytes(invalid)
    checked = runner.invoke(app, [*args, "validate"])
    assert checked.exit_code == 5
    assert "[MISSING_NODE]" in checked.stderr
    assert model.read_bytes() == invalid


def test_show_missing_model_does_not_create_it(tmp_path: Path) -> None:
    model = tmp_path / "missing.dot"
    shown = runner.invoke(app, ["--model", str(model), "show"])

    assert shown.exit_code == 4
    assert "[FILE_NOT_FOUND]" in shown.stderr
    assert not model.exists()


def test_explicit_id_disambiguates_duplicate_names_without_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    model = tmp_path / "model.dot"
    repository = GraphRepository()
    repository.create(model)
    graph = SemanticGraph(
        revision=1,
        nodes=(
            SemanticNode("person_a", "Анна", NodeType.PERSON),
            SemanticNode("person_b", "Анна", NodeType.PERSON),
        ),
    )
    repository.save(model, graph)

    result = runner.invoke(
        app,
        [
            "--model",
            str(model),
            "update",
            "Анна",
            "--node-id",
            "person_b",
            "--label",
            "Анна Орлова",
        ],
        input="да\n",
    )

    assert result.exit_code == 0, result.output
    updated = repository.load(model)
    assert updated.revision == 2
    assert updated.node("person_a").name == "Анна"
    assert updated.node("person_b").name == "Анна Орлова"


def test_explicit_id_for_missing_object_reports_diagnostic_without_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    model = tmp_path / "model.dot"
    repository = GraphRepository()
    repository.create(model)
    graph = SemanticGraph(
        revision=1,
        nodes=(SemanticNode("person_a", "Анна", NodeType.PERSON),),
    )
    repository.save(model, graph)
    before = model.read_bytes()

    result = runner.invoke(
        app,
        [
            "--model",
            str(model),
            "update",
            "Анна",
            "--node-id",
            "missing",
            "--label",
            "Анна Орлова",
        ],
        input="да\n",
    )

    assert result.exit_code == 5, result.output
    assert "[MISSING_OBJECT]" in result.stderr
    assert model.read_bytes() == before


def test_ask_empty_context_does_not_write_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    model = tmp_path / "model.dot"
    args = ["--model", str(model)]
    assert runner.invoke(app, [*args, "init"]).exit_code == 0
    original = model.read_bytes()

    answer = runner.invoke(app, [*args, "ask", "Кто работает в отделе?"])
    assert answer.exit_code == 0
    assert answer.stdout.strip() == "Недостаточно данных в модели."
    assert model.read_bytes() == original

    blank = runner.invoke(app, [*args, "ask", " "])
    assert blank.exit_code == 2
    assert "[INVALID_INPUT]" in blank.stderr


def test_explicit_rename_does_not_require_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    example = Path(__file__).resolve().parents[2] / "examples" / "dot" / "valid.dot"
    model = tmp_path / "model.dot"
    model.write_bytes(example.read_bytes())

    result = runner.invoke(
        app,
        [
            "--model",
            str(model),
            "update",
            "Анна Иванова",
            "--node-id",
            "person_1",
            "--label",
            "Анна Орлова",
        ],
        input="да\n",
    )

    assert result.exit_code == 0, result.output
    assert "Сохранено:" in result.stdout
    updated = GraphRepository().load(model)
    assert updated.revision == 1
    assert updated.node("person_1").name == "Анна Орлова"
    assert updated.edge("edge_1").target_node_id == "team_1"


@pytest.mark.parametrize("timeout", [False, True])
def test_ask_reports_grounded_answer_or_provider_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeout: bool
) -> None:
    example = Path(__file__).resolve().parents[2] / "examples" / "dot" / "valid.dot"
    path = tmp_path / "model.dot"
    original = example.read_bytes()
    path.write_bytes(original)
    gateway = FakeLLMGateway()
    payload = {
        "contract_version": "1",
        "status": "ANSWERED",
        "answer": "Анна работает в отделе аналитики.",
        "used_node_ids": ["person_1", "team_1"],
        "used_edge_ids": ["edge_1"],
    }
    response = (
        LLMTimeoutError("Истекло время ожидания.")
        if timeout
        else LLMResponse(json.dumps(payload), "fake", finish_reason="stop")
    )
    gateway.enqueue("answer.generate", response)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "fake")
    monkeypatch.setattr("semantic_knowledge.cli.main.create_llm_gateway", lambda _settings: gateway)

    result = runner.invoke(app, ["--model", str(path), "ask", "Где работает Аня Иванова?"])

    gateway.assert_all_consumed()
    assert path.read_bytes() == original
    if timeout:
        assert result.exit_code == 3
        assert "[LLM_TIMEOUT]" in result.stderr
        assert result.stdout == ""
    else:
        assert result.exit_code == 0
        assert result.stdout.splitlines() == [
            "Анна работает в отделе аналитики.",
            "Узлы: person_1, team_1",
            "Связи: edge_1",
        ]
