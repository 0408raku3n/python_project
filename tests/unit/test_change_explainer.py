"""Проверка explanations с FakeLLMGateway без сетевых обращений."""

import json
from typing import Any

import pytest

from semantic_knowledge.domain.models import (
    ChangeExplanationStatus,
    ChangeKind,
    NodeType,
    SemanticEdge,
    SemanticGraph,
    SemanticNode,
)
from semantic_knowledge.domain.patches import (
    AddEdge,
    AddNode,
    DeleteEdge,
    DeleteNode,
    GraphPatch,
    UpdateEdge,
    UpdateNode,
)
from semantic_knowledge.graph.patch_validator import PatchValidator
from semantic_knowledge.llm import (
    ChangeExplainer,
    FakeLLMGateway,
    GenerationParams,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
    PromptRegistry,
)
from semantic_knowledge.llm.change_explainer import build_applied_changes

PARAMS = GenerationParams(model="fake", max_output_tokens=4096)


def original() -> SemanticGraph:
    return SemanticGraph(
        revision=4,
        nodes=(
            SemanticNode("person", "Анна", NodeType.PERSON),
            SemanticNode("project", "Старый проект", NodeType.OBJECT),
            SemanticNode("obsolete", "Устаревший", NodeType.OBJECT),
            SemanticNode("unrelated", "Не передавать LLM", NodeType.CONCEPT),
        ),
        edges=(
            SemanticEdge("old_edge", "person", "obsolete", "uses"),
            SemanticEdge("current_edge", "person", "project", "uses"),
        ),
    )


def mixed_patch() -> GraphPatch:
    return GraphPatch(
        4,
        (
            AddNode("new_project", "Новый проект", NodeType.OBJECT),
            AddEdge("new_edge", "person", "new_project", "uses"),
            UpdateNode("project", {"label": "Обновлённый проект"}),
            UpdateEdge("current_edge", {"label": "owns"}),
            DeleteEdge("old_edge"),
            DeleteNode("obsolete"),
            UpdateNode("person", {"label": "Анна"}),  # операция без изменения
        ),
    )


def saved(before: SemanticGraph, patch: GraphPatch) -> SemanticGraph:
    result = PatchValidator().validate_or_raise(patch, before)
    return result.with_revision(before.revision + (result != before))


def response(**overrides: Any) -> LLMResponse:
    payload = {
        "contract_version": "1",
        "status": "EXPLAINED",
        "message": "Добавлены, изменены и удалены перечисленные сведения.",
        "items": [
            {"change_id": f"c{i}", "kind": kind, "text": text}
            for i, (kind, text) in enumerate(
                [
                    ("added", "Добавлен новый проект."),
                    ("added", "Добавлена связь с новым проектом."),
                    ("updated", "Изменено название старого проекта."),
                    ("updated", "Отношение uses изменено на owns."),
                    ("deleted", "Удалена связь с устаревшим проектом."),
                    ("deleted", "Удалён устаревший проект."),
                ]
            )
        ],
    }
    payload.update(overrides)
    return LLMResponse(json.dumps(payload, ensure_ascii=False), "fake")


def test_confirmed_changes_only_and_all_operation_kinds() -> None:
    before, patch = original(), mixed_patch()
    after = saved(before, patch)
    gateway = FakeLLMGateway()
    gateway.enqueue("changes.explain", response())
    result = ChangeExplainer(gateway, PromptRegistry(), PARAMS).explain(before, patch, after)
    assert result.status == ChangeExplanationStatus.EXPLAINED
    assert result.message.startswith("Добавлены")
    assert [item.kind for item in result.items] == [
        ChangeKind.ADDED,
        ChangeKind.ADDED,
        ChangeKind.UPDATED,
        ChangeKind.UPDATED,
        ChangeKind.DELETED,
        ChangeKind.DELETED,
    ]
    request = gateway.calls[0]
    assert request.prompt_version == "2"
    assert "Не передавать LLM" not in request.messages[1].content
    assert "unrelated" not in request.messages[1].content
    payload = json.loads(request.messages[1].content.splitlines()[-1])
    assert payload["base_revision"] == 4
    assert payload["saved_revision"] == 5
    changes = payload["applied_changes"]
    assert [change["change_id"] for change in changes] == [f"c{i}" for i in range(6)]
    assert changes[0]["before"] is None
    assert changes[0]["after"]["name"] == "Новый проект"
    assert changes[1]["after"]["source_node_id"] == "person"
    assert changes[2]["before"]["name"] == "Старый проект"
    assert changes[2]["after"]["name"] == "Обновлённый проект"
    assert changes[3]["before"]["relation"] == "uses"
    assert changes[3]["after"]["relation"] == "owns"
    assert changes[4]["after"] is None
    assert changes[5]["before"]["name"] == "Устаревший"
    assert changes[5]["after"] is None
    gateway.assert_all_consumed()


@pytest.mark.parametrize("with_noop", [False, True])
def test_no_changes_without_llm(with_noop: bool) -> None:
    before = original()
    patch = GraphPatch(4, (UpdateNode("person", {"label": "Анна"}),)) if with_noop else None
    gateway = FakeLLMGateway()
    result = ChangeExplainer(gateway, PromptRegistry(), PARAMS).explain(before, patch, before)
    assert result.status == ChangeExplanationStatus.NO_CHANGES
    assert result.items == ()
    assert "не изменилась" in result.message
    assert not gateway.calls


@pytest.mark.parametrize(
    "reply",
    [
        LLMUnavailableError("offline"),
        LLMTimeoutError("timeout"),
        LLMResponse("", "fake"),
        LLMResponse("not json", "fake"),
        LLMResponse("{}", "fake"),
        LLMResponse(response().content, "fake", finish_reason="length"),
        response(status="NO_CHANGES", items=[]),
        response(message=" "),
        response(items=[{"change_id": "unexpected", "kind": "added", "text": "Ложь"}]),
        response(items=json.loads(response().content)["items"][:-1]),
        response(
            items=json.loads(response().content)["items"]
            + [
                {"change_id": "c0", "kind": "added", "text": "Дубликат"},
            ]
        ),
        response(
            items=[
                {**item, "kind": "deleted"} if item["change_id"] == "c0" else item
                for item in json.loads(response().content)["items"]
            ]
        ),
        response(
            items=[
                {**item, "text": " "} if item["change_id"] == "c0" else item
                for item in json.loads(response().content)["items"]
            ]
        ),
    ],
)
def test_invalid_or_unavailable_llm_falls_back_to_actual_changes(reply: Any) -> None:
    before, patch = original(), mixed_patch()
    after = saved(before, patch)
    gateway = FakeLLMGateway()
    gateway.enqueue("changes.explain", reply)
    explainer = ChangeExplainer(gateway, PromptRegistry(), PARAMS)
    result = explainer.explain(before, patch, after)
    assert result.status == ChangeExplanationStatus.EXPLAINED
    assert len(result.items) == 6
    assert "Новый проект" in result.message
    assert "Старый проект" in result.message
    assert "Обновлённый проект" in result.message
    assert "Устаревший" in result.message
    assert "uses" in result.message and "owns" in result.message
    assert "Не передавать LLM" not in result.message
    assert "Добавлено:" in result.message
    assert "Изменено:" in result.message
    assert "Удалено:" in result.message
    assert len(gateway.calls) == 1
    gateway.enqueue("changes.explain", LLMUnavailableError("offline"))
    assert explainer.explain(before, patch, after) == result


def test_reject_result_outside_patch_or_unconfirmed_revision() -> None:
    before, patch = original(), mixed_patch()
    after = saved(before, patch)
    with pytest.raises(ValueError, match="Ревизия"):
        build_applied_changes(before, patch, after.with_revision(4))
    with pytest.raises(ValueError, match="вне применённого"):
        build_applied_changes(before, None, after)
