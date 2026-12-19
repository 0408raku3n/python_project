"""Интеграция объяснения с проверкой и атомарным сохранением DOT."""

from pathlib import Path

import pytest

from semantic_knowledge.application import PatchApplicationService
from semantic_knowledge.domain.models import ChangeExplanationStatus, ExtractionResult, NodeType
from semantic_knowledge.domain.patches import AddNode, GraphPatch, UpdateNode
from semantic_knowledge.graph.patch_validator import PatchValidationError
from semantic_knowledge.llm import (
    ChangeExplainer,
    FakeLLMGateway,
    GenerationParams,
    LLMRequest,
    LLMResponse,
    LLMUnavailableError,
    PromptRegistry,
)
from semantic_knowledge.storage.graph_repository import GraphRepository


def service(repository: GraphRepository, gateway: FakeLLMGateway) -> PatchApplicationService:
    return PatchApplicationService(
        repository,
        ChangeExplainer(gateway, PromptRegistry(), GenerationParams(model="fake")),
    )


def test_explanation_called_after_save_and_fallback_keeps_saved_graph(tmp_path: Path) -> None:
    path = tmp_path / "model.dot"
    repository = GraphRepository()
    repository.create(path)

    class InspectingGateway(FakeLLMGateway):
        def generate(self, request: LLMRequest) -> LLMResponse:
            graph = repository.load(path)
            assert graph.revision == 1
            assert graph.node("project").name == "Проект"
            return super().generate(request)

    gateway = InspectingGateway()
    gateway.enqueue("changes.explain", LLMUnavailableError("offline"))
    result = service(repository, gateway).apply_patch(
        path, GraphPatch(0, (AddNode("project", "Проект", NodeType.OBJECT),))
    )
    assert result.graph == repository.load(path)
    assert result.explanation.status == ChangeExplanationStatus.EXPLAINED
    assert "Проект" in result.explanation.message
    assert len(gateway.calls) == 1


def test_noop_preserves_file_revision_and_does_not_call_llm(tmp_path: Path) -> None:
    path = tmp_path / "model.dot"
    repository = GraphRepository()
    repository.create(path)
    gateway = FakeLLMGateway()
    gateway.enqueue("changes.explain", LLMUnavailableError("offline"))
    app = service(repository, gateway)
    app.apply_patch(path, GraphPatch(0, (AddNode("project", "Проект", NodeType.OBJECT),)))
    before = path.read_bytes()
    timestamp = path.stat().st_mtime_ns
    result = app.apply_patch(path, GraphPatch(1, (UpdateNode("project", {"label": "Проект"}),)))
    assert result.explanation.status == ChangeExplanationStatus.NO_CHANGES
    assert app.apply_patch(path, None).explanation.status == ChangeExplanationStatus.NO_CHANGES
    assert path.read_bytes() == before
    assert path.stat().st_mtime_ns == timestamp
    assert repository.load(path).revision == 1
    assert len(gateway.calls) == 1


def test_planner_no_changes_returns_local_explanation(tmp_path: Path) -> None:
    path = tmp_path / "model.dot"
    repository = GraphRepository()
    repository.create(path)
    gateway = FakeLLMGateway()
    before = path.read_bytes()
    result = service(repository, gateway).apply_extraction(
        path, ExtractionResult(source_ref="doc", entities=(), relations=())
    )
    assert result.explanation.status == ChangeExplanationStatus.NO_CHANGES
    assert path.read_bytes() == before
    assert not gateway.calls


def test_invalid_patch_does_not_save_or_explain(tmp_path: Path) -> None:
    path = tmp_path / "model.dot"
    repository = GraphRepository()
    repository.create(path)
    before = path.read_bytes()
    gateway = FakeLLMGateway()
    with pytest.raises(PatchValidationError):
        service(repository, gateway).apply_patch(
            path, GraphPatch(0, (UpdateNode("missing", {"label": "Нет"}),))
        )
    assert path.read_bytes() == before
    assert not gateway.calls


def test_failed_save_does_not_explain(tmp_path: Path) -> None:
    class FailingRepository(GraphRepository):
        def save(self, path: Path, graph: object) -> None:
            raise OSError("Запись не выполнена")

    path = tmp_path / "model.dot"
    repository = FailingRepository()
    repository.create(path)
    before = path.read_bytes()
    gateway = FakeLLMGateway()
    with pytest.raises(OSError, match="Запись не выполнена"):
        service(repository, gateway).apply_patch(
            path, GraphPatch(0, (AddNode("project", "Проект", NodeType.OBJECT),))
        )
    assert path.read_bytes() == before
    assert not gateway.calls
