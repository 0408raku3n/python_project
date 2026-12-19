"""Прикладная граница применения, сохранения и объяснения патча."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from semantic_knowledge.domain.models import ChangeExplanation, ExtractionResult, SemanticGraph
from semantic_knowledge.domain.patches import GraphPatch
from semantic_knowledge.graph.patch_planner import ExplicitChange, PatchPlanner, PatchPlanningError
from semantic_knowledge.graph.patch_validator import PatchValidator
from semantic_knowledge.graph.subgraph_selector import SubgraphSelection
from semantic_knowledge.llm.change_explainer import ChangeExplainer
from semantic_knowledge.storage.graph_repository import GraphRepository


@dataclass(frozen=True, slots=True)
class PatchProcessingResult:
    """Состояние модели и объяснение фактически сохранённых изменений."""

    graph: SemanticGraph
    explanation: ChangeExplanation


class PatchApplicationService:
    """Координирует этап обновления графа после планирования изменений."""

    def __init__(
        self,
        repository: GraphRepository,
        change_explainer: ChangeExplainer,
        patch_validator: PatchValidator | None = None,
        patch_planner: PatchPlanner | None = None,
    ) -> None:
        self._repository = repository
        self._change_explainer = change_explainer
        self._patch_validator = patch_validator or PatchValidator()
        self._patch_planner = patch_planner or PatchPlanner()

    def apply_patch(self, path: Path, patch: GraphPatch | None) -> PatchProcessingResult:
        """Загрузить текущий граф, применить и объяснить патч, если он есть."""
        return self._apply_patch(path, self._repository.load(path), patch)

    def apply_extraction(
        self,
        path: Path,
        extraction: ExtractionResult,
        *,
        subgraph: SemanticGraph | SubgraphSelection | None = None,
        explicit_changes: Sequence[ExplicitChange] = (),
    ) -> PatchProcessingResult:
        """Запланировать обновление из извлечённых знаний и сохранить результат."""
        before = self._repository.load(path)
        try:
            patch = self._patch_planner.plan(
                before,
                subgraph if subgraph is not None else before,
                extraction,
                explicit_changes=explicit_changes,
            )
        except PatchPlanningError as error:
            if error.code != "NO_CHANGES":
                raise
            return self._apply_patch(path, before, None)
        return self._apply_patch(path, before, patch)

    def _apply_patch(
        self, path: Path, before: SemanticGraph, patch: GraphPatch | None
    ) -> PatchProcessingResult:
        # PatchValidator уже возвращает валидный неизменяемый результат применения.
        # Не дублируем алгоритм отсутствующего в исходном архиве PatchApplier.
        saved = before
        if patch is not None:
            candidate = self._patch_validator.validate_or_raise(patch, before)
            if candidate != before:
                saved = candidate.with_revision(before.revision + 1)
                self._repository.save(path, saved)
        # При исключении проверки или сохранения сюда не попадаем.
        explanation = self._change_explainer.explain(before, patch, saved)
        return PatchProcessingResult(saved, explanation)
