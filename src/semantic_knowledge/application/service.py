"""Координация пользовательских сценариев над загруженным графом."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from semantic_knowledge.application.intent_resolution import resolve_intent
from semantic_knowledge.domain.models import (
    AnswerResult,
    IntentCategory,
    IntentDecision,
    SemanticGraph,
)
from semantic_knowledge.graph.patch_applier import PatchApplier, PatchApplyResult
from semantic_knowledge.graph.patch_planner import ExplicitChange, PatchPlanner, PatchPlanningError
from semantic_knowledge.graph.subgraph_selector import (
    SubgraphLimits,
    SubgraphQuery,
    SubgraphSelector,
)
from semantic_knowledge.graph.validator import GraphValidationError
from semantic_knowledge.llm.answer_generator import AnswerGenerator
from semantic_knowledge.llm.intent_classifier import IntentClassifier
from semantic_knowledge.llm.semantic_extractor import SemanticExtractor
from semantic_knowledge.storage.dot_codec import DotCodecError
from semantic_knowledge.storage.graph_repository import GraphRepository, GraphRevisionConflictError

type ProcessingMode = Literal["ask", "ingest", "update", "process", "automatic"]


@dataclass(frozen=True, slots=True)
class ProcessingRequest:
    """Текст, источник и необязательные параметры прикладного запроса."""

    mode: ProcessingMode
    text: str
    source_ref: str = "message"
    limits: SubgraphLimits = field(default_factory=SubgraphLimits)
    explicit_changes: tuple[ExplicitChange, ...] = ()


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    """Результат маршрутизации и граф, который можно передать хранилищу."""

    intent: IntentCategory
    graph: SemanticGraph
    decision: IntentDecision | None = None
    answer: AnswerResult | None = None
    patch_result: PatchApplyResult | None = None
    message: str | None = None
    diagnostics: tuple[str, ...] = ()
    changed: bool = False
    confirmation_required: bool = False
    save_status: Literal["not_needed", "saved", "failed"] | None = None
    save_error_code: Literal["IO_ERROR", "REVISION_CONFLICT"] | None = None


class ApplicationService:
    def __init__(
        self,
        *,
        classifier: IntentClassifier,
        selector: SubgraphSelector,
        answer_generator: AnswerGenerator,
        extractor: SemanticExtractor,
        planner: PatchPlanner,
        applier: PatchApplier,
        repository: GraphRepository | None = None,
    ) -> None:
        self._classifier = classifier
        self._selector = selector
        self._answer_generator = answer_generator
        self._extractor = extractor
        self._planner = planner
        self._applier = applier
        self._repository = repository if repository is not None else GraphRepository()

    def process_file(
        self,
        request: ProcessingRequest,
        path: Path,
        *,
        confirm: Callable[[PatchApplyResult], bool] | None = None,
    ) -> ProcessingResult:
        """Обрабатывает запрос над актуальным DOT и сохраняет подтверждённые изменения."""
        before, before_bytes = self._repository.load_snapshot(path)
        result = self.process(request, before, confirm=confirm)
        if not result.changed:
            return replace(result, save_status="not_needed")

        try:
            self._repository.save(path, result.graph, expected_bytes=before_bytes)
        except (OSError, GraphValidationError, DotCodecError, GraphRevisionConflictError) as error:
            message = f"Не удалось сохранить граф {path}: {error}"
            return replace(
                result,
                graph=before,
                patch_result=None,
                message=message,
                diagnostics=(*result.diagnostics, message),
                changed=False,
                save_status="failed",
                save_error_code=(
                    "REVISION_CONFLICT"
                    if isinstance(error, GraphRevisionConflictError)
                    else "IO_ERROR"
                ),
            )
        return replace(result, save_status="saved")

    def process(
        self,
        request: ProcessingRequest,
        graph: SemanticGraph,
        *,
        confirm: Callable[[PatchApplyResult], bool] | None = None,
    ) -> ProcessingResult:
        """Маршрутизирует запрос и передаёт изменённый граф после подтверждения."""
        if request.mode in ("ask", "ingest", "update") and not request.text.strip():
            raise ValueError("INVALID_INPUT: требуется непустой текст")

        resolved = resolve_intent(request.text, mode=request.mode, classifier=self._classifier)
        decision = resolved if isinstance(resolved, IntentDecision) else None
        intent = resolved.category if isinstance(resolved, IntentDecision) else resolved
        if request.explicit_changes and intent is not IntentCategory.UPDATE:
            raise ValueError("INVALID_INPUT: явные правки допустимы только при обновлении")

        if intent is IntentCategory.CLARIFICATION_REQUIRED:
            assert decision is not None
            return ProcessingResult(
                intent, graph, decision, message=decision.clarification_question
            )
        if intent is IntentCategory.UNKNOWN:
            return ProcessingResult(
                intent,
                graph,
                decision,
                message="Запрос не распознан. Выберите ask, update или ingest.",
            )

        scope = (
            graph
            if intent is IntentCategory.INGEST
            else self._selector.select(
                graph, SubgraphQuery(request.text, intent, limits=request.limits)
            )
        )
        if intent is IntentCategory.QUESTION:
            answer = self._answer_generator.generate(request.text, scope)
            return ProcessingResult(intent, graph, decision, answer=answer)

        extraction = self._extractor.extract(request.text, source_ref=request.source_ref)
        try:
            patch = self._planner.plan(
                graph, scope, extraction, explicit_changes=request.explicit_changes
            )
        except PatchPlanningError as error:
            if error.code == "NO_CHANGES":
                return ProcessingResult(
                    intent,
                    graph,
                    decision,
                    message="Без изменений.",
                    diagnostics=extraction.warnings,
                )
            if error.code == "AMBIGUOUS_ENTITY":
                return ProcessingResult(
                    intent,
                    graph,
                    decision,
                    message=str(error),
                    diagnostics=(*extraction.warnings, str(error)),
                )
            raise

        preview = self._applier.apply(graph, patch)
        if not preview.changed:
            return ProcessingResult(
                intent,
                graph,
                decision,
                patch_result=preview,
                message="Без изменений.",
                diagnostics=extraction.warnings,
            )

        accepted = confirm is not None and confirm(preview)
        return ProcessingResult(
            intent,
            preview.graph if accepted else graph,
            decision,
            patch_result=preview,
            message="Отменено." if confirm is not None and not accepted else None,
            diagnostics=extraction.warnings,
            changed=accepted,
            confirmation_required=confirm is None,
        )
