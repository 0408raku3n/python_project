"""Координация пользовательских сценариев над загруженным графом."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from semantic_knowledge.application.intent_resolution import (
    DEFAULT_MIN_READ_CONFIDENCE,
    DEFAULT_MIN_WRITE_INTENT_CONFIDENCE,
    IntentRoute,
    IntentSource,
    RoutingStatus,
    resolve_intent_route,
    validate_confidence_threshold,
)
from semantic_knowledge.domain.models import (
    AnswerResult,
    ChangeExplanation,
    ExtractionResult,
    IntentCategory,
    IntentDecision,
    SemanticGraph,
)
from semantic_knowledge.domain.patches import GraphPatch
from semantic_knowledge.graph.patch_applier import PatchApplier, PatchApplyResult
from semantic_knowledge.graph.patch_planner import ExplicitChange, PatchPlanner, PatchPlanningError
from semantic_knowledge.graph.subgraph_selector import (
    SubgraphLimits,
    SubgraphQuery,
    SubgraphSelector,
)
from semantic_knowledge.graph.validator import GraphValidationError
from semantic_knowledge.llm.answer_generator import AnswerGenerator
from semantic_knowledge.llm.change_explainer import ChangeExplainer
from semantic_knowledge.llm.intent_classifier import IntentClassifier
from semantic_knowledge.llm.semantic_extractor import SemanticExtractor
from semantic_knowledge.storage.dot_codec import DotCodecError
from semantic_knowledge.storage.graph_repository import GraphRepository, GraphRevisionConflictError

type ProcessingMode = Literal["ask", "ingest", "update", "process", "automatic"]


@dataclass(frozen=True, slots=True)
class ProcessingRequest:
    """Текст, источник и необязательные параметры прикладного запроса.

    Непустой ``explicit_changes`` задаёт завершённые типизированные операции;
    в таком запросе сервис не вызывает LLM-извлечение дополнительных фактов.
    Для смешанного запроса используйте отдельные операции.
    """

    mode: ProcessingMode
    text: str
    source_ref: str = "message"
    limits: SubgraphLimits = field(default_factory=SubgraphLimits)
    explicit_changes: tuple[ExplicitChange, ...] = ()


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    """Результат маршрутизации; process_file добавляет объяснение после сохранения."""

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
    intent_source: IntentSource = IntentSource.EXPLICIT_COMMAND
    explicit_intent: IntentCategory | None = None
    confidence_threshold: float | None = None
    routing_status: RoutingStatus = RoutingStatus.ROUTED
    explanation: ChangeExplanation | None = None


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
        change_explainer: ChangeExplainer,
        repository: GraphRepository | None = None,
        min_read_confidence: float = DEFAULT_MIN_READ_CONFIDENCE,
        min_write_intent_confidence: float = DEFAULT_MIN_WRITE_INTENT_CONFIDENCE,
    ) -> None:
        self._classifier = classifier
        self._selector = selector
        self._answer_generator = answer_generator
        self._extractor = extractor
        self._planner = planner
        self._applier = applier
        self._change_explainer = change_explainer
        self._repository = repository if repository is not None else GraphRepository()
        self._min_read_confidence = validate_confidence_threshold(
            min_read_confidence, "min_read_confidence"
        )
        self._min_write_intent_confidence = validate_confidence_threshold(
            min_write_intent_confidence, "min_write_intent_confidence"
        )

    @staticmethod
    def _result(
        route: IntentRoute,
        graph: SemanticGraph,
        *,
        answer: AnswerResult | None = None,
        patch_result: PatchApplyResult | None = None,
        message: str | None = None,
        diagnostics: tuple[str, ...] = (),
        changed: bool = False,
        confirmation_required: bool = False,
    ) -> ProcessingResult:
        return ProcessingResult(
            intent=route.intent,
            graph=graph,
            decision=route.decision,
            answer=answer,
            patch_result=patch_result,
            message=route.message if message is None else message,
            diagnostics=diagnostics,
            changed=changed,
            confirmation_required=confirmation_required,
            intent_source=route.source,
            explicit_intent=route.explicit_intent,
            confidence_threshold=route.confidence_threshold,
            routing_status=route.status,
        )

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
        explanation: ChangeExplanation | None = None
        if result.patch_result is not None and result.patch_result.changed:
            patch = GraphPatch(
                base_revision=result.patch_result.base_revision,
                operations=tuple(change.operation for change in result.patch_result.changes),
            )
            explanation = self._change_explainer.explain(before, patch, result.graph)
        return replace(result, save_status="saved", explanation=explanation)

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
        if request.mode != "update" and request.explicit_changes:
            raise ValueError(
                "INVALID_INPUT: явные правки допустимы только при обновлении "
                "(режим update)"
            )

        route = resolve_intent_route(
            request.text,
            mode=request.mode,
            classifier=self._classifier,
            min_read_confidence=self._min_read_confidence,
            min_write_intent_confidence=self._min_write_intent_confidence,
        )
        intent = route.intent

        if intent in (IntentCategory.CLARIFICATION_REQUIRED, IntentCategory.UNKNOWN):
            return self._result(route, graph)

        scope = (
            graph
            if intent is IntentCategory.INGEST
            else self._selector.select(
                graph, SubgraphQuery(request.text, intent, limits=request.limits)
            )
        )
        if intent is IntentCategory.QUESTION:
            answer = self._answer_generator.generate(request.text, scope)
            return self._result(route, graph, answer=answer)

        extraction = (
            ExtractionResult(source_ref=request.source_ref)
            if request.explicit_changes
            else self._extractor.extract(request.text, source_ref=request.source_ref)
        )
        try:
            patch = self._planner.plan(
                graph, scope, extraction, explicit_changes=request.explicit_changes
            )
        except PatchPlanningError as error:
            if error.code == "NO_CHANGES":
                return self._result(
                    route,
                    graph,
                    message="Без изменений.",
                    diagnostics=extraction.warnings,
                )
            if error.code == "AMBIGUOUS_ENTITY":
                return self._result(
                    route,
                    graph,
                    message=str(error),
                    diagnostics=(*extraction.warnings, str(error)),
                )
            raise

        preview = self._applier.apply(graph, patch)
        if not preview.changed:
            return self._result(
                route,
                graph,
                patch_result=preview,
                message="Без изменений.",
                diagnostics=extraction.warnings,
            )

        accepted = confirm is not None and confirm(preview)
        return self._result(
            route,
            preview.graph if accepted else graph,
            patch_result=preview,
            message="Отменено." if confirm is not None and not accepted else None,
            diagnostics=extraction.warnings,
            changed=accepted,
            confirmation_required=confirm is None,
        )
