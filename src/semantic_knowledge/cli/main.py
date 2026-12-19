"""Командный интерфейс работы с локальной моделью."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from semantic_knowledge.application.service import ApplicationService, ProcessingRequest
from semantic_knowledge.domain.models import AnswerResult, AnswerStatus, SemanticEdge, SemanticNode
from semantic_knowledge.domain.patches import UpdateEdge, UpdateNode
from semantic_knowledge.graph.patch_applier import PatchApplier, PatchApplyResult
from semantic_knowledge.graph.patch_planner import PatchPlanner, PatchPlanningError
from semantic_knowledge.graph.patch_validator import PatchValidationError
from semantic_knowledge.graph.subgraph_selector import SubgraphSelector
from semantic_knowledge.graph.validator import GraphValidationError
from semantic_knowledge.llm import (
    AnswerGenerator,
    ChangeExplainer,
    IntentClassifier,
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMSettings,
    LLMUnavailableError,
    PromptRegistry,
    SemanticExtractor,
    create_llm_gateway,
)
from semantic_knowledge.storage.dot_codec import DotCodecError
from semantic_knowledge.storage.graph_repository import GraphContentError, GraphRepository

app = typer.Typer(add_completion=False)


def show_version(value: bool) -> None:
    if value:
        typer.echo(version("semantic-knowledge"))
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    model: Annotated[Path, typer.Option("--model", help="Путь к файлу модели DOT.")] = Path(
        "model.dot"
    ),
    version_flag: bool | None = typer.Option(
        None, "--version", callback=show_version, is_eager=True, help="Показать версию."
    ),
) -> None:
    """Работа с семантической моделью."""
    ctx.obj = model


def _fail(
    code: str,
    message: str,
    exit_code: int,
    path: Path,
    obj: str | None = None,
    operation: int | None = None,
) -> NoReturn:
    context = f"файл={path}"
    if operation is not None:
        context += f", операция={operation}"
    if obj is not None:
        context += f", id={obj}"
    typer.echo(f"[{code}] {message} ({context})", err=True)
    raise typer.Exit(exit_code)


@contextmanager
def _report_errors(path: Path) -> Iterator[None]:
    try:
        yield
    except FileNotFoundError:
        _fail("FILE_NOT_FOUND", "Модель не найдена", 4, path)
    except FileExistsError:
        _fail("FILE_EXISTS", "Модель уже существует", 4, path)
    except OSError as error:
        _fail("IO_ERROR", str(error), 4, path)
    except LLMError as error:
        _fail(error.code, str(error), 3, path)
    except PatchPlanningError as error:
        _fail(error.code, str(error).partition(": ")[2], 3, path)
    except PatchValidationError as error:
        diagnosis = error.diagnostic
        _fail(
            diagnosis.code,
            diagnosis.message,
            5,
            path,
            diagnosis.object_id,
            diagnosis.operation_index,
        )
    except GraphContentError as error:
        cause = error.__cause__
        if isinstance(cause, GraphValidationError) and cause.diagnostics:
            graph_diagnosis = cause.diagnostics[0]
            _fail(
                graph_diagnosis.code.value,
                graph_diagnosis.message,
                5,
                path,
                graph_diagnosis.object_id,
            )
        if isinstance(cause, DotCodecError):
            code, separator, message = str(cause).partition(": ")
            if separator:
                _fail(code, message, 5, path)
        _fail("INVALID_DOT", str(cause or error), 5, path)


class _UnavailableTestGateway:
    """Сообщает об отсутствии сценария при запуске CLI без тестовой очереди."""

    def generate(self, request: LLMRequest) -> LLMResponse:
        raise LLMUnavailableError("Для команды с LLM настройте LLM_PROVIDER и LLM_MODEL.")


def _build_service() -> ApplicationService:
    settings = LLMSettings.from_env()
    gateway = (
        _UnavailableTestGateway() if settings.provider == "fake" else create_llm_gateway(settings)
    )
    registry = PromptRegistry()
    params = settings.generation_params()
    return ApplicationService(
        classifier=IntentClassifier(gateway, registry, params),
        selector=SubgraphSelector(),
        answer_generator=AnswerGenerator(gateway, registry, params),
        change_explainer=ChangeExplainer(gateway, registry, params),
        extractor=SemanticExtractor(gateway, registry, params),
        planner=PatchPlanner(),
        applier=PatchApplier(),
    )


@app.command()
def init(ctx: typer.Context) -> None:
    """Создать пустую модель."""
    path: Path = ctx.obj
    with _report_errors(path):
        graph = GraphRepository().create(path)
        typer.echo(f"Создано: {path}, ревизия {graph.revision}")


@app.command()
def show(ctx: typer.Context) -> None:
    """Показать ревизию, узлы и связи модели."""
    path: Path = ctx.obj
    with _report_errors(path):
        graph = GraphRepository().load(path)
        typer.echo(f"Ревизия: {graph.revision}")
        groups: tuple[tuple[str, tuple[SemanticNode | SemanticEdge, ...]], ...] = (
            ("Узлы", graph.nodes),
            ("Связи", graph.edges),
        )
        for title, objects in groups:
            typer.echo(f"{title}:")
            for item in sorted(objects, key=lambda value: value.id):
                typer.echo(json.dumps(asdict(item), ensure_ascii=False))


@app.command()
def validate(ctx: typer.Context) -> None:
    """Проверить синтаксис DOT и целостность модели."""
    path: Path = ctx.obj
    with _report_errors(path):
        graph = GraphRepository().load(path)
        typer.echo(f"Модель корректна: {path}, ревизия {graph.revision}")


def _print_answer(answer: AnswerResult) -> None:
    if answer.status is AnswerStatus.INSUFFICIENT_CONTEXT:
        typer.echo("Недостаточно данных в модели.")
        return
    typer.echo(answer.answer)
    if answer.used_node_ids:
        typer.echo("Узлы: " + ", ".join(answer.used_node_ids))
    if answer.used_edge_ids:
        typer.echo("Связи: " + ", ".join(answer.used_edge_ids))


def _confirm(preview: PatchApplyResult) -> bool:
    for change in preview.changes:
        before = asdict(change.before) if change.before is not None else None
        after = asdict(change.after) if change.after is not None else None
        typer.echo(
            f"{change.operation.op} {change.operation.id} "
            f"{json.dumps(before, ensure_ascii=False)} -> {json.dumps(after, ensure_ascii=False)}",
            err=True,
        )
    typer.echo("Применить изменения? [да/Нет]", err=True)
    return typer.get_text_stream("stdin").readline().strip().casefold() == "да"


def _process(path: Path, request: ProcessingRequest) -> None:
    if request.mode != "process" and not request.text.strip():
        _fail("INVALID_INPUT", "Требуется непустой текст", 2, path)
    with _report_errors(path):
        result = _build_service().process_file(request, path, confirm=_confirm)
        if request.mode == "process":
            typer.echo(f"Намерение: {result.intent.value}")
        if result.save_status == "failed":
            _fail(
                result.save_error_code or "IO_ERROR",
                result.message or "Не удалось сохранить модель",
                4,
                path,
            )
        for diagnostic in result.diagnostics:
            typer.echo(diagnostic, err=True)
        if result.save_status == "saved" and result.patch_result is not None:
            typer.echo(
                f"Сохранено: {path}, ревизия {result.patch_result.base_revision}"
                f" -> {result.graph.revision}"
            )
            if result.explanation is not None:
                typer.echo(result.explanation.message)
        elif result.answer is not None:
            _print_answer(result.answer)
        elif result.message is not None:
            typer.echo(result.message)


@app.command()
def ask(ctx: typer.Context, text: str) -> None:
    """Ответить на вопрос по сохранённой модели."""
    _process(ctx.obj, ProcessingRequest("ask", text))


@app.command()
def ingest(ctx: typer.Context, file: Path) -> None:
    """Извлечь факты из документа UTF-8 и предложить их для записи."""
    try:
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError:
        _fail("FILE_NOT_FOUND", "Документ не найден", 4, file)
    except OSError as error:
        _fail("IO_ERROR", str(error), 4, file)
    except UnicodeDecodeError:
        _fail("INVALID_INPUT", "Документ должен быть в UTF-8", 2, file)
    if not text.strip():
        _fail("INVALID_INPUT", "Документ пуст", 2, file)
    # Keep a readable provenance label without persisting/transmitting the
    # caller's absolute filesystem path.
    _process(ctx.obj, ProcessingRequest("ingest", text, source_ref=file.name))


@app.command()
def update(
    ctx: typer.Context,
    text: str,
    node_id: Annotated[str | None, typer.Option("--node-id")] = None,
    edge_id: Annotated[str | None, typer.Option("--edge-id")] = None,
    label: Annotated[str | None, typer.Option("--label")] = None,
) -> None:
    """Предложить обновление фактов или явно изменить метку объекта."""
    if (node_id is not None and edge_id is not None) or (
        (label is not None) != (node_id is not None or edge_id is not None)
    ):
        _fail("INVALID_INPUT", "Укажите --label и один из --node-id или --edge-id", 2, ctx.obj)
    changes: tuple[UpdateNode | UpdateEdge, ...] = ()
    if label is not None:
        try:
            if node_id is not None:
                changes = (UpdateNode(node_id, {"label": label}),)
            elif edge_id is not None:
                changes = (UpdateEdge(edge_id, {"label": label}),)
        except (ValueError, TypeError) as error:
            _fail("INVALID_INPUT", str(error), 2, ctx.obj)
    _process(ctx.obj, ProcessingRequest("update", text, explicit_changes=changes))


@app.command()
def process(ctx: typer.Context, text: str) -> None:
    """Определить намерение и обработать сообщение."""
    _process(ctx.obj, ProcessingRequest("process", text))
