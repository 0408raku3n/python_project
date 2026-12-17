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
from semantic_knowledge.domain.models import AnswerStatus, SemanticEdge, SemanticNode
from semantic_knowledge.graph.patch_applier import PatchApplier
from semantic_knowledge.graph.patch_planner import PatchPlanner
from semantic_knowledge.graph.subgraph_selector import SubgraphSelector
from semantic_knowledge.graph.validator import GraphValidationError
from semantic_knowledge.llm import (
    AnswerGenerator,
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


def _fail(code: str, message: str, exit_code: int, path: Path, obj: str | None = None) -> NoReturn:
    context = f"файл={path}" + (f", id={obj}" if obj is not None else "")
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
    except GraphContentError as error:
        cause = error.__cause__
        if isinstance(cause, GraphValidationError) and cause.diagnostics:
            diagnosis = cause.diagnostics[0]
            _fail(diagnosis.code.value, diagnosis.message, 5, path, diagnosis.object_id)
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


@app.command()
def ask(ctx: typer.Context, text: str) -> None:
    """Ответить на вопрос по сохранённой модели."""
    path: Path = ctx.obj
    if not text.strip():
        _fail("INVALID_INPUT", "Требуется непустой вопрос", 2, path)
    with _report_errors(path):
        graph = GraphRepository().load(path)
        result = _build_service().process(ProcessingRequest("ask", text), graph)
        answer = result.answer
        assert answer is not None
        if answer.status is AnswerStatus.INSUFFICIENT_CONTEXT:
            typer.echo("Недостаточно данных в модели.")
            return
        typer.echo(answer.answer)
        if answer.used_node_ids:
            typer.echo("Узлы: " + ", ".join(answer.used_node_ids))
        if answer.used_edge_ids:
            typer.echo("Связи: " + ", ".join(answer.used_edge_ids))
