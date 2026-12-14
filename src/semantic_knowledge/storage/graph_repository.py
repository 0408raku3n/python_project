"""Файловое хранение семантической модели."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from semantic_knowledge.domain.models import SemanticGraph
from semantic_knowledge.graph.validator import GraphValidationError, GraphValidator
from semantic_knowledge.storage.dot_codec import DotCodec, DotCodecError


class GraphContentError(ValueError):
    """Файл содержит некорректную семантическую модель."""


class GraphRepository:
    """Читает и атомарно записывает графы в файлы DOT."""

    def __init__(self) -> None:
        self._codec = DotCodec()
        self._validator = GraphValidator()

    def create(self, path: Path) -> SemanticGraph:
        """Создаёт пустой граф или возбуждает FileExistsError."""
        graph = SemanticGraph()
        self._write(path, graph, create=True)
        return graph

    def load(self, path: Path) -> SemanticGraph:
        """Читает и проверяет граф. Ошибки файловой системы передаются вызывающему коду."""
        try:
            graph = self._codec.parse(path.read_bytes().decode("utf-8"))
            self._validator.validate_or_raise(graph)
        except (UnicodeDecodeError, DotCodecError, GraphValidationError) as error:
            raise GraphContentError(f"{path}: {error}") from error
        return graph

    def save(self, path: Path, graph: SemanticGraph) -> None:
        """Проверяет граф и атомарно сохраняет его с переданной ревизией."""
        self._write(path, graph, create=False)

    def _write(self, path: Path, graph: SemanticGraph, *, create: bool) -> None:
        self._validator.validate_or_raise(graph)
        data = self._codec.serialize(graph).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path: Path | None = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
            if create:
                os.link(temporary_path, path)
            else:
                os.replace(temporary_path, path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
