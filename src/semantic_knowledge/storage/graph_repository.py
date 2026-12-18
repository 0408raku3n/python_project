"""Файловое хранение семантической модели."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from semantic_knowledge.domain.models import SemanticGraph
from semantic_knowledge.graph.validator import GraphValidationError, GraphValidator
from semantic_knowledge.storage.dot_codec import DotCodec, DotCodecError


class GraphContentError(ValueError):
    """Файл содержит некорректную семантическую модель."""


class GraphRevisionConflictError(RuntimeError):
    """Файл изменился после чтения исходной версии."""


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
        graph, _ = self.load_snapshot(path)
        return graph

    def load_snapshot(self, path: Path) -> tuple[SemanticGraph, bytes]:
        """Читает проверенный граф и исходные байты из одного снимка."""
        data = path.read_bytes()
        try:
            graph = self._codec.parse(data.decode("utf-8"))
            self._validator.validate_or_raise(graph)
        except (UnicodeDecodeError, DotCodecError, GraphValidationError) as error:
            raise GraphContentError(f"{path}: {error}") from error
        return graph, data

    def save(
        self, path: Path, graph: SemanticGraph, *, expected_bytes: bytes | None = None
    ) -> None:
        """Атомарно сохранить граф с best-effort проверкой исходного снимка.

        ``expected_bytes`` обнаруживает изменение, уже существующее при
        контрольном чтении перед заменой. Это не межпроцессный compare-and-swap:
        вызывающий код обязан соблюдать модель одного писателя.
        """
        self._write(path, graph, create=False, expected_bytes=expected_bytes)

    def _write(
        self,
        path: Path,
        graph: SemanticGraph,
        *,
        create: bool,
        expected_bytes: bytes | None = None,
    ) -> None:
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
                if expected_bytes is not None:
                    try:
                        # Оптимистичная проверка снимка, а не блокировка/CAS.
                        actual_bytes = path.read_bytes()
                    except FileNotFoundError as error:
                        raise GraphRevisionConflictError("Файл модели был удалён.") from error
                    if actual_bytes != expected_bytes:
                        raise GraphRevisionConflictError("Модель изменилась после чтения.")
                os.replace(temporary_path, path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
