"""Архитектурные проверки направлений зависимостей и циклов импортов."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = ROOT / "src" / "semantic_knowledge"


def _module_name(path: Path) -> str:
    relative = path.relative_to(PACKAGE_ROOT.parent).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _internal_imports(path: Path, module: str, known: set[str]) -> tuple[set[str], set[str]]:
    """Вернуть внутренние зависимости модуля и все импортированные top-level имена."""

    tree = ast.parse(path.read_text(encoding="utf-8"))
    is_package = path.name == "__init__.py"
    package = module if is_package else module.rsplit(".", 1)[0]
    internal: set[str] = set()
    top_level: set[str] = set()

    def resolve(target: str) -> str | None:
        candidate = target
        while candidate:
            if candidate in known:
                return candidate
            if "." not in candidate:
                return None
            candidate = candidate.rsplit(".", 1)[0]
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("semantic_knowledge"):
                    resolved = resolve(alias.name)
                    if resolved is not None:
                        internal.add(resolved)
                else:
                    top_level.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base_parts = package.split(".")
                keep = len(base_parts) - (node.level - 1)
                base = ".".join(base_parts[:keep])
                target = ".".join(part for part in (base, node.module or "") if part)
            else:
                target = node.module or ""
                if not target:
                    continue
                if not target.startswith("semantic_knowledge"):
                    top_level.add(target.split(".", 1)[0])
            if target.startswith("semantic_knowledge"):
                resolved = resolve(target)
                if resolved is not None:
                    internal.add(resolved)
    return internal, top_level


def _dependency_graph() -> dict[str, set[str]]:
    modules = {_module_name(path): path for path in PACKAGE_ROOT.rglob("*.py")}
    known = set(modules)
    edges: dict[str, set[str]] = {}
    for module, path in modules.items():
        internal, _ = _internal_imports(path, module, known)
        edges[module] = {target for target in internal if target != module}
    return edges


def test_domain_layer_does_not_depend_on_llm_or_infrastructure() -> None:
    modules = {_module_name(path): path for path in PACKAGE_ROOT.rglob("*.py")}
    known = set(modules)
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    for module, path in modules.items():
        if not module.startswith("semantic_knowledge.domain"):
            continue
        internal, top_level = _internal_imports(path, module, known)
        assert all(target.startswith("semantic_knowledge.domain") for target in internal), (
            f"{module} импортирует внешний внутренний слой: {internal}"
        )
        assert all(name in stdlib for name in top_level), (
            f"доменный модуль {module} зависит от внешнего пакета: {top_level}"
        )


def test_internal_imports_have_no_cycles() -> None:
    edges = _dependency_graph()
    state: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[list[str]] = []

    def visit(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for neighbor in sorted(edges[node]):
            if state.get(neighbor, 0) == 0:
                visit(neighbor)
            elif state.get(neighbor) == 1:
                start = stack.index(neighbor)
                cycles.append([*stack[start:], neighbor])
        stack.pop()
        state[node] = 2

    for module in sorted(edges):
        if state.get(module, 0) == 0:
            visit(module)

    assert cycles == [], f"Обнаружены циклические импорты: {cycles}"
