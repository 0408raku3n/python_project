"""Согласованность демонстрационных текста и эталонной модели."""

from __future__ import annotations

from pathlib import Path

from semantic_knowledge.graph.validator import GraphValidator
from semantic_knowledge.storage.graph_repository import GraphRepository

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "examples" / "demo"


def test_demo_model_is_valid_and_grounded_in_demo_text() -> None:
    model = GraphRepository().load(DEMO / "model.dot")
    text = (DEMO / "input.txt").read_text(encoding="utf-8")

    assert GraphValidator().validate(model) == []
    assert model.revision == 0
    assert len(model.nodes) == 8
    assert len(model.edges) == 7
    assert model.node("person_anna_smirnova").aliases == ("Аня",)
    for edge in model.edges:
        assert edge.evidence is not None
        assert edge.evidence in text
        assert edge.source_ref == "examples/demo/input.txt"


def test_demo_new_document_contains_material_for_ingest() -> None:
    text = (DEMO / "new-document.txt").read_text(encoding="utf-8")

    assert "лабораторию «Спектр»" in text
    assert "Анна Смирнова" in text
    assert text.strip()
