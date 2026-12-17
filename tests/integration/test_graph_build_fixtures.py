"""Проверка согласованности входных текстов, ответов LLM и эталонных графов."""

from pathlib import Path

import pytest

from semantic_knowledge.llm import (
    FakeLLMGateway,
    GenerationParams,
    LLMResponse,
    PromptRegistry,
    SemanticExtractor,
)
from semantic_knowledge.storage.graph_repository import GraphRepository

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "graph_build"


@pytest.mark.parametrize(("case", "revision"), [("team", 1), ("no_facts", 0)])
def test_graph_build_fixture(case: str, revision: int) -> None:
    folder = FIXTURES / case
    source_path = folder / "input.txt"
    text = source_path.read_text(encoding="utf-8")
    source_ref = source_path.relative_to(FIXTURES).as_posix()
    response = (folder / "extraction.json").read_text(encoding="utf-8")
    gateway = FakeLLMGateway()
    gateway.enqueue("knowledge.extract", LLMResponse(response, "fake", finish_reason="stop"))
    extractor = SemanticExtractor(
        gateway, PromptRegistry(), GenerationParams(model="fake", max_output_tokens=4096)
    )

    result = extractor.extract(text, source_ref=source_ref)
    gateway.assert_all_consumed()
    graph = GraphRepository().load(folder / "expected.dot")

    assert graph.revision == revision
    assert {node.id: (node.name, node.type, node.aliases) for node in graph.nodes} == {
        entity.local_id: (entity.name, entity.type, entity.aliases) for entity in result.entities
    }
    assert {
        edge.id: (
            edge.source_node_id,
            edge.target_node_id,
            edge.relation,
            edge.evidence,
            edge.source_ref,
            edge.confidence,
        )
        for edge in graph.edges
    } == {
        relation.local_id: (
            relation.source_local_id,
            relation.target_local_id,
            relation.relation,
            relation.evidence,
            relation.source_ref,
            relation.confidence,
        )
        for relation in result.relations
    }
    assert all(entity.mention in text for entity in result.entities)
    assert all(relation.evidence in text for relation in result.relations)
