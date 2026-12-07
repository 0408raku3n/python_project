"""Сквозной сценарий поддержки алиасов без реальной LLM."""

from __future__ import annotations

from semantic_knowledge.domain.models import (
    ExtractedEntity,
    ExtractionResult,
    IntentCategory,
    NodeType,
    SemanticGraph,
)
from semantic_knowledge.domain.patches import AddNode
from semantic_knowledge.graph.entity_resolver import EntityResolver, ResolutionStatus
from semantic_knowledge.graph.subgraph_selector import SubgraphQuery, SubgraphSelector
from semantic_knowledge.graph.validator import GraphValidator
from semantic_knowledge.storage.dot_codec import DotCodec


def test_extraction_alias_to_dot_search_and_repeat_resolution() -> None:
    extraction = ExtractionResult(
        entities=(
            ExtractedEntity(
                local_id="e1",
                name="Анна Смирнова",
                type=NodeType.PERSON,
                mention="Анной Смирновой",
                aliases=("Аня",),
            ),
        )
    )

    resolution = EntityResolver().resolve(SemanticGraph(), extraction)
    created = resolution.new[0]
    assert created.status is ResolutionStatus.NEW
    assert created.node_id == "person_1"

    operation = AddNode(
        id=created.node_id or "",
        label=extraction.entities[0].name,
        type=extraction.entities[0].type,
        aliases=extraction.entities[0].aliases,
    )
    graph = SemanticGraph(nodes=(operation.to_node(),))
    GraphValidator().validate_or_raise(graph)

    codec = DotCodec()
    loaded = codec.parse(codec.serialize(graph))
    assert loaded.node("person_1").aliases == ("Аня",)

    selection = SubgraphSelector().select(
        loaded,
        SubgraphQuery(text="Аня", intent=IntentCategory.QUESTION),
    )
    assert [match.node_id for match in selection.matches] == ["person_1"]

    repeated = ExtractionResult(
        entities=(
            ExtractedEntity(
                local_id="e2",
                name="Аня",
                type=NodeType.PERSON,
                mention="Аня",
            ),
        )
    )
    second_resolution = EntityResolver().resolve(loaded, repeated)
    assert second_resolution.matches[0].status is ResolutionStatus.EXISTING
    assert second_resolution.matches[0].node_id == "person_1"
    assert len(loaded.nodes) == 1
