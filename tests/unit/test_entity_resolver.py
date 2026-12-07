"""Модульные тесты EntityResolver."""

from __future__ import annotations

import pytest

from semantic_knowledge.domain.models import (
    ExtractedEntity,
    ExtractionResult,
    NodeType,
    SemanticGraph,
    SemanticNode,
    ValueKind,
)
from semantic_knowledge.graph.entity_resolver import (
    EntityMatch,
    EntityResolution,
    EntityResolutionError,
    EntityResolver,
    ResolutionStatus,
    normalize_entity_name,
)


def make_node(
    node_id: str,
    name: str,
    node_type: NodeType = NodeType.PERSON,
    *,
    aliases: tuple[str, ...] = (),
) -> SemanticNode:
    return SemanticNode(id=node_id, name=name, type=node_type, aliases=aliases)


def make_entity(
    local_id: str = "e1",
    name: str = "Анна Смирнова",
    node_type: NodeType = NodeType.PERSON,
    mention: str | None = None,
    *,
    aliases: tuple[str, ...] = (),
) -> ExtractedEntity:
    return ExtractedEntity(
        local_id=local_id,
        name=name,
        type=node_type,
        mention=mention if mention is not None else name,
        aliases=aliases,
    )


def make_extraction(*entities: ExtractedEntity) -> ExtractionResult:
    return ExtractionResult(entities=entities)


def test_normalize_entity_name_handles_case_unicode_and_spaces() -> None:
    assert normalize_entity_name("  ЁЛКА\t  И\u00a0ПАЛКА ") == "ёлка и палка"
    assert normalize_entity_name("ﬁ") == "fi"


def test_existing_entity_is_matched_by_normalized_name_and_type() -> None:
    graph = SemanticGraph(nodes=(make_node("person_1", "Анна Смирнова"),))
    extraction = make_extraction(make_entity(name="  анна   смирнова "))

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.matches == (
        EntityMatch(
            local_id="e1",
            status=ResolutionStatus.EXISTING,
            node_id="person_1",
        ),
    )
    assert resolution.existing == resolution.matches
    assert resolution.new == ()
    assert resolution.ambiguities == ()
    assert not resolution.has_ambiguities
    assert resolution.resolved_ids == {"e1": "person_1"}


def test_existing_entity_is_matched_by_alias() -> None:
    graph = SemanticGraph(
        nodes=(make_node("person_1", "Анна Смирнова", aliases=("Аня",)),)
    )
    extraction = make_extraction(make_entity(name="Аня"))

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.matches[0].status is ResolutionStatus.EXISTING
    assert resolution.matches[0].node_id == "person_1"


def test_extracted_alias_can_match_existing_primary_name() -> None:
    graph = SemanticGraph(nodes=(make_node("person_1", "Анна"),))
    extraction = make_extraction(
        make_entity(name="Анна Смирнова", aliases=("Анна",))
    )

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.resolved_ids == {"e1": "person_1"}


def test_alias_matching_multiple_nodes_is_ambiguous() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна", aliases=("Аня",)),
            make_node("person_2", "Борис", aliases=("Аня",)),
        )
    )
    extraction = make_extraction(make_entity(name="Аня"))

    resolution = EntityResolver().resolve(graph, extraction)

    match = resolution.matches[0]
    assert match.status is ResolutionStatus.AMBIGUOUS
    assert match.candidates == ("person_1", "person_2")
    assert resolution.resolved_ids == {}


def test_name_and_alias_pointing_to_different_nodes_are_ambiguous() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна"),
            make_node("person_2", "Мария", aliases=("Смирнова",)),
        )
    )
    extraction = make_extraction(
        make_entity(name="Анна", aliases=("Смирнова",))
    )

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.matches[0].status is ResolutionStatus.AMBIGUOUS
    assert resolution.matches[0].candidates == ("person_1", "person_2")


def test_alias_is_not_used_across_entity_types() -> None:
    graph = SemanticGraph(
        nodes=(make_node("organization_1", "Север", NodeType.ORGANIZATION, aliases=("Аня",)),)
    )
    extraction = make_extraction(make_entity(name="Аня", node_type=NodeType.PERSON))

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.matches[0].status is ResolutionStatus.NEW
    assert resolution.matches[0].node_id == "person_1"


def test_duplicate_extracted_entities_with_same_aliases_share_new_id() -> None:
    extraction = make_extraction(
        make_entity("e1", "Анна", aliases=("Аня",)),
        make_entity("e2", "  АННА ", aliases=("аня",)),
    )

    resolution = EntityResolver().resolve(SemanticGraph(), extraction)

    assert resolution.resolved_ids == {
        "e1": "person_1",
        "e2": "person_1",
    }


def test_different_type_is_not_matched_by_name_only() -> None:
    graph = SemanticGraph(nodes=(make_node("person_1", "Анна"),))
    extraction = make_extraction(make_entity(name="Анна", node_type=NodeType.ORGANIZATION))

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.matches[0].status is ResolutionStatus.NEW
    assert resolution.matches[0].node_id == "organization_1"


def test_same_name_of_different_types_matches_correct_nodes() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна"),
            make_node("organization_1", "Анна", NodeType.ORGANIZATION),
        )
    )
    extraction = make_extraction(
        make_entity("e1", "Анна", NodeType.PERSON),
        make_entity("e2", "Анна", NodeType.ORGANIZATION),
    )

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.resolved_ids == {
        "e1": "person_1",
        "e2": "organization_1",
    }


def test_no_match_assigns_a_new_id_with_type_prefix() -> None:
    extraction = make_extraction(make_entity(name="Иван Петров"))

    resolution = EntityResolver().resolve(SemanticGraph(), extraction)

    match = resolution.matches[0]
    assert match.status is ResolutionStatus.NEW
    assert match.node_id == "person_1"
    assert resolution.new == (match,)
    assert resolution.resolved_ids == {"e1": "person_1"}


def test_new_ids_use_next_sequence_after_existing_ids() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна"),
            make_node("person_2", "Борис"),
            make_node("organization_1", "Север", NodeType.ORGANIZATION),
        )
    )
    extraction = make_extraction(
        make_entity("e1", "Иван", NodeType.PERSON),
        make_entity("e2", "Восток", NodeType.ORGANIZATION),
    )

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.resolved_ids == {
        "e1": "person_3",
        "e2": "organization_2",
    }


def test_new_ids_are_unique_within_one_extraction() -> None:
    extraction = make_extraction(
        make_entity("e1", "Анна"),
        make_entity("e2", "Иван"),
        make_entity("e3", "Север", NodeType.ORGANIZATION),
    )

    resolution = EntityResolver().resolve(SemanticGraph(), extraction)

    assert resolution.resolved_ids == {
        "e1": "person_1",
        "e2": "person_2",
        "e3": "organization_1",
    }


def test_multiple_existing_candidates_are_reported_as_ambiguous() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна"),
            make_node("person_2", "  АННА "),
        )
    )
    extraction = make_extraction(make_entity(name=" анна "))

    resolution = EntityResolver().resolve(graph, extraction)

    match = resolution.matches[0]
    assert match.status is ResolutionStatus.AMBIGUOUS
    assert match.node_id is None
    assert match.candidates == ("person_1", "person_2")
    assert resolution.resolved_ids == {}
    assert resolution.ambiguities == (match,)
    assert resolution.has_ambiguities
    assert len(graph.nodes) == 2


def test_duplicate_extracted_entities_receive_one_new_id() -> None:
    extraction = make_extraction(
        make_entity("e1", "Анна"),
        make_entity("e2", "  АННА "),
    )

    resolution = EntityResolver().resolve(SemanticGraph(), extraction)

    assert [match.status for match in resolution.matches] == [
        ResolutionStatus.NEW,
        ResolutionStatus.NEW,
    ]
    assert resolution.resolved_ids == {
        "e1": "person_1",
        "e2": "person_1",
    }


def test_duplicate_extracted_entities_share_existing_match() -> None:
    graph = SemanticGraph(nodes=(make_node("person_1", "Анна"),))
    extraction = make_extraction(
        make_entity("e1", "Анна"),
        make_entity("e2", "анна"),
    )

    resolution = EntityResolver().resolve(graph, extraction)

    assert resolution.resolved_ids == {
        "e1": "person_1",
        "e2": "person_1",
    }


def test_duplicate_extracted_entities_share_ambiguity() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна"),
            make_node("person_2", "Анна"),
        )
    )
    extraction = make_extraction(
        make_entity("e1", "Анна"),
        make_entity("e2", "Анна"),
    )

    resolution = EntityResolver().resolve(graph, extraction)

    assert len(resolution.ambiguities) == 2
    assert all(match.candidates == ("person_1", "person_2") for match in resolution.ambiguities)
    assert resolution.resolved_ids == {}


def test_empty_extraction_returns_empty_resolution() -> None:
    resolution = EntityResolver().resolve(SemanticGraph(), ExtractionResult())

    assert resolution == EntityResolution()
    assert resolution.matches == ()
    assert resolution.resolved_ids == {}
    assert resolution.existing == ()
    assert resolution.new == ()
    assert resolution.ambiguities == ()
    assert not resolution.has_ambiguities


def test_value_entity_gets_value_id_prefix() -> None:
    entity = ExtractedEntity(
        local_id="v1",
        name="2018 год",
        type=NodeType.VALUE,
        mention="в 2018 году",
        value_kind=ValueKind.YEAR,
        value="2018",
    )

    resolution = EntityResolver().resolve(
        SemanticGraph(),
        ExtractionResult(entities=(entity,)),
    )

    assert resolution.resolved_ids == {"v1": "value_1"}


def test_match_accessor_and_unknown_local_id() -> None:
    extraction = make_extraction(make_entity("e1", "Анна"))
    resolution = EntityResolver().resolve(SemanticGraph(), extraction)

    assert resolution.match("e1") is resolution.matches[0]
    with pytest.raises(KeyError):
        resolution.match("missing")


def test_resolved_ids_is_read_only() -> None:
    extraction = make_extraction(make_entity("e1", "Анна"))
    resolution = EntityResolver().resolve(SemanticGraph(), extraction)

    with pytest.raises(TypeError):
        resolution.resolved_ids["e1"] = "person_2"  # type: ignore[index]


def test_resolve_entities_accepts_an_iterable() -> None:
    entities = (make_entity(f"e{index}", "Анна") for index in range(2))

    resolution = EntityResolver().resolve_entities(SemanticGraph(), entities)

    assert resolution.resolved_ids == {
        "e0": "person_1",
        "e1": "person_1",
    }


def test_invalid_extracted_entity_is_reported() -> None:
    entity = make_entity()
    extraction = make_extraction(entity)
    object.__setattr__(entity, "name", "")

    with pytest.raises(EntityResolutionError) as error:
        EntityResolver().resolve(SemanticGraph(), extraction)

    assert error.value.code == "INVALID_ENTITY"
    assert "INVALID_ENTITY" in str(error.value)


def test_duplicate_local_ids_are_reported() -> None:
    entities = (
        make_entity("duplicate", "Анна"),
        make_entity("duplicate", "Иван"),
    )

    with pytest.raises(EntityResolutionError) as error:
        EntityResolver().resolve_entities(SemanticGraph(), entities)

    assert error.value.code == "INVALID_ENTITY"
    assert "local_id" in str(error.value)


def test_invalid_input_types_are_reported() -> None:
    resolver = EntityResolver()

    with pytest.raises(EntityResolutionError):
        resolver.resolve(object(), ExtractionResult())  # type: ignore[arg-type]

    with pytest.raises(EntityResolutionError):
        resolver.resolve(SemanticGraph(), object())  # type: ignore[arg-type]


def test_entity_match_rejects_inconsistent_status() -> None:
    with pytest.raises(ValueError):
        EntityMatch("e1", ResolutionStatus.EXISTING)

    with pytest.raises(ValueError):
        EntityMatch(
            "e1",
            ResolutionStatus.AMBIGUOUS,
            candidates=("person_1",),
        )
