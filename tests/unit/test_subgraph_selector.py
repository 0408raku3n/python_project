"""Модульные тесты SubgraphSelector."""

from __future__ import annotations

import pytest

from semantic_knowledge.domain.models import (
    IntentCategory,
    NodeType,
    SemanticEdge,
    SemanticGraph,
    SemanticNode,
    ValueKind,
)
from semantic_knowledge.graph.subgraph_selector import (
    SelectionOutcome,
    SubgraphLimits,
    SubgraphQuery,
    SubgraphSelectionError,
    SubgraphSelector,
    normalize_query_terms,
    normalize_text,
)


def make_node(
    node_id: str,
    name: str,
    node_type: NodeType = NodeType.PERSON,
    *,
    description: str | None = None,
    value_kind: ValueKind | None = None,
    value: str | None = None,
    aliases: tuple[str, ...] = (),
) -> SemanticNode:
    return SemanticNode(
        id=node_id,
        name=name,
        type=node_type,
        description=description,
        value_kind=value_kind,
        value=value,
        aliases=aliases,
    )


def make_edge(
    edge_id: str,
    source: str,
    target: str,
    relation: str = "knows",
    *,
    evidence: str | None = None,
    source_ref: str | None = None,
    confidence: float | None = None,
) -> SemanticEdge:
    return SemanticEdge(
        id=edge_id,
        source_node_id=source,
        target_node_id=target,
        relation=relation,
        evidence=evidence,
        source_ref=source_ref,
        confidence=confidence,
    )


def make_query(text: str, **kwargs: object) -> SubgraphQuery:
    return SubgraphQuery(
        text=text,
        intent=IntentCategory.QUESTION,
        **kwargs,  # type: ignore[arg-type]
    )


def test_normalize_text_and_query_terms() -> None:
    assert normalize_text("  ЁЛКА\t  И\u00a0ПАЛКА ") == "ёлка и палка"
    assert normalize_query_terms("Где работает Анна?") == ("работает", "анна")
    assert normalize_query_terms("Анна, Анна, Борис") == ("анна", "борис")
    assert normalize_query_terms('  "Анна   Иванова" ') == ("анна иванова",)


def test_empty_graph_returns_empty_graph_outcome() -> None:
    selection = SubgraphSelector().select(
        SemanticGraph(revision=3),
        make_query("Анна"),
    )

    assert selection.outcome is SelectionOutcome.EMPTY_GRAPH
    assert selection.graph.nodes == ()
    assert selection.graph.edges == ()
    assert selection.graph.revision == 3
    assert selection.matches == ()
    assert selection.terms == ()


def test_no_match_returns_empty_subgraph_and_preserves_revision() -> None:
    graph = SemanticGraph(
        revision=3,
        nodes=(make_node("person_1", "Анна"),),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query("Какая погода в Москве?"),
    )

    assert selection.outcome is SelectionOutcome.NO_MATCH
    assert selection.graph.nodes == ()
    assert selection.graph.edges == ()
    assert selection.graph.revision == 3
    assert selection.matches == ()
    assert selection.terms == ("погода", "москве")
    assert not selection.truncated


def test_query_with_only_stop_words_returns_no_match() -> None:
    graph = SemanticGraph(nodes=(make_node("person_1", "Анна"),))

    selection = SubgraphSelector().select(graph, make_query("Где что?"))

    assert selection.outcome is SelectionOutcome.NO_MATCH
    assert selection.terms == ()


def test_exact_name_match_gets_100_points() -> None:
    graph = SemanticGraph(nodes=(make_node("person_1", "Анна"),))

    selection = SubgraphSelector().select(graph, make_query("Анна"))

    assert selection.outcome is SelectionOutcome.MATCHED
    assert selection.matches[0].node_id == "person_1"
    assert selection.matches[0].score == 100
    assert selection.matches[0].reasons == ("label:exact:анна",)


def test_exact_alias_match_gets_100_points() -> None:
    graph = SemanticGraph(
        nodes=(make_node("person_1", "Анна Смирнова", aliases=("Аня",)),)
    )

    selection = SubgraphSelector().select(graph, make_query("Аня"))

    assert selection.matches[0].node_id == "person_1"
    assert selection.matches[0].score == 100
    assert selection.matches[0].reasons == ("alias:exact:аня",)


@pytest.mark.parametrize(
    ("alias", "query", "score", "reason"),
    [
        ("Анна Ивановна", "Ивановна", 40, "alias:token:ивановна"),
        ("Анна Ивановна", "Иванов", 60, "alias:substring:иванов"),
        ("Аннушка", "Аннушками", 20, "alias:prefix:аннушками"),
    ],
)
def test_alias_scoring_uses_name_features(
    alias: str,
    query: str,
    score: int,
    reason: str,
) -> None:
    graph = SemanticGraph(
        nodes=(make_node("person_1", "Анна Смирнова", aliases=(alias,)),)
    )

    selection = SubgraphSelector().select(graph, make_query(query))

    assert selection.matches[0].score == score
    assert selection.matches[0].reasons == (reason,)


def test_best_feature_for_one_term_is_used_once() -> None:
    graph = SemanticGraph(
        nodes=(make_node("person_1", "Анна", aliases=("Анна Ивановна",)),)
    )

    selection = SubgraphSelector().select(graph, make_query("Анна"))

    assert selection.matches[0].score == 100
    assert selection.matches[0].reasons == ("label:exact:анна",)


def test_alias_keyword_can_create_seed() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node(
                "organization_1",
                "Компания Север",
                NodeType.ORGANIZATION,
                aliases=("Север",),
            ),
        )
    )

    selection = SubgraphSelector().select(
        graph,
        SubgraphQuery(text="", intent=IntentCategory.UPDATE, keywords=("север",)),
    )

    assert selection.matches[0].node_id == "organization_1"
    assert selection.matches[0].score == 20
    assert selection.matches[0].reasons == ("keyword:север",)


def test_alias_shared_by_multiple_nodes_is_ambiguous() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна", aliases=("Аня",)),
            make_node("person_2", "Борис", aliases=("Аня",)),
        )
    )

    selection = SubgraphSelector().select(graph, make_query("Аня"))

    assert selection.ambiguous
    assert [match.node_id for match in selection.matches] == ["person_1", "person_2"]


def test_quoted_phrase_match_gets_100_points() -> None:
    graph = SemanticGraph(nodes=(make_node("person_1", "Анна Смирнова"),))

    selection = SubgraphSelector().select(
        graph,
        make_query('"Анна Смирнова"'),
    )

    assert selection.matches[0].score == 100
    assert selection.matches[0].reasons == ("label:exact:анна смирнова",)


def test_name_token_adds_direct_neighbors_in_bfs_order() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна Смирнова"),
            make_node("organization_1", "Компания Север", NodeType.ORGANIZATION),
        ),
        edges=(
            make_edge(
                "edge_1",
                "person_1",
                "organization_1",
                relation="works_at",
                evidence="Анна работает в компании",
            ),
        ),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query("Где работает Анна?"),
    )

    assert selection.outcome is SelectionOutcome.MATCHED
    assert [match.node_id for match in selection.matches] == ["person_1"]
    assert selection.matches[0].score == 40
    assert [node.id for node in selection.graph.nodes] == ["person_1", "organization_1"]
    assert [edge.id for edge in selection.graph.edges] == ["edge_1"]
    assert selection.terms == ("работает", "анна")
    assert not selection.ambiguous
    assert not selection.truncated


def test_disconnected_component_is_not_included() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна"),
            make_node("b", "Борис"),
            make_node("c", "Север", NodeType.ORGANIZATION),
            make_node("d", "Восток", NodeType.ORGANIZATION),
        ),
        edges=(
            make_edge("e1", "a", "b"),
            make_edge("e2", "c", "d"),
        ),
    )

    selection = SubgraphSelector().select(graph, make_query("Анна"))

    assert {node.id for node in selection.graph.nodes} == {"a", "b"}
    assert {edge.id for edge in selection.graph.edges} == {"e1"}


def test_depth_zero_returns_only_seed_nodes() -> None:
    graph = SemanticGraph(
        nodes=(make_node("a", "Анна"), make_node("b", "Борис")),
        edges=(make_edge("e1", "a", "b"),),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query("Анна", limits=SubgraphLimits(depth=0)),
    )

    assert [node.id for node in selection.graph.nodes] == ["a"]
    assert selection.graph.edges == ()
    assert not selection.truncated


def test_depth_zero_excludes_edges_between_seeds() -> None:
    graph = SemanticGraph(
        nodes=(make_node("a", "Анна"), make_node("b", "Анна")),
        edges=(make_edge("e1", "a", "b"),),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query(
            "Анна",
            limits=SubgraphLimits(depth=0, max_nodes=10, max_edges=10, max_seeds=2),
        ),
    )

    assert {node.id for node in selection.graph.nodes} == {"a", "b"}
    assert selection.graph.edges == ()
    assert not selection.truncated


def test_depth_one_includes_only_direct_neighbors() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна"),
            make_node("b", "Борис"),
            make_node("c", "Виктор"),
        ),
        edges=(
            make_edge("e1", "a", "b"),
            make_edge("e2", "b", "c"),
        ),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query("Анна", limits=SubgraphLimits(depth=1)),
    )

    assert {node.id for node in selection.graph.nodes} == {"a", "b"}
    assert {edge.id for edge in selection.graph.edges} == {"e1"}


def test_cycle_self_loop_and_parallel_edges_are_preserved() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна"),
            make_node("b", "Борис"),
            make_node("c", "Виктор"),
        ),
        edges=(
            make_edge("e1", "a", "b"),
            make_edge("e2", "b", "c"),
            make_edge("e3", "c", "a"),
            make_edge("e4", "a", "a"),
            make_edge("e5", "a", "b"),
        ),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query("Анна", limits=SubgraphLimits(depth=3)),
    )

    assert {node.id for node in selection.graph.nodes} == {"a", "b", "c"}
    assert {edge.id for edge in selection.graph.edges} == {"e1", "e2", "e3", "e4", "e5"}
    assert not selection.truncated


def test_incoming_and_outgoing_edges_are_available_for_updates() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна"),
            make_node("b", "Борис"),
            make_node("c", "Виктор"),
        ),
        edges=(
            make_edge("e1", "a", "b"),
            make_edge("e2", "c", "a"),
        ),
    )

    query = SubgraphQuery(
        text="Анна",
        intent=IntentCategory.UPDATE,
        limits=SubgraphLimits(depth=1),
    )
    selection = SubgraphSelector().select(graph, query)

    assert {node.id for node in selection.graph.nodes} == {"a", "b", "c"}
    assert {edge.id for edge in selection.graph.edges} == {"e1", "e2"}


def test_parallel_edges_are_kept_within_edge_budget() -> None:
    graph = SemanticGraph(
        nodes=(make_node("a", "Анна"), make_node("b", "Борис")),
        edges=(make_edge("e1", "a", "b"), make_edge("e2", "a", "b")),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query("Анна", limits=SubgraphLimits(max_edges=2)),
    )

    assert {edge.id for edge in selection.graph.edges} == {"e1", "e2"}
    assert not selection.truncated


def test_max_nodes_limits_neighbors_and_sets_truncated() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна"),
            make_node("b", "Борис"),
            make_node("c", "Виктор"),
        ),
        edges=(make_edge("e1", "a", "b"), make_edge("e2", "a", "c")),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query(
            "Анна",
            limits=SubgraphLimits(max_nodes=2, max_edges=10, max_seeds=1, depth=1),
        ),
    )

    assert {node.id for node in selection.graph.nodes} == {"a", "b"}
    assert {edge.id for edge in selection.graph.edges} == {"e1"}
    assert selection.truncated


def test_max_edges_limits_result_without_dangling_edges() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна"),
            make_node("b", "Борис"),
            make_node("c", "Виктор"),
        ),
        edges=(make_edge("e1", "a", "b"), make_edge("e2", "a", "c")),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query(
            "Анна",
            limits=SubgraphLimits(max_nodes=10, max_edges=1, max_seeds=1, depth=1),
        ),
    )

    assert {node.id for node in selection.graph.nodes} == {"a", "b"}
    assert {edge.id for edge in selection.graph.edges} == {"e1"}
    assert all(
        edge.source_node_id in {node.id for node in selection.graph.nodes}
        and edge.target_node_id in {node.id for node in selection.graph.nodes}
        for edge in selection.graph.edges
    )
    assert selection.truncated


def test_zero_edge_budget_returns_only_seed_and_marks_truncated() -> None:
    graph = SemanticGraph(
        nodes=(make_node("a", "Анна"), make_node("b", "Борис")),
        edges=(make_edge("e1", "a", "b"),),
    )

    selection = SubgraphSelector().select(
        graph,
        make_query(
            "Анна",
            limits=SubgraphLimits(max_nodes=10, max_edges=0, max_seeds=1, depth=1),
        ),
    )

    assert [node.id for node in selection.graph.nodes] == ["a"]
    assert selection.graph.edges == ()
    assert selection.truncated


def test_equal_names_are_ambiguous_and_candidates_include_both() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна"),
            make_node("person_2", "Анна"),
        )
    )

    selection = SubgraphSelector().select(graph, make_query("Анна"))

    assert selection.ambiguous
    assert [match.node_id for match in selection.matches] == ["person_1", "person_2"]
    assert [match.node_id for match in selection.candidates] == ["person_1", "person_2"]
    assert not selection.truncated


def test_same_token_in_different_names_is_ambiguous() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна Иванова"),
            make_node("person_2", "Анна Петрова"),
        )
    )

    selection = SubgraphSelector().select(graph, make_query("Анна"))

    assert [match.node_id for match in selection.matches] == ["person_1", "person_2"]
    assert [match.score for match in selection.matches] == [40, 40]
    assert selection.ambiguous
    assert [match.node_id for match in selection.candidates] == ["person_1", "person_2"]


def test_candidates_include_nodes_beyond_max_seeds_without_truncation() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна"),
            make_node("b", "Анна"),
            make_node("c", "Анна"),
        )
    )

    selection = SubgraphSelector().select(
        graph,
        make_query("Анна", limits=SubgraphLimits(max_seeds=1)),
    )

    assert [match.node_id for match in selection.matches] == ["a"]
    assert [match.node_id for match in selection.candidates] == ["a", "b", "c"]
    assert selection.ambiguous
    assert not selection.truncated


def test_entity_type_filter_excludes_other_types() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна", NodeType.PERSON),
            make_node("organization_1", "Анна", NodeType.ORGANIZATION),
        )
    )

    selection = SubgraphSelector().select(
        graph,
        make_query("Анна", entity_types=frozenset({NodeType.PERSON})),
    )

    assert [match.node_id for match in selection.matches] == ["person_1"]
    assert [node.id for node in selection.graph.nodes] == ["person_1"]

    no_match = SubgraphSelector().select(
        graph,
        make_query("Анна", entity_types=frozenset({NodeType.EVENT})),
    )
    assert no_match.outcome is SelectionOutcome.NO_MATCH


def test_keywords_can_create_seed_without_query_terms() -> None:
    graph = SemanticGraph(
        nodes=(make_node("organization_1", "Компания Север", NodeType.ORGANIZATION),)
    )

    query = SubgraphQuery(
        text="",
        intent=IntentCategory.UPDATE,
        keywords=("север",),
    )
    selection = SubgraphSelector().select(graph, query)

    assert selection.outcome is SelectionOutcome.MATCHED
    assert [match.node_id for match in selection.matches] == ["organization_1"]
    assert selection.matches[0].score == 20
    assert selection.matches[0].reasons == ("keyword:север",)
    assert selection.terms == ("север",)


def test_selection_does_not_mutate_source_graph() -> None:
    graph = SemanticGraph(
        nodes=(make_node("a", "Анна"), make_node("b", "Борис")),
        edges=(make_edge("e1", "a", "b"),),
    )
    original_nodes = graph.nodes
    original_edges = graph.edges

    SubgraphSelector().select(graph, make_query("Анна"))

    assert graph.nodes == original_nodes
    assert graph.edges == original_edges


def test_context_contains_only_selected_subgraph() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна"),
            make_node("b", "Борис"),
            make_node("c", "Север", NodeType.ORGANIZATION),
            make_node("d", "Восток", NodeType.ORGANIZATION),
        ),
        edges=(
            make_edge("e1", "a", "b"),
            make_edge("e2", "c", "d"),
        ),
    )

    selection = SubgraphSelector().select(graph, make_query("Анна", limits=SubgraphLimits(depth=1)))
    context = selection.to_llm_context()

    assert context["schema_version"] == "1"
    assert context["revision"] == 0
    assert [node["id"] for node in context["nodes"]] == ["a", "b"]
    assert [edge["id"] for edge in context["edges"]] == ["e1"]
    assert selection.context == context


def test_context_includes_only_nonempty_aliases() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна", aliases=("Аня", "Аннушка")),
            make_node("b", "Борис"),
        ),
        edges=(make_edge("e1", "a", "b"),),
    )

    context = SubgraphSelector().select(graph, make_query("Анна")).to_llm_context()
    nodes = {node["id"]: node for node in context["nodes"]}

    assert nodes["a"]["aliases"] == ["Аня", "Аннушка"]
    assert "aliases" not in nodes["b"]


def test_context_omits_empty_optional_fields() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("person_1", "Анна", description="Аналитик"),
            make_node(
                "value_1",
                "2018 год",
                NodeType.VALUE,
                value_kind=ValueKind.YEAR,
                value="2018",
            ),
        ),
        edges=(
            make_edge(
                "edge_1",
                "person_1",
                "value_1",
                relation="born_in",
                evidence="в 2018 году",
                source_ref="doc_1",
                confidence=0.9,
            ),
        ),
    )

    selection = SubgraphSelector().select(graph, make_query("Анна"))
    context = selection.to_llm_context()
    nodes = {node["id"]: node for node in context["nodes"]}
    edges = {edge["id"]: edge for edge in context["edges"]}

    assert nodes["person_1"]["description"] == "Аналитик"
    assert "value_kind" not in nodes["person_1"]
    assert "value" not in nodes["person_1"]
    assert nodes["value_1"]["value_kind"] == "year"
    assert nodes["value_1"]["value"] == "2018"
    assert edges["edge_1"]["relation"] == "born_in"
    assert edges["edge_1"]["evidence"] == "в 2018 году"
    assert edges["edge_1"]["source_ref"] == "doc_1"
    assert edges["edge_1"]["confidence"] == pytest.approx(0.9)


def test_context_omits_empty_string_optional_fields() -> None:
    graph = SemanticGraph(
        nodes=(
            make_node("a", "Анна", description=""),
            make_node("b", "Борис", description=""),
        ),
        edges=(make_edge("e1", "a", "b", evidence="", source_ref=""),),
    )

    context = SubgraphSelector().select(graph, make_query("Анна")).to_llm_context()
    nodes = {node["id"]: node for node in context["nodes"]}
    edges = {edge["id"]: edge for edge in context["edges"]}

    assert "description" not in nodes["a"]
    assert "evidence" not in edges["e1"]
    assert "source_ref" not in edges["e1"]


def test_result_is_deterministic_when_graph_order_changes() -> None:
    nodes = (
        make_node("a", "Анна"),
        make_node("b", "Борис"),
        make_node("c", "Виктор"),
    )
    edges = (
        make_edge("e1", "a", "b"),
        make_edge("e2", "b", "c"),
    )
    first = SubgraphSelector().select(
        SemanticGraph(nodes=nodes, edges=edges),
        make_query("Анна"),
    )
    second = SubgraphSelector().select(
        SemanticGraph(nodes=tuple(reversed(nodes)), edges=tuple(reversed(edges))),
        make_query("Анна"),
    )

    assert [node.id for node in first.graph.nodes] == [node.id for node in second.graph.nodes]
    assert [edge.id for edge in first.graph.edges] == [edge.id for edge in second.graph.edges]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_nodes": 0},
        {"max_nodes": 501},
        {"max_edges": -1},
        {"max_edges": 2001},
        {"depth": -1},
        {"depth": 6},
        {"max_seeds": 0},
        {"max_seeds": 51},
        {"min_score": -1},
        {"min_score": 201},
        {"max_nodes": 1, "max_seeds": 2},
        {"max_nodes": True},
    ],
)
def test_invalid_limits_are_reported(kwargs: dict[str, object]) -> None:
    with pytest.raises(SubgraphSelectionError) as error:
        SubgraphLimits(**kwargs)  # type: ignore[arg-type]

    assert error.value.code == "INVALID_LIMIT"
    assert "INVALID_LIMIT" in str(error.value)


def test_invalid_query_inputs_are_reported() -> None:
    with pytest.raises(ValueError):
        make_query("Анна", entity_types=frozenset({"unknown"}))

    with pytest.raises(ValueError):
        make_query("Анна", keywords=("",))
