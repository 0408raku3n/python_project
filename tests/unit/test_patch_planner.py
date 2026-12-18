import pytest

from semantic_knowledge.domain.models import (
    ExtractedEntity,
    ExtractedRelation,
    ExtractionResult,
    IntentCategory,
    NodeType,
    SemanticEdge,
    SemanticGraph,
    SemanticNode,
)
from semantic_knowledge.domain.patches import AddEdge, AddNode, DeleteEdge, UpdateEdge, UpdateNode
from semantic_knowledge.graph.patch_planner import PatchPlanner, PatchPlanningError
from semantic_knowledge.graph.patch_validator import PatchValidationError, PatchValidator
from semantic_knowledge.graph.subgraph_selector import (
    SubgraphQuery,
    SubgraphSelector,
)

ANNA = SemanticNode(id="a", name="Анна", type=NodeType.PERSON)
TEAM = SemanticNode(id="b", name="Отдел", type=NodeType.ORGANIZATION)
EDGE = SemanticEdge(id="edge_1", source_node_id="a", target_node_id="b", relation="works_in")
GRAPH = SemanticGraph(revision=4, nodes=(ANNA, TEAM), edges=(EDGE,))
EXTRACTION = ExtractionResult(
    entities=(
        ExtractedEntity("person", "Анна", NodeType.PERSON, "Анна"),
        ExtractedEntity("team", "Отдел", NodeType.ORGANIZATION, "Отдел"),
    ),
    relations=(ExtractedRelation("fact", "person", "team", "works_in", "Анна работает в отделе"),),
    source_ref="doc_1",
)


def test_add_new_entities_and_relation() -> None:
    graph = SemanticGraph()
    patch = PatchPlanner().plan(graph, graph, EXTRACTION)
    assert tuple(type(op) for op in patch.operations) == (AddNode, AddNode, AddEdge)
    preview = PatchValidator().validate_or_raise(patch, graph)
    assert preview.edges[0].source_ref == "doc_1"
    assert preview.edges[0].evidence == EXTRACTION.relations[0].evidence
    assert graph == SemanticGraph()


def test_known_fact_outside_subgraph_is_not_duplicated() -> None:
    with pytest.raises(PatchPlanningError, match="NO_CHANGES"):
        PatchPlanner().plan(GRAPH, SemanticGraph(revision=4), EXTRACTION)


def test_add_edge_between_existing_nodes_without_removing_other_fact() -> None:
    extraction = ExtractionResult(
        entities=EXTRACTION.entities,
        relations=(
            ExtractedRelation("fact", "person", "team", "leads", "руководит"),
            ExtractedRelation("copy", "person", "team", "leads", "руководит"),
        ),
    )
    patch = PatchPlanner().plan(GRAPH, GRAPH, extraction)
    assert patch.base_revision == 4
    assert patch.operations == (AddEdge("edge_2", "a", "b", "leads", evidence="руководит"),)
    assert PatchValidator().validate_or_raise(patch, GRAPH).edges[0] == EDGE
    assert GRAPH.edges == (EDGE,)


def test_explicit_update_attributes_and_relation() -> None:
    changes = (
        UpdateNode("a", {"description": "Руководитель"}),
        UpdateEdge("edge_1", {"label": "leads"}),
    )
    patch = PatchPlanner().plan(GRAPH, GRAPH, EXTRACTION, explicit_changes=changes)
    assert patch.operations == changes
    preview = PatchValidator().validate_or_raise(patch, GRAPH)
    assert preview.node("a").description == "Руководитель"
    assert preview.edge("edge_1").relation == "leads"
    assert GRAPH.node("a") == ANNA
    assert GRAPH.edge("edge_1") == EDGE


def test_explicit_delete_does_not_readd_extracted_fact() -> None:
    patch = PatchPlanner().plan(GRAPH, GRAPH, EXTRACTION, explicit_changes=(DeleteEdge("edge_1"),))
    assert patch.operations == (DeleteEdge("edge_1"),)


def test_ambiguity_blocks_explicit_deletion() -> None:
    other = SemanticNode(id="c", name="Анна", type=NodeType.PERSON)
    graph = SemanticGraph(revision=4, nodes=(*GRAPH.nodes, other), edges=GRAPH.edges)
    with pytest.raises(PatchPlanningError, match="AMBIGUOUS_ENTITY"):
        PatchPlanner().plan(graph, GRAPH, EXTRACTION, explicit_changes=(DeleteEdge("edge_1"),))
    assert graph.edges == GRAPH.edges


def test_invalid_patch_is_rejected_without_changes() -> None:
    changes = (UpdateEdge("edge_1", {"label": "leads"}), DeleteEdge("edge_1"))
    with pytest.raises(PatchValidationError, match="DUPLICATE_OPERATION"):
        PatchPlanner().plan(GRAPH, GRAPH, EXTRACTION, explicit_changes=changes)
    assert GRAPH.edges == (EDGE,)


def test_explicit_change_outside_subgraph_is_rejected() -> None:
    selection = SemanticGraph(revision=4, nodes=(ANNA,))
    with pytest.raises(PatchPlanningError, match="вне релевантного подграфа"):
        PatchPlanner().plan(GRAPH, selection, EXTRACTION, explicit_changes=(DeleteEdge("edge_1"),))


def test_explicit_id_disambiguates_duplicate_name_selection() -> None:
    graph = SemanticGraph(
        revision=4,
        nodes=(
            SemanticNode("person_a", "Анна", NodeType.PERSON),
            SemanticNode("person_b", "Анна", NodeType.PERSON),
        ),
    )
    selection = SubgraphSelector().select(
        graph, SubgraphQuery("Анна", IntentCategory.UPDATE)
    )
    change = UpdateNode("person_b", {"label": "Анна Орлова"})

    assert selection.ambiguous
    patch = PatchPlanner().plan(
        graph,
        selection,
        ExtractionResult(),
        explicit_changes=(change,),
    )
    updated = PatchValidator().validate_or_raise(patch, graph)

    assert patch.operations == (change,)
    assert updated.node("person_a").name == "Анна"
    assert updated.node("person_b").name == "Анна Орлова"


def test_explicit_edge_id_disambiguates_duplicate_endpoint_names() -> None:
    graph = SemanticGraph(
        revision=4,
        nodes=(
            SemanticNode("person_a", "Анна", NodeType.PERSON),
            SemanticNode("person_b", "Анна", NodeType.PERSON),
            SemanticNode("team", "Отдел", NodeType.ORGANIZATION),
        ),
        edges=(
            SemanticEdge("edge_a", "person_a", "team", "works_in"),
            SemanticEdge("edge_b", "person_b", "team", "works_in"),
        ),
    )
    selection = SubgraphSelector().select(
        graph, SubgraphQuery("Анна", IntentCategory.UPDATE)
    )
    change = UpdateEdge("edge_b", {"label": "leads"})

    assert selection.ambiguous
    patch = PatchPlanner().plan(
        graph,
        selection,
        ExtractionResult(),
        explicit_changes=(change,),
    )
    updated = PatchValidator().validate_or_raise(patch, graph)

    assert patch.operations == (change,)
    assert updated.edge("edge_a").relation == "works_in"
    assert updated.edge("edge_b").relation == "leads"


def test_explicit_id_for_missing_object_reports_patch_diagnostic() -> None:
    graph = SemanticGraph(
        revision=4,
        nodes=(SemanticNode("person_a", "Анна", NodeType.PERSON),),
    )
    selection = SubgraphSelector().select(
        graph, SubgraphQuery("Анна", IntentCategory.UPDATE)
    )

    with pytest.raises(PatchValidationError, match="MISSING_OBJECT"):
        PatchPlanner().plan(
            graph,
            selection,
            ExtractionResult(),
            explicit_changes=(UpdateNode("missing", {"label": "Анна Орлова"}),),
        )
