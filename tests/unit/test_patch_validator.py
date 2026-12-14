import json
from pathlib import Path

import pytest

from semantic_knowledge.domain.patches import (
    AddEdge,
    AddNode,
    DeleteEdge,
    DeleteNode,
    GraphPatch,
    UpdateEdge,
    UpdateNode,
)
from semantic_knowledge.graph.patch_validator import PatchValidationError, PatchValidator
from semantic_knowledge.storage.dot_codec import DotCodec

OPERATIONS = {
    cls.op: cls for cls in (AddEdge, AddNode, DeleteEdge, DeleteNode, UpdateEdge, UpdateNode)
}


@pytest.mark.parametrize("path", sorted(Path("examples/patches").glob("*.json")))
def test_patch_examples(path: Path) -> None:
    source = Path("examples/dot/valid.dot").read_text(encoding="utf-8")
    graph = DotCodec().parse(source)
    data = json.loads(path.read_text(encoding="utf-8"))
    operations = []
    for fields in data["operations"]:
        cls = OPERATIONS[fields.pop("op")]
        operations.append(cls(**fields))
    patch = GraphPatch(data["base_revision"], tuple(operations))
    if path.name == "invalid-missing-node.json":
        with pytest.raises(PatchValidationError, match="MISSING_NODE"):
            PatchValidator().validate_or_raise(patch, graph)
    else:
        preview = PatchValidator().validate_or_raise(patch, graph)
        assert preview != graph
        assert preview.revision == graph.revision
    assert graph == DotCodec().parse(source)


def test_delete_node_requires_removing_its_edge_first() -> None:
    graph = DotCodec().parse(Path("examples/dot/valid.dot").read_text(encoding="utf-8"))
    first, second = DeleteNode("person_1"), DeleteEdge("edge_1")
    validator = PatchValidator()
    diagnostic, = validator.validate(GraphPatch(0, (first, second)), graph)
    assert (diagnostic.code, diagnostic.operation_index) == ("NODE_HAS_EDGES", 0)
    assert not validator.validate_or_raise(GraphPatch(0, (second, first)), graph).has_node("person_1")


def test_conflict_does_not_change_original() -> None:
    graph = DotCodec().parse(Path("examples/dot/valid.dot").read_text(encoding="utf-8"))
    update = UpdateEdge("edge_1", {"label": "leads"})
    patch = GraphPatch(0, (update, DeleteEdge("edge_1")))
    diagnostic, = PatchValidator().validate(patch, graph)
    assert (diagnostic.code, diagnostic.operation_index) == ("DUPLICATE_OPERATION", 1)
    assert graph.edge("edge_1").relation == "works_in"
