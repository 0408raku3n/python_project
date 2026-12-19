"""Проверки чтения и записи графа DOT."""

import warnings
from pathlib import Path

import pytest

from semantic_knowledge.domain.models import (
    NodeType,
    SemanticEdge,
    SemanticGraph,
    SemanticNode,
    ValueKind,
)
from semantic_knowledge.storage.dot_codec import DotCodec, DotCodecError


def test_examples_round_trip() -> None:
    codec = DotCodec()
    for filename in (
        "examples/dot/valid.dot",
        "examples/dot/aliases.dot",
        "examples/example-model.dot",
        "examples/demo/model.dot",
    ):
        graph = codec.parse(Path(filename).read_text(encoding="utf-8"))
        assert codec.parse(codec.serialize(graph)) == graph


def test_pydot_legacy_pyparsing_warning_is_filtered_locally() -> None:
    text = Path("examples/dot/valid.dot").read_text(encoding="utf-8")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        DotCodec().parse(text)

    assert not any("setParseAction" in str(warning.message) for warning in caught)


def test_unicode_escapes_and_order() -> None:
    codec = DotCodec()
    graph = SemanticGraph(
        nodes=(
            SemanticNode(id="z", name='Кириллица "ёлка"\nстрока', type=NodeType.PERSON),
            SemanticNode(id="a", name="Путь C:\\docs", type=NodeType.CONCEPT),
        )
    )
    text = codec.serialize(graph)
    result = codec.parse(text)
    assert result.nodes == tuple(sorted(graph.nodes, key=lambda n: n.id))
    assert codec.serialize(result) == text


@pytest.mark.parametrize(
    "filename", ["missing-node.dot", "duplicate-edge-id.dot", "unsupported-subgraph.dot"]
)
def test_invalid_examples(filename: str) -> None:
    with pytest.raises(DotCodecError):
        DotCodec().parse(Path("examples/dot", filename).read_text(encoding="utf-8"))


def test_duplicate_attribute_rejected() -> None:
    text = 'digraph "semantic_graph" { graph [revision="0", revision="1", schema_version="1"]; }'
    with pytest.raises(DotCodecError, match="повтор"):
        DotCodec().parse(text)


def test_implicit_node_rejected() -> None:
    text = Path("examples/dot/missing-node.dot").read_text(encoding="utf-8")
    with pytest.raises(DotCodecError, match="MISSING_NODE"):
        DotCodec().parse(text)


def test_confidence_round_trip_small_and_negative_zero() -> None:
    codec = DotCodec()
    node = SemanticNode(id="a", name="A", type=NodeType.CONCEPT)
    for confidence in (1e-7, -0.0):
        edge = SemanticEdge(
            id="e",
            source_node_id="a",
            target_node_id="a",
            relation="related",
            confidence=confidence,
        )
        graph = SemanticGraph(nodes=(node,), edges=(edge,))
        assert codec.parse(codec.serialize(graph)) == graph


def test_all_metadata_round_trip() -> None:
    codec = DotCodec()
    node = SemanticNode(
        id="a",
        name="Год",
        type=NodeType.VALUE,
        description="Строка\nдве",
        value_kind=ValueKind.YEAR,
        value="2024",
    )
    edge = SemanticEdge(
        id="e",
        source_node_id="a",
        target_node_id="a",
        relation="related_to",
        evidence='Цитата "текст"',
        source_ref="doc_1",
        confidence=0.73,
    )
    graph = SemanticGraph(revision=3, nodes=(node,), edges=(edge,))
    assert codec.parse(codec.serialize(graph)) == graph


def test_aliases_round_trip_with_unicode_quotes_and_backslashes() -> None:
    codec = DotCodec()
    node = SemanticNode(
        id="a",
        name="Анна",
        type=NodeType.PERSON,
        aliases=('Аня "младшая"', "C:\\docs\\anna", "строка\nперенос", "ﬁ"),
    )
    graph = SemanticGraph(nodes=(node,))

    text = codec.serialize(graph)

    assert 'aliases="[\\"Аня ' in text
    assert ", " not in text.split("aliases=", maxsplit=1)[1].split("]", maxsplit=1)[0]
    assert codec.parse(text) == graph
    assert codec.serialize(codec.parse(text)) == text


def test_dot_without_aliases_returns_empty_tuple() -> None:
    graph = DotCodec().parse(
        Path("examples/dot/valid.dot").read_text(encoding="utf-8")
    )

    assert all(node.aliases == () for node in graph.nodes)


def _dot_with_alias_json(raw_json: str) -> str:
    encoded = raw_json.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return (
        'digraph "semantic_graph" { '
        'graph [revision="0", schema_version="1"]; '
        f'"a" [label="A", type="concept", aliases="{encoded}"]; '
        "}"
    )


@pytest.mark.parametrize(
    "raw_json",
    ["not json", "{}", "[1]", '["A","A"]', '["A"]', '[""]', '[" "]'],
)
def test_invalid_alias_attribute_is_rejected(raw_json: str) -> None:
    with pytest.raises(DotCodecError, match="INVALID_ATTRIBUTE"):
        DotCodec().parse(_dot_with_alias_json(raw_json))


def test_pydot_exception_is_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_text: str) -> None:
        raise RuntimeError("ошибка парсера")

    monkeypatch.setattr("semantic_knowledge.storage.dot_codec.pydot.graph_from_dot_data", fail)
    text = 'digraph "semantic_graph" { graph [revision="0", schema_version="1"]; }'
    with pytest.raises(DotCodecError, match="INVALID_DOT") as exc:
        DotCodec().parse(text)
    assert isinstance(exc.value.__cause__, RuntimeError)
