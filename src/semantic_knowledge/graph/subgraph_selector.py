"""Детерминированный выбор релевантного подграфа.

``SubgraphSelector`` не использует LLM и не изменяет исходный граф. Он
находит начальные узлы по названиям, алиасам, типам и ключевым словам
запроса, затем обходит окрестность в ширину с ограничениями по глубине и
бюджету.

Результат содержит отдельный ``SemanticGraph`` для чтения, совпадения,
признак неоднозначности и усечения, а также компактный JSON-контекст для
передачи в LLM.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from semantic_knowledge.domain.models import (
    IntentCategory,
    NodeType,
    SemanticEdge,
    SemanticGraph,
    SemanticNode,
)
from semantic_knowledge.domain.normalization import normalize_text
from semantic_knowledge.graph.validator import GraphValidator

_QUERY_TOKEN = re.compile(
    r'"[^"]*"|«[^»]*»|“[^”]*”|„[^“]*“|\'[^\']*\'|\w+',
    re.UNICODE,
)
_WORD = re.compile(r"\w+", re.UNICODE)
_QUOTE_CHARS = frozenset("\"'«»“”„“")

_STOP_WORDS = frozenset(
    {
        "а",
        "без",
        "более",
        "бы",
        "был",
        "была",
        "были",
        "было",
        "быть",
        "в",
        "вам",
        "вас",
        "весь",
        "во",
        "вот",
        "все",
        "всего",
        "вы",
        "где",
        "да",
        "даже",
        "для",
        "до",
        "его",
        "ее",
        "если",
        "есть",
        "еще",
        "же",
        "за",
        "здесь",
        "и",
        "из",
        "или",
        "им",
        "их",
        "к",
        "как",
        "какая",
        "какие",
        "какой",
        "когда",
        "кто",
        "ли",
        "мне",
        "может",
        "мы",
        "на",
        "над",
        "надо",
        "наш",
        "не",
        "него",
        "нее",
        "нет",
        "ни",
        "но",
        "ну",
        "о",
        "об",
        "однако",
        "он",
        "она",
        "они",
        "оно",
        "от",
        "по",
        "при",
        "с",
        "со",
        "так",
        "также",
        "такой",
        "там",
        "те",
        "тем",
        "то",
        "того",
        "тоже",
        "той",
        "только",
        "том",
        "ты",
        "у",
        "уже",
        "хотя",
        "чего",
        "чей",
        "чем",
        "что",
        "чтобы",
        "чье",
        "эта",
        "эти",
        "это",
        "я",
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "she",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
    }
)

_DEFAULT_MAX_TERMS = 32
_MAX_SCORE = 120


class SelectionOutcome(StrEnum):
    """Итог поиска начальных узлов."""

    MATCHED = "MATCHED"
    NO_MATCH = "NO_MATCH"
    EMPTY_GRAPH = "EMPTY_GRAPH"


class SubgraphSelectionError(ValueError):
    """Ошибка параметров выбора подграфа с кодом ``INVALID_LIMIT``."""

    code = "INVALID_LIMIT"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.code}: {message}")


def _require_int_range(field: str, value: object, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SubgraphSelectionError(f"{field} должен быть целым числом: {value!r}")
    if not minimum <= value <= maximum:
        raise SubgraphSelectionError(
            f"{field} должен быть в диапазоне {minimum}..{maximum}: {value!r}"
        )


@dataclass(frozen=True, slots=True)
class SubgraphLimits:
    """Бюджет и глубина поиска подграфа."""

    max_nodes: int = 64
    max_edges: int = 128
    depth: int = 2
    max_seeds: int = 5
    min_score: int = 20

    def __post_init__(self) -> None:
        _require_int_range("max_nodes", self.max_nodes, 1, 500)
        _require_int_range("max_edges", self.max_edges, 0, 2000)
        _require_int_range("depth", self.depth, 0, 5)
        _require_int_range("max_seeds", self.max_seeds, 1, 50)
        _require_int_range("min_score", self.min_score, 0, 200)
        if self.max_seeds > self.max_nodes:
            raise SubgraphSelectionError("max_seeds не может быть больше max_nodes")


@dataclass(frozen=True, slots=True)
class NodeMatch:
    """Совпадение узла с запросом."""

    node_id: str
    score: int
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id:
            raise ValueError("node_id должен быть непустой строкой")
        if isinstance(self.score, bool) or not isinstance(self.score, int):
            raise TypeError(f"score должен быть целым числом: {self.score!r}")
        if self.score < 0:
            raise ValueError("score не может быть отрицательным")

        reasons = tuple(self.reasons)
        if any(not isinstance(reason, str) or not reason for reason in reasons):
            raise ValueError("reasons должен содержать непустые строки")
        object.__setattr__(self, "reasons", reasons)


@dataclass(frozen=True, slots=True)
class SubgraphQuery:
    """Параметры поиска релевантного подграфа."""

    text: str
    intent: IntentCategory
    entity_types: frozenset[NodeType] = frozenset()
    keywords: tuple[str, ...] = ()
    limits: SubgraphLimits = SubgraphLimits()

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError(f"text должен быть строкой: {self.text!r}")
        if not isinstance(self.intent, IntentCategory):
            raise TypeError(f"intent должен быть IntentCategory: {self.intent!r}")
        if not isinstance(self.limits, SubgraphLimits):
            raise TypeError(f"limits должен быть SubgraphLimits: {self.limits!r}")

        if isinstance(self.entity_types, (str, bytes)):
            raise TypeError("entity_types должен быть коллекцией NodeType")
        try:
            raw_types = tuple(self.entity_types)
        except TypeError as error:
            raise TypeError("entity_types должен быть коллекцией NodeType") from error
        node_types: set[NodeType] = set()
        for item in raw_types:
            if isinstance(item, NodeType):
                node_types.add(item)
            elif isinstance(item, str):
                try:
                    node_types.add(NodeType(item))
                except ValueError as error:
                    raise ValueError(f"неизвестный тип узла: {item!r}") from error
            else:
                raise TypeError(f"entity_types может содержать только NodeType: {item!r}")
        object.__setattr__(self, "entity_types", frozenset(node_types))

        if isinstance(self.keywords, (str, bytes)):
            raise TypeError("keywords должен быть коллекцией строк")
        try:
            keywords = tuple(self.keywords)
        except TypeError as error:
            raise TypeError("keywords должен быть коллекцией строк") from error
        if any(not isinstance(keyword, str) or not keyword.strip() for keyword in keywords):
            raise ValueError("keywords должен содержать непустые строки")
        object.__setattr__(self, "keywords", keywords)


@dataclass(frozen=True, slots=True)
class SubgraphSelection:
    """Результат выбора релевантного подграфа."""

    graph: SemanticGraph
    matches: tuple[NodeMatch, ...] = ()
    outcome: SelectionOutcome = SelectionOutcome.NO_MATCH
    ambiguous: bool = False
    candidates: tuple[NodeMatch, ...] = ()
    truncated: bool = False
    terms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.graph, SemanticGraph):
            raise TypeError(f"graph должен быть SemanticGraph: {self.graph!r}")
        if not isinstance(self.outcome, SelectionOutcome):
            raise TypeError(f"outcome должен быть SelectionOutcome: {self.outcome!r}")
        if not isinstance(self.ambiguous, bool):
            raise TypeError("ambiguous должен быть bool")
        if not isinstance(self.truncated, bool):
            raise TypeError("truncated должен быть bool")

        matches = _as_match_tuple(self.matches, "matches")
        candidates = _as_match_tuple(self.candidates, "candidates")
        terms = _as_string_tuple(self.terms, "terms")
        object.__setattr__(self, "matches", matches)
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "terms", terms)

    @property
    def context(self) -> dict[str, object]:
        """Компактный JSON-контекст выбранного подграфа для LLM."""

        return self.to_llm_context()

    def to_llm_context(self) -> dict[str, object]:
        """Сериализовать только выбранный подграф без служебных совпадений."""

        return {
            "schema_version": self.graph.schema_version,
            "revision": self.graph.revision,
            "nodes": [_node_context(node) for node in self.graph.nodes],
            "edges": [_edge_context(edge) for edge in self.graph.edges],
        }


class SubgraphSelector:
    """Ищет начальные узлы и обходит их окрестность без изменения графа."""

    def select(self, graph: SemanticGraph, query: SubgraphQuery) -> SubgraphSelection:
        """Выбрать релевантный подграф по запросу и лимитам."""

        if not isinstance(graph, SemanticGraph):
            raise TypeError(f"graph должен быть SemanticGraph: {graph!r}")
        if not isinstance(query, SubgraphQuery):
            raise TypeError(f"query должен быть SubgraphQuery: {query!r}")

        empty_graph = _empty_graph_like(graph)
        if not graph.nodes:
            return SubgraphSelection(
                graph=empty_graph,
                outcome=SelectionOutcome.EMPTY_GRAPH,
            )

        terms = normalize_query_terms(query.text)
        keyword_terms = normalize_keywords(query.keywords)
        selection_terms = _merge_terms(terms, keyword_terms)
        scored: list[NodeMatch] = []

        for node in graph.nodes:
            if query.entity_types and node.type not in query.entity_types:
                continue
            score, reasons = _score_node(node, terms, keyword_terms)
            if score >= query.limits.min_score:
                scored.append(NodeMatch(node_id=node.id, score=score, reasons=reasons))

        scored.sort(key=lambda match: (-match.score, match.node_id))
        if not scored:
            return SubgraphSelection(
                graph=empty_graph,
                outcome=SelectionOutcome.NO_MATCH,
                terms=selection_terms,
            )

        seeds = tuple(scored[: query.limits.max_seeds])
        ambiguous, candidates = _detect_ambiguity(scored, seeds)
        selected_nodes: dict[str, SemanticNode] = {
            match.node_id: graph.node(match.node_id) for match in seeds
        }
        selected_edges: dict[str, SemanticEdge] = {}
        queue = deque((match.node_id, 0) for match in seeds)
        if query.limits.depth == 0:
            # При depth=0 результат состоит только из начальных узлов, без связей.
            queue.clear()
        truncated = False

        while queue:
            node_id, distance = queue.popleft()
            incidents = sorted(
                graph.incident_edges(node_id),
                key=lambda edge: (
                    _other_node(edge, node_id) in selected_nodes,
                    _other_node(edge, node_id),
                    edge.id,
                ),
            )
            for edge in incidents:
                if edge.id in selected_edges:
                    continue
                neighbour = _other_node(edge, node_id)
                if neighbour in selected_nodes:
                    if len(selected_edges) < query.limits.max_edges:
                        selected_edges[edge.id] = edge
                    else:
                        truncated = True
                    continue

                if distance >= query.limits.depth:
                    continue
                if len(selected_nodes) >= query.limits.max_nodes:
                    truncated = True
                    continue
                if len(selected_edges) >= query.limits.max_edges:
                    truncated = True
                    continue

                selected_nodes[neighbour] = graph.node(neighbour)
                selected_edges[edge.id] = edge
                queue.append((neighbour, distance + 1))

        subgraph = SemanticGraph(
            schema_version=graph.schema_version,
            revision=graph.revision,
            nodes=tuple(selected_nodes.values()),
            edges=tuple(selected_edges.values()),
        )
        GraphValidator().validate_or_raise(subgraph)

        return SubgraphSelection(
            graph=subgraph,
            matches=seeds,
            outcome=SelectionOutcome.MATCHED,
            ambiguous=ambiguous,
            candidates=candidates,
            truncated=truncated,
            terms=selection_terms,
        )


def normalize_query_terms(text: str) -> tuple[str, ...]:
    """Выделить уникальные поисковые термины, сохранив порядок запроса."""

    normalized = normalize_text(text)
    terms: list[str] = []
    seen: set[str] = set()

    for token in _QUERY_TOKEN.findall(normalized):
        if not token:
            continue
        if token[0] in _QUOTE_CHARS and token[-1] in _QUOTE_CHARS and len(token) >= 2:
            term = token[1:-1].strip()
            if len(term) < 2 or term in _STOP_WORDS:
                continue
        else:
            term = token
            if len(term) < 2 or term in _STOP_WORDS:
                continue
        if term in seen:
            continue
        terms.append(term)
        seen.add(term)
        if len(terms) >= _DEFAULT_MAX_TERMS:
            break

    return tuple(terms)


def normalize_keywords(keywords: Iterable[str]) -> tuple[str, ...]:
    """Нормализовать дополнительные ключевые слова запроса."""

    if isinstance(keywords, (str, bytes)):
        raise TypeError("keywords должен быть коллекцией строк")
    normalized: list[str] = []
    seen: set[str] = set()
    for keyword in keywords:
        if not isinstance(keyword, str):
            raise TypeError(f"ключевое слово должно быть строкой: {keyword!r}")
        term = normalize_text(keyword)
        if len(term) < 2 or term in _STOP_WORDS or term in seen:
            continue
        normalized.append(term)
        seen.add(term)
        if len(normalized) >= _DEFAULT_MAX_TERMS:
            break
    return tuple(normalized)


def _merge_terms(
    terms: tuple[str, ...],
    keywords: tuple[str, ...],
) -> tuple[str, ...]:
    merged: list[str] = []
    seen: set[str] = set()
    for term in (*terms, *keywords):
        if term in seen:
            continue
        seen.add(term)
        merged.append(term)
    return tuple(merged)


def _score_feature(feature: str, term: str, prefix: str) -> tuple[int, str | None]:
    feature_tokens = tuple(_WORD.findall(feature))
    if feature == term:
        return 100, f"{prefix}:exact:{term}"
    if " " in term and term in feature:
        return 60, f"{prefix}:phrase:{term}"
    if term in feature_tokens:
        return 40, f"{prefix}:token:{term}"
    if term in feature:
        return 60, f"{prefix}:substring:{term}"
    if len(term) >= 4 and any(
        token.startswith(term) or term.startswith(token) for token in feature_tokens
    ):
        return 20, f"{prefix}:prefix:{term}"
    return 0, None


def _score_node(
    node: SemanticNode,
    terms: tuple[str, ...],
    keywords: tuple[str, ...],
) -> tuple[int, tuple[str, ...]]:
    features = (
        ("label", normalize_text(node.name)),
        *(("alias", normalize_text(alias)) for alias in node.aliases),
    )
    score = 0
    reasons: list[str] = []

    for term in terms:
        best_score = 0
        best_reason: str | None = None
        for prefix, feature in features:
            candidate_score, reason = _score_feature(feature, term, prefix)
            if candidate_score > best_score:
                best_score = candidate_score
                best_reason = reason
        if best_reason is not None:
            score += best_score
            reasons.append(best_reason)

    keyword_score = 0
    for keyword in keywords:
        if any(keyword in feature for _prefix, feature in features):
            keyword_score += 20
            reasons.append(f"keyword:{keyword}")
    score += min(keyword_score, 40)
    return min(score, _MAX_SCORE), tuple(reasons)


def _detect_ambiguity(
    scored: list[NodeMatch],
    seeds: tuple[NodeMatch, ...],
) -> tuple[bool, tuple[NodeMatch, ...]]:
    if len(scored) < 2:
        return False, ()

    best = scored[0].score
    second = scored[1].score
    ambiguous = best == second or second * 10 >= best * 9

    candidates: list[NodeMatch] = []
    if ambiguous:
        threshold = math.ceil(best * 0.9)
        candidates.extend(match for match in scored if match.score >= threshold)
    candidates.extend(scored[len(seeds) :])

    unique: list[NodeMatch] = []
    seen: set[str] = set()
    for match in candidates:
        if match.node_id in seen:
            continue
        seen.add(match.node_id)
        unique.append(match)
    return ambiguous, tuple(unique)


def _empty_graph_like(graph: SemanticGraph) -> SemanticGraph:
    return SemanticGraph(
        schema_version=graph.schema_version,
        revision=graph.revision,
    )


def _other_node(edge: SemanticEdge, node_id: str) -> str:
    return edge.target_node_id if edge.source_node_id == node_id else edge.source_node_id


def _node_context(node: SemanticNode) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": node.id,
        "name": node.name,
        "type": node.type.value,
    }
    if node.aliases:
        payload["aliases"] = list(node.aliases)
    if node.description:
        payload["description"] = node.description
    if node.value_kind is not None:
        payload["value_kind"] = node.value_kind.value
    if node.value is not None:
        payload["value"] = node.value
    return payload


def _edge_context(edge: SemanticEdge) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": edge.id,
        "source_node_id": edge.source_node_id,
        "target_node_id": edge.target_node_id,
        "relation": edge.relation,
    }
    if edge.evidence:
        payload["evidence"] = edge.evidence
    if edge.source_ref:
        payload["source_ref"] = edge.source_ref
    if edge.confidence is not None:
        payload["confidence"] = edge.confidence
    return payload


def _as_match_tuple(value: object, field: str) -> tuple[NodeMatch, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{field} должен быть коллекцией NodeMatch")
    try:
        items = tuple(value)
    except TypeError as error:
        raise TypeError(f"{field} должен быть коллекцией NodeMatch") from error
    for item in items:
        if not isinstance(item, NodeMatch):
            raise TypeError(f"{field} может содержать только NodeMatch: {item!r}")
    return items


def _as_string_tuple(value: object, field: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{field} должен быть коллекцией строк")
    try:
        items = tuple(value)
    except TypeError as error:
        raise TypeError(f"{field} должен быть коллекцией строк") from error
    if any(not isinstance(item, str) or not item for item in items):
        raise ValueError(f"{field} должен содержать непустые строки")
    return items
