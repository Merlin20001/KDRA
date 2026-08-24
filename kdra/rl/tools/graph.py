"""Deterministic read-only adapter over the in-memory KDRA KnowledgeGraph."""

from __future__ import annotations

import hashlib
from collections import defaultdict

from kdra.core.schemas import KnowledgeGraph, KnowledgeGraphEdge, KnowledgeGraphNode
from kdra.rl.schemas import ActionType, EvidenceItem, GraphSearchAction, ToolResult


class GraphSearchTool:
    def __init__(self, graph: KnowledgeGraph) -> None:
        self.graph = graph
        self._nodes: dict[str, KnowledgeGraphNode] = {node.id: node for node in graph.nodes}
        self._adjacency: dict[str, list[KnowledgeGraphEdge]] = defaultdict(list)
        for edge in graph.edges:
            self._adjacency[edge.source.lower()].append(edge)
            if edge.target.lower() != edge.source.lower():
                self._adjacency[edge.target.lower()].append(edge)
        for edges in self._adjacency.values():
            edges.sort(key=self._edge_key)

    def execute(self, action: GraphSearchAction) -> ToolResult:
        entity = action.entity.lower()
        relation = action.relation.upper() if action.relation else None
        matching_node_ids = sorted(
            node_id for node_id in self._nodes if entity in node_id.lower()
        )

        matching_edges: dict[tuple[str, str, str], KnowledgeGraphEdge] = {}
        if matching_node_ids:
            for node_id in matching_node_ids:
                for edge in self._adjacency.get(node_id.lower(), []):
                    matching_edges[self._edge_key(edge)] = edge
        else:
            # Preserve the existing KDRA substring behavior for incomplete IDs.
            for edge in self.graph.edges:
                if entity in edge.source.lower() or entity in edge.target.lower():
                    matching_edges[self._edge_key(edge)] = edge

        edges = [
            edge
            for _, edge in sorted(matching_edges.items())
            if relation is None or self._relation_value(edge) == relation
        ][: action.top_k]

        evidence = [self._edge_evidence(edge, action.entity) for edge in edges]
        return ToolResult(
            action_type=ActionType.GRAPH_SEARCH,
            evidence=evidence,
            message=f"Graph connections for: {action.entity}",
            metadata={
                "entity": action.entity,
                "relation": relation,
                "top_k": action.top_k,
                "matched_nodes": matching_node_ids,
            },
        )

    def _edge_evidence(self, edge: KnowledgeGraphEdge, query_entity: str) -> EvidenceItem:
        relation = self._relation_value(edge)
        source_node = self._nodes.get(edge.source)
        target_node = self._nodes.get(edge.target)
        content = f"{edge.source} -[{relation}]-> {edge.target}"
        raw_id = f"{edge.source}|{relation}|{edge.target}"
        evidence_id = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:20]
        paper_id = None
        for node in (source_node, target_node):
            if node is not None and getattr(node.type, "value", str(node.type)) == "Paper":
                paper_id = node.id
                break
        return EvidenceItem(
            evidence_id=f"graph:{evidence_id}",
            source_type="graph",
            source_id=raw_id,
            paper_id=paper_id,
            content=content,
            provenance={"query_entity": query_entity},
            metadata={
                "source": edge.source,
                "target": edge.target,
                "relation": relation,
                "source_type": self._node_type(source_node),
                "target_type": self._node_type(target_node),
            },
        )

    @staticmethod
    def _node_type(node: KnowledgeGraphNode | None) -> str | None:
        if node is None:
            return None
        return getattr(node.type, "value", str(node.type))

    @staticmethod
    def _relation_value(edge: KnowledgeGraphEdge) -> str:
        return getattr(edge.relation, "value", str(edge.relation))

    @classmethod
    def _edge_key(cls, edge: KnowledgeGraphEdge) -> tuple[str, str, str]:
        return edge.source, cls._relation_value(edge), edge.target
