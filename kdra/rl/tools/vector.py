"""Adapter from KDRA BaseRetriever to typed vector-search evidence."""

from __future__ import annotations

import hashlib

from kdra.core.retrieval.base import BaseRetriever
from kdra.rl.schemas import ActionType, EvidenceItem, ToolResult, VectorSearchAction


class VectorSearchTool:
    def __init__(self, retriever: BaseRetriever) -> None:
        self.retriever = retriever

    def execute(self, action: VectorSearchAction) -> ToolResult:
        results = self.retriever.retrieve(action.query, top_k=action.top_k)
        evidence = []
        for rank, (chunk, score) in enumerate(results, start=1):
            source_id = getattr(chunk, "chunk_id", "") or self._content_id(chunk.text)
            evidence.append(
                EvidenceItem(
                    evidence_id=f"vector:{source_id}",
                    source_type="vector",
                    source_id=source_id,
                    paper_id=getattr(chunk, "paper_id", None),
                    content=chunk.text,
                    score=float(score),
                    provenance={"retriever": type(self.retriever).__name__, "query": action.query},
                    metadata={"rank": rank, "section": getattr(chunk, "section", None)},
                )
            )
        return ToolResult(
            action_type=ActionType.VECTOR_SEARCH,
            evidence=evidence,
            message=f"Vector search results for: {action.query}",
            metadata={"query": action.query, "top_k": action.top_k},
        )

    @staticmethod
    def _content_id(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
