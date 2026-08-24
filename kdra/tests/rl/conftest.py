import pytest

from kdra.core.retrieval.dummy import DummyRetriever
from kdra.core.schemas import (
    EdgeType,
    KnowledgeGraph,
    KnowledgeGraphEdge,
    KnowledgeGraphNode,
    NodeType,
    PaperChunk,
    PaperMetadata,
)


@pytest.fixture
def metadata() -> PaperMetadata:
    return PaperMetadata(paper_id="paper-1", title="KDRA Test Paper")


@pytest.fixture
def chunks(metadata: PaperMetadata) -> list[PaperChunk]:
    return [
        PaperChunk(
            chunk_id="chunk-attention",
            paper_id="paper-1",
            text="Self-attention models relationships between tokens.",
            section="Methods",
            metadata=metadata,
        ),
        PaperChunk(
            chunk_id="chunk-graph",
            paper_id="paper-1",
            text="Knowledge graphs represent entities and typed relations.",
            section="Background",
            metadata=metadata,
        ),
    ]


@pytest.fixture
def retriever(chunks: list[PaperChunk]) -> DummyRetriever:
    instance = DummyRetriever()
    instance.index(chunks)
    return instance


@pytest.fixture
def graph() -> KnowledgeGraph:
    # Intentionally unsorted to verify deterministic adapter output.
    return KnowledgeGraph(
        nodes=[
            KnowledgeGraphNode(id="method:kdra", type=NodeType.METHOD, properties={"name": "KDRA"}),
            KnowledgeGraphNode(id="dataset:hotpotqa", type=NodeType.DATASET, properties={"name": "HotpotQA"}),
            KnowledgeGraphNode(id="paper-1", type=NodeType.PAPER),
        ],
        edges=[
            KnowledgeGraphEdge(source="paper-1", target="dataset:hotpotqa", relation=EdgeType.EVALUATED_ON),
            KnowledgeGraphEdge(source="paper-1", target="method:kdra", relation=EdgeType.USES),
        ],
    )
