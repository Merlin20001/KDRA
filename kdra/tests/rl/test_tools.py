from kdra.rl.schemas import GraphSearchAction, VectorSearchAction
from kdra.rl.tools.graph import GraphSearchTool
from kdra.rl.tools.vector import VectorSearchTool


def test_vector_tool_returns_structured_evidence(retriever):
    result = VectorSearchTool(retriever).execute(
        VectorSearchAction(query="attention", top_k=1)
    )

    assert len(result.evidence) == 1
    evidence = result.evidence[0]
    assert evidence.evidence_id == "vector:chunk-attention"
    assert evidence.source_type == "vector"
    assert evidence.paper_id == "paper-1"
    assert evidence.provenance["query"] == "attention"


def test_graph_tool_is_deterministic_and_supports_relation_filter(graph):
    tool = GraphSearchTool(graph)
    action = GraphSearchAction(entity="paper-1")

    first = tool.execute(action)
    second = tool.execute(action)

    assert first == second
    assert [item.metadata["relation"] for item in first.evidence] == ["EVALUATED_ON", "USES"]
    assert all(item.source_type == "graph" for item in first.evidence)

    filtered = tool.execute(GraphSearchAction(entity="paper-1", relation="uses"))
    assert len(filtered.evidence) == 1
    assert filtered.evidence[0].metadata["relation"] == "USES"


def test_graph_tool_returns_no_evidence_for_unknown_entity(graph):
    result = GraphSearchTool(graph).execute(GraphSearchAction(entity="missing"))
    assert result.evidence == []
