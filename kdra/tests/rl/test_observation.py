from kdra.rl.observation import ObservationBuilder, ObservationLimits
from kdra.rl.schemas import ActionType, EvidenceItem, ObservationStatus, ToolResult


def make_evidence(evidence_id: str, content: str) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        source_type="vector",
        source_id=evidence_id,
        content=content,
    )


def test_observation_deduplicates_and_truncates_evidence():
    builder = ObservationBuilder(
        ObservationLimits(max_evidence=2, max_content_chars=10, max_display_chars=200)
    )
    result = ToolResult(
        action_type=ActionType.VECTOR_SEARCH,
        evidence=[
            make_evidence("one", "0123456789-extra"),
            make_evidence("one", "duplicate"),
            make_evidence("two", "short"),
            make_evidence("three", "overflow"),
        ],
    )

    observation = builder.build(result)

    assert observation.status == ObservationStatus.OK
    assert observation.truncated is True
    assert [item.evidence_id for item in observation.evidence] == ["one", "two"]
    assert observation.evidence[0].content == "0123456789 [TRUNCATED]"
    assert observation.metadata["total_evidence"] == 4
    assert observation.metadata["returned_evidence"] == 2


def test_empty_result_has_stable_no_results_observation():
    result = ToolResult(action_type=ActionType.GRAPH_SEARCH)
    first = ObservationBuilder().build(result)
    second = ObservationBuilder().build(result)

    assert first == second
    assert first.status == ObservationStatus.NO_RESULTS
    assert first.display_text.endswith("No evidence found.")
