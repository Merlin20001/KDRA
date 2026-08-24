import pytest

from kdra.rl.parser import ActionParseError, KDRAActionParser
from kdra.rl.schemas import AnswerAction, GraphSearchAction, VectorSearchAction


@pytest.mark.parametrize(
    ("raw", "expected_type"),
    [
        ('{"action":"VECTOR_SEARCH","query":"attention"}', VectorSearchAction),
        ('{"action":"GRAPH_SEARCH","entity":"paper-1"}', GraphSearchAction),
        ('{"action":"ANSWER","answer":"KDRA"}', AnswerAction),
    ],
)
def test_parse_valid_actions(raw, expected_type):
    action = KDRAActionParser().parse(raw)
    assert isinstance(action, expected_type)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not json",
        "[]",
        '```json\n{"action":"ANSWER","answer":"x"}\n```',
        '{"action":"UNKNOWN","query":"x"}',
        '{"action":"VECTOR_SEARCH","query":""}',
        '{"action":"ANSWER","answer":"x","unexpected":true}',
        '{"action":"ANSWER","answer":"x"}{"action":"ANSWER","answer":"y"}',
    ],
)
def test_reject_invalid_or_multiple_actions(raw):
    with pytest.raises(ActionParseError):
        KDRAActionParser().parse(raw)
