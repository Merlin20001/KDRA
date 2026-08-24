import json

import pytest
import torch

from kdra.rl.environment import KDRAEnvironment
from kdra.rl.parser import ActionParseError
from kdra.rl.rollout.search_r1 import (
    KDRAEnvironmentRegistry,
    SearchR1ActionParser,
    SearchR1KDRAAdapter,
    build_information_loss_mask,
    build_kdra_search_prompt,
    truncate_after_first_action,
    to_search_r1_dataproto,
)
from kdra.rl.schemas import AnswerAction, GraphSearchAction, VectorSearchAction
from kdra.rl.tools.graph import GraphSearchTool
from kdra.rl.tools.vector import VectorSearchTool


def environment_factory(retriever, graph, search_budget=3):
    return lambda: KDRAEnvironment(
        vector_tool=VectorSearchTool(retriever),
        graph_tool=GraphSearchTool(graph),
        search_budget=search_budget,
    )


@pytest.mark.parametrize(
    ("text", "expected_type"),
    [
        ("<vector_search>attention retrieval</vector_search>", VectorSearchAction),
        (
            '<graph_search>{"entity":"paper-1","relation":"uses","top_k":5}</graph_search>',
            GraphSearchAction,
        ),
        ("<answer>Final grounded answer.</answer>", AnswerAction),
    ],
)
def test_search_r1_parser_maps_all_actions(text, expected_type):
    assert isinstance(SearchR1ActionParser().parse(text), expected_type)


def test_search_r1_parser_allows_reasoning_but_exactly_one_action():
    parser = SearchR1ActionParser()
    action = parser.parse("<think>I need evidence.</think><vector_search>KDRA</vector_search>")
    assert action.query == "KDRA"
    with pytest.raises(ActionParseError, match="exactly one"):
        parser.parse("<vector_search>a</vector_search><answer>b</answer>")
    with pytest.raises(ActionParseError, match="invalid graph_search"):
        parser.parse("<graph_search>not-json</graph_search>")


def test_generation_is_truncated_after_first_complete_action():
    raw = "<think>x</think><vector_search>KDRA</vector_search><answer>extra</answer>"
    assert truncate_after_first_action(raw) == (
        "<think>x</think><vector_search>KDRA</vector_search>"
    )


def test_prompt_declares_three_actions_and_budget():
    prompt = build_kdra_search_prompt("How does KDRA work?", search_budget=3)
    assert "<vector_search>" in prompt
    assert "<graph_search>" in prompt
    assert "<answer>" in prompt
    assert "Maximum executed searches: 3" in prompt


def test_adapter_injects_observation_and_completes(retriever, graph):
    registry = KDRAEnvironmentRegistry(environment_factory(retriever, graph))
    registry.reset("episode-1", "How does attention work?")
    adapter = SearchR1KDRAAdapter(registry)

    search = adapter.execute_predictions(
        ["<vector_search>attention</vector_search>"], ["episode-1"]
    )[0]
    assert search.valid_action and search.is_search and not search.done
    assert search.observation.startswith("\n<information>")
    payload = json.loads(search.observation.removeprefix("\n<information>").removesuffix("</information>\n"))
    assert payload["status"] == "OK"
    assert payload["evidence"][0]["source_type"] == "vector"

    answer = adapter.execute_predictions(
        ["<answer>Self-attention relates tokens.</answer>"], ["episode-1"]
    )[0]
    assert answer.done and answer.valid_action and not answer.is_search
    assert answer.observation == ""
    assert answer.state.final_answer == "Self-attention relates tokens."


def test_malformed_action_is_controlled_without_state_mutation(retriever, graph):
    registry = KDRAEnvironmentRegistry(environment_factory(retriever, graph))
    before = registry.reset("bad-action", "Retry malformed output.")
    output = SearchR1KDRAAdapter(registry).execute_predictions(
        ["not an action"], ["bad-action"]
    )[0]

    assert output.valid_action is False
    assert output.done is False
    assert "MALFORMED_ACTION" in output.observation
    assert output.state == before == registry.state("bad-action")


def test_registry_isolates_episode_state(retriever, graph):
    registry = KDRAEnvironmentRegistry(environment_factory(retriever, graph))
    registry.reset("a", "Question A?")
    registry.reset("b", "Question B?")
    adapter = SearchR1KDRAAdapter(registry)
    outputs = adapter.execute_predictions(
        ["<vector_search>attention</vector_search>", "<answer>B.</answer>"],
        ["a", "b"],
    )

    assert outputs[0].state.done is False
    assert outputs[1].state.done is True
    assert registry.state("a").final_answer is None
    assert registry.state("b").final_answer == "B."


def test_one_hundred_deterministic_episodes_and_statistics(retriever, graph):
    registry = KDRAEnvironmentRegistry(environment_factory(retriever, graph))
    adapter = SearchR1KDRAAdapter(registry)
    episode_ids = [f"episode-{index}" for index in range(100)]
    for episode_id in episode_ids:
        registry.reset(episode_id, "What is self-attention?")

    first = adapter.execute_predictions(
        ["<vector_search>self-attention</vector_search>"] * 100, episode_ids
    )
    second = adapter.execute_predictions(
        ["<graph_search>{\"entity\":\"paper-1\"}</graph_search>"] * 100,
        episode_ids,
    )
    third = adapter.execute_predictions(["<answer>Answer.</answer>"] * 100, episode_ids)

    assert all(not item.done for item in first + second)
    assert all(item.done for item in third)
    stats = adapter.statistics()
    assert stats == {
        "total_actions": 300,
        "invalid_actions": 0,
        "invalid_rate": 0.0,
        "vector_searches": 100,
        "graph_searches": 100,
        "answers": 100,
        "completed_episodes": 100,
        "average_steps": 3.0,
    }


def test_information_spans_are_excluded_from_policy_loss():
    assert build_information_loss_mask(10, [(2, 5), (7, 9)]) == [
        True,
        True,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError, match="invalid information span"):
        build_information_loss_mask(5, [(2, 6)])


def test_dataproto_adapter_validates_required_tensor_names():
    with pytest.raises(ValueError, match="missing Search-R1 trajectory tensors"):
        to_search_r1_dataproto({"input_ids": object()})


def test_dataproto_adapter_accepts_search_r1_trajectory_tensors():
    batch = {
        key: torch.zeros((2, 4), dtype=torch.long)
        for key in [
            "prompts",
            "responses",
            "input_ids",
            "attention_mask",
            "position_ids",
            "info_mask",
        ]
    }
    data = to_search_r1_dataproto(batch, {"episode_ids": ["a", "b"]})
    assert len(data) == 2
    assert set(data.batch.keys()) == set(batch)
    assert data.meta_info["episode_ids"] == ["a", "b"]
