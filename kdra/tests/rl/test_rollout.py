import json

import pytest

from kdra.rl.environment import KDRAEnvironment
from kdra.rl.rollout.local import (
    DeterministicMockPolicy,
    LocalRolloutRunner,
    export_trajectories_jsonl,
    load_trajectories_jsonl,
)
from kdra.rl.schemas import ObservationStatus
from kdra.rl.tools.graph import GraphSearchTool
from kdra.rl.tools.vector import VectorSearchTool


class ScriptedPolicy:
    def __init__(self, actions: list[str]) -> None:
        self.actions = actions
        self.index = 0

    def generate(self, **_kwargs) -> str:
        action = self.actions[min(self.index, len(self.actions) - 1)]
        self.index += 1
        return action


class RecordingScriptedPolicy(ScriptedPolicy):
    def __init__(self, actions: list[str]) -> None:
        super().__init__(actions)
        self.observations = []

    def generate(self, **kwargs) -> str:
        self.observations.append(kwargs["last_observation"])
        return super().generate(**kwargs)


def make_environment(retriever, graph, *, search_budget: int = 3) -> KDRAEnvironment:
    return KDRAEnvironment(
        vector_tool=VectorSearchTool(retriever),
        graph_tool=GraphSearchTool(graph),
        search_budget=search_budget,
    )


def test_mock_policy_runs_vector_graph_answer(retriever, graph):
    runner = LocalRolloutRunner(
        environment=make_environment(retriever, graph),
        policy=DeterministicMockPolicy(answer="Grounded mock answer."),
    )

    trajectory = runner.run("How does KDRA combine retrieval and graphs?")

    assert [step.parsed_action.action.value for step in trajectory.steps] == [
        "VECTOR_SEARCH",
        "GRAPH_SEARCH",
        "ANSWER",
    ]
    assert trajectory.final_state.done is True
    assert trajectory.final_state.final_answer == "Grounded mock answer."
    assert trajectory.final_state.termination_reason == "ANSWER"
    for step in trajectory.steps:
        assert step.state is not None
        assert step.action
        assert step.observation is not None
        assert step.cost >= 0


def test_malformed_action_is_controlled_and_policy_can_retry(retriever, graph):
    policy = RecordingScriptedPolicy(
        [
            "not-json",
            json.dumps({"action": "ANSWER", "answer": "Recovered."}),
        ]
    )
    runner = LocalRolloutRunner(
        environment=make_environment(retriever, graph), policy=policy
    )

    trajectory = runner.run("Can malformed output be recovered?")

    rejected, answered = trajectory.steps
    assert rejected.parsed_action is None
    assert rejected.observation.status == ObservationStatus.ERROR
    assert rejected.observation.error_code == "MALFORMED_ACTION"
    assert rejected.state == rejected.next_state
    assert policy.observations[0] is None
    assert policy.observations[1].error_code == "MALFORMED_ACTION"
    assert answered.parsed_action.action.value == "ANSWER"
    assert trajectory.final_state.final_answer == "Recovered."


def test_search_budget_terminates_episode(retriever, graph):
    vector = json.dumps({"action": "VECTOR_SEARCH", "query": "attention"})
    runner = LocalRolloutRunner(
        environment=make_environment(retriever, graph, search_budget=1),
        policy=ScriptedPolicy([vector]),
    )

    trajectory = runner.run("What is attention?")

    assert len(trajectory.steps) == 2
    assert trajectory.steps[-1].observation.status == ObservationStatus.BUDGET_EXHAUSTED
    assert trajectory.final_state.done is True
    assert trajectory.final_state.termination_reason == "SEARCH_BUDGET_EXHAUSTED"


def test_same_input_and_mock_policy_have_deterministic_trace(retriever, graph):
    first = LocalRolloutRunner(
        environment=make_environment(retriever, graph),
        policy=DeterministicMockPolicy(),
    ).run("Explain KDRA.")
    second = LocalRolloutRunner(
        environment=make_environment(retriever, graph),
        policy=DeterministicMockPolicy(),
    ).run("Explain KDRA.")

    assert first.initial_state.episode_id != second.initial_state.episode_id
    assert first.deterministic_trace() == second.deterministic_trace()


def test_jsonl_export_is_loadable_and_replayable(retriever, graph, tmp_path):
    trajectory = LocalRolloutRunner(
        environment=make_environment(retriever, graph),
        policy=DeterministicMockPolicy(),
    ).run("Export this episode.")
    output = tmp_path / "nested" / "trajectories.jsonl"

    assert export_trajectories_jsonl([trajectory], output) == output
    loaded = load_trajectories_jsonl(output)

    assert loaded == [trajectory]
    assert loaded[0].deterministic_trace() == trajectory.deterministic_trace()


def test_rollout_safety_limit_for_permanently_malformed_policy(retriever, graph):
    runner = LocalRolloutRunner(
        environment=make_environment(retriever, graph),
        policy=ScriptedPolicy(["bad"]),
        max_policy_calls=2,
    )

    with pytest.raises(RuntimeError, match="max_policy_calls=2"):
        runner.run("Never terminates.")
