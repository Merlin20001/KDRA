from kdra.rl.environment import KDRAEnvironment
from kdra.rl.schemas import (
    AnswerAction,
    GraphSearchAction,
    ObservationStatus,
    VectorSearchAction,
)
from kdra.rl.tools.graph import GraphSearchTool
from kdra.rl.tools.vector import VectorSearchTool


def make_environment(retriever, graph, search_budget=3):
    return KDRAEnvironment(
        vector_tool=VectorSearchTool(retriever),
        graph_tool=GraphSearchTool(graph),
        search_budget=search_budget,
        token_budget=2048,
    )


def test_complete_typed_environment_flow(retriever, graph):
    env = make_environment(retriever, graph)
    initial = env.reset("Which method is used and what does attention do?")

    vector = env.step(VectorSearchAction(query="attention", top_k=1))
    graph_result = env.step(GraphSearchAction(entity="paper-1", relation="USES"))
    answer = env.step(AnswerAction(answer="The paper uses KDRA."))

    assert initial.steps == []
    assert vector.done is False
    assert graph_result.done is False
    assert answer.done is True
    assert answer.state.final_answer == "The paper uses KDRA."
    assert answer.state.termination_reason == "ANSWER"
    assert answer.state.remaining_search_budget == 1
    assert len(answer.state.steps) == 3
    assert len(answer.state.evidence_pool) == 2


def test_budget_exhaustion_terminates_before_extra_search(retriever, graph):
    env = make_environment(retriever, graph, search_budget=1)
    env.reset("question")

    first = env.step(VectorSearchAction(query="attention"))
    exhausted = env.step(GraphSearchAction(entity="paper-1"))

    assert first.state.remaining_search_budget == 0
    assert exhausted.done is True
    assert exhausted.observation.status == ObservationStatus.BUDGET_EXHAUSTED
    assert exhausted.observation.error_code == "SEARCH_BUDGET_EXHAUSTED"
    assert exhausted.state.remaining_search_budget == 0


def test_action_after_done_is_not_appended(retriever, graph):
    env = make_environment(retriever, graph)
    env.reset("question")
    completed = env.step(AnswerAction(answer="done"))
    after_done = env.step(VectorSearchAction(query="attention"))

    assert completed.done is True
    assert after_done.observation.status == ObservationStatus.EPISODE_DONE
    assert len(after_done.state.steps) == 1
    assert after_done.state.remaining_search_budget == 3


def test_environment_instances_do_not_share_episode_state(retriever, graph):
    first = make_environment(retriever, graph, search_budget=2)
    second = make_environment(retriever, graph, search_budget=2)
    first.reset("first question")
    second.reset("second question")

    first.step(VectorSearchAction(query="attention"))
    second.step(GraphSearchAction(entity="paper-1"))
    second.step(AnswerAction(answer="second answer"))

    assert first.state.question == "first question"
    assert first.state.done is False
    assert first.state.final_answer is None
    assert len(first.state.steps) == 1
    assert second.state.question == "second question"
    assert second.state.done is True
    assert len(second.state.steps) == 2


def test_unavailable_tool_returns_structured_error(graph):
    env = KDRAEnvironment(graph_tool=GraphSearchTool(graph), search_budget=1)
    env.reset("question")
    result = env.step(VectorSearchAction(query="attention"))

    assert result.done is False
    assert result.observation.status == ObservationStatus.ERROR
    assert result.observation.error_code == "VECTOR_TOOL_UNAVAILABLE"
    assert result.state.remaining_search_budget == 0
