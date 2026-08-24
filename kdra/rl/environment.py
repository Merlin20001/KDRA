"""Episode-safe synchronous environment over KDRA retrieval adapters."""

from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

from kdra.rl.observation import ObservationBuilder
from kdra.rl.schemas import (
    ActionType,
    AnswerAction,
    GraphSearchAction,
    KDRAState,
    Observation,
    ObservationStatus,
    ResearchAction,
    StepRecord,
    StepResult,
    VectorSearchAction,
)
from kdra.rl.tools.graph import GraphSearchTool
from kdra.rl.tools.vector import VectorSearchTool


class KDRAEnvironment:
    def __init__(
        self,
        *,
        vector_tool: VectorSearchTool | None = None,
        graph_tool: GraphSearchTool | None = None,
        search_budget: int = 3,
        token_budget: int | None = None,
        observation_builder: ObservationBuilder | None = None,
    ) -> None:
        if search_budget < 0:
            raise ValueError("search_budget must be non-negative")
        if token_budget is not None and token_budget < 0:
            raise ValueError("token_budget must be non-negative")
        self.vector_tool = vector_tool
        self.graph_tool = graph_tool
        self.search_budget = search_budget
        self.token_budget = token_budget
        self.observation_builder = observation_builder or ObservationBuilder()
        self._state: KDRAState | None = None

    @property
    def state(self) -> KDRAState:
        if self._state is None:
            raise RuntimeError("environment must be reset before accessing state")
        return deepcopy(self._state)

    def reset(self, question: str) -> KDRAState:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        self._state = KDRAState(
            episode_id=str(uuid4()),
            question=question,
            remaining_search_budget=self.search_budget,
            remaining_token_budget=self.token_budget,
        )
        return self.state

    def step(self, action: ResearchAction) -> StepResult:
        if self._state is None:
            raise RuntimeError("environment must be reset before step")

        if self._state.done:
            observation = self.observation_builder.error(
                action_type=action.action,
                status=ObservationStatus.EPISODE_DONE,
                error_code="EPISODE_DONE",
                message="Episode is already complete; action was not executed.",
            )
            return StepResult(state=self.state, observation=observation, done=True)

        if isinstance(action, AnswerAction):
            observation = self.observation_builder.answer()
            self._state.final_answer = action.answer
            self._state.done = True
            self._state.termination_reason = "ANSWER"
            self._append_step(action, observation)
            return StepResult(state=self.state, observation=observation, done=True)

        if self._state.remaining_search_budget <= 0:
            observation = self.observation_builder.error(
                action_type=action.action,
                status=ObservationStatus.BUDGET_EXHAUSTED,
                error_code="SEARCH_BUDGET_EXHAUSTED",
                message="Search budget exhausted; episode terminated.",
            )
            self._state.done = True
            self._state.termination_reason = "SEARCH_BUDGET_EXHAUSTED"
            self._append_step(action, observation)
            return StepResult(state=self.state, observation=observation, done=True)

        observation = self._execute_search(action)
        self._state.remaining_search_budget -= 1
        self._merge_evidence(observation)
        self._append_step(action, observation)
        return StepResult(state=self.state, observation=observation, done=False)

    def _execute_search(self, action: VectorSearchAction | GraphSearchAction) -> Observation:
        try:
            if isinstance(action, VectorSearchAction):
                if self.vector_tool is None:
                    return self.observation_builder.error(
                        ActionType.VECTOR_SEARCH,
                        ObservationStatus.ERROR,
                        "VECTOR_TOOL_UNAVAILABLE",
                        "Vector search tool is not configured.",
                    )
                return self.observation_builder.build(self.vector_tool.execute(action))

            if self.graph_tool is None:
                return self.observation_builder.error(
                    ActionType.GRAPH_SEARCH,
                    ObservationStatus.ERROR,
                    "GRAPH_TOOL_UNAVAILABLE",
                    "Graph search tool is not configured.",
                )
            return self.observation_builder.build(self.graph_tool.execute(action))
        except Exception as exc:
            return self.observation_builder.error(
                action.action,
                ObservationStatus.ERROR,
                "TOOL_EXECUTION_ERROR",
                f"Tool execution failed: {type(exc).__name__}: {exc}",
            )

    def _merge_evidence(self, observation: Observation) -> None:
        known = {item.evidence_id for item in self._state.evidence_pool}
        for item in observation.evidence:
            if item.evidence_id not in known:
                self._state.evidence_pool.append(item)
                known.add(item.evidence_id)

    def _append_step(self, action: ResearchAction, observation: Observation) -> None:
        self._state.steps.append(
            StepRecord(
                step_index=len(self._state.steps),
                action=action,
                observation=observation,
            )
        )
