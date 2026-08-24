"""Deterministic local rollout loop over :class:`KDRAEnvironment`.

Phase 2 deliberately keeps the policy boundary synchronous and text based.  A
real local model can implement ``PolicyClient`` later without changing the
environment protocol exercised here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from pydantic import Field

from kdra.rl.environment import KDRAEnvironment
from kdra.rl.parser import ActionParseError, KDRAActionParser
from kdra.rl.schemas import (
    ActionType,
    KDRAState,
    Observation,
    ObservationStatus,
    ResearchAction,
    StrictModel,
)


class PolicyObservation(StrictModel):
    """Serializable policy-level observation, including parser failures."""

    status: ObservationStatus
    display_text: str
    action_type: ActionType | None = None
    error_code: str | None = None
    environment_observation: Observation | None = None

    @classmethod
    def from_environment(cls, observation: Observation) -> "PolicyObservation":
        return cls(
            status=observation.status,
            display_text=observation.display_text,
            action_type=observation.action_type,
            error_code=observation.error_code,
            environment_observation=observation,
        )


class PolicyClient(Protocol):
    """Smallest policy interface needed for local multi-turn inference."""

    def generate(
        self,
        *,
        question: str,
        state: KDRAState,
        last_observation: PolicyObservation | None,
    ) -> str:
        """Return exactly one action as JSON text."""


class RolloutStep(StrictModel):
    step_index: int = Field(ge=0)
    state: KDRAState
    action: str
    parsed_action: ResearchAction | None = None
    observation: PolicyObservation
    next_state: KDRAState
    cost: float = Field(default=0.0, ge=0.0)


class Trajectory(StrictModel):
    question: str
    initial_state: KDRAState
    steps: list[RolloutStep]
    final_state: KDRAState

    def deterministic_trace(self) -> list[dict[str, object]]:
        """Return the episode-ID-independent trace used for reproducibility."""

        return [
            {
                "action": step.action,
                "parsed_action": (
                    step.parsed_action.model_dump(mode="json")
                    if step.parsed_action is not None
                    else None
                ),
                "observation": step.observation.model_dump(
                    mode="json", exclude={"environment_observation": {"metadata"}}
                ),
                "remaining_search_budget": step.next_state.remaining_search_budget,
                "done": step.next_state.done,
                "termination_reason": step.next_state.termination_reason,
                "cost": step.cost,
            }
            for step in self.steps
        ]


class DeterministicMockPolicy:
    """Fixed vector -> graph -> answer policy for protocol validation."""

    def __init__(self, *, answer: str = "Mock research answer.") -> None:
        self.answer = answer

    def generate(
        self,
        *,
        question: str,
        state: KDRAState,
        last_observation: PolicyObservation | None,
    ) -> str:
        del last_observation
        if len(state.steps) == 0:
            payload = {"action": "VECTOR_SEARCH", "query": question, "top_k": 4}
        elif len(state.steps) == 1:
            payload = {"action": "GRAPH_SEARCH", "entity": "paper-1", "top_k": 10}
        else:
            payload = {"action": "ANSWER", "answer": self.answer}
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


class LocalRolloutRunner:
    """Run a policy until the environment terminates or a safety limit is hit."""

    def __init__(
        self,
        *,
        environment: KDRAEnvironment,
        policy: PolicyClient,
        parser: KDRAActionParser | None = None,
        max_policy_calls: int = 32,
    ) -> None:
        if max_policy_calls < 1:
            raise ValueError("max_policy_calls must be positive")
        self.environment = environment
        self.policy = policy
        self.parser = parser or KDRAActionParser()
        self.max_policy_calls = max_policy_calls

    def run(self, question: str) -> Trajectory:
        initial_state = self.environment.reset(question)
        steps: list[RolloutStep] = []
        last_observation: PolicyObservation | None = None

        for step_index in range(self.max_policy_calls):
            state = self.environment.state
            raw_action = self.policy.generate(
                question=question,
                state=state,
                last_observation=last_observation,
            )
            try:
                action = self.parser.parse(raw_action)
            except ActionParseError as exc:
                policy_observation = PolicyObservation(
                    status=ObservationStatus.ERROR,
                    display_text=f"Policy action rejected: {exc}",
                    error_code="MALFORMED_ACTION",
                )
                last_observation = policy_observation
                steps.append(
                    RolloutStep(
                        step_index=step_index,
                        state=state,
                        action=raw_action,
                        observation=policy_observation,
                        next_state=self.environment.state,
                        cost=0.0,
                    )
                )
                continue

            result = self.environment.step(action)
            policy_observation = PolicyObservation.from_environment(result.observation)
            last_observation = policy_observation
            steps.append(
                RolloutStep(
                    step_index=step_index,
                    state=state,
                    action=raw_action,
                    parsed_action=action,
                    observation=policy_observation,
                    next_state=result.state,
                    cost=result.observation.cost,
                )
            )
            if result.done:
                return Trajectory(
                    question=question,
                    initial_state=initial_state,
                    steps=steps,
                    final_state=result.state,
                )

        raise RuntimeError(
            f"rollout exceeded max_policy_calls={self.max_policy_calls} without termination"
        )


def export_trajectories_jsonl(
    trajectories: list[Trajectory], path: str | Path
) -> Path:
    """Write complete trajectory records as deterministic UTF-8 JSONL."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for trajectory in trajectories:
            handle.write(
                json.dumps(
                    trajectory.model_dump(mode="json"),
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            handle.write("\n")
    return output_path


def load_trajectories_jsonl(path: str | Path) -> list[Trajectory]:
    """Load and validate exported episodes for replay or inspection."""

    trajectories: list[Trajectory] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                trajectories.append(Trajectory.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"invalid trajectory at JSONL line {line_number}: {exc}") from exc
    return trajectories
