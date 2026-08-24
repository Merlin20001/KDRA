"""Search-R1 compatibility boundary for KDRA's typed environment.

This module intentionally does not import veRL, Ray or vLLM.  Search-R1 workers
can call this boundary, while unit tests and dataset preparation remain usable
on machines that do not host the distributed inference stack.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kdra.rl.environment import KDRAEnvironment
from kdra.rl.parser import ActionParseError
from kdra.rl.schemas import (
    AnswerAction,
    GraphSearchAction,
    KDRAState,
    Observation,
    ResearchAction,
    VectorSearchAction,
)

ACTION_TAGS = ("vector_search", "graph_search", "answer")
_ACTION_PATTERN = re.compile(
    r"<(vector_search|graph_search|answer)>(.*?)</\1>", re.DOTALL
)


def truncate_after_first_action(text: str) -> str:
    """Match Search-R1 generation stopping by retaining the first full action."""

    matches = list(_ACTION_PATTERN.finditer(text))
    return text[: matches[0].end()] if matches else text


class SearchR1ActionParser:
    """Map one Search-R1 tag action to the Phase 1 typed action contract."""

    def parse(self, text: str) -> ResearchAction:
        if not isinstance(text, str) or not text.strip():
            raise ActionParseError("policy output must be a non-empty string")
        matches = list(_ACTION_PATTERN.finditer(text))
        if len(matches) != 1:
            raise ActionParseError("policy output must contain exactly one action tag")

        tag, content = matches[0].group(1), matches[0].group(2).strip()
        if not content:
            raise ActionParseError(f"{tag} content must not be empty")
        try:
            if tag == "vector_search":
                return VectorSearchAction(query=content)
            if tag == "answer":
                return AnswerAction(answer=content)
            payload = json.loads(content)
            if not isinstance(payload, dict):
                raise ActionParseError("graph_search content must be one JSON object")
            return GraphSearchAction.model_validate(
                {"action": "GRAPH_SEARCH", **payload}
            )
        except (ValueError, TypeError) as exc:
            if isinstance(exc, ActionParseError):
                raise
            raise ActionParseError(f"invalid {tag} action: {exc}") from exc


def build_kdra_search_prompt(question: str, search_budget: int = 3) -> str:
    """Build the model-facing three-action prompt used by Phase 3 datasets."""

    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    if search_budget < 0:
        raise ValueError("search_budget must be non-negative")
    return f"""You are a research agent with vector and knowledge-graph retrieval.
Generate exactly one action per turn using one of these forms:
<vector_search>semantic retrieval query</vector_search>
<graph_search>{{\"entity\":\"entity id\",\"relation\":\"USES\",\"top_k\":10}}</graph_search>
<answer>concise grounded final answer</answer>

Use graph_search for explicit entities and relations. Use vector_search for
semantic details and supporting passages. Do not invent evidence. Stop when
the evidence is sufficient. The final answer must contain at most 40 words and
must include the closing </answer> tag. Never copy the placeholder text from
the action forms. Maximum executed searches: {search_budget}.

Question: {question}"""


def format_search_r1_observation(observation: Observation) -> str:
    """Serialize an environment observation for injection into rolling context."""

    payload = {
        "status": observation.status.value,
        "evidence": [item.model_dump(mode="json") for item in observation.evidence],
        "message": observation.display_text,
        "error_code": observation.error_code,
        "remaining_metadata": observation.metadata,
    }
    return (
        "\n<information>"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "</information>\n"
    )


def malformed_action_observation(message: str) -> str:
    payload = {
        "status": "ERROR",
        "error_code": "MALFORMED_ACTION",
        "message": message,
        "allowed_actions": list(ACTION_TAGS),
    }
    return (
        "\n<information>"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "</information>\n"
    )


@dataclass(frozen=True)
class SearchR1StepOutput:
    observation: str
    done: bool
    valid_action: bool
    is_search: bool
    action_name: str | None
    state: KDRAState


class KDRAEnvironmentRegistry:
    """Own one isolated environment per rollout sample/episode."""

    def __init__(self, environment_factory: Callable[[], KDRAEnvironment]) -> None:
        self._factory = environment_factory
        self._environments: dict[str, KDRAEnvironment] = {}

    def reset(self, episode_id: str, question: str) -> KDRAState:
        if not episode_id:
            raise ValueError("episode_id must not be empty")
        environment = self._factory()
        state = environment.reset(question)
        self._environments[episode_id] = environment
        return state

    def state(self, episode_id: str) -> KDRAState:
        return self._get(episode_id).state

    def step(self, episode_id: str, action: ResearchAction):
        return self._get(episode_id).step(action)

    def discard(self, episode_id: str) -> None:
        self._environments.pop(episode_id, None)

    def _get(self, episode_id: str) -> KDRAEnvironment:
        try:
            return self._environments[episode_id]
        except KeyError as exc:
            raise KeyError(f"unknown episode_id: {episode_id}") from exc


class SearchR1KDRAAdapter:
    """Batch callback matching Search-R1's execute-predictions semantics."""

    def __init__(
        self,
        registry: KDRAEnvironmentRegistry,
        parser: SearchR1ActionParser | None = None,
    ) -> None:
        self.registry = registry
        self.parser = parser or SearchR1ActionParser()
        self._counts: Counter[str] = Counter()
        self._completed_steps: list[int] = []

    def execute_predictions(
        self,
        predictions: Sequence[str],
        episode_ids: Sequence[str],
        active_mask: Sequence[bool] | None = None,
        *,
        do_search: bool = True,
    ) -> list[SearchR1StepOutput]:
        if len(predictions) != len(episode_ids):
            raise ValueError("predictions and episode_ids must have equal length")
        if active_mask is None:
            active_mask = [True] * len(predictions)
        if len(active_mask) != len(predictions):
            raise ValueError("active_mask and predictions must have equal length")

        outputs: list[SearchR1StepOutput] = []
        for prediction, episode_id, active in zip(
            predictions, episode_ids, active_mask
        ):
            state = self.registry.state(episode_id)
            if not active:
                outputs.append(SearchR1StepOutput("", True, False, False, None, state))
                continue
            try:
                action = self.parser.parse(prediction)
            except ActionParseError as exc:
                self._counts["invalid"] += 1
                outputs.append(
                    SearchR1StepOutput(
                        malformed_action_observation(str(exc)),
                        False,
                        False,
                        False,
                        None,
                        state,
                    )
                )
                continue

            is_search = isinstance(action, (VectorSearchAction, GraphSearchAction))
            self._counts[action.action.value.lower()] += 1
            if is_search and not do_search:
                outputs.append(SearchR1StepOutput("", True, True, True, action.action.value, state))
                continue

            result = self.registry.step(episode_id, action)
            observation = "" if isinstance(action, AnswerAction) else format_search_r1_observation(result.observation)
            if result.done:
                self._completed_steps.append(len(result.state.steps))
            outputs.append(
                SearchR1StepOutput(
                    observation,
                    result.done,
                    True,
                    is_search,
                    action.action.value,
                    result.state,
                )
            )
        return outputs

    def statistics(self) -> dict[str, Any]:
        total = sum(self._counts.values())
        invalid = self._counts["invalid"]
        return {
            "total_actions": total,
            "invalid_actions": invalid,
            "invalid_rate": invalid / total if total else 0.0,
            "vector_searches": self._counts["vector_search"],
            "graph_searches": self._counts["graph_search"],
            "answers": self._counts["answer"],
            "completed_episodes": len(self._completed_steps),
            "average_steps": (
                sum(self._completed_steps) / len(self._completed_steps)
                if self._completed_steps
                else 0.0
            ),
        }


def build_information_loss_mask(
    token_count: int, information_spans: Sequence[tuple[int, int]]
) -> list[bool]:
    """Return an assistant-loss mask with tool observation spans disabled."""

    if token_count < 0:
        raise ValueError("token_count must be non-negative")
    mask = [True] * token_count
    for start, end in information_spans:
        if start < 0 or end < start or end > token_count:
            raise ValueError(f"invalid information span: ({start}, {end})")
        mask[start:end] = [False] * (end - start)
    return mask


def to_search_r1_dataproto(batch: dict[str, Any], meta_info: dict[str, Any] | None = None):
    """Validate and construct the vendored Search-R1 ``DataProto`` lazily."""

    required = {
        "prompts",
        "responses",
        "input_ids",
        "attention_mask",
        "position_ids",
        "info_mask",
    }
    missing = required.difference(batch)
    if missing:
        raise ValueError(f"missing Search-R1 trajectory tensors: {sorted(missing)}")
    try:
        from verl import DataProto
    except ImportError as exc:
        vendored_root = Path(__file__).resolve().parents[3] / "third_party" / "Search-R1"
        if not vendored_root.is_dir():
            raise RuntimeError(
                "veRL is unavailable and vendored Search-R1 was not found"
            ) from exc
        sys.path.insert(0, str(vendored_root))
        try:
            from verl import DataProto
        except ImportError as vendored_exc:
            raise RuntimeError(
                "vendored veRL dependencies are unavailable; install the Phase 3 runtime"
            ) from vendored_exc
    result = DataProto.from_dict(batch)
    result.meta_info.update(meta_info or {})
    return result
