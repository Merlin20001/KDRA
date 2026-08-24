"""Pydantic schemas shared by the KDRA-RL environment boundary."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    """Reject unknown fields so malformed policy actions cannot be ignored."""

    model_config = ConfigDict(extra="forbid")


class ActionType(str, Enum):
    VECTOR_SEARCH = "VECTOR_SEARCH"
    GRAPH_SEARCH = "GRAPH_SEARCH"
    ANSWER = "ANSWER"


class VectorSearchAction(StrictModel):
    action: Literal[ActionType.VECTOR_SEARCH] = ActionType.VECTOR_SEARCH
    query: str
    top_k: int = Field(default=4, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be empty")
        return value


class GraphSearchAction(StrictModel):
    action: Literal[ActionType.GRAPH_SEARCH] = ActionType.GRAPH_SEARCH
    entity: str
    relation: Optional[str] = None
    top_k: int = Field(default=10, ge=1, le=50)

    @field_validator("entity")
    @classmethod
    def validate_entity(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("entity must not be empty")
        return value

    @field_validator("relation")
    @classmethod
    def normalize_relation(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = value.strip().upper()
        return value or None


class AnswerAction(StrictModel):
    action: Literal[ActionType.ANSWER] = ActionType.ANSWER
    answer: str

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("answer must not be empty")
        return value


ResearchAction = Annotated[
    Union[VectorSearchAction, GraphSearchAction, AnswerAction],
    Field(discriminator="action"),
]


class EvidenceItem(StrictModel):
    evidence_id: str
    source_type: Literal["vector", "graph"]
    source_id: str
    content: str
    paper_id: Optional[str] = None
    score: Optional[float] = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolResult(StrictModel):
    action_type: ActionType
    evidence: list[EvidenceItem] = Field(default_factory=list)
    message: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ObservationStatus(str, Enum):
    OK = "OK"
    NO_RESULTS = "NO_RESULTS"
    ERROR = "ERROR"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    EPISODE_DONE = "EPISODE_DONE"


class Observation(StrictModel):
    action_type: ActionType
    status: ObservationStatus
    evidence: list[EvidenceItem] = Field(default_factory=list)
    display_text: str
    error_code: Optional[str] = None
    cost: float = Field(default=0.0, ge=0.0)
    truncated: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class StepRecord(StrictModel):
    step_index: int = Field(ge=0)
    action: ResearchAction
    observation: Observation


class KDRAState(StrictModel):
    episode_id: str
    question: str
    steps: list[StepRecord] = Field(default_factory=list)
    evidence_pool: list[EvidenceItem] = Field(default_factory=list)
    remaining_search_budget: int = Field(ge=0)
    remaining_token_budget: Optional[int] = Field(default=None, ge=0)
    done: bool = False
    final_answer: Optional[str] = None
    termination_reason: Optional[str] = None


class StepResult(StrictModel):
    state: KDRAState
    observation: Observation
    done: bool
