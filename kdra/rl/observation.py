"""Stable and bounded serialization of structured tool results."""

from __future__ import annotations

from dataclasses import dataclass

from kdra.rl.schemas import (
    ActionType,
    EvidenceItem,
    Observation,
    ObservationStatus,
    ToolResult,
)


@dataclass(frozen=True)
class ObservationLimits:
    max_evidence: int = 10
    max_content_chars: int = 1200
    max_display_chars: int = 6000


class ObservationBuilder:
    def __init__(self, limits: ObservationLimits | None = None) -> None:
        self.limits = limits or ObservationLimits()
        if self.limits.max_evidence < 1:
            raise ValueError("max_evidence must be positive")
        if self.limits.max_content_chars < 1 or self.limits.max_display_chars < 1:
            raise ValueError("character limits must be positive")

    def build(self, result: ToolResult, cost: float = 1.0) -> Observation:
        evidence, truncated = self._bounded_evidence(result.evidence)
        status = ObservationStatus.OK if evidence else ObservationStatus.NO_RESULTS
        display_text = self._render(result.action_type, evidence, result.message)
        if len(display_text) > self.limits.max_display_chars:
            display_text = display_text[: self.limits.max_display_chars].rstrip() + "\n[TRUNCATED]"
            truncated = True

        metadata = dict(result.metadata)
        metadata["total_evidence"] = len(result.evidence)
        metadata["returned_evidence"] = len(evidence)
        return Observation(
            action_type=result.action_type,
            status=status,
            evidence=evidence,
            display_text=display_text,
            cost=cost,
            truncated=truncated,
            metadata=metadata,
        )

    def error(
        self,
        action_type: ActionType,
        status: ObservationStatus,
        error_code: str,
        message: str,
    ) -> Observation:
        return Observation(
            action_type=action_type,
            status=status,
            display_text=message,
            error_code=error_code,
            cost=0.0,
        )

    def answer(self) -> Observation:
        return Observation(
            action_type=ActionType.ANSWER,
            status=ObservationStatus.OK,
            display_text="Final answer accepted.",
            cost=0.0,
        )

    def _bounded_evidence(self, items: list[EvidenceItem]) -> tuple[list[EvidenceItem], bool]:
        unique: list[EvidenceItem] = []
        seen: set[str] = set()
        truncated = False

        for item in items:
            if item.evidence_id in seen:
                truncated = True
                continue
            seen.add(item.evidence_id)
            if len(unique) >= self.limits.max_evidence:
                truncated = True
                continue

            if len(item.content) > self.limits.max_content_chars:
                item = item.model_copy(
                    update={"content": item.content[: self.limits.max_content_chars].rstrip() + " [TRUNCATED]"}
                )
                truncated = True
            unique.append(item)

        return unique, truncated

    @staticmethod
    def _render(
        action_type: ActionType,
        evidence: list[EvidenceItem],
        message: str | None,
    ) -> str:
        lines = [f"[{action_type.value}]", message or ""]
        for index, item in enumerate(evidence, start=1):
            fields = [f"source={item.source_id}"]
            if item.paper_id:
                fields.append(f"paper={item.paper_id}")
            if item.score is not None:
                fields.append(f"score={item.score:.6f}")
            lines.append(f"{index}. {' | '.join(fields)}")
            lines.append(item.content)
        if not evidence:
            lines.append("No evidence found.")
        return "\n".join(line for line in lines if line != "")
