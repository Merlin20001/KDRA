"""Protocols for typed, synchronous KDRA research tools."""

from __future__ import annotations

from typing import Protocol, TypeVar

from kdra.rl.schemas import ToolResult


ActionT = TypeVar("ActionT", contravariant=True)


class ResearchTool(Protocol[ActionT]):
    def execute(self, action: ActionT) -> ToolResult:
        """Execute one typed action without maintaining episode state."""
        ...
