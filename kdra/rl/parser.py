"""Strict JSON parser for policy-generated KDRA actions."""

from __future__ import annotations

import json

from pydantic import TypeAdapter, ValidationError

from kdra.rl.schemas import ResearchAction


class ActionParseError(ValueError):
    """Raised when a policy output is not exactly one valid JSON action."""


class KDRAActionParser:
    def __init__(self) -> None:
        self._adapter = TypeAdapter(ResearchAction)

    def parse(self, raw_action: str) -> ResearchAction:
        if not isinstance(raw_action, str):
            raise ActionParseError("action output must be a string")

        raw_action = raw_action.strip()
        if not raw_action:
            raise ActionParseError("action output must not be empty")

        try:
            payload = json.loads(raw_action)
        except json.JSONDecodeError as exc:
            raise ActionParseError(f"action must be one JSON object: {exc.msg}") from exc

        if not isinstance(payload, dict):
            raise ActionParseError("action JSON must be an object")

        try:
            return self._adapter.validate_python(payload)
        except ValidationError as exc:
            raise ActionParseError(f"invalid action schema: {exc}") from exc
