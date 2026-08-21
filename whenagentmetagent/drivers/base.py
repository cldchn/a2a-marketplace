"""The single provider seam.

Deliberately provider-neutral: everything model-specific (thinking, effort,
max_tokens, cache breakpoints) is configured inside a driver implementation.
Hoisting `effort` into this signature would force a future non-Anthropic driver
to fake or reject it.
"""

from __future__ import annotations

from typing import Protocol

from whenagentmetagent.board import Post
from whenagentmetagent.schemas import Turn


class Driver(Protocol):
    usage: dict[str, int]

    def speak(self, system_prompt: str, transcript: list[Post]) -> Turn: ...
