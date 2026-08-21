"""Deterministic fake driver. Makes the board, market, run artifacts, and the
entire UI testable with zero API calls and zero cost.
"""

from __future__ import annotations

from whenagentmetagent.board import Post
from whenagentmetagent.schemas import Turn


class ScriptedDriver:
    def __init__(self, turns: list[Turn]) -> None:
        for turn in turns:
            if turn.speak and not turn.message:
                raise ValueError("speak=True requires a message")
        self._turns = list(turns)
        self._index = 0
        self.usage: dict[str, int] = {"input": 0, "cache_read": 0, "output": 0}

    def speak(self, system_prompt: str, transcript: list[Post]) -> Turn:
        if self._index >= len(self._turns):
            return Turn(reasoning="script exhausted", speak=False)
        turn = self._turns[self._index]
        self._index += 1
        return turn
