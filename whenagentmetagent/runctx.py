"""The run directory and its artifacts.

transcript.jsonl is the primary artifact — everything else is derived from it,
which is why an improved extractor can be re-run over old conversations later.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

from whenagentmetagent.board import Board


def _slug(name: str) -> str:
    """Filesystem-safe label, as close to what was typed as is safe.

    Case is preserved; only characters that would break a path (spaces,
    slashes, colons) collapse to dashes. Empty if nothing usable survives.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")[:64]


def _abbrev_model(model: str) -> str:
    """claude-haiku-4-5 -> hai45. Three letters of the family, then its digits.

    The digits are not decoration: opus-4-8 against opus-5 is a comparison
    someone will want to make, and dropping them would make the two runs
    indistinguishable by name.
    """
    body = model.removeprefix("claude-")
    letters = "".join(c for c in body if c.isalpha())[:3]
    digits = "".join(c for c in body if c.isdigit())
    return (letters + digits).lower()


def _derived(now: datetime, models: list[str], participants: list[str]) -> str:
    """month-day-model-participants, so `ls runs/` reads as an experiment log.

    A bare timestamp says when a run happened and nothing about what it was, and
    which model sat in which chair is usually the whole point. Kept short enough
    to scan a column of them: the year is dropped, models and names are
    abbreviated. Uniqueness comes from the collision suffix rather than from the
    name being descriptive, so two people whose names share three letters are
    fine - the second run just lands beside the first.
    """
    families = "-vs-".join(sorted({_abbrev_model(m) for m in models if m}))
    people = "-".join(sorted(p[:3].lower() for p in participants if p))
    if not families and not people:
        # A date alone would collide with every other run that day, so with
        # nothing to describe the run by, the caller gets the timestamp instead.
        return ""
    return _slug("-".join(p for p in (now.strftime("%m-%d"), families, people) if p))


def _occupied(directory: Path) -> bool:
    """Board.__init__ touches transcript.jsonl, so existence alone would also
    reject an aborted run that never posted. Size is the test."""
    transcript = directory / "transcript.jsonl"
    return transcript.exists() and transcript.stat().st_size > 0


class RunContext:
    def __init__(
        self,
        root: Path | None = None,
        *,
        now: datetime | None = None,
        name: str | None = None,
        models: list[str] | None = None,
        participants: list[str] | None = None,
    ) -> None:
        root = root or Path("runs")
        moment = now or datetime.now(UTC)
        self.name = name

        chosen = bool(_slug(name) if name else "")
        slug = _slug(name) if name else _derived(moment, models or [], participants or [])
        self.dir = root / (slug or moment.strftime("%Y-%m-%dT%H-%M-%S-%f"))

        # A directory that already holds a run must never be reused: the board
        # opens transcript.jsonl in append mode, so a second run would splice
        # itself into the first and produce a transcript that never happened.
        if _occupied(self.dir):
            if chosen:
                # A label typed deliberately - better to stop than to guess
                # which of two runs was meant to be kept.
                raise FileExistsError(
                    f"{self.dir} already holds a run - pick another --runname, "
                    f"or move the existing directory aside"
                )
            # A derived name repeats by design: a baseline and a re-run after a
            # prompt change share their date, models and people. So it steps
            # aside rather than blocking the run.
            n = 2
            while _occupied(root / f"{slug}-{n}"):
                n += 1
            self.dir = root / f"{slug}-{n}"

        self.dir.mkdir(parents=True, exist_ok=True)
        self.board = Board(jsonl_path=self.dir / "transcript.jsonl")
        self._reasoning_path = self.dir / "reasoning.jsonl"
        self._reasoning_path.touch()

    def record_reasoning(self, identity: str, seq: int, reasoning: str) -> None:
        row = {"seq": seq, "agent": identity, "reasoning": reasoning}
        with self._reasoning_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def finish(
        self,
        *,
        agents_meta: dict[str, dict[str, str]],
        people: list[str],
        seed: int,
        turn_cap: int,
        turns_used: int,
        end_reason: str,
        usage: dict[str, int],
        providers: dict[str, int] | None = None,
    ) -> None:
        meta = {
            # Recorded as given, not slugified: meta.json is how runs are
            # grouped into an experiment, so the label you typed is the one
            # you should be able to filter on later.
            "name": self.name,
            "agents": agents_meta,
            "people": people,
            "turn_seed": seed,
            "turn_cap": turn_cap,
            "turns_used": turns_used,
            "end_reason": end_reason,
            "usage": usage,
        }
        # Which OpenRouter host served how many requests. Absent for drivers
        # that do not route (anthropic, scripted). Without this a prose failure
        # cannot be attributed to a host, which is what made the 2026-08-17
        # DeepSeek regression undiagnosable.
        if providers:
            meta["providers"] = providers
        (self.dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
