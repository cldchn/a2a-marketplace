"""The public channel. Deliberately the dumbest component in the system.

It knows nothing about items, prices, offers, or deals. That constraint is what
keeps negotiation in the language: the moment the board can validate an offer,
someone will make agents emit offers, and bundle invention dies.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class Post:
    seq: int
    author: str
    text: str
    ts: datetime


class Board:
    def __init__(self, jsonl_path: Path | None = None) -> None:
        self._posts: list[Post] = []
        self._subscribers: list[Callable[[Post], None]] = []
        self._jsonl_path = jsonl_path
        if jsonl_path is not None:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            jsonl_path.touch()

    @classmethod
    def resume_from(cls, jsonl_path: Path) -> "Board":
        """Rebuild a board from an existing transcript, ready to append to.

        Used by `whenagentmetagent resume`: the jsonl already contains the posts a
        crashed run had produced. New posts keep the sequence numbering
        continuous with what is on disk.
        """
        board = cls.__new__(cls)
        board._posts = load_transcript(jsonl_path)
        board._subscribers = []
        board._jsonl_path = jsonl_path
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_path.touch()
        return board

    def post(self, author: str, text: str) -> Post:
        entry = Post(
            seq=len(self._posts) + 1,
            author=author,
            text=text,
            ts=datetime.now(UTC),
        )
        self._posts.append(entry)
        self._append_jsonl(entry)
        for notify in self._subscribers:
            notify(entry)
        return entry

    def transcript(self) -> list[Post]:
        return list(self._posts)

    def subscribe(self, fn: Callable[[Post], None]) -> None:
        self._subscribers.append(fn)

    def _append_jsonl(self, entry: Post) -> None:
        if self._jsonl_path is None:
            return
        row = asdict(entry) | {"ts": entry.ts.isoformat()}
        with self._jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_transcript(jsonl_path: Path) -> list[Post]:
    """Read a persisted transcript back. Used by replay and by the extractor."""
    posts: list[Post] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        posts.append(
            Post(
                seq=row["seq"],
                author=row["author"],
                text=row["text"],
                ts=datetime.fromisoformat(row["ts"]),
            )
        )
    return posts
