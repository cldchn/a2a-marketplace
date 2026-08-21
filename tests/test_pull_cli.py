"""End-to-end test of `whenagentmetagent pull` against an in-process web app.

The CLI uses `httpx.get` and `httpx.post`; the test monkeypatches those on
`whenagentmetagent.cli` to redirect through a FastAPI TestClient. The TestClient
shares the same in-memory DB as the seeded row via SQLAlchemy StaticPool.
"""
from __future__ import annotations

import argparse
import json
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from whenagentmetagent.cli import cmd_pull
from whenagentmetagent.interviewer_web import Interview, app, get_session, init_db


class _HttpxViaTestClient:
    """Redirects httpx.get/post at `http://testserver/...` into the TestClient."""

    def __init__(self, client: TestClient) -> None:
        self._client = client

    @staticmethod
    def _path(url: str) -> str:
        return url.replace("http://testserver", "")

    def get(self, url: str, **kw):
        # httpx accepts `params=`; TestClient too. Timeout kwarg: TestClient ignores.
        kw.pop("timeout", None)
        return self._client.get(self._path(url), **kw)

    def post(self, url: str, **kw):
        kw.pop("timeout", None)
        return self._client.post(self._path(url), **kw)


@pytest.fixture
def running_web(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    Session = sessionmaker(engine, expire_on_commit=False)

    def _override():
        with Session() as s:
            yield s

    app.dependency_overrides[get_session] = _override
    tc = TestClient(app)

    monkeypatch.setattr("whenagentmetagent.cli.httpx", _HttpxViaTestClient(tc))
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    monkeypatch.setenv("WHENAGENTMETAGENT_WEB_URL", "http://testserver")
    monkeypatch.setenv("WHENAGENTMETAGENT_ADMIN_TOKEN", "secret")

    yield Session
    app.dependency_overrides.clear()


def _seed(session, slug: str, name: str) -> Interview:
    row = Interview(
        id=uuid.uuid4().hex,
        name=name,
        slug=slug,
        budget=Decimal("100"),
        status="submitted",
        submitted_at=datetime.now(UTC),
        messages_json=[],
        transcript_text=f"Interviewer: hi\n{name}: hi",
        brief_json={
            "person": name.lower(),
            "budget": "100",
            "brief": f"{name}'s brief.",
            "sells": [],
            "buys": [],
        },
    )
    session.add(row)
    session.commit()
    return row


def test_pull_writes_files_and_marks_downloaded(running_web, tmp_path, monkeypatch):
    Session = running_web
    with Session() as s:
        _seed(s, slug="emma", name="Emma")

    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(dir="people")
    rc = cmd_pull(args)
    assert rc == 0

    interview_file = tmp_path / "people" / "emma.interview.txt"
    brief_file = tmp_path / "people" / "emma.json"
    assert interview_file.exists()
    assert brief_file.exists()

    brief = json.loads(brief_file.read_text(encoding="utf-8"))
    assert brief["person"] == "emma"

    # Second pull returns nothing.
    rc = cmd_pull(args)
    assert rc == 0


def test_pull_skips_when_files_already_present(running_web, tmp_path, monkeypatch):
    Session = running_web
    with Session() as s:
        _seed(s, slug="ada", name="Ada")

    monkeypatch.chdir(tmp_path)
    people = tmp_path / "people"
    people.mkdir()
    (people / "ada.interview.txt").write_text("previously edited", encoding="utf-8")

    args = argparse.Namespace(dir="people")
    rc = cmd_pull(args)
    assert rc == 0

    # File not overwritten.
    assert (people / "ada.interview.txt").read_text(encoding="utf-8") == "previously edited"


def test_pull_bails_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("WHENAGENTMETAGENT_WEB_URL", raising=False)
    monkeypatch.delenv("WHENAGENTMETAGENT_ADMIN_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(dir="people")
    rc = cmd_pull(args)
    assert rc == 1
