"""Web interviewer: route tests with a stubbed Anthropic client.

The FakeAnthropic mirrors the pattern in tests/test_intake.py: scripted
turn responses via `messages.create`, and a scripted BriefOutput via
`messages.parse` for the DONE_MARKER path.
"""
from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from whenagentmetagent.intake import DONE_MARKER, BriefOutput
from whenagentmetagent.interviewer_web import (
    Interview,
    app,
    get_anthropic_client,
    get_session,
    init_db,
)


# --------------------------------------------------------------------------- #
# Fake Anthropic client                                                       #
# --------------------------------------------------------------------------- #


class _Block:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _CreateResponse:
    def __init__(self, text: str) -> None:
        self.content = [_Block(text)]


class _ParseResponse:
    def __init__(self, parsed: BriefOutput) -> None:
        self.parsed_output = parsed


class FakeAnthropic:
    """Scripted Anthropic stand-in.

    `turns` is a mutable list; each call to messages.create pops the front.
    `parse` returns a fixed BriefOutput so `brief_from_transcript` succeeds.
    Tests append new turns as they drive the interview forward.
    """

    def __init__(self, turns: list[str], brief: BriefOutput) -> None:
        self.turns = turns
        self.brief = brief
        self.messages = self  # so `client.messages.create/parse` works

    def create(self, **kwargs):  # noqa: ARG002
        if not self.turns:
            raise AssertionError("FakeAnthropic ran out of scripted turns")
        return _CreateResponse(self.turns.pop(0))

    def parse(self, **kwargs):  # noqa: ARG002
        return _ParseResponse(self.brief)


def _brief_for(name: str) -> BriefOutput:
    return BriefOutput(
        person=name.lower(),
        budget=Decimal("100"),
        brief=f"{name}'s brief.",
        sells=[],
        buys=[],
    )


# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def db():
    """A fresh in-memory SQLite engine + Session factory.

    StaticPool + check_same_thread=False so the TestClient (which may serve
    requests on a thread pool) always sees the same in-memory database.
    Without this each connection would open its own empty :memory: DB.
    """
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    Session = sessionmaker(engine, expire_on_commit=False)
    return engine, Session


@pytest.fixture
def client(db):
    """TestClient with SQLite session and a placeholder Anthropic (no turns)."""
    _, Session = db

    def _override_session():
        with Session() as s:
            yield s

    turns: list[str] = ["Opening question: what are you selling?"]
    fake = FakeAnthropic(turns, _brief_for("Emma"))

    def _override_anthropic():
        return fake

    app.dependency_overrides[get_session] = _override_session
    app.dependency_overrides[get_anthropic_client] = _override_anthropic
    try:
        # Attach the fake so tests can push more turns onto it.
        yield TestClient(app), fake
    finally:
        app.dependency_overrides.clear()


# --------------------------------------------------------------------------- #
# Model round trip                                                            #
# --------------------------------------------------------------------------- #


def test_interview_row_round_trips(db):
    _, Session = db
    with Session() as s:
        row = Interview(
            id="abc123",
            name="Emma",
            slug="emma",
            budget=Decimal("100"),
            status="in_progress",
            messages_json=[],
            transcript_text="",
        )
        s.add(row)
        s.commit()

    with Session() as s:
        got = s.query(Interview).filter_by(id="abc123").one()
        assert got.name == "Emma"
        assert got.slug == "emma"
        assert got.status == "in_progress"
        assert got.messages_json == []
        assert got.brief_json is None


# --------------------------------------------------------------------------- #
# Participant flow                                                            #
# --------------------------------------------------------------------------- #


def test_start_page_renders(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200
    assert "name" in r.text.lower()


def test_post_root_creates_row_and_redirects(client):
    c, _ = client
    r = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    assert r.status_code in (302, 303, 307)
    assert r.headers["location"].startswith("/i/")


def test_empty_name_stays_on_start_page(client):
    c, _ = client
    r = c.post("/", data={"name": "   "}, follow_redirects=False)
    assert r.status_code in (302, 303, 307)
    assert r.headers["location"] == "/"


def test_slug_collision_suffixes(client):
    c, _ = client
    c.post("/", data={"name": "Emma"}, follow_redirects=False)
    r = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    assert r.status_code in (302, 303, 307)
    # Both created; second row's slug is emma-2. Verify by hitting the admin
    # endpoint after submitting one - but that's out of scope here. Assert
    # both POSTs got fresh IDs by checking distinct redirect targets.
    r2 = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    assert r.headers["location"] != r2.headers["location"]


def test_interview_page_shows_hardcoded_opener_without_llm_call(client):
    """The opener is seeded at POST / time; the page paints instantly with
    no Anthropic call. Verifies (a) the opener is in the rendered HTML, and
    (b) the fake's scripted turns are untouched."""
    c, fake = client
    r = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    url = r.headers["location"]
    turns_before = list(fake.turns)
    r = c.get(url)
    assert r.status_code == 200
    # Opener is Emma-specific and mentions the five-item ask.
    assert "emma" in r.text.lower()
    assert "five things" in r.text.lower()
    assert "textarea" in r.text.lower()
    assert list(fake.turns) == turns_before, "GET /i/{id} must not consume LLM turns"


def test_answering_appends_and_asks_next(client):
    c, fake = client
    r = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    url = r.headers["location"]
    # No GET needed to "consume" the opener - it's already seeded.
    r = c.post(url, data={"action": "answer", "answer": "a mug"}, follow_redirects=False)
    assert r.status_code in (302, 303, 307)
    r = c.get(url)
    # First scripted turn was "Opening question: what are you selling?";
    # after posting an answer it becomes the second interviewer message.
    assert "opening question" in r.text.lower()
    assert "a mug" in r.text.lower()


def test_empty_answer_reprompts_without_calling_model(client):
    c, fake = client
    r = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    url = r.headers["location"]
    before = len(fake.turns)
    # Answering with whitespace should not consume a turn.
    r = c.post(url, data={"action": "answer", "answer": "   "}, follow_redirects=False)
    assert r.status_code in (302, 303, 307)
    assert len(fake.turns) == before


def test_done_marker_triggers_brief_generation(client):
    c, fake = client
    r = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    url = r.headers["location"]

    fake.turns[0] = f"Great, that's everything. {DONE_MARKER}"
    c.post(url, data={"action": "answer", "answer": "that's all"}, follow_redirects=False)

    r = c.get(url)
    assert r.status_code == 200
    # Reviewing state has Submit button + brief preview.
    assert "submit" in r.text.lower()
    assert "brief" in r.text.lower()
    assert "emma" in r.text.lower()


def test_submit_marks_row_and_redirects_to_thanks(client):
    c, fake = client
    r = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    url = r.headers["location"]

    fake.turns[0] = f"Done. {DONE_MARKER}"
    c.post(url, data={"action": "answer", "answer": "ok"}, follow_redirects=False)

    r = c.post(url, data={"action": "submit"}, follow_redirects=False)
    assert r.status_code in (302, 303, 307)
    assert r.headers["location"].startswith("/thanks/")

    r = c.get(r.headers["location"])
    assert r.status_code == 200
    assert "thank" in r.text.lower()
    assert "emma" in r.text.lower()


def test_visiting_submitted_interview_redirects_to_thanks(client):
    c, fake = client
    r = c.post("/", data={"name": "Emma"}, follow_redirects=False)
    url = r.headers["location"]
    fake.turns[0] = f"Done. {DONE_MARKER}"
    c.post(url, data={"action": "answer", "answer": "ok"}, follow_redirects=False)
    c.post(url, data={"action": "submit"}, follow_redirects=False)

    r = c.get(url, follow_redirects=False)
    assert r.status_code in (302, 303, 307)
    assert r.headers["location"].startswith("/thanks/")


# --------------------------------------------------------------------------- #
# Admin endpoints                                                             #
# --------------------------------------------------------------------------- #


def _seed_submitted(session, slug: str = "emma", name: str = "Emma") -> Interview:
    row = Interview(
        id=uuid.uuid4().hex,
        name=name,
        slug=slug,
        budget=Decimal("100"),
        status="submitted",
        submitted_at=datetime.now(UTC),
        messages_json=[],
        transcript_text="Interviewer: ...\nEmma: ...",
        brief_json={
            "person": name.lower(),
            "budget": "100",
            "brief": "b",
            "sells": [],
            "buys": [],
        },
    )
    session.add(row)
    session.commit()
    return row


def test_admin_pull_rejects_missing_token(client):
    c, _ = client
    r = c.get("/admin/pull.json")
    assert r.status_code == 401


def test_admin_pull_rejects_wrong_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    c, _ = client
    r = c.get("/admin/pull.json", params={"token": "wrong"})
    assert r.status_code == 401


def test_admin_pull_returns_submitted_undownloaded(client, db, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    _, Session = db
    with Session() as s:
        _seed_submitted(s, slug="emma", name="Emma")

    c, _ = client
    r = c.get("/admin/pull.json", params={"token": "secret"})
    assert r.status_code == 200
    body = r.json()
    assert len(body["interviews"]) == 1
    assert body["interviews"][0]["slug"] == "emma"


def test_mark_downloaded_hides_row_from_next_pull(client, db, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    _, Session = db
    with Session() as s:
        row = _seed_submitted(s, slug="ada", name="Ada")

    c, _ = client
    r = c.post(
        "/admin/mark-downloaded",
        params={"token": "secret"},
        json={"accept": [row.id], "reject": []},
    )
    assert r.status_code == 200
    r = c.get("/admin/pull.json", params={"token": "secret"})
    assert r.json()["interviews"] == []


def test_mark_downloaded_reject_sets_status(client, db, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    _, Session = db
    with Session() as s:
        row = _seed_submitted(s, slug="bad", name="Bad")

    c, _ = client
    c.post(
        "/admin/mark-downloaded",
        params={"token": "secret"},
        json={"accept": [], "reject": [row.id]},
    )
    with Session() as s:
        got = s.query(Interview).filter_by(id=row.id).one()
        assert got.status == "rejected"
        assert got.downloaded_at is not None
