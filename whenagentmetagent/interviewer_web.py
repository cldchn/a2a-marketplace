"""Web app that collects marketplace interviews.

One FastAPI module. Imports `whenagentmetagent.intake` directly so the interviewer
prompt, follow-up probe, and brief generator are shared with the CLI - no
duplicated prompts, no drift. Postgres in production (Supabase, via
Railway's `DATABASE_URL` env), SQLite for tests. Schema is a single
CREATE TABLE IF NOT EXISTS on startup; no Alembic.

Admin endpoints are gated by a URL-token query param compared with
`secrets.compare_digest` against `ADMIN_TOKEN` env. Chosen over HTTPBasic
because it makes `curl` / the CLI pull one line, and the threat model
(coworkers who know or do not know the token) is the same either way.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import anthropic
import markdown as _markdown
from fastapi import Depends, FastAPI, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sqlalchemy import Engine, String, and_, create_engine, or_
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.types import JSON, DateTime, Numeric

from whenagentmetagent.intake import (
    DONE_MARKER,
    INTERVIEWER_MODEL,
    INTERVIEWER_SYSTEM,
    brief_from_transcript,
)

# Hardcoded opener that gets seeded into messages_json when the row is
# created. Two reasons: (1) no LLM roundtrip on the first pageview, so the
# interview feels instant after entering the name; (2) the opener is the
# most stable part of the interview - "$100, five things, no check-back,
# 12-15 minutes" is not a place we want model creativity. The LLM takes
# over from turn 2 (the participant's first answer) with this message
# already in its context.
OPENER_TEMPLATE = """\
Nice to meet you, {name} 👋 I'm your agent representing you in the marketplace. This will take about **15 minutes** to fill out.

To start, **what are the five things you'd be willing to part with?**
"""

# --------------------------------------------------------------------------- #
# DB                                                                          #
# --------------------------------------------------------------------------- #


class Base(DeclarativeBase):
    pass


class Interview(Base):
    __tablename__ = "interviews"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    slug: Mapped[str] = mapped_column(String, nullable=False, index=True)
    budget: Mapped[Decimal] = mapped_column(
        Numeric, nullable=False, default=Decimal("100")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(UTC), nullable=False
    )
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    downloaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(String, nullable=False, default="in_progress")
    messages_json: Mapped[list[Any]] = mapped_column(JSON, nullable=False, default=list)
    transcript_text: Mapped[str] = mapped_column(String, nullable=False, default="")
    brief_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)


def _build_engine() -> Engine:
    url = os.environ.get("DATABASE_URL", "sqlite:///:memory:")
    # Railway/Supabase sometimes ship DATABASE_URL as postgres://; SQLAlchemy
    # needs an explicit driver. Rewrite to psycopg (v3).
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql+psycopg://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return create_engine(url, future=True)


engine: Engine = _build_engine()
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def init_db(target_engine: Engine | None = None) -> None:
    """Create tables. Idempotent."""
    Base.metadata.create_all(target_engine or engine)


def get_session():
    """FastAPI dependency yielding a session and closing on exit."""
    with SessionLocal() as session:
        yield session


def get_anthropic_client() -> anthropic.Anthropic:
    """FastAPI dependency. Tests override this with a scripted fake."""
    return anthropic.Anthropic()


# --------------------------------------------------------------------------- #
# App                                                                         #
# --------------------------------------------------------------------------- #


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="whenagentmetagent interviewer", lifespan=_lifespan)

TEMPLATES = Jinja2Templates(
    directory=str(Path(__file__).parent / "interviewer_web_templates")
)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def slugify(name: str, session: Session) -> str:
    """Kebab-case the name; suffix -2, -3, ... on collision."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "person"
    slug = base
    n = 2
    while session.query(Interview).filter_by(slug=slug).first() is not None:
        slug = f"{base}-{n}"
        n += 1
    return slug


def _ask_interviewer(client: anthropic.Anthropic, messages: list[dict]) -> str:
    """One call to the interviewer LLM. Returns the assistant text.

    The system prompt is marked with cache_control so turn 2+ hits the
    5-minute ephemeral cache - a noticeable latency win on a long prompt.
    """
    payload = messages or [{"role": "user", "content": "Please begin."}]
    r = client.messages.create(
        model=INTERVIEWER_MODEL,
        max_tokens=8000,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": INTERVIEWER_SYSTEM,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=payload,
    )
    return "".join(b.text for b in r.content if b.type == "text")


def _load_or_404(session: Session, interview_id: str) -> Interview:
    row = session.query(Interview).filter_by(id=interview_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="interview not found")
    return row


def _render_interviewer_markdown(text: str) -> str:
    """Render the interviewer's markdown-formatted questions to HTML.

    The interviewer prompt emits bold, bullets, and the occasional heading;
    without conversion those render as literal asterisks and dashes. Only
    applied to assistant messages (trusted LLM); user answers pass through
    Jinja's autoescape as plaintext.
    """
    return _markdown.markdown(text, extensions=["extra", "sane_lists"])


def _transcript_pairs(row: Interview) -> list[dict]:
    """Render messages_json as template-friendly pairs.

    Interviewer messages get their markdown rendered to HTML (marked safe in
    the template). Participant answers stay plaintext.
    """
    pairs = []
    for msg in row.messages_json:
        role = "interviewer" if msg["role"] == "assistant" else "you"
        content = msg.get("content", "")
        text = content if isinstance(content, str) else ""
        text = text.replace(DONE_MARKER, "").strip()
        if not text:
            continue
        entry = {"role": role, "text": text}
        if role == "interviewer":
            entry["html"] = _render_interviewer_markdown(text)
        pairs.append(entry)
    return pairs


def _last_assistant(row: Interview) -> str | None:
    return next(
        (m["content"] for m in reversed(row.messages_json) if m["role"] == "assistant"),
        None,
    )


def _view_state(row: Interview) -> str:
    """Which state the interview.html template should render."""
    if row.submitted_at is not None:
        return "submitted"
    last = _last_assistant(row)
    if last is not None and DONE_MARKER in last and row.brief_json is not None:
        return "reviewing"
    return "answering"


def _require_token(token: str) -> None:
    expected = os.environ.get("ADMIN_TOKEN", "")
    if expected == "" or not secrets.compare_digest(token or "", expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="bad token"
        )


# --------------------------------------------------------------------------- #
# Participant routes                                                          #
# --------------------------------------------------------------------------- #


@app.get("/", response_class=HTMLResponse)
def start_page(request: Request):
    return TEMPLATES.TemplateResponse(request, "start.html", {})


@app.post("/")
def start_submit(
    name: str = Form(...),
    session: Session = Depends(get_session),
):
    clean = name.strip()
    if not clean:
        return RedirectResponse("/", status_code=303)
    slug = slugify(clean, session)
    opener = OPENER_TEMPLATE.format(name=clean)
    row = Interview(
        id=uuid.uuid4().hex,
        name=clean,
        slug=slug,
        budget=Decimal("100"),
        status="in_progress",
        # Seed the opener so the interview page loads instantly - no LLM
        # roundtrip. Written into both messages_json (LLM context) and
        # transcript_text (the audit artifact / brief-generation input),
        # matching the shape the CLI's run_interview produces.
        messages_json=[{"role": "assistant", "content": opener}],
        transcript_text=f"Interviewer: {opener}\n",
    )
    session.add(row)
    session.commit()
    return RedirectResponse(f"/i/{row.id}", status_code=303)


@app.get("/i/{interview_id}", response_class=HTMLResponse)
def interview_page(
    interview_id: str,
    request: Request,
    session: Session = Depends(get_session),
):
    """Render the interview page.

    No LLM call happens here - the opener is seeded during POST / so this
    page paints instantly. Subsequent LLM calls happen on POST /i/{id}
    when the participant submits an answer.
    """
    row = _load_or_404(session, interview_id)
    if row.submitted_at is not None:
        return RedirectResponse(f"/thanks/{row.id}", status_code=303)

    return TEMPLATES.TemplateResponse(
        request,
        "interview.html",
        {
            "row": row,
            "transcript_pairs": _transcript_pairs(row),
            "state": _view_state(row),
            "brief_pretty": json.dumps(row.brief_json, indent=2, default=str)
            if row.brief_json
            else "",
        },
    )


@app.post("/i/{interview_id}")
def interview_action(
    interview_id: str,
    action: str = Form(...),
    answer: str = Form(""),
    session: Session = Depends(get_session),
    client: anthropic.Anthropic = Depends(get_anthropic_client),
):
    row = _load_or_404(session, interview_id)

    if action == "answer":
        clean = answer.strip()
        if not clean:
            return RedirectResponse(f"/i/{row.id}", status_code=303)
        messages = list(row.messages_json)
        messages.append({"role": "user", "content": clean})
        assistant_text = _ask_interviewer(client, messages)
        messages.append({"role": "assistant", "content": assistant_text})
        row.messages_json = messages
        row.transcript_text += f"{row.name}: {clean}\nInterviewer: {assistant_text}\n"

        if DONE_MARKER in assistant_text and row.brief_json is None:
            person = brief_from_transcript(
                row.transcript_text, row.name, row.budget, client=client
            )
            row.brief_json = json.loads(person.model_dump_json())

        session.commit()
        return RedirectResponse(f"/i/{row.id}", status_code=303)

    if action == "submit":
        if row.brief_json is None:
            raise HTTPException(status_code=400, detail="brief not ready yet")
        row.status = "submitted"
        row.submitted_at = datetime.now(UTC)
        session.commit()
        return RedirectResponse(f"/thanks/{row.id}", status_code=303)

    raise HTTPException(status_code=400, detail=f"unknown action {action!r}")


@app.get("/thanks/{interview_id}", response_class=HTMLResponse)
def thanks_page(
    interview_id: str,
    request: Request,
    session: Session = Depends(get_session),
):
    row = _load_or_404(session, interview_id)
    return TEMPLATES.TemplateResponse(request, "thanks.html", {"row": row})


# --------------------------------------------------------------------------- #
# Admin routes                                                                #
# --------------------------------------------------------------------------- #


class MarkBody(BaseModel):
    accept: list[str]
    reject: list[str]


@app.get("/admin/pull.json")
def admin_pull_json(
    token: str = "",
    include_pending: bool = False,
    session: Session = Depends(get_session),
):
    """Return interviews ready to sync.

    Default: only rows the participant explicitly submitted. With
    include_pending=1, also returns in-progress rows whose brief has
    been generated (interviewer emitted DONE_MARKER and the brief was
    populated) but where the participant never clicked Submit. Rescues
    completed-but-not-submitted interviews.
    """
    _require_token(token)
    q = session.query(Interview).filter(Interview.downloaded_at.is_(None))
    if include_pending:
        q = q.filter(
            or_(
                Interview.status == "submitted",
                and_(
                    Interview.status == "in_progress",
                    Interview.brief_json.isnot(None),
                ),
            )
        )
    else:
        q = q.filter(Interview.status == "submitted")
    rows = q.all()
    return {
        "interviews": [
            {
                "id": r.id,
                "slug": r.slug,
                "name": r.name,
                "budget": str(r.budget),
                "transcript_text": r.transcript_text,
                "brief_json": r.brief_json,
            }
            for r in rows
        ]
    }


@app.post("/admin/mark-downloaded")
def admin_mark_downloaded(
    body: MarkBody,
    token: str = "",
    session: Session = Depends(get_session),
):
    _require_token(token)
    now = datetime.now(UTC)
    if body.accept:
        (
            session.query(Interview)
            .filter(Interview.id.in_(body.accept))
            .update({Interview.downloaded_at: now}, synchronize_session=False)
        )
    if body.reject:
        (
            session.query(Interview)
            .filter(Interview.id.in_(body.reject))
            .update(
                {Interview.status: "rejected", Interview.downloaded_at: now},
                synchronize_session=False,
            )
        )
    session.commit()
    return {"ok": True, "accepted": len(body.accept), "rejected": len(body.reject)}
