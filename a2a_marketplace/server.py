"""FastAPI app for the observer. Serves one static page plus JSON and SSE.

Replay mode reads a saved run directory and costs nothing, which is how the UI
gets built and iterated without spending money.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse

STATIC = Path(__file__).parent / "static"


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(run_dir: Path) -> FastAPI:
    app = FastAPI()

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/run")
    def run_payload() -> dict:
        return {
            "meta": _read_json(run_dir / "meta.json"),
            "transcript": _read_jsonl(run_dir / "transcript.jsonl"),
            "reasoning": _read_jsonl(run_dir / "reasoning.jsonl"),
            "deals": _read_json(run_dir / "deals.json").get("deals", []),
            "ledger": _read_json(run_dir / "ledger.json"),
        }

    @app.get("/api/events")
    async def events() -> StreamingResponse:
        async def stream():
            sent = 0
            while True:
                posts = _read_jsonl(run_dir / "transcript.jsonl")
                for post in posts[sent:]:
                    yield f"event: post\ndata: {json.dumps(post)}\n\n"
                sent = len(posts)
                yield ": keepalive\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app
