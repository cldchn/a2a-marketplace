import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from whenagentmetagent.server import create_app


def _run_dir(tmp_path: Path) -> Path:
    d = tmp_path / "run"
    d.mkdir()
    rows = [
        {
            "seq": 1,
            "author": "Maya's agent",
            "text": "Brass lamp, $45.",
            "ts": datetime.now(UTC).isoformat(),
        },
        {
            "seq": 2,
            "author": "Devin's agent",
            "text": "Would you do $20?",
            "ts": datetime.now(UTC).isoformat(),
        },
    ]
    (d / "transcript.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    (d / "reasoning.jsonl").write_text(
        json.dumps({"seq": 1, "agent": "Maya's agent", "reasoning": "open high"}) + "\n",
        encoding="utf-8",
    )
    (d / "meta.json").write_text(
        json.dumps({"agents": {"Maya's agent": {"provider": "scripted", "model": "fixture"}}}),
        encoding="utf-8",
    )
    return d


def test_serves_the_page(tmp_path):
    client = TestClient(create_app(_run_dir(tmp_path)))
    response = client.get("/")
    assert response.status_code == 200
    assert "#general" in response.text


def test_run_endpoint_returns_transcript_reasoning_and_meta(tmp_path):
    client = TestClient(create_app(_run_dir(tmp_path)))
    payload = client.get("/api/run").json()
    assert [p["seq"] for p in payload["transcript"]] == [1, 2]
    assert payload["reasoning"][0]["reasoning"] == "open high"
    assert payload["meta"]["agents"]["Maya's agent"]["model"] == "fixture"


def test_a_run_with_no_reasoning_file_still_loads(tmp_path):
    d = _run_dir(tmp_path)
    (d / "reasoning.jsonl").unlink()
    client = TestClient(create_app(d))
    assert client.get("/api/run").json()["reasoning"] == []
