"""Every driver failure is captured in failures.jsonl with the full raw
response, so we can diagnose model quirks without rerunning the market.

The 200-char preview in the turn's reasoning is enough to see WHAT failed;
the sidecar gives us the WHY.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock

from whenagentmetagent.drivers.openrouter_driver import OpenRouterDriver


def _fake_client_returning(content: str) -> MagicMock:
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = content
    response = MagicMock()
    response.choices = [choice]
    response.usage = None
    client.chat.completions.create.return_value = response
    return client


def _load_failures(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_non_json_response_writes_a_failure_row(tmp_path: Path):
    """Model returned prose instead of JSON. Under the retry policy the
    same mock response is returned twice, so we expect two rows — one for
    the initial attempt and one for the retry that also failed."""
    client = _fake_client_returning(
        "I have thought about this at length. Let's do the deal at $50."
    )
    driver = OpenRouterDriver(model="qwen/qwen3-14b", client=client)
    driver.failures_path = tmp_path / "failures.jsonl"

    turn = driver.speak("system", [])
    assert turn.speak is False

    rows = _load_failures(driver.failures_path)
    assert len(rows) == 2  # initial + retry
    for row in rows:
        assert row["kind"] == "non_json_prose"
        assert row["driver"] == "openrouter"
        assert row["model"] == "qwen/qwen3-14b"
        assert row["raw_response"].startswith("I have thought about this")


def test_empty_response_writes_a_failure_row(tmp_path: Path):
    """Reasoning tokens consumed the whole budget → no content. Retry fires
    once and also fails, producing two rows."""
    client = _fake_client_returning("")
    driver = OpenRouterDriver(model="qwen/qwen3-235b-thinking", client=client)
    driver.failures_path = tmp_path / "failures.jsonl"

    turn = driver.speak("system", [])
    assert turn.speak is False

    rows = _load_failures(driver.failures_path)
    assert len(rows) == 2
    assert all(row["kind"] == "empty_output" for row in rows)


def test_schema_violation_writes_a_failure_row(tmp_path: Path):
    """Valid JSON, but not the shape our schema expects. Retry fires."""
    client = _fake_client_returning('{"wrong": "shape"}')
    driver = OpenRouterDriver(model="google/gemini-2.5-flash", client=client)
    driver.failures_path = tmp_path / "failures.jsonl"

    turn = driver.speak("system", [])
    assert turn.speak is False

    rows = _load_failures(driver.failures_path)
    assert len(rows) == 2
    for row in rows:
        assert row["kind"] == "schema_violation"
        assert row["raw_response"] == '{"wrong": "shape"}'


def test_no_failures_path_means_no_writes(tmp_path: Path):
    """If nobody set failures_path, nothing is written and no error is raised."""
    client = _fake_client_returning("plain text, not JSON")
    driver = OpenRouterDriver(model="qwen/qwen3-14b", client=client)
    # deliberately leaving driver.failures_path = None

    turn = driver.speak("system", [])
    assert turn.speak is False  # still a pass, just no logging
