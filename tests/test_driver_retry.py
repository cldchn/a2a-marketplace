"""One retry per turn on schema failures and rate-limit errors.

Recovers roughly half the schema-adherence failures we saw in Qwen 14B
and Arcee Trinity without noticeably increasing cost — a retry only
fires when the first attempt already failed.
"""
import json as _json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from whenagentmetagent.drivers.openrouter_driver import OpenRouterDriver


def _client_returning_in_sequence(*contents: str) -> MagicMock:
    """Fake OpenAI client whose successive calls return the given contents."""
    client = MagicMock()
    responses = []
    for content in contents:
        choice = MagicMock()
        choice.message.content = content
        response = MagicMock()
        response.choices = [choice]
        response.usage = None
        responses.append(response)
    client.chat.completions.create.side_effect = responses
    return client


VALID_TURN_JSON = _json.dumps({
    "reasoning": "yes to the offer",
    "speak": False,
    "message": "",
    "offer": None,
})


def test_retry_on_non_json_recovers_when_second_attempt_is_valid(tmp_path: Path):
    """First attempt returns prose, second returns valid JSON. Turn is the
    valid one, not the failure fallback."""
    client = _client_returning_in_sequence(
        "definitely not JSON",
        VALID_TURN_JSON,
    )
    driver = OpenRouterDriver(model="qwen/qwen3-14b", client=client)
    driver.failures_path = tmp_path / "failures.jsonl"

    turn = driver.speak("system", [])
    assert turn.reasoning == "yes to the offer"
    assert turn.speak is False

    # One failure logged (the initial attempt); the retry succeeded so no
    # second row.
    rows = [_json.loads(l) for l in (tmp_path / "failures.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    assert rows[0]["kind"] == "non_json_prose"


def test_retry_on_empty_output_recovers(tmp_path: Path):
    """First attempt returns empty, second returns valid JSON."""
    client = _client_returning_in_sequence("", VALID_TURN_JSON)
    driver = OpenRouterDriver(model="google/gemini-2.5-flash", client=client)
    driver.failures_path = tmp_path / "failures.jsonl"

    turn = driver.speak("system", [])
    assert turn.reasoning == "yes to the offer"


def test_retry_only_fires_once(tmp_path: Path):
    """Never retry the retry - persistent failures surface, not silently
    burn budget. Two failures logged, both attempts made, then stop."""
    client = _client_returning_in_sequence("prose", "still prose")
    driver = OpenRouterDriver(model="qwen/qwen3-14b", client=client)
    driver.failures_path = tmp_path / "failures.jsonl"

    turn = driver.speak("system", [])
    assert turn.speak is False  # pass

    # Second call was made, but no third.
    assert client.chat.completions.create.call_count == 2


def test_retry_hint_is_appended_to_the_user_message(tmp_path: Path):
    """The retry attempt gets a stricter instruction so the model has a
    chance to correct itself. Without the hint, retrying the identical
    request wouldn't be much use."""
    client = _client_returning_in_sequence("prose", VALID_TURN_JSON)
    driver = OpenRouterDriver(model="qwen/qwen3-14b", client=client)
    driver.failures_path = tmp_path / "failures.jsonl"

    driver.speak("system", [])

    # Look at what was sent on attempt 2
    second_call_kwargs = client.chat.completions.create.call_args_list[1].kwargs
    messages = second_call_kwargs["messages"]
    user_content = messages[-1]["content"]
    # Retry hint is a distinctive uppercase marker
    if isinstance(user_content, list):
        combined = " ".join(block.get("text", "") for block in user_content)
    else:
        combined = user_content
    assert "SYSTEM RETRY" in combined


def test_no_retry_when_first_attempt_succeeds(tmp_path: Path):
    """The happy path is unchanged: one call, no retries, no failure rows."""
    client = _client_returning_in_sequence(VALID_TURN_JSON)
    driver = OpenRouterDriver(model="anthropic/claude-haiku-4.5", client=client)
    driver.failures_path = tmp_path / "failures.jsonl"

    turn = driver.speak("system", [])
    assert turn.reasoning == "yes to the offer"
    assert client.chat.completions.create.call_count == 1
    # failures.jsonl doesn't even exist if no failures were logged
    assert not (tmp_path / "failures.jsonl").exists()


def test_rate_limit_error_triggers_backoff_retry(tmp_path: Path):
    """403 / Key limit / 429 errors get a short backoff and one retry.

    Uses the openai SDK's PermissionDeniedError shape as it appeared in the
    Path B runs.
    """
    class PermissionDeniedError(Exception):
        pass

    successful_choice = MagicMock()
    successful_choice.message.content = VALID_TURN_JSON
    successful_response = MagicMock()
    successful_response.choices = [successful_choice]
    successful_response.usage = None

    client = MagicMock()
    client.chat.completions.create.side_effect = [
        PermissionDeniedError("Error code: 403 - Key limit exceeded (total limit)"),
        successful_response,
    ]

    # Skip the real sleep - we don't want tests to actually wait 5 seconds.
    from whenagentmetagent.drivers import openrouter_driver as odr
    original_backoff = odr.OpenRouterDriver._RATE_LIMIT_BACKOFF_SECONDS
    odr.OpenRouterDriver._RATE_LIMIT_BACKOFF_SECONDS = 0
    try:
        driver = OpenRouterDriver(model="anthropic/claude-opus-5", client=client)
        driver.failures_path = tmp_path / "failures.jsonl"
        turn = driver.speak("system", [])
    finally:
        odr.OpenRouterDriver._RATE_LIMIT_BACKOFF_SECONDS = original_backoff

    assert turn.reasoning == "yes to the offer"
    assert client.chat.completions.create.call_count == 2
