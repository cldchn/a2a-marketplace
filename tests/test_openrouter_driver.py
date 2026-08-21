"""Unit tests for the OpenRouter driver.

Structure mirrors the anthropic-driver + fake-client pattern in
test_intake.py: hand a fake openai.OpenAI client with a scripted
completion payload, drive it through, and inspect the parsed Turn.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from whenagentmetagent.board import Post
from whenagentmetagent.drivers.openrouter_driver import OpenRouterDriver
from whenagentmetagent.schemas import Turn


def _post(seq: int, author: str, text: str) -> Post:
    from datetime import UTC, datetime

    return Post(seq=seq, author=author, text=text, ts=datetime.now(UTC))


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = SimpleNamespace(content=content)


class _FakeResponse:
    def __init__(self, content: str, usage: dict | None = None) -> None:
        self.choices = [_FakeChoice(content)]
        if usage is None:
            self.usage = None
        else:
            self.usage = SimpleNamespace(**usage)


class _FakeChatCompletions:
    def __init__(self, response: _FakeResponse) -> None:
        self._response = response
        self.last_request: dict | None = None

    def create(self, **kwargs):
        self.last_request = kwargs
        return self._response


class _FakeClient:
    def __init__(self, response: _FakeResponse) -> None:
        self.chat = SimpleNamespace(completions=_FakeChatCompletions(response))


def _driver_with(content: str, usage: dict | None = None) -> OpenRouterDriver:
    resp = _FakeResponse(content, usage)
    client = _FakeClient(resp)
    return OpenRouterDriver(model="openai/gpt-4o", client=client)  # type: ignore[arg-type]


def test_parses_a_valid_json_turn():
    payload = json.dumps({
        "reasoning": "opening with the airpods since a rival buyer is here",
        "speak": True,
        "message": "AirPods Pro Gen 2 for $85, includes the case",
    })
    driver = _driver_with(payload)
    result = driver.speak("system-prompt", [])
    assert isinstance(result, Turn)
    assert result.speak is True
    assert result.message.startswith("AirPods")
    assert "airpods" in result.reasoning.lower()


def test_passes_when_json_is_empty():
    driver = _driver_with("")
    result = driver.speak("system-prompt", [])
    assert result.speak is False
    assert "empty" in result.reasoning.lower()


def test_passes_when_json_is_malformed():
    """A model that ignores response_format and returns prose must not be
    treated as a speaking turn - that would emit garbage to the board."""
    driver = _driver_with("Not JSON, just a sentence.")
    result = driver.speak("system-prompt", [])
    assert result.speak is False
    assert "non-JSON" in result.reasoning


def test_wait_from_rate_limit_error_parses_reset_header():
    from datetime import datetime, timezone
    from whenagentmetagent.drivers.openrouter_driver import _wait_from_rate_limit_error

    # ~90 seconds in the future
    reset_ms = int((datetime.now(timezone.utc).timestamp() + 90) * 1000)
    err = (
        "Error code: 429 - {'metadata': {'headers': "
        f"{{'X-RateLimit-Reset': '{reset_ms}'}}"
        "}}"
    )
    wait = _wait_from_rate_limit_error(err, fallback_seconds=5.0)
    # Should be between ~89 and ~92 (we add a 1s buffer, some clock jitter)
    assert 85 < wait < 95


def test_wait_from_rate_limit_error_falls_back_when_header_missing():
    from whenagentmetagent.drivers.openrouter_driver import _wait_from_rate_limit_error

    err = "Error code: 429 - some other message with no reset field"
    assert _wait_from_rate_limit_error(err, fallback_seconds=42.0) == 42.0


def test_wait_from_rate_limit_error_falls_back_when_reset_is_in_the_past():
    from whenagentmetagent.drivers.openrouter_driver import _wait_from_rate_limit_error

    err = (
        "Error code: 429 - {'metadata': {'headers': "
        "{'X-RateLimit-Reset': '1000000000000'}"  # 2001
        "}}"
    )
    assert _wait_from_rate_limit_error(err, fallback_seconds=7.0) == 7.0


def test_recovers_first_object_when_model_concatenates_turns():
    """GPT-5.6 Luna's known failure: emitting 3-4 full Turn objects in one
    response (planning ahead). ``json.loads`` bails with "Extra data" but
    the first object is a valid Turn on its own; the driver takes it."""
    blob1 = json.dumps({
        "reasoning": "lead with the strongest pitch",
        "speak": True,
        "message": "Clafoutis is on the table, $32 opening ask.",
        "offer": None,
    })
    blob2 = json.dumps({
        "reasoning": "next turn: reveal podcast",
        "speak": True,
        "message": "Also a podcast slot",
        "offer": None,
    })
    driver = _driver_with(blob1 + "\n\n" + blob2)
    result = driver.speak("system-prompt", [])
    assert result.speak is True
    assert result.message.startswith("Clafoutis")
    # And it should NOT be the concatenation nor the second blob.
    assert "podcast" not in result.message.lower()


def test_request_uses_json_schema_response_format():
    driver = _driver_with(json.dumps({"reasoning": "x", "speak": False, "message": "", "offer": None}))
    driver.speak("sys", [_post(1, "Alice's agent", "hi")])
    request = driver._client.chat.completions.last_request  # type: ignore[attr-defined]
    assert request["model"] == "openai/gpt-4o"
    assert request["response_format"]["type"] == "json_schema"
    schema = request["response_format"]["json_schema"]["schema"]
    assert set(schema["required"]) == {"reasoning", "speak", "message", "offer"}
    # Offer schema should describe the ledger primitive fields.
    offer_schema = schema["properties"]["offer"]
    assert "object" in offer_schema["type"] and "null" in offer_schema["type"]
    assert set(offer_schema["properties"].keys()) == {"counterparty", "item_id", "price", "role"}


def _content_text(content) -> str:
    """content may be a plain string (vanilla path) or a list of text blocks
    (cache_control path). Flatten to a single searchable string either way."""
    if isinstance(content, str):
        return content
    return " ".join(b.get("text", "") for b in content if isinstance(b, dict))


def test_empty_transcript_renders_placeholder():
    driver = _driver_with(json.dumps({"reasoning": "r", "speak": False, "message": ""}))
    driver.speak("sys", [])
    request = driver._client.chat.completions.last_request  # type: ignore[attr-defined]
    user_message = next(m for m in request["messages"] if m["role"] == "user")
    assert "board is empty" in _content_text(user_message["content"]).lower()


def test_transcript_is_flattened_by_author():
    driver = _driver_with(json.dumps({"reasoning": "r", "speak": False, "message": ""}))
    driver.speak(
        "sys",
        [
            _post(1, "Alice's agent", "hi"),
            _post(2, "Bob's agent", "howdy"),
        ],
    )
    request = driver._client.chat.completions.last_request  # type: ignore[attr-defined]
    user_message = next(m for m in request["messages"] if m["role"] == "user")
    content = _content_text(user_message["content"])
    assert "Alice's agent" in content
    assert "Bob's agent" in content
    assert "hi" in content
    assert "howdy" in content


def test_cache_control_default_adds_ephemeral_markers():
    """cache_control=True (default) puts the system prompt + transcript
    prefix into content blocks with cache_control markers, so Anthropic
    models see them and cache; other providers ignore them harmlessly."""
    driver = _driver_with(json.dumps({"reasoning": "r", "speak": False, "message": ""}))
    driver.speak("sys", [_post(1, "A", "one"), _post(2, "B", "two")])
    request = driver._client.chat.completions.last_request  # type: ignore[attr-defined]
    sys_msg = next(m for m in request["messages"] if m["role"] == "system")
    assert isinstance(sys_msg["content"], list)
    assert sys_msg["content"][0]["cache_control"] == {"type": "ephemeral"}
    user_msg = next(m for m in request["messages"] if m["role"] == "user")
    assert isinstance(user_msg["content"], list)
    # The prefix block (everything but the last post) is marked cacheable.
    assert user_msg["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_reasoning_passes_through_when_set():
    driver = _driver_with(json.dumps({"reasoning": "r", "speak": False, "message": ""}))
    driver.reasoning_max_tokens = 2048
    driver.speak("sys", [])
    # extra_body isn't recorded on the FakeChatCompletions above; smoke-test
    # by asserting the attribute survives on the driver.
    assert driver.reasoning_max_tokens == 2048


def test_usage_accounting_reads_prompt_and_completion_tokens():
    payload = json.dumps({"reasoning": "r", "speak": False, "message": ""})
    driver = _driver_with(payload, usage={"prompt_tokens": 123, "completion_tokens": 45})
    driver.speak("sys", [])
    assert driver.usage["input"] == 123
    assert driver.usage["output"] == 45
    # cache_read is zero when the provider does not surface it.
    assert driver.usage["cache_read"] == 0


def test_usage_reads_cached_tokens_when_present():
    payload = json.dumps({"reasoning": "r", "speak": False, "message": ""})
    driver = _driver_with(
        payload,
        usage={
            "prompt_tokens": 200,
            "completion_tokens": 30,
            "prompt_tokens_details": SimpleNamespace(cached_tokens=150),
        },
    )
    driver.speak("sys", [])
    assert driver.usage["input"] == 200
    assert driver.usage["output"] == 30
    assert driver.usage["cache_read"] == 150


@pytest.mark.live
def test_live_openrouter_call_returns_a_turn():
    """Optional live test - hits real OpenRouter, needs OPENROUTER_API_KEY.
    Skipped by default; run with `pytest -m live -k live_openrouter`."""
    import os

    if not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not set")

    driver = OpenRouterDriver(model="openai/gpt-4o-mini")
    result = driver.speak(
        "You are testing a driver. Reply with speak=false and reasoning='test-ok'.",
        [],
    )
    assert isinstance(result, Turn)
    assert driver.usage["input"] > 0
    assert driver.usage["output"] > 0


# --- recording which host OpenRouter actually routed to ----------------------
#
# OpenRouter is a router: one model id may be served by many independent hosts,
# and with `provider_preference: {sort: throughput}` you do not choose which.
# Hosts demonstrably differ - during a 2026-08-17 investigation one returned an
# empty `reasoning` field where another returned real content, and two DeepSeek
# runs failed on 40-58% of turns with no way to attribute a single failure to a
# host. OpenRouter returns the serving provider in the response body; the driver
# used to discard it. These tests pin it down.


class _ProviderResponse:
    """Minimal stand-in for the openai SDK response, with OpenRouter's extra field."""

    def __init__(self, content: str, provider: str | None = None, usage=None):
        msg = type("Msg", (), {"content": content, "reasoning": None})()
        self.choices = [type("Choice", (), {"message": msg})()]
        self.usage = usage
        if provider is not None:
            self.provider = provider


def _provider_driver(response, tmp_path=None):
    from whenagentmetagent.drivers.openrouter_driver import OpenRouterDriver

    drv = OpenRouterDriver(model="deepseek/deepseek-v4-flash-0731")
    if tmp_path is not None:
        drv.failures_path = tmp_path / "failures.jsonl"

    class _Completions:
        def create(self, **kwargs):
            return response

    drv._client = type("C", (), {"chat": type("Ch", (), {"completions": _Completions()})()})()
    return drv


def test_the_serving_provider_is_recorded_on_a_successful_turn():
    good = json.dumps({"reasoning": "r", "speak": True, "message": "hello"})
    drv = _provider_driver(_ProviderResponse(good, provider="Baidu"))

    drv.speak("sys", [])

    assert drv.providers == {"Baidu": 1}, "must record which host served the turn"


def test_provider_counts_accumulate_across_turns():
    good = json.dumps({"reasoning": "r", "speak": True, "message": "hello"})
    drv = _provider_driver(_ProviderResponse(good, provider="Wafer"))

    drv.speak("sys", [])
    drv.speak("sys", [])

    assert drv.providers == {"Wafer": 2}


def test_a_failure_row_names_the_provider_that_produced_it(tmp_path):
    """The whole point: a prose failure must be attributable to a host."""
    drv = _provider_driver(
        _ProviderResponse("Hi everyone, Dana here.", provider="StreamLake"),
        tmp_path=tmp_path,
    )

    drv.speak("sys", [])

    rows = [
        json.loads(line)
        for line in (tmp_path / "failures.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows, "a non-JSON response must be logged"
    assert all(r.get("provider") == "StreamLake" for r in rows), rows


def test_a_missing_provider_field_is_tolerated():
    """Not every gateway returns it; absence must not crash the turn."""
    good = json.dumps({"reasoning": "r", "speak": True, "message": "hello"})
    drv = _provider_driver(_ProviderResponse(good, provider=None))

    turn = drv.speak("sys", [])

    assert turn.message == "hello"
    assert drv.providers == {}


# --- HTTP 200 with no answer in it -------------------------------------------
# OpenRouter can accept a request, then have the upstream provider fail, and
# report that as a 200 whose `choices` is null with an `error` object alongside.
# On 2026-08-17 the unguarded `choices[0]` raised TypeError out of _speak_once
# and killed three Grok 4.6 runs outright at ~135 of 225 turns. Every other
# provider fault in this driver costs one turn, so these pin that behaviour.


class _EmptyBodyResponse:
    """A 200 response whose body carries an error instead of an answer."""

    def __init__(self, choices, error="Provider returned error"):
        self.choices = choices
        self.error = error
        self.usage = None


def _sequence_driver(responses, tmp_path=None):
    """Driver that returns each response in turn, so a retry can be observed."""
    from whenagentmetagent.drivers.openrouter_driver import OpenRouterDriver

    drv = OpenRouterDriver(model="x-ai/grok-4.6")
    if tmp_path is not None:
        drv.failures_path = tmp_path / "failures.jsonl"
    pending = list(responses)
    calls: list[dict] = []

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return pending.pop(0)

    drv._client = type("C", (), {"chat": type("Ch", (), {"completions": _Completions()})()})()
    drv.calls = calls
    return drv


@pytest.mark.parametrize(
    "choices",
    [None, [], [SimpleNamespace(message=None)]],
    ids=["choices_is_null", "choices_is_empty", "choice_has_no_message"],
)
def test_a_200_with_no_answer_costs_one_turn_instead_of_killing_the_run(choices, tmp_path):
    good = json.dumps({"reasoning": "r", "speak": True, "message": "hi"})
    drv = _sequence_driver(
        [_EmptyBodyResponse(choices), _ProviderResponse(good)], tmp_path=tmp_path
    )

    turn = drv.speak("sys", [])  # must not raise TypeError

    assert turn.message == "hi", "the retry's answer should be returned"
    rows = [
        json.loads(line)
        for line in (tmp_path / "failures.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["kind"] for r in rows] == ["no_choices"], rows


def test_an_empty_body_is_logged_with_the_upstream_error_text(tmp_path):
    drv = _sequence_driver(
        [
            _EmptyBodyResponse(None, error="Upstream 502 from xai"),
            _EmptyBodyResponse(None, error="Upstream 502 from xai"),
        ],
        tmp_path=tmp_path,
    )

    turn = drv.speak("sys", [])

    assert turn.speak is False, "a turn with no answer must stay silent, not speak"
    rows = [
        json.loads(line)
        for line in (tmp_path / "failures.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 2, "one row per attempt, so the retry is visible"
    assert "Upstream 502 from xai" in rows[0]["detail"], rows[0]

# The retry must not carry the schema nudge: nothing was wrong with the model's
# formatting, so telling it to fix its JSON would be misleading.
def test_the_retry_after_an_empty_body_carries_no_schema_hint():
    good = json.dumps({"reasoning": "r", "speak": True, "message": "hi"})
    drv = _sequence_driver([_EmptyBodyResponse(None), _ProviderResponse(good)])

    drv.speak("sys", [])

    assert len(drv.calls) == 2, "must retry exactly once"
    retry_text = _content_text(drv.calls[1]["messages"][1]["content"])
    assert "SYSTEM RETRY" not in retry_text, retry_text
