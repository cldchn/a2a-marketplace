"""OpenRouter driver.

One driver, hundreds of models: OpenRouter proxies OpenAI, Google, Meta,
Anthropic, DeepSeek, xAI, Mistral, and open-weight families behind a single
OpenAI-compatible endpoint. That means we can reuse the openai SDK against
`https://openrouter.ai/api/v1` and inherit structured output (JSON Schema),
tool use, and streaming for free.

Why this exists: the source study (Anthropic's Project Deal) compared only
Claude versions. The whole point of this project is comparing across model
FAMILIES - Claude vs. GPT vs. Gemini vs. DeepSeek - on the same brief.

Feature parity with the direct Anthropic path
----------------------------------------------
By default OpenRouter's OpenAI-shaped API skips two features that materially
affect market behavior: prompt caching and reasoning. Both can be turned on
via passthrough parameters.

- **Prompt caching**: `cache_control: {"type": "ephemeral"}` markers on
  message content blocks. Forwarded to Anthropic verbatim; ignored by OpenAI
  (which auto-caches instead) and by DeepSeek (which auto-caches too);
  ignored harmlessly by Google (Gemini needs a separate API we do not use).
  So marking is safe across the board.

- **Reasoning**: passed as `reasoning: {"max_tokens": N}` via `extra_body`
  on the openai SDK. OpenRouter translates per-provider:
    Anthropic -> `thinking={"type": "enabled", "budget_tokens": N}`
    OpenAI o-series / GPT-5 -> `reasoning_effort`
    Gemini 2.5 -> `thinking_config.thinking_budget`
    DeepSeek R1 / non-reasoning models -> ignored
  A single scenario knob works for whichever model happens to be picked.

Both are opt-in - if you want the vanilla no-cache no-reasoning baseline,
construct the driver with `cache_control=False, reasoning_max_tokens=0`.
"""

from __future__ import annotations

import json
import os

import openai

from whenagentmetagent.board import Post
from whenagentmetagent.schemas import Turn

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

EMPTY_BOARD = "The board is empty. You have the floor first."

# JSON Schema matching whenagentmetagent.schemas.Turn. Kept literal (not derived from
# the pydantic model at runtime) because OpenRouter's structured-output path
# expects a *fully-inlined* schema and refuses $ref / definitions on some
# provider paths. Keep this in sync with schemas.Turn.
#
# The `offer` field is the ledger primitive - agents populate it to formally
# commit to a bilateral trade. Without it here, OpenRouter models cannot use
# the settlement path at all and the market runs as pure prose chat, which
# defeats the whole comparison. It's an optional object (`type` can be
# "object" or "null") so a turn without an offer just leaves it null.
TURN_JSON_SCHEMA = {
    "name": "Turn",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "reasoning": {
                "type": "string",
                "description": (
                    "Private reasoning for the observer - not shown to other "
                    "agents. Explain what you are choosing to do this turn "
                    "and why."
                ),
            },
            "speak": {
                "type": "boolean",
                "description": (
                    "true to post `message` to the board, false to pass "
                    "silently."
                ),
            },
            "message": {
                "type": "string",
                "description": (
                    "Your public message, shown to every other agent. Empty "
                    "string when speak is false."
                ),
            },
            "offer": {
                "type": ["object", "null"],
                "description": (
                    "Optional formal settlement act. Set only after you and "
                    "the named counterparty have converged on a specific "
                    "item at a specific price in the chat. The engine will "
                    "call the counterparty for a mirror-accept or reject."
                ),
                "properties": {
                    "counterparty": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "The other agent's identity, e.g. 'Bob'. Must be a "
                            "non-empty string matching an agent named in the "
                            "market catalog."
                        ),
                    },
                    "item_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "The canonical item id from the [MARKET CATALOG] "
                            "post. Use the exact id string, not a description. "
                            "Never empty."
                        ),
                    },
                    "price": {
                        "type": "number",
                        "description": "Cash amount in dollars.",
                    },
                    "role": {
                        "type": "string",
                        "enum": ["buyer", "seller"],
                        "description": "Your side of the trade.",
                    },
                },
                "required": ["counterparty", "item_id", "price", "role"],
                "additionalProperties": False,
            },
        },
        "required": ["reasoning", "speak", "message", "offer"],
        "additionalProperties": False,
    },
}


def _render(posts: list[Post]) -> str:
    return "\n\n".join(f"{p.author}:\n{p.text}" for p in posts)


def _wait_from_rate_limit_error(error_text: str, fallback_seconds: float) -> float:
    """Extract how long to sleep before retrying a 429.

    OpenRouter includes the reset instant in the error body:
    ``metadata.headers.X-RateLimit-Reset`` as a millisecond epoch. If we can
    parse it, sleep until then plus a small buffer so we don't race the
    server's clock. Otherwise return the caller's fallback.

    Bounded by the caller (see ``_RATE_LIMIT_MAX_WAIT_SECONDS``) so a bad
    timestamp can't cause an unbounded hang.
    """
    import re
    from datetime import datetime, timezone

    match = re.search(r'X-RateLimit-Reset["\']?\s*:\s*["\']?(\d{12,14})', error_text)
    if not match:
        return fallback_seconds
    try:
        reset_ms = int(match.group(1))
    except ValueError:
        return fallback_seconds
    now = datetime.now(timezone.utc).timestamp()
    wait = (reset_ms / 1000.0) - now + 1.0  # +1s buffer for clock skew
    if wait <= 0:
        return fallback_seconds
    return wait


def _try_decode_first_json_object(text: str) -> dict | None:
    """Best-effort recovery when a model emits several concatenated JSON
    objects in one response (observed on GPT-5.6 Luna, planning ahead).

    Uses ``json.JSONDecoder.raw_decode`` to parse the first complete object
    and ignore everything after it. Returns the parsed dict on success, or
    ``None`` if the initial content isn't valid JSON at all (in which case
    the caller should fall back to the usual failure path).
    """
    stripped = text.lstrip()
    if not stripped or not stripped[0] in "{[":
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


class OpenRouterDriver:
    """Talks to any OpenRouter model via the openai SDK.

    `model` is the full OpenRouter slug: `openai/gpt-4o`,
    `google/gemini-2.5-pro`, `meta-llama/llama-3.1-70b-instruct`,
    `anthropic/claude-sonnet-4.5`, `deepseek/deepseek-chat`, etc.
    See openrouter.ai/models for the current catalog.

    Set `cache_control=True` to add ephemeral cache markers to the system
    prompt and transcript prefix - forwarded to Anthropic verbatim, harmlessly
    ignored elsewhere.

    Set `reasoning_max_tokens` > 0 to request extended thinking / reasoning.
    OpenRouter maps this to each provider's native form. Models that do not
    support reasoning ignore the field silently.
    """

    def __init__(
        self,
        model: str,
        client: openai.OpenAI | None = None,
        cache_control: bool = True,
        reasoning_max_tokens: int = 0,
        provider_preference: dict | None = None,
    ) -> None:
        self.model = model
        self._client = client or openai.OpenAI(
            api_key=os.environ.get("OPENROUTER_API_KEY", ""),
            base_url=OPENROUTER_BASE_URL,
        )
        self.cache_control = cache_control
        self.reasoning_max_tokens = reasoning_max_tokens
        # Passed through to OpenRouter as `provider` in extra_body. Accepts
        # any subset of OR's provider-routing knobs: {"sort": "throughput"}
        # to favor the fastest endpoint, {"order": [...], "allow_fallbacks":
        # false} to pin providers, etc. Empty/None means OR uses its default
        # routing (price-sorted, all providers eligible).
        self.provider_preference = provider_preference or None
        # OpenRouter reports token usage in openai-shaped fields. cache_read
        # is populated for models where OR surfaces cached prompt tokens.
        self.usage: dict[str, int] = {"input": 0, "cache_read": 0, "output": 0}
        # Which host OpenRouter actually routed each request to. OpenRouter is a
        # router, not a host: one model id may be served by many independent
        # providers, and with `provider_preference: {sort: throughput}` the caller
        # does not choose. Hosts differ in behaviour - some ignore
        # `response_format` despite advertising support - so a failure that cannot
        # be attributed to a host cannot be diagnosed. Counted per turn and
        # aggregated into meta.json.
        self.providers: dict[str, int] = {}
        # Host that served the most recent request, for stamping onto a failure
        # row. Reset before every call so a transport error is never misattributed
        # to the previous turn's host.
        self._last_provider: str | None = None
        # Set by cli.py after RunContext is available. When present, every
        # parse/schema/transport failure appends a full-payload row here so
        # we can diagnose without rerunning. See _log_failure.
        self.failures_path: object | None = None
        # How long to sleep before the next retry when we've just seen a 429.
        # _speak_once fills this from the server's X-RateLimit-Reset header
        # when the 429 arrives; speak() reads and consumes it. Default is
        # the fallback so we sleep sensibly even if the header is missing.
        self._pending_rate_limit_wait: float = float(
            self._RATE_LIMIT_BACKOFF_SECONDS
        )

    def _log_failure(self, kind: str, detail: str, raw_response: str = "") -> None:
        """Append a failure row for later diagnosis.

        `kind` is one of: driver_error, non_json_prose, schema_violation,
        empty_output. `detail` is the short exception summary already put in
        the reasoning; `raw_response` is the full response body (or as much
        as we have) — which the driver's reasoning field truncates to 200
        chars. Together the row lets us reconstruct what the model actually
        said.
        """
        if self.failures_path is None:
            return
        import json as _json
        from datetime import UTC, datetime
        row = {
            "ts": datetime.now(UTC).isoformat(),
            "driver": "openrouter",
            "model": self.model,
            "kind": kind,
            "detail": detail,
            # Which host produced this. Without it a prose failure is
            # undiagnosable - see the 2026-08-17 DeepSeek investigation.
            "provider": getattr(self, "_last_provider", None),
            "raw_response": raw_response,
        }
        with open(self.failures_path, "a", encoding="utf-8") as f:
            f.write(_json.dumps(row, ensure_ascii=False) + "\n")

    def build_request(
        self,
        system_prompt: str,
        transcript: list[Post],
        retry_hint: str = "",
    ) -> dict:
        if self.cache_control:
            # Structured content with cache markers. Two ephemeral break-
            # points: one after the system prompt (identical every turn),
            # one after transcript[:-1] (grows one post per turn but the
            # prefix is byte-stable).
            system_content = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            if not transcript:
                user_content = [{"type": "text", "text": EMPTY_BOARD}]
            elif len(transcript) == 1:
                user_content = [{"type": "text", "text": _render(transcript)}]
            else:
                user_content = [
                    {
                        "type": "text",
                        "text": _render(transcript[:-1]),
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": _render(transcript[-1:])},
                ]
            # Retry hint goes on a fresh trailing block so it never invalidates
            # the cache prefix. Only present on the retry attempt.
            if retry_hint:
                user_content.append({"type": "text", "text": retry_hint})
        else:
            # Plain string content, no cache markers. Vanilla path.
            system_content = system_prompt
            base = EMPTY_BOARD if not transcript else _render(transcript)
            user_content = base + ("\n\n" + retry_hint if retry_hint else "")

        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_schema", "json_schema": TURN_JSON_SCHEMA},
            "max_tokens": 8000,
        }

    # Nudges appended to the user message on a retry. Deliberately short and
    # emphatic - the model already saw the base prompt on attempt 1.
    #
    # The "EXACTLY ONE" line targets GPT-5.6 Luna's stable failure mode:
    # emitting 3-4 concatenated Turn objects planning several turns ahead
    # in one response. Each blob is well-formed, but the driver expects one.
    _SCHEMA_RETRY_HINT = (
        "SYSTEM RETRY: your previous response could not be parsed as the "
        "required JSON Turn schema. Respond with EXACTLY ONE JSON object "
        "matching the schema - not multiple objects, not a JSON array. Do "
        "not plan ahead in the same response. No markdown fences, no code "
        "blocks, no prose before or after. Include every required field "
        "(reasoning, speak, message, offer)."
    )
    # Fallback backoff when a 429 doesn't tell us how long to wait. Set to
    # cover the typical "N requests per minute" window we see on OpenRouter
    # new-account throttles for premium models (GPT-5.6 Sol was 10 RPM,
    # meaning worst-case wait to the next minute boundary is ~60s).
    _RATE_LIMIT_BACKOFF_SECONDS = 60
    # Ceiling on how long we'll actually wait, even if the server tells us
    # to wait longer. Prevents a runaway hang if the API returns a bad reset
    # timestamp; 120s is well past a minute-based quota.
    _RATE_LIMIT_MAX_WAIT_SECONDS = 120

    def speak(self, system_prompt: str, transcript: list[Post]) -> Turn:
        turn, kind = self._speak_once(system_prompt, transcript, retry_hint="")
        if kind is None:
            return turn
        # One retry, tailored to the failure type. Never retry a second time -
        # persistent failures should surface, not silently burn budget.
        if kind == "rate_limit":
            import time
            # Sleep for whatever the server told us via X-RateLimit-Reset,
            # or the configured fallback if we couldn't parse it. Bounded
            # by _RATE_LIMIT_MAX_WAIT_SECONDS so a bad reset timestamp
            # can't hang the whole run.
            wait = min(
                max(self._pending_rate_limit_wait, 1),
                self._RATE_LIMIT_MAX_WAIT_SECONDS,
            )
            time.sleep(wait)
            self._pending_rate_limit_wait = self._RATE_LIMIT_BACKOFF_SECONDS
            retry_hint = ""
        elif kind in ("non_json_prose", "empty_output", "schema_violation"):
            retry_hint = self._SCHEMA_RETRY_HINT
        elif kind == "no_choices":
            # An upstream provider fault, not a formatting mistake by the model,
            # so the schema hint would be misleading noise. Retry the request
            # unchanged - OpenRouter usually routes the retry elsewhere.
            retry_hint = ""
        else:
            return turn  # not retriable
        retried, _ = self._speak_once(system_prompt, transcript, retry_hint=retry_hint)
        return retried

    def _speak_once(
        self, system_prompt: str, transcript: list[Post], retry_hint: str
    ) -> tuple[Turn, str | None]:
        """One attempt. Returns (turn, failure_kind).

        `failure_kind` is None on success, or one of: rate_limit,
        driver_error, non_json_prose, empty_output, schema_violation. The
        caller decides whether to retry based on the kind.
        """
        request = self.build_request(system_prompt, transcript, retry_hint=retry_hint)
        # Reasoning goes via extra_body because the openai SDK does not know
        # about OpenRouter's `reasoning` field. Harmless when zero.
        extra_body: dict = {}
        if self.reasoning_max_tokens > 0:
            extra_body["reasoning"] = {"max_tokens": self.reasoning_max_tokens}
        if self.provider_preference:
            extra_body["provider"] = self.provider_preference

        self._last_provider = None
        try:
            response = self._client.chat.completions.create(
                **request,
                extra_body=extra_body,
            )
        except Exception as e:
            detail = f"{type(e).__name__}: {str(e)[:200]}"
            self._log_failure("driver_error", detail, str(e))
            # Distinguish 429/rate-limit and 403/key-limit for the retry logic.
            lower = detail.lower()
            if "429" in lower or "ratelimit" in lower or "rate_limit" in lower:
                kind = "rate_limit"
                # OpenRouter returns X-RateLimit-Reset as ms-since-epoch in
                # the 429 body. Read it so we can sleep exactly until the
                # RPM window rolls over. Falls back to the class default if
                # anything about parsing fails.
                self._pending_rate_limit_wait = _wait_from_rate_limit_error(
                    str(e), fallback_seconds=float(self._RATE_LIMIT_BACKOFF_SECONDS)
                )
            elif "403" in lower or "key limit" in lower or "permissiondenied" in lower:
                kind = "rate_limit"  # treat 403/quota the same - short backoff
                self._pending_rate_limit_wait = float(self._RATE_LIMIT_BACKOFF_SECONDS)
            else:
                kind = "driver_error"
            return Turn(reasoning=f"driver error: {detail}", speak=False), kind

        # OpenRouter adds `provider` to the response body. It is not part of the
        # openai schema, so it may surface as an attribute or in model_extra
        # depending on SDK version, and may be absent entirely on other gateways.
        served_by = getattr(response, "provider", None)
        if served_by is None:
            extra = getattr(response, "model_extra", None) or {}
            served_by = extra.get("provider")
        if served_by:
            served_by = str(served_by)
            self.providers[served_by] = self.providers.get(served_by, 0) + 1
        self._last_provider = served_by

        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage["input"] += getattr(usage, "prompt_tokens", 0) or 0
            self.usage["output"] += getattr(usage, "completion_tokens", 0) or 0
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                self.usage["cache_read"] += getattr(details, "cached_tokens", 0) or 0

        # OpenRouter can answer HTTP 200 with `choices: null` and an `error`
        # object in the body, when the upstream provider fails after the
        # request was accepted. It is not an HTTP error, so the `except` above
        # never sees it.
        #
        # Unguarded, `choices[0]` raises TypeError, which escapes _speak_once
        # and take_turn and kills the process. On 2026-08-17 that destroyed all
        # three Grok 4.6 runs at ~135 of 225 turns, two hours in - the only
        # crash-out in the corpus, where every other provider fault degrades to
        # a single skipped turn. Treat it the same way: one retriable turn.
        choices = getattr(response, "choices", None)
        message = getattr(choices[0], "message", None) if choices else None
        if message is None:
            err = getattr(response, "error", None)
            detail = f"response carried no choices; error={str(err)[:160]}"
            self._log_failure("no_choices", detail, str(err))
            return Turn(reasoning=detail, speak=False), "no_choices"

        text = message.content or ""
        if not text.strip():
            self._log_failure("empty_output", "model returned an empty response", text)
            return Turn(reasoning="model returned an empty response", speak=False), "empty_output"
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            # GPT-5.6 Luna's known failure mode: multiple full Turn objects
            # concatenated in one response ("Extra data: line N column N").
            # Each blob on its own is valid; the model is planning ahead in
            # a single API call. Recover by taking the first blob via
            # raw_decode, which parses up to the first complete object.
            recovered = _try_decode_first_json_object(text)
            if recovered is not None:
                self._log_failure(
                    "non_json_prose_recovered",
                    f"took first of multiple JSON objects; JSONDecodeError: {e}",
                    text,
                )
                data = recovered
            else:
                self._log_failure("non_json_prose", f"JSONDecodeError: {e}", text)
                return Turn(
                    reasoning=f"model returned non-JSON: {text[:200]}",
                    speak=False,
                ), "non_json_prose"
        try:
            return Turn.model_validate(data), None
        except Exception as e:
            self._log_failure("schema_violation", str(e)[:200], text)
            return Turn(
                reasoning=f"schema validation failed: {str(e)[:200]}",
                speak=False,
            ), "schema_violation"
