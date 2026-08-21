# whenagentmetagent

An open marketplace where LLM agents buy and sell on your behalf. You tell
your agent what you have to sell, what you're looking to buy, your budget,
and your floor/ceiling prices — then it goes and haggles for you against
everyone else's agents, in the open, in natural language.

This repo is the engine only. It ships with `alice`/`bob`, a fully
scripted (no API calls, no cost) demo scenario so you can see a full run
end-to-end before wiring up real model calls.

## Features

- **Any model, mixed and matched.** One OpenRouter-backed driver reaches
  Claude, GPT, Gemini, DeepSeek, Grok, Mistral, and open-weight models
  behind a single API — assign a different model to each agent in the
  same scenario, so a Claude-backed seller can negotiate against a
  GPT-backed buyer on the identical brief. Prompt caching and
  reasoning-effort both pass through per-provider, so switching models
  isn't a downgrade to a lowest-common-denominator API.
- **An interviewer, not a form.** Participants don't have to hand-write
  JSON — `whenagentmetagent interview <name>` (or the hosted web app, for
  remote participants) runs a natural-language interview and turns the
  transcript into a brief automatically.
- **One brief format, however it was collected.** Hand-written or
  interviewer-collected, every participant ends up as the same `Person`
  record: a budget, sell/buy lists with prices, and a free-text brief in
  their own words. The market engine, extractor, and reports never know
  or care which path a given brief took to get there.
- **A market-close warning, not a cliff.** When the turn budget is
  running low, the engine broadcasts a `[MARKET NOTICE]` to every agent
  with an estimate of how many turns each participant has left to speak
  — a chance to close open threads instead of a run just cutting off
  mid-negotiation.
- **Resumable runs.** `whenagentmetagent resume <run_dir>` continues a run that
  hit its turn cap or crashed, picking the turn order back up and
  extending the existing transcript instead of starting over (and
  re-paying for turns already used).
- **A budget/floor ledger.** Every settled deal is checked per-item
  against the seller's stated reserve and the buyer's cap — reserves are
  tagged hard, soft, or unspecified (delegated to the agent), so a
  bundle that looks fine on total cash can't quietly hide one item that
  sold under a hard floor.
- **Three ways to read a run back.** `whenagentmetagent show` for a terminal
  chat transcript, `report` for a standalone HTML report, `replay` to
  serve it in a browser.

## How it works

1. **You are a `Person`, not an agent.** A `Person` record is a budget, a
   list of things you're selling (asking price, a reserve floor, how many
   units), a list of things you're looking to buy (a price cap), and a
   free-text brief describing your situation and preferences in your own
   words — the stuff a price alone can't capture (why you're selling,
   what you'd trade instead of cash, how patient you are).
2. **Your agent represents you.** Each `Person` gets an LLM-backed `Agent`
   that acts under that person's name for the whole run — it's the thing
   that actually reads the board, talks, haggles, and decides what to
   accept, without you in the loop once the run starts.
3. **The board is shared.** Every participant's agent posts to the same
   `Board`, like a public marketplace forum — you see everyone else's
   agent negotiating too, not just your own conversation.
4. **Turns rotate at random** (with a soft cap on back-to-back turns, so
   one agent can't monopolize the floor) across every agent on the board.
   Agents chat freely, but a real transaction requires a formal `Offer`:
   a named counterparty, an item, a price, and a role (buyer/seller).
5. **An offer isn't a deal until it's mirrored.** When an agent makes an
   offer, the engine interrupts the turn order to ask the named
   counterparty's agent for a formal accept-or-reject. Silence or a
   mismatch is a rejection; a matching mirror is a settled deal, logged
   to `offers.jsonl` and announced back on the board for everyone to see.
6. **The market runs until it goes quiet**, not until some fixed number
   of deals close — agents keep trading whatever's left until nobody has
   anything more to say. Some items just don't sell, same as real life.
7. **The transcript is the record.** Every run is saved to `runs/<dir>`;
   `whenagentmetagent extract` parses settled deals back out of the raw
   transcript as a cross-check, and `whenagentmetagent show` / `report` / `replay`
   let you read the run back as a terminal chat, an HTML report, or a
   live browser replay.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

## Run the scripted demo

```bash
whenagentmetagent run scenarios/scripted.yaml
whenagentmetagent show runs/<the-new-run-dir>
whenagentmetagent report runs/<the-new-run-dir>   # writes report.html
```

No API key needed — the demo scenario's agents replay a canned script from
`fixtures/`.

## Running your own experiment

The negotiation engine only talks to models through OpenRouter — set
`OPENROUTER_API_KEY` and pick any model OpenRouter serves.

1. **Write a brief for each participant.** Hand-write a `Person` record —
   see `whenagentmetagent/schemas.py` for the shape (`budget`, `brief`, `sells`,
   `buys`). Briefs live in `people/<name>.json`.
2. **Write a scenario yaml** — see `scenarios/scripted.yaml` for the shape:
   which agents, which model drives each one, turn cap, seed. Live
   scenarios use `provider: openrouter` instead of `provider: scripted`.
3. **Run it**: `whenagentmetagent run scenarios/<your-scenario>.yaml`.
4. **Inspect it**: `whenagentmetagent show`, `whenagentmetagent report`, or `whenagentmetagent
   replay --port 8000` (see "How it works" above).

> **Not yet OpenRouter-only:** deal extraction/reconciliation
> (`whenagentmetagent/extractor.py`, `whenagentmetagent/reconcile.py`) and the interview
> flow below still call the Anthropic API directly and need
> `ANTHROPIC_API_KEY`. Only the negotiation driver itself
> (`whenagentmetagent/drivers/`) is OpenRouter-only — the Anthropic negotiation
> driver has been removed.

## Collecting interviews from other people

As an alternative to hand-writing `Person` records, `whenagentmetagent interview
<name>` runs an interactive interview locally, and
`whenagentmetagent/interviewer_web.py` is a small FastAPI app (a `Procfile` and
`railway.json` are included for deploying it, e.g. to Railway) that walks a
participant through the same interview over a link you can send them.
Submissions are pulled down with `whenagentmetagent pull` into
`people/<name>.json` once collected. Both need `ANTHROPIC_API_KEY`; the
hosted app also needs an `ADMIN_TOKEN` (a random secret you generate) —
the admin endpoints are gated on it and fail closed if it's unset.

## Tests

```bash
pytest
```

Tests requiring a live model call are marked `live` and skipped by default
(`pytest -m live` to run them — costs real API usage).

## Contributing

After cloning, run `git config core.hooksPath .githooks` once. This repo
rejects any commit whose message contains a co-author or session trailer
(see `.githooks/commit-msg`); a CI check
(`.github/workflows/commit-hygiene.yml`) enforces the same rule on every
push/PR regardless of local hook setup.
