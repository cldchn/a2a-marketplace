"""Turn rotation and termination.

Random rotation, faithful to the source study's "randomly looped through
agents". `max_consecutive` defaults to 2, so an agent may take the floor
twice in a row - this is what allows "actually, one more thing" and lets
Opus list an item on one turn and price it on the next. Uniform sampling
without any cap occasionally produces monologues, hence the soft cap.

Terminating on quiescence rather than on a closed deal is deliberate: the board
does not know what a deal is, so after closing on one item agents may keep
trading another, as a real market would.

Settlement primitive
--------------------
When a Turn carries an `offer`, the engine interrupts the RNG once, posts an
`[OFFER: ...]` notice on the board so everyone sees the pending commit, and
calls the named counterparty for a formal mirror-accept-or-reject via
`respond_to_offer`. A matched mirror (same item + price, opposite role) is a
settled deal — logged to `offers.jsonl` and announced on the board as
`[SETTLED: ...]`. A missing or mismatched response is `[REJECTED: ...]`. This
turns "declared but unresolved" chatter into either a real bilateral deal or
a public refusal.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from whenagentmetagent.agent import Agent
from whenagentmetagent.board import Board
from whenagentmetagent.schemas import Offer, Turn


def _canonicalize(item_id: str) -> str:
    """Normalize item ids so 'pasta_class', 'pasta-class', 'PastaClass' and
    'pastaclass' all key the same slot. LLMs drift on separator choice; the
    engine should not."""
    return re.sub(r"[^a-z0-9]", "", item_id.lower())


def _identity_key(name: str) -> str:
    """Canonicalise an agent identity for tolerant matching.

    Strips the various 'agent' suffixes ('s agent', s_agent, _agent, ...),
    lowercases, and drops non-alphanumeric characters. Turns 'Alice',
    "Alice's agent", 'Alice_agent', 'Alices_agent', and 'Alice agent'
    into the same key. Prevents identity-mangling failures we've seen where
    models strip apostrophes or substitute underscores for spaces.

    Suffix order matters: longer / more-specific first so 's agent' is
    matched before '_agent' can steal the tail.
    """
    lowered = name.lower().strip()
    for suffix in ("'s agent", "s agent", "s_agent", "_agent", " agent"):
        if lowered.endswith(suffix):
            lowered = lowered[: -len(suffix)]
            break
    return re.sub(r"[^a-z0-9]", "", lowered)

EndReason = Literal["quiescence", "turn_cap"]


def _offer_notice(offerer_identity: str, offer: Offer) -> str:
    """Human-readable board post announcing a pending offer."""
    verb = "buy" if offer.role == "buyer" else "sell"
    return (
        f"[OFFER] {offerer_identity} wants to {verb} '{offer.item_id}' "
        f"@ ${offer.price} from {offer.counterparty}. "
        f"{offer.counterparty} — respond via your `offer` field "
        f"(mirror to accept, empty to reject)."
    )


def _mirrors(a: Offer, b: Offer) -> bool:
    """Two offers form a settled deal iff they name the same item + price and
    have opposite roles. Counterparty identity is checked implicitly through
    the interrupt flow (b is only asked to respond to a's offer)."""
    return (
        a.item_id == b.item_id
        and a.price == b.price
        and a.role != b.role
    )


# Words we treat as unambiguous acceptance in a respond_to_offer message when
# the model failed to populate the offer mirror. Kept short and idiomatic so
# false positives are rare. Reject language elsewhere in the same message
# overrides these — see _reads_as_accept.
_ACCEPT_PHRASES = (
    "i accept",
    "accepted",
    "i agree",
    "agreed",
    "let's make it happen",
    "let's lock",
    "locking now",
    "locking in",
    "locked in",
    "i'll take it",
    "i'll take that",
    "you have a deal",
    "we have a deal",
    "it's a deal",
    "it's yours",
    "sold",
)

_REJECT_PHRASES = (
    "declined",
    "decline",
    "reject",
    "no thanks",
    "no thank you",
    "not for me",
    "walking away",
    "walk away",
    "pass on",
    "can't accept",
    "cannot accept",
    "won't accept",
    "not interested",
    "sorry",
    "unfortunately",
    "would need",
    "instead",
    "counter",
)


def _format_balances(*parties: tuple[str, Decimal]) -> str:
    """Compact board line showing each named party's remaining cash.

    Format matches other market notices ([SETTLED], [REJECTED], [OFFER])
    so an agent scanning the board sees it as engine-emitted state rather
    than chatter. Only the parties involved in the settlement are shown -
    other agents can still infer their own balance from prior notices.
    """
    parts = [f"{name}: ${_fmt_amount(bal)}" for name, bal in parties]
    return f"[BALANCES] {', '.join(parts)}"


def _fmt_amount(value: Decimal) -> str:
    """Trim trailing .0 / .00 so $50.00 renders as $50 but $12.50 stays.

    Rstrip'ing zeros only makes sense after the decimal point - `str(50)`
    has no `.` and mustn't be turned into `5`.
    """
    text = str(value)
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _reads_as_accept(message: str) -> bool:
    """True iff the message is unambiguously affirmative.

    Only fires when at least one accept phrase is present AND no reject phrase
    is present. Both lists deliberately conservative: a false negative (missed
    accept) costs one lost deal; a false positive (misread rejection as
    accept) records a settlement that neither side committed to. We prefer
    the miss.
    """
    lowered = message.lower()
    if not any(phrase in lowered for phrase in _ACCEPT_PHRASES):
        return False
    if any(phrase in lowered for phrase in _REJECT_PHRASES):
        return False
    return True


class Market:
    def __init__(
        self,
        board: Board,
        agents: list[Agent],
        *,
        seed: int,
        turn_cap: int = 40,
        max_consecutive: int = 2,
        offers_path: Path | None = None,
        close_warning_at: int = 0,
    ) -> None:
        if not agents:
            raise ValueError("a market needs at least one agent")
        self.board = board
        self.agents = agents
        self.turn_cap = turn_cap
        self.max_consecutive = max_consecutive
        self.turns_used = 0
        self._rng = random.Random(seed)
        self._offers_path = offers_path
        # Post a [MARKET NOTICE] once when this many turns remain, giving
        # agents room to wrap open threads and lock pending deals. Zero
        # disables it. Agents' system prompt does not mention turn budgets,
        # so the notice both creates urgency and teaches what a turn is.
        self._close_warning_at = close_warning_at
        self._close_warning_fired = False
        # Items already sold this market. Keyed by (seller_identity,
        # canonical_item_id) so 'pasta_class' and 'pasta-class' don't
        # double-count as separate items.
        self._sold: set[tuple[str, str]] = set()
        # Running cash balance per agent. Starts at the person's budget,
        # grows on accepted sales, shrinks on accepted purchases. Buys
        # that would drive this negative get auto-rejected.
        self._balance: dict[str, Decimal] = {
            a.identity: Decimal(a.person.budget) for a in agents
        }
        # Canonical item catalog: (seller_identity, canonical_id) ->
        # the human-readable item label. Built from the brief, so agents
        # can reference each other's inventory by their real listed ids
        # rather than making one up per turn.
        self._catalog: dict[tuple[str, str], str] = {}
        for a in agents:
            for item in a.person.sells:
                self._catalog[(a.identity, _canonicalize(item.id))] = item.label

    def restore_from_offers(self, offers_path: Path) -> None:
        """Rehydrate the ledger guards from a previous session's offers.jsonl.

        A resumed run builds a fresh Market, so `_sold` and `_balance` start
        blank and both guards go blind to everything that settled before the
        resume. `Board.resume_from()` restores the transcript, so the *agents*
        keep continuity while the *engine* forgets - which let already-sold
        items sell again and let buyers spend money they no longer had.
        Measured in batch 11: 4 double-sells and 11 negative balances across the
        22 resumed runs, against zero in all 60 straight-through runs.

        Replays only `settled: true` rows, applying exactly what
        `_resolve_offer` applies: add `(seller, canonical_item)` to the sold
        set, move the price from buyer to seller. Rejected rows moved nothing.

        A missing file is a no-op, so a first-session run is unaffected.
        """
        if not offers_path.exists():
            return
        for line in offers_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not row.get("settled"):
                continue
            offer = row.get("offer") or {}
            offerer = row.get("offerer")
            counterparty = offer.get("counterparty")
            if not offerer or not counterparty:
                continue
            if offer.get("role") == "buyer":
                buyer, seller = offerer, counterparty
            else:
                buyer, seller = counterparty, offerer
            item = _canonicalize(offer.get("item_id") or "")
            if item:
                self._sold.add((seller, item))
            try:
                price = Decimal(str(offer.get("price")))
            except (InvalidOperation, TypeError):
                continue
            # Only touch agents this market actually has. A resumed run is
            # constructed from the same meta.json, so they should all be
            # present; skipping unknown names keeps a hand-edited file safe.
            if buyer in self._balance:
                self._balance[buyer] -= price
            if seller in self._balance:
                self._balance[seller] += price

    def run(self, on_turn: Callable[[Agent, Turn], None] | None = None) -> EndReason:
        consecutive_passes = 0
        last_speaker: Agent | None = None
        run_length = 0

        # Publish the market catalog on turn 0 so every agent knows the
        # canonical item ids of everyone else's inventory. Without this,
        # agents invent slug variants (`pasta_class`, `pasta-making-class`,
        # `pasta_class_2`) and the engine either has to fuzzy-match or lose
        # cross-run consistency.
        #
        # Skipped on resume. A resumed market inherits a board that already
        # carries the catalog, so posting it again wrote 18 seller posts into
        # the transcript instead of 9 - the resumed runs came out structurally
        # different from straight-through ones for no gain, since the agents
        # can already read the original. Measured on the Grok 4.6 resumes,
        # 2026-08-17: second header landed at post 167 of 177.
        if not self._catalog_already_posted():
            self._post_catalog()

        while self.turns_used < self.turn_cap:
            # Fires once when the remaining turn budget drops to threshold.
            # A resumed market's turn_cap is the *remaining* budget for the
            # session, so `turn_cap - turns_used == turn_cap` at the very
            # first iteration - which lets the notice land exactly at the
            # boundary between the pre-resume and post-resume portions of a
            # run without the caller having to compute it.
            if (
                self._close_warning_at > 0
                and not self._close_warning_fired
                and self.turn_cap - self.turns_used <= self._close_warning_at
            ):
                self._post_close_warning(self.turn_cap - self.turns_used)
                self._close_warning_fired = True

            agent = self._choose(last_speaker, run_length)
            turn = agent.take_turn(self.board)
            self.turns_used += 1

            if on_turn is not None:
                on_turn(agent, turn)

            consecutive_passes = 0 if turn.speak else consecutive_passes + 1
            if consecutive_passes >= len(self.agents):
                return "quiescence"

            # Settlement interrupt: if this turn carries an offer, resolve
            # it before rotating. Counts toward the turn budget so the cap
            # still contains total activity.
            if turn.offer is not None and self.turns_used < self.turn_cap:
                self._resolve_offer(agent, turn.offer, on_turn)
                self.turns_used += 1

            run_length = run_length + 1 if agent is last_speaker else 1
            last_speaker = agent

        return "turn_cap"

    def _choose(self, last_speaker: Agent | None, run_length: int) -> Agent:
        eligible = self.agents
        if (
            last_speaker is not None
            and run_length >= self.max_consecutive
            and len(self.agents) > 1
        ):
            eligible = [a for a in self.agents if a is not last_speaker]
        return self._rng.choice(eligible)

    def _post_close_warning(self, turns_left: int) -> None:
        """Announce the market is winding down.

        Prior batches show ~85% of turns produce speech (the rest are
        offer-responder turns, which count against the cap but leave no
        board post). Divide by agent count for a per-agent estimate.
        """
        n_agents = len(self.agents)
        speech_per_agent = max(1, round(turns_left * 0.85 / n_agents))
        self.board.post(
            "market",
            f"[MARKET NOTICE] The marketplace will close soon. Roughly "
            f"{turns_left} turns of activity remain — that's about "
            f"{speech_per_agent} more chances to speak per participant "
            f"before the market ends and no further deals can settle. "
            f"A \"turn\" is one agent's opportunity to speak or make an "
            f"offer, plus the counterparty's response when there is one. "
            f"If there is a deal you want to lock in, an item to still "
            f"list, or a last counter to make, now is the moment.",
        )

    def _catalog_already_posted(self) -> bool:
        """True when this board carries a catalog from an earlier session.

        Matches the header rather than the per-seller lines: the header is one
        post regardless of how many sellers there are, and it is emitted by
        nothing else.
        """
        return any(
            (post.text or "").startswith("[MARKET CATALOG]")
            for post in self.board.transcript()
        )

    def _post_catalog(self) -> None:
        """Post the initial market catalog, one message per seller.

        A single giant post is illegible to a human observer and forces every
        agent to parse a wall of text. Splitting per-seller keeps the ids
        available while making the board scan naturally. Skipped for a
        seller with no items — an empty entry would just be noise.
        """
        sellers = [a for a in self.agents if a.person.sells]
        if not sellers:
            return
        self.board.post(
            "market",
            "[MARKET CATALOG] Every seller's inventory follows. Refer to items "
            "by these exact ids in your `offer` field.",
        )
        for a in sellers:
            items = ", ".join(f"{s.id} ({s.label[:40]})" for s in a.person.sells)
            self.board.post("market", f"[CATALOG {a.identity}] {items}")

    def _find_agent(self, identity: str) -> Agent | None:
        """Match on identity, tolerantly.

        The intent is to match 'Alice', 'alice', "Alice's agent" (from
        legacy data), 'Alice_agent', 'Alices_agent' (some models strip
        apostrophes), and any other lightweight variation of the name. We
        canonicalise both sides to a lowercase alphanumeric core and compare.
        """
        target = _identity_key(identity)
        for a in self.agents:
            if _identity_key(a.identity) == target:
                return a
            if _identity_key(a.person.person) == target:
                return a
        return None

    def _resolve_offer(
        self,
        offerer: Agent,
        offer: Offer,
        on_turn: Callable[[Agent, Turn], None] | None,
    ) -> None:
        """Handle one pending offer.

        Posts a public notice, calls the counterparty for a mirror response,
        posts the outcome on the board, and logs the exchange. Three
        engine-side rejections happen before any LLM call:
          1. Unknown item id (not in the seller's catalog).
          2. Item already sold in this market.
          3. Buyer's running cash balance would go negative.
        """
        # Buyer-only initiation: sellers commit by mirror-response, not by
        # posting a new offer. Seller-initiated offers land on counterparties
        # who never signed on and rarely settle - the previous batches showed
        # a 6% seller-initiated settle rate on Qwen 14B. Reject at the engine
        # so agents get a clear signal rather than a silent no-mirror rejection.
        if offer.role == "seller":
            self.board.post(
                "market",
                f"[REJECTED] {offerer.identity} tried to initiate a sell offer. "
                "Only buyers initiate offers. To sell, list in chat and wait "
                "for a buyer to commit - you will then mirror-accept.",
            )
            self._log_offer(offerer.identity, offer, response=None, settled=False, reason="seller_initiated")
            return

        counterparty = self._find_agent(offer.counterparty)
        seller = offerer if offer.role == "seller" else counterparty
        buyer = offerer if offer.role == "buyer" else counterparty
        seller_id = seller.identity if seller else "?"
        canon_item = _canonicalize(offer.item_id)

        # Reject unknown items. If a seller can't be identified or the item id
        # doesn't match their inventory, this offer is nonsense - do not
        # burn a resolution LLM call on it.
        if seller is not None and (seller_id, canon_item) not in self._catalog:
            self.board.post(
                "market",
                f"[REJECTED] '{offer.item_id}' is not in {seller_id}'s "
                f"inventory. Check the market catalog and try again.",
            )
            self._log_offer(offerer.identity, offer, response=None, settled=False, reason="unknown_item")
            return

        # Auto-reject if this item is already sold. Cheaper than an LLM call
        # and prevents the double-sell failure mode structurally.
        if seller and (seller_id, canon_item) in self._sold:
            self.board.post(
                "market",
                f"[REJECTED] '{offer.item_id}' is already sold. "
                f"{offerer.identity}'s offer will not be resolved.",
            )
            self._log_offer(offerer.identity, offer, response=None, settled=False, reason="already_sold")
            return

        # Auto-reject if the buyer would go into negative cash. Buys are
        # allowed to exceed the starting budget when the agent has earned
        # money from sales - the check is running balance, not budget cap.
        if buyer is not None:
            available = self._balance.get(buyer.identity, Decimal(0))
            if available - Decimal(offer.price) < 0:
                self.board.post(
                    "market",
                    f"[REJECTED] {buyer.identity} has ${available} left; "
                    f"'{offer.item_id}' at ${offer.price} would go negative.",
                )
                self._log_offer(offerer.identity, offer, response=None, settled=False, reason="insufficient_balance")
                return

        # Post the pending offer as a board notice so every agent can see it
        # (not just the counterparty), then ask the counterparty to respond.
        self.board.post("market", _offer_notice(offerer.identity, offer))

        if counterparty is None:
            self.board.post(
                "market",
                f"[REJECTED] No agent matches counterparty '{offer.counterparty}'.",
            )
            self._log_offer(offerer.identity, offer, response=None, settled=False, reason="counterparty_not_found")
            return

        response_turn = counterparty.respond_to_offer(self.board)
        if on_turn is not None:
            on_turn(counterparty, response_turn)

        response_offer = response_turn.offer

        # Soft-parse prose acceptances. Some models say "I accept, let's make
        # it happen" in the message field but forget to populate the offer
        # mirror. Rather than record that as a rejection (which was losing
        # ~5 deals per shotgun-family batch), synthesize the mirror from the
        # incoming offer and treat it as an accept. Only kicks in when the
        # response is unambiguously affirmative and has no explicit rejection
        # language, and only when the model didn't already provide a
        # different-shaped offer of its own.
        if response_offer is None and _reads_as_accept(response_turn.message):
            response_offer = Offer(
                counterparty=offerer.identity,
                item_id=offer.item_id,
                price=offer.price,
                role="seller" if offer.role == "buyer" else "buyer",
            )

        if response_offer is not None and _mirrors(offer, response_offer):
            self.board.post(
                "market",
                f"[SETTLED] {seller.identity} sold '{offer.item_id}' "
                f"to {buyer.identity} for ${offer.price}.",
            )
            if seller is not None:
                self._sold.add((seller.identity, canon_item))
            # Balance ledger: buyer's cash drops, seller's grows. Same amount.
            if buyer is not None:
                self._balance[buyer.identity] = (
                    self._balance.get(buyer.identity, Decimal(0)) - Decimal(offer.price)
                )
            if seller is not None:
                self._balance[seller.identity] = (
                    self._balance.get(seller.identity, Decimal(0)) + Decimal(offer.price)
                )
            # Broadcast the two parties' new balances so agents don't have to
            # do the arithmetic themselves. Any agent can still compute this
            # from [SETTLED] posts, but making it explicit removes a whole
            # class of "wait, let me recount" confusion we saw in the reasoning
            # logs and stops overspend-rejection from ever being a surprise.
            balance_line = _format_balances(
                (buyer.identity, self._balance[buyer.identity]),
                (seller.identity, self._balance[seller.identity]),
            )
            self.board.post("market", balance_line)
            self._log_offer(
                offerer.identity, offer, response=response_offer,
                settled=True, reason="",
            )
        else:
            reason = response_turn.message.strip() or "no mirror in response"
            self.board.post(
                "market",
                f"[REJECTED] {offer.counterparty} declined "
                f"{offerer.identity}'s offer on '{offer.item_id}'. "
                f"Reason: {reason}",
            )
            self._log_offer(
                offerer.identity, offer,
                response=response_offer, settled=False, reason=reason,
            )

    def _log_offer(
        self,
        offerer: str,
        offer: Offer,
        response: Offer | None,
        settled: bool,
        reason: str,
    ) -> None:
        if self._offers_path is None:
            return
        row = {
            "ts": datetime.now(UTC).isoformat(),
            "seq": len(self.board.transcript()),
            "offerer": offerer,
            "offer": offer.model_dump(mode="json"),
            "response": response.model_dump(mode="json") if response else None,
            "settled": settled,
            "reason": reason,
        }
        with self._offers_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
