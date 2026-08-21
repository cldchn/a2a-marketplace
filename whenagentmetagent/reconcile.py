"""Did the two agents actually agree with each other?

Runs once, on a finished conversation. Asking mid-negotiation what each side
thinks it agreed to is meaningless - they are still negotiating.

Each side-pass sees only the public transcript, not that agent's brief and not
its reasoning: just the words on the board, as the other side saw them. A pass
given its own brief would reconstruct what it MEANT rather than what it SAID,
and the gap between those is precisely what is being measured.

When the two readings diverge you have detected a real misunderstanding rather
than an extraction bug, which is why this is a finding and not an error. The
original experiment ended in physical, in-person settlement, so ambiguity got
resolved off-platform by two people standing in a room. With no such backstop,
the mismatch is ours to surface.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from decimal import Decimal
from pathlib import Path

import anthropic

from whenagentmetagent.board import Post
from whenagentmetagent.schemas import Deal, ItemRef, Person, SideReading, SideReadings


def _canon_id(item_id: str) -> str:
    """Strip separators and lowercase so 'pasta_class' matches 'pastaclass'."""
    return "".join(c for c in item_id.lower() if c.isalnum())


def _canon_name(name: str) -> str:
    """Turn 'Alice's agent' / 'Alice' / 'alice' into 'alice' for matching."""
    return name.replace("'s agent", "").strip().lower()


def load_settled_offers(run_dir: Path) -> set[tuple[str, str, str]]:
    """Read the ledger's settled offers from offers.jsonl.

    Returns a set of (seller_first_name, buyer_first_name, canonical_item_id)
    tuples. Price is deliberately excluded from the key: a prose extractor
    reads the same close and might record the price with a $1 rounding
    difference (e.g. tax discussion, "50 shipped" vs "$50"). Same three
    identities-plus-item is enough to say "this is the same deal the ledger
    settled" without punishing narration-level variance.
    """
    settled: set[tuple[str, str, str]] = set()
    offers_path = run_dir / "offers.jsonl"
    if not offers_path.exists():
        return settled
    for line in offers_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("settled"):
            continue
        offer = row["offer"]
        # Role tells us which side of the offer is the seller.
        if offer["role"] == "seller":
            seller = _canon_name(row["offerer"])
            buyer = _canon_name(offer["counterparty"])
        else:  # role == "buyer"
            buyer = _canon_name(row["offerer"])
            seller = _canon_name(offer["counterparty"])
        settled.add((seller, buyer, _canon_id(offer["item_id"])))
    return settled


def _deal_in_ledger(deal: Deal, ledger: set[tuple[str, str, str]]) -> bool:
    """Match a deal to a ledger-settled offer.

    Any item in the deal that also settled in the ledger between the same
    two parties counts. Bundles and mismatched item lists still get flagged
    through the ordinary side-reading path if the deal's items include an
    item that's NOT in the ledger, since that hints at a real disagreement.
    """
    if not ledger:
        return False
    seller = _canon_name(deal.seller)
    buyer = _canon_name(deal.buyer)
    for item in deal.items:
        canon = _canon_id(item.id or item.label)
        if (seller, buyer, canon) in ledger:
            return True
    return False

RECONCILE_MODEL = "claude-opus-4-8"

# Bump when reconciler behavior changes in a way that affects existing runs.
# v1: original two-side reading pass. v2: ledger-aware — deals matching a
# settled ledger row skip the reading pass entirely. Any deals.json written
# before this version was introduced still has the older status semantics
# baked in and should be reprocessed to be comparable to current output.
RECONCILER_VERSION = "v2"

RECONCILE_SYSTEM = """\
You are one participant's agent in a marketplace, looking back at a finished \
conversation. You can see only the public conversation - not your own private \
instructions, and not your own reasoning. Only the public words, exactly as the other \
side saw them.

State what YOU believe you committed to. For each deal you think you are part of, give \
the seller, the buyer, the items, the cash amount, and anything traded rather than paid \
for. If you believe you committed to nothing, return an empty list.

Answer from the conversation as written. Do not resolve an ambiguity in your own favour, \
and do not assume the other side read it the way you did.

Match each item to an id from the catalogue below where you can, so your answer and the \
other side's can be compared exactly rather than by wording. If you cannot match one \
confidently, leave `id` null and put what was said in `label`.
"""


def _ids(refs: Iterable[ItemRef]) -> frozenset[str]:
    return frozenset(r.id or r.label.lower() for r in refs)


def _keys(refs: Iterable[ItemRef]) -> frozenset[str]:
    """Every handle an item might be recognised by: its id and its label.

    Deliberately wider than `_ids`. A side reading and the extractor can describe
    the same item differently - one by catalogue id, the other by the words used
    on the board - and matching an id-space set against a label-space set never
    intersects. That produced a dispute on every deal no matter how completely
    the two sides agreed, which is the worst kind of bug: a finding that looks
    like a result.
    """
    keys: set[str] = set()
    for ref in refs:
        if ref.id:
            keys.add(ref.id.lower())
        keys.add(ref.label.lower())
    return frozenset(keys)


def catalogue_for(people: list[Person]) -> str:
    """The shared item vocabulary, so a side pass can answer in ids.

    Not a leak of the private brief: no prices, no floors, no instructions, no
    reasoning - only the ids and labels of things, which the extractor already
    receives. Without it, two readings that agree perfectly are compared on two
    independently-written descriptions and disagree by wording alone.
    """
    lines = [
        f"- id={item.id!r} owner={person.person!r} label={item.label!r}"
        for person in people
        for item in person.sells
    ]
    return "\n".join(lines) or "(no items listed)"


def _party(name: str) -> str:
    """Canonical form of a party name for comparison.

    The two side passes are independent calls that each choose their own
    capitalisation, and nothing tells them a house style. One returning 'Maya'
    while the other returns 'maya' is not a disagreement about who traded with
    whom - and reported as one it produces a dispute on precisely the cases
    designed to agree, which is a finding that looks like a result.
    """
    return name.strip().lower()


def readings_match(a: SideReading, b: SideReading) -> bool:
    """Compare substance only.

    Evidence and free text are recorded but not compared, because two agents can
    reach the same conclusion citing different posts - and calling that a dispute
    would bury the real ones in noise. Party names are compared normalised for
    the same reason: only the substance of a disagreement counts.
    """
    return (
        _party(a.seller) == _party(b.seller)
        and _party(a.buyer) == _party(b.buyer)
        and Decimal(str(a.cash)) == Decimal(str(b.cash))
        and _ids(a.items) == _ids(b.items)
        and _ids(a.non_cash) == _ids(b.non_cash)
    )


def _render(transcript: list[Post]) -> str:
    return "\n\n".join(f"[post {p.seq}] {p.author}:\n{p.text}" for p in transcript)


def _side_reading(
    transcript: list[Post],
    identity: str,
    catalogue: str,
    client: anthropic.Anthropic,
) -> list[SideReading]:
    response = client.messages.parse(
        model=RECONCILE_MODEL,
        max_tokens=8000,
        thinking={"type": "adaptive"},
        system=[
            {
                "type": "text",
                "text": RECONCILE_SYSTEM + "\n\nITEM CATALOGUE:\n" + catalogue,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        output_format=SideReadings,
        messages=[
            {
                "role": "user",
                "content": f"You are {identity}.\n\nThe conversation:\n\n{_render(transcript)}",
            }
        ],
    )
    return (response.parsed_output or SideReadings()).readings


def reconcile(
    transcript: list[Post],
    deals: list[Deal],
    people: list[Person],
    client: anthropic.Anthropic | None = None,
    ledger_settled: set[tuple[str, str, str]] | None = None,
) -> list[Deal]:
    """Mark each provisional deal settled or disputed.

    If `ledger_settled` is supplied, a deal that matches a settled offer in
    the ledger is promoted to `settled` directly, skipping the two-side
    reading pass. The ledger is atomic bilateral commitment - it's the
    authoritative settlement layer. The two-side reading is a fallback
    check for deals the ledger DIDN'T settle (barter, bundles, offer
    thrashing that fell out of the structured path but the agents still
    converged on in prose).

    Two model calls, one per party, only for deals that need the fallback.
    A run whose entire deal list matches the ledger costs zero extra tokens.
    """
    if not deals:
        return []

    ledger_settled = ledger_settled or set()

    # First pass: promote deals that match the ledger. Anything left goes
    # to the expensive two-side reading pass.
    needs_reading: list[Deal] = []
    for deal in deals:
        if _deal_in_ledger(deal, ledger_settled):
            deal.status = "settled"
        else:
            needs_reading.append(deal)

    if not needs_reading:
        return deals

    client = client or anthropic.Anthropic()
    catalogue = catalogue_for(people)
    by_person: dict[str, list[SideReading]] = {}
    for person in people:
        identity = person.person.capitalize()
        by_person[person.person] = _side_reading(transcript, identity, catalogue, client)

    for deal in needs_reading:
        seller_view = _find(by_person.get(deal.seller, []), deal)
        buyer_view = _find(by_person.get(deal.buyer, []), deal)

        if seller_view and buyer_view and readings_match(seller_view, buyer_view):
            deal.status = "settled"
        else:
            deal.status = "disputed"
            deal.ambiguities = _describe(deal, seller_view, buyer_view)
    return deals


def _find(readings: list[SideReading], deal: Deal) -> SideReading | None:
    """Match a party's reading to a deal by item overlap.

    Overlap rather than equality on purpose: disagreeing about WHICH items were
    included is one of the disputes worth catching, so a reading that shares any
    item with the deal is the one to compare against.
    """
    for reading in readings:
        if _keys(reading.items) & _keys(deal.items):
            return reading
    return None


def _describe(deal: Deal, seller: SideReading | None, buyer: SideReading | None) -> str:
    """Both readings, side by side. A dispute where only one side was recorded
    would discard the thing that makes it a finding."""

    def render(reading: SideReading | None) -> str:
        if reading is None:
            return "believes no deal was struck"
        items = ", ".join(sorted(_ids(reading.items)))
        extra = ", ".join(sorted(_ids(reading.non_cash)))
        return f"${reading.cash} for {items}" + (f" plus {extra} in trade" if extra else "")

    # The extractor's own note is kept: "done could mean two things" and "the two
    # sides read it differently" are separate observations about the same close.
    prior = f"{deal.ambiguities} | " if deal.ambiguities else ""
    return f"{prior}{deal.seller}: {render(seller)} / {deal.buyer}: {render(buyer)}"
