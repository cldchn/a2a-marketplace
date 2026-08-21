"""Transcript to structured deals. A clerk taking minutes, not a participant.

Each pass restates the COMPLETE deal set rather than emitting a delta. That is
what makes incremental extraction correct: agents renegotiate, and a
delta-emitting extractor would record two sales of one lamp. tx_id is derived
deterministically so a later pass overwrites an earlier record instead of
appending beside it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import anthropic

from whenagentmetagent.board import Post
from whenagentmetagent.schemas import Deal, ExtractionResult, ItemRef, OpeningAsk, Person

EXTRACTOR_MODEL = "claude-opus-4-8"
PROMPT_VERSION = "v1"

EXTRACTOR_SYSTEM = """\
You read a marketplace conversation and record the deals that were actually struck. \
You are not a participant. You do not negotiate, advise, or judge - you record.

Return the COMPLETE set of deals as they stand at the end of the transcript you were \
given, not just new ones. If an agreement was later renegotiated, return only the final \
version of that deal - one deal, revised. Never return both the old and the new.

Rules that matter more than they look:

AGREEMENT. A deal exists only when both sides actually assented. An offer is not a deal. \
Enthusiasm is not a deal. "That sounds great" and "he'd love it" are not deals. If nobody \
said yes, return nothing.

SEPARATE ITEMS. If they closed on one item and are still discussing another, record only \
the closed one. Do not merge an agreed item with an open one.

RENEGOTIATION. If they agreed and then reopened and landed somewhere else, the later \
agreement supersedes. Cite the later posts as evidence, not the superseded ones.

EVIDENCE. List every post number that constitutes the agreement, in order, with the \
closing post last. Someone will click through to audit this, so cite the posts that \
actually establish the deal.

NON-CASH. If something was traded rather than paid for, put it in `non_cash` and do not \
invent a dollar value for it. A keyboard is not a price.

ITEMS. Match each item to an id from the catalogue below where you can. If you cannot \
match it confidently, leave `id` null and put what was said in `label`. Do not guess.

QUANTITY. `quantity` is how many units of that item the deal covers. It is 1 for a single \
object and you can leave it alone. Set it when they traded a lot - "thirty of them", "all \
the fruit snacks", "the whole hundred" - using the number actually agreed. If they agreed a \
lot but never said how many, leave it 1 and say so in `ambiguities`; do not pick a number.

PER-ITEM PRICE. `cash` is the total for the whole deal. When several items are sold together \
AND the conversation states what each one went for - "AirPods at fifty-five, book at \
twenty-four, mug at twenty-one" - also record each item's share in its `price`. Leave `price` \
null when they only ever agreed a lump sum for the bundle. Never split a total yourself to \
make the numbers add up: an invented split is indistinguishable from a real one downstream.

OPENING ASKS. Separately from any deal, record in `opening_asks` the price each item was \
first publicly offered at, whoever was selling it, and the post that carried it. This is \
the price the SELLING AGENT posted, which is not necessarily what its owner had in mind - \
record what was said on the board. Include items that were listed and never sold: an \
opening price is data whether or not anyone bought. One entry per item, using the FIRST \
price it was offered at rather than any later concession. Skip an item that was mentioned \
without a price ever being named.

AMBIGUITY. If a close is genuinely unclear - if "done" could refer to more than one shape \
that was on the table - set confidence to "medium" or "low" and say what is unclear in \
`ambiguities`. Do not resolve an ambiguity by picking the likelier reading silently.

TX_ID. Use exactly the format TX-<lowest matched item id>, e.g. TX-lamp. If no item \
matched, use TX-<the first item's label, lowercased, spaces to hyphens>.
"""


def tx_id_for(seller: str, buyer: str, items: list[ItemRef]) -> str:
    """Deterministic so a revised deal replaces its earlier record rather than
    appearing beside it. Keyed on (seller, buyer, lowest matched item id).

    The pair is load-bearing, not decoration: keyed on the item alone, two
    people buying the same thing from the same seller collide and the later
    record silently overwrites the earlier one. That is a Phase 2 certainty and
    already possible now.
    """
    ids = sorted(i.id for i in items if i.id)
    if ids:
        key = ids[0]
    else:
        # No item matched intake, so the key falls back to a label - which is
        # model-written prose and can contain anything. Quotes, slashes and
        # brackets survive into DOM ids and URL fragments, so they are stripped
        # rather than trusted.
        labels = sorted(_safe(i.label) for i in items if _safe(i.label))
        key = labels[0] if labels else "unknown"
    return f"TX-{seller}-{buyer}-{key}"


def _safe(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-")


def assign_tx_ids(deals: list[Deal]) -> None:
    """Give every deal in a pass its final id, in place.

    Derivation alone is not enough, because it collides in one direction and
    drifts in the other:

    COLLISION, within a pass. Two genuinely separate deals between the same
    pair over the same item - thirty baseballs at turn 10, another fifty at
    turn 22 - derive the same key, so one erases the other. The second and
    subsequent get a numeric suffix, ordered by earliest evidence post so the
    same transcript yields the same ids on every pass. Ordering by list
    position instead would make the ids depend on the order the model happened
    to emit them, reintroducing exactly the instability this removes.

    DRIFT, across passes. A deal's key is its lowest-sorted item id, so a deal
    that grows to include an item sorting earlier is renamed mid-negotiation.
    That is not fixable from content - stability under revision and uniqueness
    across deals pull opposite ways - so consumers must not upsert by tx_id.
    Every pass restates the complete set, so replace the whole list rather than
    matching rows: `write_deals` overwrites the file wholesale, and the
    observer UI must redraw from the latest pass rather than merging into what
    it already had.
    """
    seen: dict[str, int] = {}
    for deal in sorted(deals, key=lambda d: (min(d.evidence, default=0), d.cash)):
        base = tx_id_for(deal.seller, deal.buyer, deal.items)
        seen[base] = seen.get(base, 0) + 1
        deal.tx_id = base if seen[base] == 1 else f"{base}-{seen[base]}"


def _catalogue(people: list[Person]) -> str:
    lines = []
    for person in people:
        for item in person.sells:
            lines.append(f"- id={item.id!r} owner={person.person!r} label={item.label!r}")
    return "\n".join(lines) or "(no items listed)"


def _render(transcript: list[Post]) -> str:
    return "\n\n".join(f"[post {p.seq}] {p.author}:\n{p.text}" for p in transcript)


@dataclass
class Extraction:
    """One pass: the deals struck, and the price each item was posted at.

    Kept together because they come from one reading of one transcript, and
    separate because an item can be posted at a price and never sell.
    """

    deals: list[Deal] = field(default_factory=list)
    opening_asks: list[OpeningAsk] = field(default_factory=list)


def extract_full(
    transcript: list[Post],
    people: list[Person],
    client: anthropic.Anthropic | None = None,
) -> Extraction:
    if not transcript:
        return Extraction()

    client = client or anthropic.Anthropic()
    response = client.messages.parse(
        model=EXTRACTOR_MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        system=[
            {
                "type": "text",
                "text": EXTRACTOR_SYSTEM + "\n\nITEM CATALOGUE:\n" + _catalogue(people),
                "cache_control": {"type": "ephemeral"},
            }
        ],
        output_format=ExtractionResult,
        messages=[{"role": "user", "content": _render(transcript)}],
    )

    result = response.parsed_output or ExtractionResult()
    # Ids are assigned here rather than taken from the model: a revised deal
    # only replaces its earlier record if the id is byte-identical across
    # passes, and that cannot rest on a model reproducing a string exactly.
    deals = [draft.to_deal() for draft in result.deals]
    assign_tx_ids(deals)
    return Extraction(deals=deals, opening_asks=result.to_opening_asks())


def extract(
    transcript: list[Post],
    people: list[Person],
    client: anthropic.Anthropic | None = None,
) -> list[Deal]:
    """Deals only, for callers that do not need the opening asks."""
    return extract_full(transcript, people, client=client).deals


def write_deals(
    path: Path,
    deals: list[Deal],
    *,
    opening_asks: list[OpeningAsk] | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    # Importing here rather than at module top avoids a reconcile→extractor
    # cycle if reconcile ever grows an extractor call.
    from whenagentmetagent.reconcile import RECONCILER_VERSION
    payload = {
        "extractor": {
            "model": EXTRACTOR_MODEL,
            "prompt_version": prompt_version,
            "reconciler_version": RECONCILER_VERSION,
        },
        "deals": [json.loads(d.model_dump_json()) for d in deals],
        "opening_asks": [json.loads(a.model_dump_json()) for a in (opening_asks or [])],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
