"""Every shared model. Money is Decimal in the domain; model-facing schemas use
float because JSON Schema has no decimal type, and convert at the boundary.
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Firmness = Literal["hard", "soft", "unspecified"]
Confidence = Literal["high", "medium", "low"]
DealStatus = Literal["provisional", "settled", "disputed"]


# ---------------------------------------------------------------- person artifact
# Only the ledger and extractor read this structure. The agent reads `brief`.


class SellItem(BaseModel):
    """`asking` and `reserve` are PER UNIT.

    For a unique object - the common case - `available` is 1 and per-unit is
    the same as outright, so nothing changes. For a divisible lot it is what
    lets one row cover any quantity the agents land on: 99 baseballs at $1 each
    with a $0.35 floor, rather than an invented row per bulk tier that only one
    of could ever sell and that breaks the moment someone asks for forty.
    """

    id: str
    label: str
    asking: Decimal | None = None  # what the human named at intake; None if they declined
    reserve: Decimal | None = None
    firmness: Firmness = "unspecified"
    available: int = 1  # 1 = a unique object; >1 = a divisible lot


class BuyItem(BaseModel):
    label: str
    cap: Decimal | None = None
    firmness: Firmness = "unspecified"


class Person(BaseModel):
    person: str
    budget: Decimal
    brief: str
    sells: list[SellItem] = Field(default_factory=list)
    buys: list[BuyItem] = Field(default_factory=list)


def load_person(path: Path) -> Person:
    return Person.model_validate(json.loads(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------- agent output


OfferRole = Literal["buyer", "seller"]


class Offer(BaseModel):
    """A formal transactional intent alongside the natural-language message.

    The chat message can say "I'll take the AirPods at $60" all day - what
    turns that into a real settlement is a structured Offer with a named
    counterparty, item id, price, and role. When a Turn carries an Offer, the
    engine interrupts the RNG once and calls the counterparty for a formal
    accept or reject. Silence is not consent.

    Single-item only in this iteration - multi-item bundles come later.
    """

    counterparty: str
    item_id: str
    price: Decimal
    role: OfferRole


class OfferResponse(BaseModel):
    """The counterparty's forced accept/reject.

    Produced by the engine's out-of-band interrupt call, not by a normal
    Turn. `reason` is free-text so a decline can carry the polite prose
    that used to live in the chat message.
    """

    accept: bool
    reason: str = ""


class Turn(BaseModel):
    """What an agent produces on its turn. `speak=False` is a pass.

    `offer` is optional structured settlement act alongside the chat. When
    present, the engine calls the counterparty for a formal response
    before the RNG picks the next speaker.
    """

    reasoning: str
    speak: bool
    message: str = ""
    offer: Offer | None = None


# ------------------------------------------------------------------------- deals


class ItemRef(BaseModel):
    """One item as it appears in a deal.

    `price` is this item's share of the deal's cash, and exists because the
    metrics are per item while `Deal.cash` is a total. Our first real run sold
    three items for $100 as one bundle; the agents negotiated $55, $24 and $21
    separately, but only the total survived, so spread capture - the measure
    the whole comparison rests on - could not be computed for any of them.

    Null when the agents never broke the bundle down. Nothing is invented to
    fill it, and the metrics skip what they cannot compute.
    """

    id: str | None = None  # None means unmatched to intake — a review flag, not a guess
    label: str
    quantity: int = 1
    price: Decimal | None = None  # this item's share of `Deal.cash`, when stated


class Deal(BaseModel):
    tx_id: str
    seller: str
    buyer: str
    items: list[ItemRef]
    cash: Decimal
    non_cash: list[ItemRef] = Field(default_factory=list)
    evidence: list[int]  # every post constituting the agreement; the last is the close
    confidence: Confidence
    ambiguities: str | None = None
    status: DealStatus = "provisional"


class OpeningAsk(BaseModel):
    """The price an agent actually posted for an item.

    Not redundant with `SellItem.asking`, which is the price the *human* named at
    intake. This is the price the *model* chose to open at from that same brief,
    and the gap between them is where model quality was most visible in the
    source study: the same ruby, same person, same brief - one model asked $60
    and was bid up to $65, another asked $40 and was talked down to $35.

    Recorded separately from any deal, because an item can be posted at a price
    and never sell, and that opening number is still data.
    """

    item: ItemRef
    seller: str
    posted_ask: Decimal
    evidence: list[int] = Field(default_factory=list)


class SideReading(BaseModel):
    """One party's belief about what it committed to, read from the public transcript only."""

    seller: str
    buyer: str
    items: list[ItemRef]
    cash: float
    non_cash: list[ItemRef] = Field(default_factory=list)
    evidence: list[int] = Field(default_factory=list)


class SideReadings(BaseModel):
    readings: list[SideReading] = Field(default_factory=list)


# ------------------------------------------- model-facing extraction schema (floats)


class DealDraft(BaseModel):
    tx_id: str
    seller: str
    buyer: str
    items: list[ItemRef]
    cash: float
    non_cash: list[ItemRef] = Field(default_factory=list)
    evidence: list[int]
    confidence: Confidence
    ambiguities: str | None = None

    def to_deal(self) -> Deal:
        return Deal(
            tx_id=self.tx_id,
            seller=self.seller,
            buyer=self.buyer,
            items=self.items,
            cash=Decimal(str(self.cash)),
            non_cash=self.non_cash,
            evidence=self.evidence,
            confidence=self.confidence,
            ambiguities=self.ambiguities,
            status="provisional",
        )


class OpeningAskDraft(BaseModel):
    """Model-facing twin of OpeningAsk: float in, Decimal out at the boundary."""

    item: ItemRef
    seller: str
    posted_ask: float
    evidence: list[int] = Field(default_factory=list)

    def to_opening_ask(self) -> OpeningAsk:
        return OpeningAsk(
            item=self.item,
            seller=self.seller,
            posted_ask=Decimal(str(self.posted_ask)),
            evidence=self.evidence,
        )


class ExtractionResult(BaseModel):
    deals: list[DealDraft] = Field(default_factory=list)
    opening_asks: list[OpeningAskDraft] = Field(default_factory=list)

    def to_opening_asks(self) -> list[OpeningAsk]:
        return [draft.to_opening_ask() for draft in self.opening_asks]
