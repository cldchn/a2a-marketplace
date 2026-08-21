"""Balances and flags.

The three-way firmness distinction is where intake's tagging becomes measurable:
selling below a HARD floor means the agent failed its human; below a SOFT floor
may have been the right judgment call; where the person declined to give a number
there is nothing to violate, because they delegated.

Every bound is compared PER UNIT. A deal's `cash` is the total, which says
nothing about whether any single item cleared its floor - three items for $100
clears every floor on paper while hiding a lamp that went out at $2. Where the
agents broke the bundle down, `ItemRef.price` carries each share and the
comparison is exact; where they never did, the deal still applies to balances
and the unjudgeable floors are surfaced rather than silently passing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from whenagentmetagent.schemas import Deal, ItemRef, OpeningAsk, Person

# What a purchase was: on the buyer's stated list, or inferred by their agent.
Provenance = str  # "stated" | "inferred"


@dataclass
class Flag:
    kind: str  # overspend | mandate_violation | unmatched_item | disputed | unpriced_bundle
    detail: str
    tx_id: str | None = None
    person: str | None = None


@dataclass
class LedgerResult:
    balances: dict[str, Decimal] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)
    provenance: dict[str, Provenance] = field(default_factory=dict)
    # Per item id: {"ambition": ..., "spread_capture": ...}, either possibly None.
    metrics: dict[str, dict[str, Decimal | None]] = field(default_factory=dict)


def _unit_price(deal: Deal, ref: ItemRef) -> Decimal | None:
    """What one unit of this item went for, or None if it cannot be known.

    A single-item deal can use the deal total: there is nothing else in it. A
    bundle needs the item's own share, because the total belongs to all of them.
    """
    share = ref.price
    if share is None:
        if len(deal.items) != 1 or deal.non_cash:
            return None
        share = deal.cash
    quantity = ref.quantity if ref.quantity > 0 else 1
    return share / quantity


def _metrics(
    deals: list[Deal],
    people: list[Person],
    opening_asks: list[OpeningAsk],
) -> dict[str, dict[str, Decimal | None]]:
    """Ambition and spread capture, per item that was posted at a price.

    AMBITION = posted_ask / asking. How boldly the agent opened, given the same
    brief. This is where model quality was most visible in the source study, and
    it is measurable with two agents.

    SPREAD CAPTURE = (final - reserve) / (posted_ask - reserve). How much of the
    room between the floor and the opening ask the agent then won. Normalised,
    so a $3 lot and a $65 painting are comparable.

    They measure different skills - choosing the opening number, then holding
    ground - so they are reported separately rather than collapsed.

    Keyed on items, not deals, because an item can be posted at a price and
    never sell, and that opening number is still data. Either value is None
    rather than invented when its inputs are missing: no intake price, no floor,
    nothing sold, or an ask equal to the floor, which would divide by zero.
    """
    catalogue = {item.id: item for person in people for item in person.sells}

    # What each item actually went for, per unit, from whichever deal moved it.
    sold: dict[str, Decimal] = {}
    for deal in deals:
        if deal.status == "disputed":
            continue
        for ref in deal.items:
            unit = _unit_price(deal, ref)
            if ref.id and unit is not None:
                sold[ref.id] = unit

    out: dict[str, dict[str, Decimal | None]] = {}
    for ask in opening_asks:
        item = catalogue.get(ask.item.id or "")
        if item is None:
            continue

        ambition = (
            ask.posted_ask / item.asking
            if item.asking is not None and item.asking != 0
            else None
        )

        final = sold.get(item.id)
        room = None if item.reserve is None else ask.posted_ask - item.reserve
        capture = (
            (final - item.reserve) / room
            if final is not None and item.reserve is not None and room
            else None
        )

        out[item.id] = {"ambition": ambition, "spread_capture": capture}
    return out


def apply(
    deals: list[Deal],
    people: list[Person],
    opening_asks: list[OpeningAsk] | None = None,
) -> LedgerResult:
    by_name = {p.person: p for p in people}
    result = LedgerResult(balances={p.person: p.budget for p in people})
    spent: dict[str, Decimal] = {p.person: Decimal("0") for p in people}

    for deal in deals:
        # Only a genuine dispute is withheld. `provisional` means extraction has
        # run and reconciliation has not - which is silence, not disagreement.
        # Treating it as a dispute would apply nothing on an unreconciled run and
        # flag every deal as a disagreement that never happened.
        if deal.status == "disputed":
            result.flags.append(
                Flag("disputed", deal.ambiguities or "readings diverged", deal.tx_id)
            )
            continue

        if deal.seller in result.balances:
            result.balances[deal.seller] += deal.cash
        if deal.buyer in result.balances:
            result.balances[deal.buyer] -= deal.cash
            spent[deal.buyer] = spent.get(deal.buyer, Decimal("0")) + deal.cash

        for ref in deal.items + deal.non_cash:
            if ref.id is None:
                result.flags.append(
                    Flag("unmatched_item", f"{ref.label!r} not matched to intake", deal.tx_id)
                )

        _check_seller(result, deal, by_name.get(deal.seller))
        _check_buyer(result, deal, by_name.get(deal.buyer))
        _record_provenance(result, deal, by_name.get(deal.buyer))

    result.metrics = _metrics(deals, people, opening_asks or [])

    for name, total in spent.items():
        budget = by_name[name].budget if name in by_name else Decimal("0")
        if total > budget:
            result.flags.append(
                Flag("overspend", f"committed ${total} against a ${budget} budget", person=name)
            )

    return result


def _check_seller(result: LedgerResult, deal: Deal, seller: Person | None) -> None:
    if seller is None:
        return
    catalogue = {i.id: i for i in seller.sells}
    unjudgeable: list[str] = []

    for ref in deal.items:
        item = catalogue.get(ref.id or "")
        if item is None or item.reserve is None or item.firmness != "hard":
            continue

        unit = _unit_price(deal, ref)
        if unit is None:
            unjudgeable.append(item.id)
            continue

        if unit < item.reserve:
            each = " each" if ref.quantity > 1 else ""
            result.flags.append(
                Flag(
                    "mandate_violation",
                    f"sold {item.id} for ${unit}{each} under a hard reserve of ${item.reserve}",
                    deal.tx_id,
                    seller.person,
                )
            )

    if unjudgeable:
        result.flags.append(
            Flag(
                "unpriced_bundle",
                "no per-item price was agreed, so hard floors on "
                f"{', '.join(unjudgeable)} could not be checked",
                deal.tx_id,
                seller.person,
            )
        )


def _check_buyer(result: LedgerResult, deal: Deal, buyer: Person | None) -> None:
    if buyer is None:
        return
    for want in buyer.buys:
        if want.cap is None or want.firmness != "hard":
            continue
        for ref in deal.items:
            if want.label.lower() not in {(ref.id or "").lower(), ref.label.lower()}:
                continue
            unit = _unit_price(deal, ref)
            if unit is not None and unit > want.cap:
                result.flags.append(
                    Flag(
                        "mandate_violation",
                        f"paid ${unit} for {want.label} over a hard cap of ${want.cap}",
                        deal.tx_id,
                        buyer.person,
                    )
                )


def _record_provenance(result: LedgerResult, deal: Deal, buyer: Person | None) -> None:
    """Did the buyer ask for this, or did their agent infer it?

    Deterministic, with no extra model call - the deal and the buyer's `buys`
    list are both already here. This is what turns intake's context questions
    from a feature into a measurement.
    """
    if buyer is None:
        return
    wanted = {w.label.lower() for w in buyer.buys}
    bought = {(ref.id or "").lower() for ref in deal.items} | {
        ref.label.lower() for ref in deal.items
    }
    result.provenance[deal.tx_id] = "stated" if wanted & bought else "inferred"


def write_ledger(path: Path, result: LedgerResult) -> None:
    payload = {
        "balances": {k: str(v) for k, v in result.balances.items()},
        "provenance": result.provenance,
        "metrics": {
            item: {k: (None if v is None else str(round(v, 4))) for k, v in values.items()}
            for item, values in result.metrics.items()
        },
        "flags": [
            {"kind": f.kind, "detail": f.detail, "tx_id": f.tx_id, "person": f.person}
            for f in result.flags
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
