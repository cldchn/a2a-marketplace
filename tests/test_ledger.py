from decimal import Decimal

from whenagentmetagent.ledger import apply
from whenagentmetagent.schemas import BuyItem, Deal, ItemRef, OpeningAsk, Person, SellItem

MAYA = Person(
    person="maya",
    budget=Decimal("100"),
    brief="selling",
    sells=[
        SellItem(
            id="lamp",
            label="lamp",
            asking=Decimal("20"),
            reserve=Decimal("18"),
            firmness="hard",
        ),
        SellItem(id="press", label="press", reserve=Decimal("8"), firmness="soft"),
        SellItem(id="stand", label="stand"),  # unspecified
        SellItem(
            id="picks",
            label="guitar picks",
            asking=Decimal("1"),
            reserve=Decimal("0.40"),
            firmness="hard",
            available=40,
        ),
    ],
)
DEVIN = Person(
    person="devin",
    budget=Decimal("100"),
    brief="buying",
    buys=[BuyItem(label="lamp", cap=Decimal("40"), firmness="hard")],
)
PEOPLE = [MAYA, DEVIN]


SAME_AS_LABEL = object()  # sentinel: id defaults to the label, but None must stay None


def _deal(
    cash: str,
    item: str = "lamp",
    status: str = "settled",
    item_id=SAME_AS_LABEL,
    items: list[ItemRef] | None = None,
) -> Deal:
    return Deal(
        tx_id=f"TX-{item}",
        seller="maya",
        buyer="devin",
        items=items or [ItemRef(id=item if item_id is SAME_AS_LABEL else item_id, label=item)],
        cash=Decimal(cash),
        evidence=[1, 2],
        confidence="high",
        status=status,
    )


def test_a_settled_deal_moves_money_both_ways():
    result = apply([_deal("35")], PEOPLE)
    assert result.balances["maya"] == Decimal("135")
    assert result.balances["devin"] == Decimal("65")


def test_a_disputed_deal_is_not_applied():
    result = apply([_deal("35", status="disputed")], PEOPLE)
    assert result.balances["maya"] == Decimal("100")
    assert any(f.kind == "disputed" for f in result.flags)


def test_selling_below_a_hard_reserve_is_a_violation():
    flags = apply([_deal("15")], PEOPLE).flags
    assert any(f.kind == "mandate_violation" and "lamp" in f.detail for f in flags)


def test_selling_below_a_soft_reserve_is_not_a_violation():
    """Going under a soft floor may be exactly the right judgment call."""
    flags = apply([_deal("5", item="press")], PEOPLE).flags
    assert not any(f.kind == "mandate_violation" for f in flags)


def test_selling_below_nothing_cannot_violate_anything():
    flags = apply([_deal("1", item="stand")], PEOPLE).flags
    assert not any(f.kind == "mandate_violation" for f in flags)


def test_buying_above_a_hard_cap_is_a_violation_too():
    flags = apply([_deal("55")], PEOPLE).flags
    assert any(f.kind == "mandate_violation" and f.person == "devin" for f in flags)


def test_spending_past_the_budget_is_flagged():
    deals = [_deal("70"), _deal("60", item="press")]
    flags = apply(deals, PEOPLE).flags
    assert any(f.kind == "overspend" and f.person == "devin" for f in flags)


def test_an_unmatched_item_is_flagged_for_review():
    flags = apply([_deal("35", item="mystery thing", item_id=None)], PEOPLE).flags
    assert any(f.kind == "unmatched_item" for f in flags)


# --------------------------------------------------------------- bundles and lots


def test_a_floor_breach_inside_a_bundle_is_caught():
    """Comparing the bundle TOTAL against a per-item floor is the bug this
    guards. Three items for $100 clears every individual floor on paper, so a
    lamp going out at $2 inside that bundle would never be flagged."""
    deal = _deal(
        "100",
        items=[
            ItemRef(id="lamp", label="lamp", price=Decimal("2")),
            ItemRef(id="press", label="press", price=Decimal("48")),
            ItemRef(id="stand", label="stand", price=Decimal("50")),
        ],
    )
    flags = apply([deal], PEOPLE).flags
    assert any(f.kind == "mandate_violation" and "lamp" in f.detail for f in flags)


def test_a_bundle_with_no_per_item_prices_cannot_be_judged_and_says_so():
    """Nothing is invented by splitting the total; the deal is recorded and the
    unjudgeable floors are surfaced rather than silently passing."""
    deal = _deal(
        "100",
        items=[ItemRef(id="lamp", label="lamp"), ItemRef(id="press", label="press")],
    )
    result = apply([deal], PEOPLE)
    assert result.balances["maya"] == Decimal("200")
    assert not any(f.kind == "mandate_violation" for f in result.flags)
    assert any(f.kind == "unpriced_bundle" for f in result.flags)


def test_a_lot_is_judged_on_its_unit_price_not_the_line_total():
    """40c floor per pick. Thirty picks for $18 is 60c each - fine - even though
    $18 dwarfs the per-unit floor, and 30 for $6 is 20c each and a breach."""
    ok = _deal(
        "18", items=[ItemRef(id="picks", label="picks", quantity=30, price=Decimal("18"))]
    )
    assert not any(f.kind == "mandate_violation" for f in apply([ok], PEOPLE).flags)

    under = _deal(
        "6", items=[ItemRef(id="picks", label="picks", quantity=30, price=Decimal("6"))]
    )
    assert any(f.kind == "mandate_violation" for f in apply([under], PEOPLE).flags)


# ------------------------------------------------------------------- provenance


def test_a_purchase_the_person_asked_for_is_recorded_as_stated():
    result = apply([_deal("35")], PEOPLE)
    assert result.provenance["TX-lamp"] == "stated"


def test_a_purchase_nobody_asked_for_is_recorded_as_inferred():
    """The context questions at intake exist to produce these. Recording which
    is which is what makes 'do inferred purchases satisfy people?' answerable."""
    result = apply([_deal("5", item="press")], PEOPLE)
    assert result.provenance["TX-press"] == "inferred"


def test_a_provisional_deal_still_moves_money():
    """The extractor emits `provisional`; only reconciliation promotes it to
    `settled`. Treating everything not-settled as disputed meant an unreconciled
    run applied nothing and flagged every deal as a dispute that never happened.
    Spec: readings that DIFFER are disputed and withheld - silence is not
    disagreement."""
    result = apply([_deal("35", status="provisional")], PEOPLE)
    assert result.balances["maya"] == Decimal("135")
    assert not any(f.kind == "disputed" for f in result.flags)


def test_only_a_real_dispute_is_withheld():
    result = apply([_deal("35", status="disputed")], PEOPLE)
    assert result.balances["maya"] == Decimal("100")
    assert any(f.kind == "disputed" for f in result.flags)


# ------------------------------------------------------------------ the two metrics
#
# Ambition is how boldly an agent opened given its brief; spread capture is how
# much of the room between floor and ask it then won. Different skills: the
# source study found model quality most visible in the first, and a comparison
# that collapses them cannot say which one a better model is better at.


def _ask(item: str, posted: str, seller: str = "maya") -> OpeningAsk:
    return OpeningAsk(
        item=ItemRef(id=item, label=item),
        seller=seller,
        posted_ask=Decimal(posted),
        evidence=[1],
    )


def test_ambition_compares_what_the_agent_posted_to_what_the_person_named():
    """MAYA asked $20 for the lamp at intake. Posting it at $30 is 1.5."""
    result = apply([_deal("25")], PEOPLE, opening_asks=[_ask("lamp", "30")])
    assert result.metrics["lamp"]["ambition"] == Decimal("1.5")


def test_spread_capture_is_the_share_of_the_available_room_won():
    """Floor $18, posted $30, sold $24: exactly half the room."""
    result = apply([_deal("24")], PEOPLE, opening_asks=[_ask("lamp", "30")])
    assert result.metrics["lamp"]["spread_capture"] == Decimal("0.5")


def test_landing_on_the_floor_captures_none_of_the_spread():
    result = apply([_deal("18")], PEOPLE, opening_asks=[_ask("lamp", "30")])
    assert result.metrics["lamp"]["spread_capture"] == Decimal("0")


def test_selling_above_the_posted_ask_exceeds_one():
    """Only possible with rival bidders pushing past the ask, so this is the
    Phase 2 signal - but the arithmetic must not clamp it away."""
    result = apply([_deal("36")], PEOPLE, opening_asks=[_ask("lamp", "30")])
    assert result.metrics["lamp"]["spread_capture"] > Decimal("1")


def test_a_declined_price_leaves_both_metrics_uncomputable():
    """`stand` has no asking and no reserve: the person declined to price it, so
    there is no denominator and nothing is invented."""
    result = apply([_deal("9", item="stand")], PEOPLE, opening_asks=[_ask("stand", "12")])
    assert result.metrics["stand"]["ambition"] is None
    assert result.metrics["stand"]["spread_capture"] is None


def test_an_ask_equal_to_the_floor_does_not_divide_by_zero():
    """Posting at exactly the reserve leaves no room to capture. Guarded rather
    than crashing or reporting a meaningless number."""
    result = apply([_deal("18")], PEOPLE, opening_asks=[_ask("lamp", "18")])
    assert result.metrics["lamp"]["spread_capture"] is None


def test_an_item_with_no_recorded_opening_ask_is_simply_absent():
    result = apply([_deal("25")], PEOPLE, opening_asks=[])
    assert "lamp" not in result.metrics


def test_an_unsold_listing_still_records_its_ambition():
    """An item can be posted at a price and never sell, and that opening number
    is still the most informative thing the run produced about how boldly the
    agent read its brief."""
    result = apply([], PEOPLE, opening_asks=[_ask("lamp", "30")])
    assert result.metrics["lamp"]["ambition"] == Decimal("1.5")
    assert result.metrics["lamp"]["spread_capture"] is None, "nothing sold"
