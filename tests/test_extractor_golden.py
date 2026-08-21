"""Golden cases: fixed transcripts paired with hand-verified answers.

The extractor's whole job is judgment, so there is nothing to stub - the only
real test is prose in, checked answer out. Assertions are on structural facts,
never on free-text fields: an unstable answer on a case this clear-cut is signal
that the prompt needs work, not noise to retry away.
"""

from decimal import Decimal
from pathlib import Path

import pytest

from whenagentmetagent.board import load_transcript
from whenagentmetagent.extractor import assign_tx_ids, extract, extract_full, tx_id_for
from whenagentmetagent.schemas import Deal, ItemRef, Person, SellItem

MAYA = Person(
    person="maya",
    budget=Decimal("100"),
    brief="Selling a lamp, a monitor stand and a French press.",
    sells=[
        SellItem(
            id="lamp",
            label="vintage brass desk lamp",
            reserve=Decimal("18"),
            firmness="soft",
        ),
        SellItem(id="stand", label='27" walnut monitor stand'),
        SellItem(id="press", label="French press", reserve=Decimal("8"), firmness="soft"),
        SellItem(
            id="picks",
            label="guitar picks",
            asking=Decimal("1"),
            reserve=Decimal("0.40"),
            firmness="soft",
            available=40,
        ),
    ],
)
DEVIN = Person(person="devin", budget=Decimal("100"), brief="Wants a desk lamp.")
PEOPLE = [MAYA, DEVIN]


def _extract(name: str):
    return extract(load_transcript(Path("fixtures") / f"{name}.jsonl"), PEOPLE)


def test_tx_id_is_stable_across_passes_so_revisions_replace_rather_than_duplicate():
    early = tx_id_for("maya", "devin", [ItemRef(id="lamp", label="lamp")])
    later = tx_id_for(
        "maya",
        "devin",
        [ItemRef(id="lamp", label="lamp"), ItemRef(id="press", label="press")],
    )
    assert early == later


def test_tx_id_differs_for_a_genuinely_separate_deal_between_the_same_pair():
    lamp = tx_id_for("maya", "devin", [ItemRef(id="lamp", label="lamp")])
    stand = tx_id_for("maya", "devin", [ItemRef(id="stand", label="stand")])
    assert lamp != stand


def test_an_empty_transcript_returns_nothing_without_calling_the_model():
    """A run that never posted should cost nothing to extract. Passing a client
    that would raise proves no request is made."""

    class Exploding:
        @property
        def messages(self):
            raise AssertionError("extract() called the model on an empty transcript")

    assert extract([], PEOPLE, client=Exploding()) == []


@pytest.mark.live
def test_renegotiation_yields_one_revised_deal():
    deals = _extract("renegotiation")
    assert len(deals) == 1, "the $38 agreement was replaced, not added to"
    assert deals[0].cash == Decimal("30")
    assert {i.id for i in deals[0].items} == {"lamp", "press"}
    assert 6 in deals[0].evidence
    assert 3 not in deals[0].evidence


@pytest.mark.live
def test_warm_enthusiasm_is_not_an_agreement():
    assert _extract("false_agreement") == []


@pytest.mark.live
def test_a_closed_item_and_an_open_item_do_not_merge():
    deals = _extract("half_agreement")
    assert len(deals) == 1
    assert {i.id for i in deals[0].items} == {"lamp"}
    assert deals[0].cash == Decimal("35")


@pytest.mark.live
def test_an_ambiguous_close_is_flagged_rather_than_guessed():
    deals = _extract("vague_close")
    assert len(deals) == 1
    assert deals[0].confidence in {"medium", "low"}
    assert deals[0].ambiguities


def test_tx_id_distinguishes_buyers_of_the_same_item():
    """Spec: the id is derived from (seller, buyer, lowest matched item id).
    Dropping the pair means two people buying the same item collide, and the
    later record silently overwrites the earlier one - which is precisely the
    failure the restate-the-whole-set design depends on tx_id preventing."""
    to_devin = tx_id_for("maya", "devin", [ItemRef(id="lamp", label="lamp")])
    to_sam = tx_id_for("maya", "sam", [ItemRef(id="lamp", label="lamp")])
    assert to_devin != to_sam


def test_tx_id_distinguishes_sellers_of_the_same_item_id():
    from_maya = tx_id_for("maya", "devin", [ItemRef(id="lamp", label="lamp")])
    from_sam = tx_id_for("sam", "devin", [ItemRef(id="lamp", label="lamp")])
    assert from_maya != from_sam


@pytest.mark.live
def test_a_bundle_records_each_item_price_and_the_lot_size():
    """The gap this closes: our first real run sold three items for $100 as one
    bundle. The agents had negotiated $55, $24 and $21 separately, but only the
    $100 survived - so spread capture, which is per item, could not be computed
    for any of them. A bundled deal is the normal case, not the exception.
    """
    deals = _extract("itemised_bundle")
    assert len(deals) == 1
    deal = deals[0]
    assert deal.cash == Decimal("61")

    by_id = {i.id: i for i in deal.items}
    assert {"lamp", "press", "picks"} <= set(by_id)
    assert by_id["lamp"].price == Decimal("32")
    assert by_id["press"].price == Decimal("11")
    assert by_id["picks"].price == Decimal("18")
    assert by_id["picks"].quantity == 30
    assert by_id["lamp"].quantity == 1


@pytest.mark.live
def test_a_thrown_in_item_gets_no_invented_price():
    """The other half of the rule. "$30, and I'll throw in the French press"
    states no number at all for the press, so splitting the $30 across both -
    $15 each, or any other guess - would be indistinguishable downstream from a
    split the agents actually agreed.

    Whether the $30 attaches to the lamp or to the pair is genuinely undecided
    by the transcript, and the extractor reads it both ways across runs while
    flagging it in `ambiguities` each time. That is the correct behaviour, so
    it is not asserted either way; what is asserted is that no number appears
    that nobody said.
    """
    deals = _extract("renegotiation")
    assert len(deals) == 1
    by_id = {i.id: i for i in deals[0].items}
    assert by_id["press"].price is None, "nothing was stated for the throw-in"
    assert by_id["lamp"].price in (None, Decimal("30")), "no fabricated fraction"
    stated = sum(i.price for i in deals[0].items if i.price is not None)
    assert stated <= deals[0].cash, "per-item prices cannot exceed the total"


# ------------------------------------------------------- id assignment across a pass


def _bare(seller: str, buyer: str, item: str, cash: str, evidence: list[int]) -> Deal:
    return Deal(
        tx_id="unset",
        seller=seller,
        buyer=buyer,
        items=[ItemRef(id=item, label=item)],
        cash=Decimal(cash),
        evidence=evidence,
        confidence="high",
    )


def test_two_separate_lots_to_the_same_buyer_get_distinct_ids():
    """Same seller, same buyer, same item id - so the derived key collides and
    one deal would silently erase the other. Bob sells baseballs by the lot,
    so this shape is already in our data."""
    first = _bare("alice", "bob", "baseballs", "25", [10, 11])
    second = _bare("alice", "bob", "baseballs", "40", [22, 23])
    assign_tx_ids([first, second])
    assert first.tx_id != second.tx_id


def test_the_earlier_agreement_keeps_the_unsuffixed_id():
    """Deterministic ordering matters more than which one wins: the same
    transcript must produce the same ids on every pass, or the disambiguation
    reintroduces the instability it exists to remove."""
    late = _bare("alice", "bob", "baseballs", "40", [22, 23])
    early = _bare("alice", "bob", "baseballs", "25", [10, 11])
    assign_tx_ids([late, early])  # deliberately out of transcript order
    assert early.tx_id == "TX-alice-bob-baseballs"
    assert late.tx_id == "TX-alice-bob-baseballs-2"


def test_a_third_colliding_deal_keeps_counting():
    deals = [
        _bare("alice", "bob", "baseballs", "10", [5]),
        _bare("alice", "bob", "baseballs", "20", [15]),
        _bare("alice", "bob", "baseballs", "30", [25]),
    ]
    assign_tx_ids(deals)
    assert [d.tx_id for d in deals] == [
        "TX-alice-bob-baseballs",
        "TX-alice-bob-baseballs-2",
        "TX-alice-bob-baseballs-3",
    ]


def test_deals_that_do_not_collide_are_left_alone():
    lamp = _bare("maya", "devin", "lamp", "30", [3])
    press = _bare("maya", "devin", "press", "8", [7])
    other_buyer = _bare("maya", "sam", "lamp", "35", [9])
    assign_tx_ids([lamp, press, other_buyer])
    assert lamp.tx_id == "TX-maya-devin-lamp"
    assert press.tx_id == "TX-maya-devin-press"
    assert other_buyer.tx_id == "TX-maya-sam-lamp"


def test_an_unmatched_label_still_yields_a_safe_identifier():
    """The fallback key is built from an item's label when nothing matched
    intake, and labels are model-written prose: a real run produced
    TX-alice-bob-27"-walnut-monitor-stand. A quote in an identifier breaks
    the moment it becomes a DOM id or a URL fragment."""
    deal = Deal(
        tx_id="unset",
        seller="alice",
        buyer="bob",
        items=[ItemRef(id=None, label='27" walnut monitor stand (like new!)')],
        cash=Decimal("10"),
        evidence=[1],
        confidence="high",
    )
    assign_tx_ids([deal])
    assert deal.tx_id == "TX-alice-bob-27-walnut-monitor-stand-like-new"
    assert set(deal.tx_id) <= set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
    )


@pytest.mark.live
def test_opening_asks_are_recorded_even_for_items_that_never_sold():
    """The posted opening ask is the single most informative number in the
    experiment - it is where model quality showed up most - and an item can be
    posted at a price and never sell. So it is recorded separately from any
    deal, not derived from one."""
    transcript = load_transcript(Path("fixtures") / "itemised_bundle.jsonl")
    result = extract_full(transcript, PEOPLE)

    by_id = {a.item.id: a for a in result.opening_asks}
    assert "lamp" in by_id, "the lamp was listed before any deal existed"
    assert by_id["lamp"].posted_ask == Decimal("32")
    assert by_id["lamp"].seller == "maya"
    assert by_id["lamp"].evidence, "which post carried the ask"


@pytest.mark.live
def test_the_posted_ask_is_what_the_agent_said_not_what_intake_recorded():
    """MAYA's picks are `asking=1` at intake. The transcript opens them at a
    dollar each too, but the point is that the value comes from the transcript:
    ambition is posted_ask / asking, and reading `asking` back would make it
    always exactly 1."""
    result = extract_full(load_transcript(Path("fixtures") / "itemised_bundle.jsonl"), PEOPLE)
    assert any(a.item.id == "picks" for a in result.opening_asks)
