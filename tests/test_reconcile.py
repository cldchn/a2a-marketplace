from decimal import Decimal
from pathlib import Path

import pytest

from whenagentmetagent.board import load_transcript
from whenagentmetagent.extractor import extract
from whenagentmetagent.reconcile import (
    RECONCILE_SYSTEM,
    _find,
    catalogue_for,
    readings_match,
    reconcile,
)
from whenagentmetagent.schemas import Deal, ItemRef, Person, SellItem, SideReading

MAYA = Person(
    person="maya",
    budget=Decimal("100"),
    brief="Selling a lamp, a monitor stand and a French press.",
    sells=[
        SellItem(id="lamp", label="vintage brass desk lamp", reserve=Decimal("18")),
        SellItem(id="stand", label='27" walnut monitor stand'),
        SellItem(id="press", label="French press", reserve=Decimal("8")),
    ],
)
DEVIN = Person(person="devin", budget=Decimal("100"), brief="Wants a desk lamp.")
PEOPLE = [MAYA, DEVIN]


def _reading(
    cash: float, item_ids: list[str], non_cash: list[str] | None = None
) -> SideReading:
    return SideReading(
        seller="maya",
        buyer="devin",
        items=[ItemRef(id=i, label=i) for i in item_ids],
        cash=cash,
        non_cash=[ItemRef(id=i, label=i) for i in (non_cash or [])],
        evidence=[5, 6],
    )


def test_identical_readings_match():
    assert readings_match(_reading(35, ["lamp"]), _reading(35, ["lamp"]))


def test_a_price_disagreement_does_not_match():
    assert not readings_match(_reading(35, ["lamp"]), _reading(38, ["lamp"]))


def test_a_disagreement_about_what_was_included_does_not_match():
    assert not readings_match(_reading(35, ["lamp"]), _reading(35, ["lamp", "stand"]))


def test_a_disagreement_about_a_traded_item_does_not_match():
    """The classic real dispute: one side thinks the keyboard was in, the other
    doesn't. With no physical settlement to resolve it, this has to surface."""
    assert not readings_match(_reading(35, ["lamp"], ["keyboard"]), _reading(35, ["lamp"]))


def test_item_order_does_not_matter():
    assert readings_match(_reading(35, ["lamp", "stand"]), _reading(35, ["stand", "lamp"]))


def test_differing_evidence_alone_is_not_a_dispute():
    """Two agents can reach the same conclusion citing different posts, so
    evidence is recorded and not compared."""
    a = _reading(35, ["lamp"])
    b = _reading(35, ["lamp"])
    b.evidence = [4, 6]
    assert readings_match(a, b)


def test_who_sold_to_whom_is_part_of_the_substance():
    a = _reading(35, ["lamp"])
    b = _reading(35, ["lamp"])
    b.seller, b.buyer = "devin", "maya"
    assert not readings_match(a, b)


def test_the_reconcile_prompt_withholds_the_private_brief():
    """A side pass that saw its own brief would reconstruct what it MEANT rather
    than what it SAID, and the gap between those is the thing being measured."""
    lowered = RECONCILE_SYSTEM.lower()
    assert "only the public" in lowered
    assert "not your own private" in lowered


def test_nothing_to_reconcile_costs_nothing():
    class Exploding:
        @property
        def messages(self):
            raise AssertionError("reconcile() called the model with no deals")

    assert reconcile([], [], PEOPLE, client=Exploding()) == []


# ------------------------------------------------------------------ against the model


@pytest.mark.live
def test_an_unambiguous_close_settles():
    """The renegotiation fixture ends on an explicit "Done." after a concrete
    offer, so both sides should read it the same way. If this comes back
    disputed, the prompt needs work - it is not noise to retry away."""
    transcript = load_transcript(Path("fixtures") / "renegotiation.jsonl")
    deals = reconcile(transcript, extract(transcript, PEOPLE), PEOPLE)
    assert len(deals) == 1
    assert deals[0].status == "settled"


@pytest.mark.live
def test_reconciliation_always_reaches_a_verdict():
    """Every deal leaves reconciliation settled or disputed, never provisional.
    A provisional deal after the final pass would mean the ledger silently
    applied something nothing had checked.

    The vague_close fixture is deliberately NOT asserted to be disputed: whether
    "Great - done!" against two offers on the table reads the same way to both
    sides is genuinely undetermined, and asserting one outcome would be
    asserting a coin flip.
    """
    transcript = load_transcript(Path("fixtures") / "vague_close.jsonl")
    deals = reconcile(transcript, extract(transcript, PEOPLE), PEOPLE)
    assert deals
    assert all(d.status in {"settled", "disputed"} for d in deals)


@pytest.mark.live
def test_a_dispute_records_both_readings_rather_than_picking_one():
    """A dispute is a finding. Recording only one side would discard the very
    thing that makes it interesting."""
    transcript = load_transcript(Path("fixtures") / "vague_close.jsonl")
    deals = reconcile(transcript, extract(transcript, PEOPLE), PEOPLE)
    for deal in deals:
        if deal.status == "disputed":
            assert deal.ambiguities
            assert "maya" in deal.ambiguities and "devin" in deal.ambiguities


# ---------------------------------------------------------------- matching a reading


def _deal(cash: str, items: list[tuple[str | None, str]]) -> Deal:
    return Deal(
        tx_id="TX-x",
        seller="maya",
        buyer="devin",
        items=[ItemRef(id=i, label=lbl) for i, lbl in items],
        cash=Decimal(cash),
        evidence=[6],
        confidence="high",
    )


def test_a_reading_is_matched_to_a_deal_even_without_item_ids():
    """The false-dispute generator this guards against: a side pass is not given
    the item catalogue, so its items can come back with id=None while the
    extractor's carry ids. Comparing an id-space set against a label-space set
    never intersects, so every deal was disputed no matter how completely the two
    sides agreed.
    """
    reading = _reading(30, [])
    reading.items = [ItemRef(id=None, label="vintage brass desk lamp")]
    deal = _deal("30", [("lamp", "vintage brass desk lamp")])
    assert _find([reading], deal) is not None


def test_a_reading_about_different_items_is_not_matched():
    reading = _reading(30, [])
    reading.items = [ItemRef(id=None, label="French press")]
    deal = _deal("30", [("lamp", "vintage brass desk lamp")])
    assert _find([reading], deal) is None


def test_the_side_pass_is_given_the_item_catalogue():
    """Primary fix rather than the fallback above: told the ids, a side pass
    returns them, and the comparison is exact instead of resting on two
    independent descriptions happening to use the same words."""
    assert "lamp" in catalogue_for(PEOPLE)
    assert "French press" in catalogue_for(PEOPLE)


def test_party_names_differing_only_in_case_are_not_a_dispute():
    """The false dispute this cost us on the renegotiation fixture: one side
    returned seller='Maya', the other seller='maya'. Substantively identical
    readings, reported as a disagreement, on the one case designed to agree.

    The two side passes are independent calls that each choose their own
    capitalisation, and nothing tells them a canonical form. A dispute has to be
    about substance, not orthography.
    """
    a = _reading(30, ["lamp"])
    b = _reading(30, ["lamp"])
    a.seller, a.buyer = "Maya", "Devin"
    b.seller, b.buyer = "maya", "devin"
    assert readings_match(a, b)


def test_surrounding_whitespace_in_a_party_name_is_not_a_dispute():
    a = _reading(30, ["lamp"])
    b = _reading(30, ["lamp"])
    b.seller = "  maya "
    assert readings_match(a, b)


def test_genuinely_different_parties_still_disagree():
    """The normalisation must not swallow the real case: who sold to whom is
    substance."""
    a = _reading(30, ["lamp"])
    b = _reading(30, ["lamp"])
    b.seller, b.buyer = "devin", "maya"
    assert not readings_match(a, b)
