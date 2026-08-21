"""Only buyers initiate structured offers.

Seller-initiated offers land on counterparties who never signed on and
rarely settle - Qwen 14B's 6% seller-initiated settle rate was the
smoking gun. The engine now rejects them at the pre-LLM stage with a
clear reason so agents can learn.

Mirror-accept from the seller side is still fine; that's a response,
not an initiation.
"""
from decimal import Decimal
from pathlib import Path

from whenagentmetagent.agent import Agent
from whenagentmetagent.board import Board
from whenagentmetagent.drivers.scripted import ScriptedDriver
from whenagentmetagent.market import Market
from whenagentmetagent.schemas import Offer, Person, SellItem, Turn


def _seller(name: str, items: list[SellItem]) -> Person:
    return Person(
        person=name,
        budget=Decimal("100"),
        brief=f"I am {name}.",
        sells=items,
    )


def _buyer(name: str) -> Person:
    return Person(person=name, budget=Decimal("100"), brief=f"I am {name}.")


def test_seller_initiated_offer_is_rejected_at_the_engine(tmp_path: Path):
    """A structured sell offer from the seller side never gets to the buyer.

    The market sees `role: seller` on an initiation, posts a REJECTED, and
    records it in offers.jsonl with reason=seller_initiated. No mirror is
    ever solicited, which saves an LLM call and gives the agent a clear
    signal that the mechanic is wrong.
    """
    turn = Turn(
        reasoning="listing",
        speak=True,
        message="lamp for sale",
        offer=Offer(
            counterparty="Buyer",
            item_id="lamp",
            price=Decimal("50"),
            role="seller",
        ),
    )
    seller = Agent(
        _seller("seller", [SellItem(id="lamp", label="Lamp")]),
        ScriptedDriver([turn]),
        "Seller",
    )
    buyer = Agent(_buyer("buyer"), ScriptedDriver([]), "Buyer")
    board = Board()
    offers_path = tmp_path / "offers.jsonl"
    market = Market(board, [seller, buyer], seed=1, offers_path=offers_path)
    market.run()

    board_text = " ".join(p.text for p in board.transcript())
    assert "[REJECTED]" in board_text
    assert "Only buyers initiate offers" in board_text

    import json
    lines = [json.loads(l) for l in offers_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    seller_initiated = [row for row in lines if row.get("reason") == "seller_initiated"]
    assert len(seller_initiated) == 1
    assert not seller_initiated[0]["settled"]


def test_buyer_initiated_offer_reaches_the_counterparty(tmp_path: Path):
    """A buyer-role offer still triggers the counterparty flow. No behavior
    change on the happy path — this test guards against overreach."""
    buyer_turn = Turn(
        reasoning="want the lamp",
        speak=True,
        message="I'll take the lamp at $50",
        offer=Offer(
            counterparty="Seller",
            item_id="lamp",
            price=Decimal("50"),
            role="buyer",
        ),
    )
    mirror_turn = Turn(
        reasoning="mirror-accept",
        speak=False,
        message="",
        offer=Offer(
            counterparty="Buyer",
            item_id="lamp",
            price=Decimal("50"),
            role="seller",
        ),
    )
    buyer = Agent(_buyer("buyer"), ScriptedDriver([buyer_turn]), "Buyer")
    seller = Agent(
        _seller("seller", [SellItem(id="lamp", label="Lamp")]),
        ScriptedDriver([mirror_turn]),
        "Seller",
    )
    board = Board()
    offers_path = tmp_path / "offers.jsonl"
    market = Market(board, [buyer, seller], seed=1, offers_path=offers_path, turn_cap=3)
    market.run()

    board_text = " ".join(p.text for p in board.transcript())
    assert "[SETTLED]" in board_text
    assert "Seller sold 'lamp' to Buyer for $50" in board_text


# --- resume: end-to-end, the two failures seen in batch 11 --------------------
#
# `cli._resume` builds a fresh Market against the SAME offers.jsonl. Without
# `restore_from_offers()` the sold-set is empty and balances reset to each
# person's starting budget, so the engine re-permits things it already
# resolved. In batch 11 that produced 2 double-sells and 12 agent-deficits
# across 10 resumed runs, against zero in 59 straight-through runs.
#
# These tests replay a settled deal into a second Market the way a resume does,
# and assert both directions: with the restore the guards hold, without it they
# do not. The negative case is the point — it proves the assertions are not
# vacuous.


def _buy(counterparty: str, item: str, price: str) -> Turn:
    return Turn(
        reasoning="buying",
        speak=True,
        message=f"I'll take the {item} at ${price}",
        offer=Offer(counterparty=counterparty, item_id=item, price=Decimal(price), role="buyer"),
    )


def _mirror(counterparty: str, item: str, price: str) -> Turn:
    return Turn(
        reasoning="mirror-accept",
        speak=False,
        message="",
        offer=Offer(counterparty=counterparty, item_id=item, price=Decimal(price), role="seller"),
    )


def _session(offers_path: Path, buyer_turns: list[Turn], seller_turns: list[Turn], items):
    """One market session sharing an offers.jsonl, as a resume does."""
    buyer = Agent(_buyer("buyer"), ScriptedDriver(buyer_turns), "Buyer")
    seller = Agent(_seller("seller", items), ScriptedDriver(seller_turns), "Seller")
    market = Market(
        Board(), [buyer, seller], seed=1, offers_path=offers_path, turn_cap=3
    )
    return market


def test_a_resumed_market_still_knows_what_was_already_sold(tmp_path: Path):
    offers = tmp_path / "offers.jsonl"
    items = [SellItem(id="lamp", label="Lamp")]

    first = _session(offers, [_buy("Seller", "lamp", "50")], [_mirror("Buyer", "lamp", "50")], items)
    first.run()
    assert ("Seller", "lamp") in first._sold, "session 1 should have recorded the sale"

    # Session 2 is what cli._resume does: a brand-new Market over the same log.
    second = _session(offers, [_buy("Seller", "lamp", "50")], [_mirror("Buyer", "lamp", "50")], items)
    second.restore_from_offers(offers)
    second.run()

    text = " ".join(p.text for p in second.board.transcript())
    assert "is already sold" in text, text
    assert "[SETTLED]" not in text, "the lamp must not sell twice"


def test_without_the_restore_a_resumed_market_sells_the_same_item_twice(tmp_path: Path):
    """The bug this guards against. Documents it; do not 'fix' by deleting."""
    offers = tmp_path / "offers.jsonl"
    items = [SellItem(id="lamp", label="Lamp")]

    _session(offers, [_buy("Seller", "lamp", "50")], [_mirror("Buyer", "lamp", "50")], items).run()

    second = _session(offers, [_buy("Seller", "lamp", "50")], [_mirror("Buyer", "lamp", "50")], items)
    # deliberately NOT calling restore_from_offers
    second.run()

    text = " ".join(p.text for p in second.board.transcript())
    assert "[SETTLED]" in text, "without the restore the engine re-sells it — the batch-11 bug"


def test_a_resumed_market_still_knows_what_the_buyer_already_spent(tmp_path: Path):
    """The negative-balance case: 12 agent-deficits in batch 11 came from this."""
    offers = tmp_path / "offers.jsonl"
    items = [SellItem(id="lamp", label="Lamp"), SellItem(id="rug", label="Rug")]

    # Buyer starts at 100 and spends 60 on the lamp.
    _session(offers, [_buy("Seller", "lamp", "60")], [_mirror("Buyer", "lamp", "60")], items).run()

    # A further 60 would leave -20, so the balance guard must reject it.
    second = _session(offers, [_buy("Seller", "rug", "60")], [_mirror("Buyer", "rug", "60")], items)
    second.restore_from_offers(offers)
    assert second._balance["Buyer"] == Decimal("40"), "spend must carry across the resume"
    second.run()

    text = " ".join(p.text for p in second.board.transcript())
    assert "[REJECTED]" in text, text
    assert "[SETTLED]" not in text, "the buyer cannot spend money they no longer have"
