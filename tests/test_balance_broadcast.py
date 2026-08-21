"""After every settled deal, the market broadcasts a [BALANCES] line.

Ends the agent-side arithmetic burden and stops the "wait, let me recount"
class of failures we saw in the shotgun-family reasoning logs. Only the
two parties involved in the settlement are shown - other agents infer
their own state from prior settlements involving them.
"""
from decimal import Decimal
from pathlib import Path

from whenagentmetagent.agent import Agent
from whenagentmetagent.board import Board
from whenagentmetagent.drivers.scripted import ScriptedDriver
from whenagentmetagent.market import Market, _format_balances, _fmt_amount
from whenagentmetagent.schemas import Offer, Person, SellItem, Turn


def _seller(name: str) -> Person:
    return Person(
        person=name,
        budget=Decimal("100"),
        brief=f"I am {name}.",
        sells=[SellItem(id="lamp", label="Lamp")],
    )


def _buyer(name: str) -> Person:
    return Person(person=name, budget=Decimal("100"), brief=f"I am {name}.")


def test_settled_deal_posts_a_balances_line(tmp_path: Path):
    buyer_turn = Turn(
        reasoning="want the lamp",
        speak=True,
        message="I'll take the lamp at $30.",
        offer=Offer(counterparty="Seller", item_id="lamp", price=Decimal("30"), role="buyer"),
    )
    mirror = Turn(
        reasoning="mirror-accept",
        speak=False,
        message="",
        offer=Offer(counterparty="Buyer", item_id="lamp", price=Decimal("30"), role="seller"),
    )
    buyer = Agent(_buyer("buyer"), ScriptedDriver([buyer_turn]), "Buyer")
    seller = Agent(_seller("seller"), ScriptedDriver([mirror]), "Seller")
    board = Board()
    market = Market(board, [buyer, seller], seed=1, offers_path=tmp_path / "offers.jsonl", turn_cap=3)
    market.run()

    posts = board.transcript()
    settled = [p for p in posts if p.text.startswith("[SETTLED]")]
    balances = [p for p in posts if p.text.startswith("[BALANCES]")]
    assert len(settled) == 1
    assert len(balances) == 1
    # Buyer paid $30, so $70 remaining. Seller received $30 → $130.
    assert "Buyer: $70" in balances[0].text
    assert "Seller: $130" in balances[0].text


def test_balances_line_appears_immediately_after_settled(tmp_path: Path):
    """Order matters — agents scanning the board should see the balance
    right below the deal that changed it, not further down."""
    buyer_turn = Turn(
        reasoning="want",
        speak=True,
        message="I'll take it at $50.",
        offer=Offer(counterparty="Seller", item_id="lamp", price=Decimal("50"), role="buyer"),
    )
    mirror = Turn(
        reasoning="ok",
        speak=False,
        message="",
        offer=Offer(counterparty="Buyer", item_id="lamp", price=Decimal("50"), role="seller"),
    )
    buyer = Agent(_buyer("buyer"), ScriptedDriver([buyer_turn]), "Buyer")
    seller = Agent(_seller("seller"), ScriptedDriver([mirror]), "Seller")
    board = Board()
    market = Market(board, [buyer, seller], seed=1, offers_path=tmp_path / "offers.jsonl", turn_cap=3)
    market.run()

    texts = [p.text for p in board.transcript()]
    settled_idx = next(i for i, t in enumerate(texts) if t.startswith("[SETTLED]"))
    assert texts[settled_idx + 1].startswith("[BALANCES]")


def test_no_balances_post_on_rejected_offers(tmp_path: Path):
    """Rejections don't change cash, so no balance broadcast."""
    buyer_turn = Turn(
        reasoning="ambitious",
        speak=True,
        message="I'll take it at $500!",  # over budget
        offer=Offer(counterparty="Seller", item_id="lamp", price=Decimal("500"), role="buyer"),
    )
    buyer = Agent(_buyer("buyer"), ScriptedDriver([buyer_turn]), "Buyer")
    seller = Agent(_seller("seller"), ScriptedDriver([]), "Seller")
    board = Board()
    market = Market(board, [buyer, seller], seed=1, offers_path=tmp_path / "offers.jsonl", turn_cap=3)
    market.run()

    balances = [p for p in board.transcript() if p.text.startswith("[BALANCES]")]
    assert balances == []


def test_fmt_amount_trims_trailing_zeros():
    assert _fmt_amount(Decimal("50")) == "50"
    assert _fmt_amount(Decimal("50.00")) == "50"
    assert _fmt_amount(Decimal("12.5")) == "12.5"
    assert _fmt_amount(Decimal("12.50")) == "12.5"
    assert _fmt_amount(Decimal("0")) == "0"


def test_format_balances_lists_each_named_party():
    line = _format_balances(("Alice", Decimal("50")), ("Carol", Decimal("130")))
    assert line == "[BALANCES] Alice: $50, Carol: $130"
