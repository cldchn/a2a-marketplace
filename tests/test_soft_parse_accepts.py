"""Prose acceptances are salvaged into structured mirrors.

Some models say "I accept, let's make it happen" in the message field but
forget to populate the offer mirror. Under the strict schema-only path,
that reads as a rejection. Under soft-parse, the engine reconstructs the
mirror and treats it as an accept.

Only unambiguous acceptance survives. If the message also contains reject
language ("but", "instead", "would need"), the engine still rejects — the
model didn't commit, it counter-offered in prose.
"""
from decimal import Decimal
from pathlib import Path

import pytest

from whenagentmetagent.agent import Agent
from whenagentmetagent.board import Board
from whenagentmetagent.drivers.scripted import ScriptedDriver
from whenagentmetagent.market import Market, _reads_as_accept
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


@pytest.mark.parametrize(
    "message",
    [
        "I accept the offer.",
        "Great, let's make it happen!",
        "Locked in - thanks.",
        "you have a deal.",
        "I'll take it at $50.",
        "Sold to Buyer, done.",
        # from real Qwen 14B / Arcee transcripts
        "The Ghana painting is exactly $100 as I was asking. I'm happy to accept your offer. Let's make it happen!",
        "At $50, that's a deal we can ride into sunset on! Let's make it happen!",
    ],
)
def test_reads_as_accept_recognises_common_affirmations(message: str):
    assert _reads_as_accept(message) is True


@pytest.mark.parametrize(
    "message",
    [
        "",
        "no thanks",
        "I decline this offer.",
        "sorry, not for me",
        "I'll take it at $45 instead of $50",  # counter, not accept
        "I accept, but I would need it delivered.",  # conditional, treat as reject
        "That's rejected.",
        "walking away",
    ],
)
def test_reads_as_accept_rejects_ambiguous_or_negative_messages(message: str):
    assert _reads_as_accept(message) is False


def test_soft_parsed_accept_settles_the_deal(tmp_path: Path):
    """The full flow: buyer offers, seller responds with prose 'let's make it
    happen' and empty offer field, engine reconstructs the mirror and settles.
    This is the concrete Qwen 14B pattern we were losing deals to.
    """
    buyer_turn = Turn(
        reasoning="want the lamp",
        speak=True,
        message="I'll buy the lamp at $50",
        offer=Offer(
            counterparty="Seller",
            item_id="lamp",
            price=Decimal("50"),
            role="buyer",
        ),
    )
    # Seller responds with prose only — no offer mirror. Under strict rules
    # this would be a rejection.
    prose_accept = Turn(
        reasoning="accepting",
        speak=True,
        message="Sounds great — let's make it happen!",
        offer=None,
    )
    buyer = Agent(_buyer("buyer"), ScriptedDriver([buyer_turn]), "Buyer")
    seller = Agent(
        _seller("seller", [SellItem(id="lamp", label="Lamp")]),
        ScriptedDriver([prose_accept]),
        "Seller",
    )
    board = Board()
    offers_path = tmp_path / "offers.jsonl"
    market = Market(board, [buyer, seller], seed=1, offers_path=offers_path, turn_cap=3)
    market.run()

    board_text = " ".join(p.text for p in board.transcript())
    assert "[SETTLED]" in board_text, board_text
    assert "Seller sold 'lamp' to Buyer for $50" in board_text
