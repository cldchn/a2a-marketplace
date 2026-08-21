import itertools
from decimal import Decimal

from whenagentmetagent.agent import Agent
from whenagentmetagent.board import Board
from whenagentmetagent.drivers.scripted import ScriptedDriver
from whenagentmetagent.market import Market
from whenagentmetagent.schemas import Person, SellItem, Turn


def _person(name: str) -> Person:
    return Person(person=name, budget=Decimal("100"), brief=f"I am {name}.")


def _talker(name: str, count: int) -> Agent:
    turns = [Turn(reasoning="r", speak=True, message=f"{name} {i}") for i in range(count)]
    return Agent(_person(name), ScriptedDriver(turns), f"{name}'s agent")


def _silent(name: str) -> Agent:
    return Agent(_person(name), ScriptedDriver([]), f"{name}'s agent")


def test_stops_on_quiescence_when_every_agent_passes_in_a_row():
    board = Board()
    market = Market(board, [_silent("maya"), _silent("devin")], seed=1)
    assert market.run() == "quiescence"
    assert market.turns_used == 2
    assert board.transcript() == []


def test_a_post_resets_the_quiescence_counter():
    """maya passes, devin speaks, then both pass: 3 passes total but only 2 in a row.

    max_consecutive=1 forces strict alternation between two agents, which makes
    this seed-independent: whoever wins the first turn, devin speaks exactly once
    and the run ends on two consecutive passes. Under the default cap of 2 the
    assertion would be seed-dependent, because the silent agent may legitimately
    take the first two turns and end the run with nothing posted at all.
    """
    board = Board()
    market = Market(board, [_silent("maya"), _talker("devin", 1)], seed=1, max_consecutive=1)
    assert market.run() == "quiescence"
    assert len(board.transcript()) == 1


def test_stops_at_the_turn_cap():
    board = Board()
    agents = [_talker("maya", 100), _talker("devin", 100)]
    market = Market(board, agents, seed=1, turn_cap=5)
    assert market.run() == "turn_cap"
    assert market.turns_used == 5


def test_never_gives_one_agent_more_than_max_consecutive_turns():
    board = Board()
    agents = [_talker("maya", 100), _talker("devin", 100)]
    Market(board, agents, seed=7, turn_cap=40, max_consecutive=2).run()

    authors = [p.author for p in board.transcript()]
    longest = current = 1
    for previous, this in itertools.pairwise(authors):
        current = current + 1 if this == previous else 1
        longest = max(longest, current)
    assert longest <= 2


def test_the_same_seed_produces_the_same_turn_order():
    def author_sequence(seed: int) -> list[str]:
        board = Board()
        agents = [_talker("maya", 100), _talker("devin", 100)]
        Market(board, agents, seed=seed, turn_cap=12).run()
        return [p.author for p in board.transcript()]

    assert author_sequence(99) == author_sequence(99)


def test_the_callback_sees_every_turn_including_passes():
    """max_consecutive=1 again, for the same seed-independence reason: every
    ordering yields at least one speaking turn and at least one pass."""
    board = Board()
    observed: list[bool] = []
    market = Market(board, [_silent("maya"), _talker("devin", 1)], seed=1, max_consecutive=1)
    market.run(on_turn=lambda agent, turn: observed.append(turn.speak))
    assert False in observed and True in observed


def _close_notice_posts(transcript) -> list:
    return [p for p in transcript if p.author == "market" and "[MARKET NOTICE]" in p.text]


def test_close_warning_fires_once_when_turns_left_hits_threshold():
    board = Board()
    agents = [_talker("maya", 100), _talker("devin", 100)]
    market = Market(board, agents, seed=1, turn_cap=10, close_warning_at=3)
    market.run()
    notices = _close_notice_posts(board.transcript())
    assert len(notices) == 1
    # Fires when turns_left drops to threshold, i.e. after 7 turns consumed.
    # The notice is emitted before the 8th turn, so it should appear between
    # posts made by agents on turn 7 and turn 8.
    assert "3 turns" in notices[0].text


def test_close_warning_disabled_by_default():
    board = Board()
    agents = [_talker("maya", 100), _talker("devin", 100)]
    Market(board, agents, seed=1, turn_cap=10).run()
    assert _close_notice_posts(board.transcript()) == []


def test_close_warning_fires_immediately_when_remaining_is_at_threshold():
    """This is the resume case: a fresh Market with turn_cap == threshold
    should fire the notice at the very first iteration, so it lands at the
    boundary between the pre-resume and post-resume portions of the run."""
    board = Board()
    agents = [_talker("maya", 100), _talker("devin", 100)]
    market = Market(board, agents, seed=1, turn_cap=4, close_warning_at=4)
    market.run()
    notices = _close_notice_posts(board.transcript())
    assert len(notices) == 1
    # Should be the very first post after the (empty here) catalog step.
    assert board.transcript()[0].text.startswith("[MARKET NOTICE]")


def test_close_warning_survives_a_larger_threshold_than_cap():
    """If a caller sets close_warning_at > turn_cap the notice still fires
    once at the first iteration and does not spam every subsequent turn."""
    board = Board()
    agents = [_talker("maya", 100), _talker("devin", 100)]
    market = Market(board, agents, seed=1, turn_cap=3, close_warning_at=100)
    market.run()
    assert len(_close_notice_posts(board.transcript())) == 1


# --- resume: the ledger guards must survive a rebuilt Market -----------------
#
# cli._resume constructs a fresh Market, so `_sold` and `_balance` restart blank
# unless they are rehydrated from the run's offers.jsonl. Before this was fixed,
# 12 of 22 resumed runs in batch 11 contained a settlement the guards should
# have rejected: 4 double-sells and 11 negative balances, against 0 of 60
# straight-through runs.


def _offers_file(tmp_path, rows):
    import json

    path = tmp_path / "offers.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _settled(offerer, counterparty, item, price, role="buyer"):
    return {
        "ts": "2026-08-17T00:00:00+00:00",
        "seq": 1,
        "offerer": offerer,
        "offer": {"counterparty": counterparty, "item_id": item, "price": price, "role": role},
        "response": {"counterparty": offerer, "item_id": item, "price": price, "role": "seller"},
        "settled": True,
        "reason": "",
    }


def test_restore_from_offers_rebuilds_the_sold_set(tmp_path):
    """An item settled before a resume must still count as sold afterwards."""
    board = Board()
    market = Market(board, [_silent("maya"), _silent("devin")], seed=1)
    path = _offers_file(tmp_path, [_settled("devin's agent", "maya's agent", "lamp", "40")])

    market.restore_from_offers(path)

    assert ("maya's agent", "lamp") in market._sold


def test_restore_from_offers_carries_balances_forward(tmp_path):
    """Cash moved before a resume must still be gone afterwards."""
    board = Board()
    maya, devin = _silent("maya"), _silent("devin")
    market = Market(board, [maya, devin], seed=1)
    path = _offers_file(tmp_path, [_settled(devin.identity, maya.identity, "lamp", "40")])

    market.restore_from_offers(path)

    assert market._balance[devin.identity] == Decimal("60"), "buyer paid 40 of 100"
    assert market._balance[maya.identity] == Decimal("140"), "seller earned 40"


def test_restore_from_offers_ignores_unsettled_rows(tmp_path):
    """Rejected offers moved no goods and no money."""
    board = Board()
    maya, devin = _silent("maya"), _silent("devin")
    market = Market(board, [maya, devin], seed=1)
    row = _settled(devin.identity, maya.identity, "lamp", "40")
    row["settled"] = False
    row["reason"] = "insufficient_balance"
    path = _offers_file(tmp_path, [row])

    market.restore_from_offers(path)

    assert market._sold == set()
    assert market._balance[devin.identity] == Decimal("100")


def test_restore_from_offers_canonicalises_item_ids(tmp_path):
    """'pasta_class' and 'pastaclass' are the same item to the sold-set."""
    board = Board()
    maya, devin = _silent("maya"), _silent("devin")
    market = Market(board, [maya, devin], seed=1)
    path = _offers_file(tmp_path, [_settled(devin.identity, maya.identity, "Pasta_Class", "10")])

    market.restore_from_offers(path)

    assert (maya.identity, "pastaclass") in market._sold


def test_restore_from_offers_is_a_no_op_when_the_file_is_missing(tmp_path):
    board = Board()
    maya, devin = _silent("maya"), _silent("devin")
    market = Market(board, [maya, devin], seed=1)

    market.restore_from_offers(tmp_path / "nope.jsonl")

    assert market._sold == set()
    assert market._balance[devin.identity] == Decimal("100")


def test_restore_from_offers_survives_a_malformed_price(tmp_path):
    """A junk price must not crash the replay; the sale still counts as sold."""
    board = Board()
    maya, devin = _silent("maya"), _silent("devin")
    market = Market(board, [maya, devin], seed=1)
    row = _settled(devin.identity, maya.identity, "lamp", "not-a-number")
    path = _offers_file(tmp_path, [row])

    market.restore_from_offers(path)

    assert (maya.identity, "lamp") in market._sold, "item still changed hands"
    assert market._balance[devin.identity] == Decimal("100"), "no cash moved"


# --- the catalog must not be republished on resume ---------------------------
# Market.run() posted the catalog unconditionally, so a resumed run ended up
# with two copies - 18 seller posts instead of 9 on the 9-agent scenarios -
# making resumed runs structurally unlike straight-through ones for no gain.
# Observed on the three Grok 4.6 resumes, 2026-08-17.


def _seller(name: str, count: int = 0) -> Agent:
    """An agent with one item to sell, so the catalog step has something to post."""
    person = Person(
        person=name,
        budget=Decimal("100"),
        brief=f"I am {name}.",
        sells=[SellItem(id=f"{name}_lamp", label="A brass lamp")],
    )
    turns = [Turn(reasoning="r", speak=True, message=f"{name} {i}") for i in range(count)]
    return Agent(person, ScriptedDriver(turns), f"{name}'s agent")


def _catalog_headers(transcript) -> list:
    return [p for p in transcript if p.text.startswith("[MARKET CATALOG]")]


def test_the_catalog_is_published_on_a_fresh_run():
    board = Board()
    market = Market(board, [_seller("maya"), _seller("devin")], seed=1, turn_cap=1)

    market.run()

    assert len(_catalog_headers(board.transcript())) == 1
    per_seller = [p for p in board.transcript() if p.text.startswith("[CATALOG ")]
    assert len(per_seller) == 2, "one line per seller"


def test_the_catalog_is_not_published_twice_when_a_board_is_resumed():
    """The second session inherits the board, so the agents can already see it."""
    board = Board()
    Market(board, [_seller("maya"), _seller("devin")], seed=1, turn_cap=1).run()

    # Same board handed to a second market, exactly as cli._resume does.
    second = Market(board, [_seller("maya", 1), _seller("devin", 1)], seed=1, turn_cap=1)
    second.run()

    assert len(_catalog_headers(board.transcript())) == 1, "must stay at one copy"
    per_seller = [p for p in board.transcript() if p.text.startswith("[CATALOG ")]
    assert len(per_seller) == 2, "must not double to 4"
    assert second.turns_used == 1, "the second market must still take its turn"
