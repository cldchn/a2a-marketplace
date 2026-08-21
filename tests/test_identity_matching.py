"""Verify the engine matches counterparty identities tolerantly.

Real-world models mangle identities in a handful of predictable ways —
stripping apostrophes, substituting underscores, dropping the 's agent'
suffix, or first-name-only. All of these should still resolve to the
correct agent. Without this, an agent that says 'Alices_agent' in the
offer field gets bounced with counterparty_not_found even though it
clearly meant Alice.
"""
from decimal import Decimal

import pytest

from whenagentmetagent.agent import Agent
from whenagentmetagent.board import Board
from whenagentmetagent.drivers.scripted import ScriptedDriver
from whenagentmetagent.market import Market, _identity_key
from whenagentmetagent.schemas import Person


def _person(name: str) -> Person:
    return Person(person=name, budget=Decimal("100"), brief=f"I am {name}.")


def _agent(name: str, identity: str) -> Agent:
    return Agent(_person(name), ScriptedDriver([]), identity)


@pytest.mark.parametrize(
    "written",
    [
        "Alice",                # canonical
        "alice",                # lowercase
        "ALICE",                # uppercase
        "Alice's agent",        # legacy identity form
        "Alice_agent",          # underscore substitution
        "Alices_agent",         # Qwen apostrophe-stripping mangling
        "Alice agent",          # apostrophe swallowed
    ],
)
def test_find_agent_recognises_common_manglings_of_the_same_name(written: str):
    market = Market(
        Board(),
        [_agent("alice", "Alice"), _agent("carol", "Carol")],
        seed=1,
    )
    assert market._find_agent(written) is not None
    assert market._find_agent(written).person.person == "alice"


def test_find_agent_still_works_for_legacy_apostrophe_identities():
    """Existing runs use 'Alice's agent' as identity. Match anything that
    normalises to the same alphanumeric core."""
    market = Market(
        Board(),
        [_agent("alice", "Alice's agent"), _agent("carol", "Carol's agent")],
        seed=1,
    )
    assert market._find_agent("Alice").person.person == "alice"
    assert market._find_agent("alice").person.person == "alice"
    assert market._find_agent("Alices_agent").person.person == "alice"


def test_find_agent_returns_none_for_a_name_no_one_holds():
    market = Market(
        Board(),
        [_agent("alice", "Alice"), _agent("carol", "Carol")],
        seed=1,
    )
    assert market._find_agent("Bob") is None
    assert market._find_agent("market") is None
    assert market._find_agent("") is None


def test_identity_key_returns_the_same_key_for_variants():
    variants = ["Alice", "alice", "Alice's agent", "Alices_agent", "Alice_agent"]
    keys = {_identity_key(v) for v in variants}
    assert keys == {"alice"}
