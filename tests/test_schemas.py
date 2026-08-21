import json
from decimal import Decimal

import pytest
from pydantic import ValidationError

from whenagentmetagent.schemas import (
    ExtractionResult,
    ItemRef,
    OpeningAsk,
    SellItem,
    Turn,
    load_person,
)


def test_a_declined_reserve_is_a_valid_state():
    item = SellItem(id="stand", label='27" walnut monitor stand')
    assert item.reserve is None
    assert item.firmness == "unspecified"


def test_a_reserve_is_stored_as_decimal_not_float():
    item = SellItem(id="lamp", label="brass lamp", reserve="18", firmness="soft")
    assert item.reserve == Decimal("18")
    assert isinstance(item.reserve, Decimal)


def test_asking_is_optional_because_a_person_may_decline_to_price_something():
    item = SellItem(id="stand", label='27" walnut monitor stand')
    assert item.asking is None


def test_asking_is_stored_as_decimal_not_float():
    item = SellItem(id="lamp", label="brass lamp", asking="45", reserve="18", firmness="soft")
    assert item.asking == Decimal("45")
    assert isinstance(item.asking, Decimal)


def test_firmness_rejects_unknown_values():
    with pytest.raises(ValidationError):
        SellItem(id="lamp", label="brass lamp", reserve="18", firmness="firmish")


def test_a_pass_turn_needs_no_message():
    turn = Turn(reasoning="Nothing to add.", speak=False)
    assert turn.message == ""


def test_extraction_drafts_convert_float_cash_to_decimal():
    result = ExtractionResult.model_validate(
        {
            "deals": [
                {
                    "tx_id": "TX-lamp",
                    "seller": "maya",
                    "buyer": "devin",
                    "items": [{"id": "lamp", "label": "brass lamp"}],
                    "cash": 35.0,
                    "non_cash": [],
                    "evidence": [6, 7, 8],
                    "confidence": "high",
                    "ambiguities": None,
                }
            ]
        }
    )
    deal = result.deals[0].to_deal()
    assert deal.cash == Decimal("35.0")
    assert isinstance(deal.cash, Decimal)
    assert deal.status == "provisional"


def test_load_person_reads_the_artifact(tmp_path):
    path = tmp_path / "maya.json"
    path.write_text(
        json.dumps(
            {
                "person": "maya",
                "budget": 100,
                "brief": "Clearing out a lamp. Under twenty feels insulting.",
                "sells": [
                    {"id": "lamp", "label": "brass lamp", "reserve": 18, "firmness": "soft"}
                ],
                "buys": [],
            }
        ),
        encoding="utf-8",
    )
    person = load_person(path)
    assert person.person == "maya"
    assert person.budget == Decimal("100")
    assert person.sells[0].firmness == "soft"


def test_an_item_reference_defaults_to_one_unit_at_no_stated_price():
    """Unique objects are the common case and must stay unchanged: a painting
    is one of a thing, and most deals never break out a per-item price."""
    ref = ItemRef(label="brass lamp")
    assert ref.quantity == 1
    assert ref.price is None


def test_an_item_reference_can_carry_a_lot_size_and_its_share_of_the_cash():
    ref = ItemRef(id="baseballs", label="new baseballs", quantity=30, price="25")
    assert ref.quantity == 30
    assert ref.price == Decimal("25")
    assert isinstance(ref.price, Decimal)


def test_a_sell_item_is_a_single_object_unless_told_otherwise():
    assert SellItem(id="lamp", label="brass lamp").available == 1


def test_a_sell_item_can_be_a_divisible_lot():
    """asking and reserve are per unit, so one row covers any lot size the
    agents land on rather than needing a row per tier."""
    balls = SellItem(
        id="baseballs", label="new baseballs", asking="1", reserve="0.35", available=99
    )
    assert balls.available == 99
    assert balls.asking == Decimal("1")


def test_an_opening_ask_records_what_the_agent_posted_not_what_the_human_said():
    """Two different numbers. `asking` on SellItem is the price the person named
    at intake; posted_ask is the price their agent chose to open at from that
    same brief. The gap between them is where model quality showed up most in
    the source study - same ruby, one model asked $60 and another $40 - so
    recording only the final price loses the most informative quantity."""
    ask = OpeningAsk(
        item=ItemRef(id="lamp", label="brass lamp"),
        seller="maya",
        posted_ask="50",
        evidence=[1],
    )
    assert ask.posted_ask == Decimal("50")
    assert isinstance(ask.posted_ask, Decimal)
    assert ask.item.id == "lamp"


def test_extraction_converts_opening_asks_to_decimal_at_the_boundary():
    """Model-facing schemas use float because JSON Schema has no decimal type."""
    result = ExtractionResult.model_validate(
        {
            "deals": [],
            "opening_asks": [
                {
                    "item": {"id": "lamp", "label": "brass lamp"},
                    "seller": "maya",
                    "posted_ask": 50.0,
                    "evidence": [1],
                }
            ],
        }
    )
    asks = result.to_opening_asks()
    assert asks[0].posted_ask == Decimal("50.0")
    assert isinstance(asks[0].posted_ask, Decimal)
