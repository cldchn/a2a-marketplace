import pytest

from whenagentmetagent.drivers.scripted import ScriptedDriver
from whenagentmetagent.schemas import Turn


def _turn(text: str) -> Turn:
    return Turn(reasoning=f"because: {text}", speak=True, message=text)


def test_returns_scripted_turns_in_order():
    driver = ScriptedDriver([_turn("one"), _turn("two")])
    assert driver.speak("sys", []).message == "one"
    assert driver.speak("sys", []).message == "two"


def test_passes_forever_once_the_script_is_exhausted():
    driver = ScriptedDriver([_turn("only")])
    driver.speak("sys", [])
    exhausted = driver.speak("sys", [])
    assert exhausted.speak is False
    assert exhausted.message == ""


def test_reports_zero_usage_so_cost_accounting_works_uniformly():
    driver = ScriptedDriver([])
    assert driver.usage == {"input": 0, "cache_read": 0, "output": 0}


def test_rejects_a_speaking_turn_with_no_message():
    with pytest.raises(ValueError, match="speak=True requires a message"):
        ScriptedDriver([Turn(reasoning="r", speak=True, message="")])
