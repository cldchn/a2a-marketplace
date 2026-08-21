from decimal import Decimal

from whenagentmetagent.agent import Agent
from whenagentmetagent.board import Board
from whenagentmetagent.drivers.scripted import ScriptedDriver
from whenagentmetagent.schemas import Person, SellItem, Turn

MAYA = Person(
    person="maya",
    budget=Decimal("100"),
    brief="Clearing out a brass lamp. Under twenty feels insulting, but I want my closet back.",
    sells=[SellItem(id="lamp", label="brass lamp", reserve=Decimal("18"), firmness="soft")],
)


def _agent(turns: list[Turn]) -> Agent:
    return Agent(person=MAYA, driver=ScriptedDriver(turns), identity="Maya's agent")


def test_system_prompt_carries_the_prose_brief():
    assert "Under twenty feels insulting" in _agent([]).system_prompt


def test_system_prompt_states_the_budget_and_the_absence_of_a_human():
    prompt = _agent([]).system_prompt
    assert "$100" in prompt
    assert "no way to check back" in prompt.lower()
    assert "full authority" in prompt.lower()


def test_the_prompt_tells_agents_about_the_balance_broadcast():
    """First live run: a seller's agent recorded a $22 sale as "spent $22"
    (right arithmetic, inverted sign), a buyer reported $180 out of $100.
    Agents were doing arithmetic and getting it wrong.

    The fix is engine-side rather than prompt-side: after every settled deal
    the market posts a `[BALANCES]` line with both parties' remaining cash,
    so the prompt no longer has to teach agents to track it. The prompt now
    just tells them where to look and confirms the direction (buy subtracts,
    sell adds).
    """
    prompt = _agent([]).system_prompt.lower()
    assert "[balances]" in prompt
    assert "buying subtracts" in prompt
    assert "selling adds" in prompt


def test_system_prompt_asks_the_agent_to_stage_what_it_reveals():
    """The first live run opened by listing all seven items with every asking
    price, handing the other side complete information before learning
    anything.

    This is a disclosure instruction, not a length one, and it sits among the
    posture bullets so the subordination clause governs it: an agent told to
    be an expansive cowboy stays expansive. A "keep posts short" rule would
    override the person's stated style, which is the `style: firm` mistake
    wearing a different hat - so the prompt must NOT carry one.
    """
    prompt = _agent([]).system_prompt.lower()
    assert "reveal what you have in stages" in prompt
    assert "not about how much you write" in prompt


def test_the_length_default_is_a_habit_rather_than_a_cap():
    """Every post in the first live run exceeded 100 words (mean 194), and the
    median was still 158 after the staging fix, so 80 words binds on nearly
    everything rather than trimming outliers. That is deliberate - shorter,
    chattier posts read like a market - but it is why the guidance has to be a
    default that yields to the brief, since Alice asked for cowboy swagger and
    Bob for Lincoln's vocabulary. A cap would silence both.
    """
    prompt = _agent([]).system_prompt.lower()
    assert "under about 80 words" in prompt
    assert "a habit, not a limit" in prompt


def test_system_prompt_never_leaks_the_structured_reserve():
    """The agent reads prose. `reserve: 18` is for the ledger's flags, not the agent."""
    prompt = _agent([]).system_prompt
    assert "reserve" not in prompt.lower()
    assert "firmness" not in prompt.lower()


def test_system_prompt_never_leaks_the_reserve_value():
    """The test above is lexical: it catches the field names. This catches the
    number itself leaking under different prose ("your floor is 18"), which is
    the same breach the boundary exists to prevent.

    Relies on MAYA.brief deliberately saying "under twenty" rather than "18".
    """
    prompt = _agent([]).system_prompt
    assert str(MAYA.sells[0].reserve) not in prompt


def test_a_speaking_turn_lands_on_the_board():
    board = Board()
    agent = _agent([Turn(reasoning="anchor high", speak=True, message="Lamp, $45.")])
    agent.take_turn(board)
    assert [p.text for p in board.transcript()] == ["Lamp, $45."]
    assert board.transcript()[0].author == "Maya's agent"


def test_a_pass_posts_nothing():
    board = Board()
    agent = _agent([Turn(reasoning="nothing to add", speak=False)])
    result = agent.take_turn(board)
    assert result.speak is False
    assert board.transcript() == []


def test_reasoning_never_reaches_the_board():
    board = Board()
    agent = _agent([Turn(reasoning="my floor is 18", speak=True, message="Lamp, $45.")])
    agent.take_turn(board)
    assert "my floor is 18" not in board.transcript()[0].text


def test_the_agent_is_told_the_opening_is_its_own_decision():
    """Twenty-five listings across five runs all posted at exactly the figure
    from intake, because the interview had asked for an "opening price" and the
    agent obeyed. Ambition then measured nothing: it punished the agent for
    following instructions.

    The interview now asks what they WANT for the item, so the opening is the
    agent's call and the gap between the two becomes measurable - which is what
    the source study found model quality most visible in.
    """
    prompt = _agent([]).system_prompt.lower()
    assert "where you open is your decision" in prompt
    assert "open above it" in prompt
