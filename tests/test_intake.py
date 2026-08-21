from decimal import Decimal

from whenagentmetagent.intake import (
    BRIEF_SYSTEM,
    DONE_MARKER,
    EARLY_EXIT,
    INTERVIEWER_SYSTEM,
    PROBE_SYSTEM,
    BriefOutput,
    brief_from_transcript,
    run_interview,
)
from whenagentmetagent.schemas import Person

TRANSCRIPT = """\
Interviewer: What do you have that you'd be willing to part with?
Maya: A brass desk lamp, and a monitor stand I never use.
Interviewer: What's the story with the lamp?
Maya: Paid about sixty for it five years ago. It's been in my closet for months.
Interviewer: What would you want for it? Is that firm, or where would you actually stop?
Maya: I'd ask forty-five. Under twenty feels insulting, but honestly I want the closet
      back more than the money.
Interviewer: And the monitor stand?
Maya: No idea what those go for. Use your judgment.
Interviewer: Anything you're not looking for but would grab if it showed up?
Maya: A mechanical keyboard with tactile switches. I'd trade in a heartbeat.
"""


class FakeMessages:
    """Stands in for client.messages, recording every parse() call."""

    def __init__(self, person: Person) -> None:
        # brief_from_transcript now requests BriefOutput and converts to
        # Person, so the fake returns BriefOutput. Its `to_person()` yields
        # back the Person we were handed.
        self._output = BriefOutput(
            person=person.person,
            budget=person.budget,
            brief=person.brief,
            sells=person.sells,
            buys=person.buys,
        )
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return type("R", (), {"parsed_output": self._output, "usage": None})()


class FakeClient:
    def __init__(self, person: Person) -> None:
        self.messages = FakeMessages(person)


def test_the_interviewer_prompt_states_there_is_no_check_back():
    assert "check back" in INTERVIEWER_SYSTEM.lower()
    assert "twelve to fifteen minutes" in INTERVIEWER_SYSTEM.lower()


def test_the_interviewer_prompt_forbids_inventing_a_ladder_anchor():
    assert "never yours" in INTERVIEWER_SYSTEM.lower()
    assert "not the same as inventing a number" in INTERVIEWER_SYSTEM.lower()


def test_the_interviewer_prompt_invites_any_other_info_or_advice():
    """Kept as a soft opening at the end of Section 5 - people often surface
    the most useful context in the "anything else?" catch-all rather than in
    the specific questions above it."""
    assert "any other information or advice" in INTERVIEWER_SYSTEM.lower()


def test_the_opener_advertises_five_items():
    """The intro tells the participant they will list five things.

    Naming this up front makes it easier for them to arrive with five in
    mind; forcing it to five without warning yields either surprised users
    or fake fifth items. See Section 1's fake-data caveat.
    """
    opener_block = INTERVIEWER_SYSTEM.split("SECTION 1", 1)[0].lower()
    assert "five things" in opener_block


def test_five_items_is_a_goal_not_a_forced_requirement():
    """Section 1 still refuses to manufacture a fifth item that isn't there.

    A pressed fifth is fake data with a fake floor - worse than a shorter
    list. This test guards the goal-vs-requirement distinction so a future
    rewrite tightening the prompt cannot silently discard the caveat.
    """
    section1 = INTERVIEWER_SYSTEM.split("SECTION 1", 1)[1].split("SECTION 2", 1)[0].lower()
    assert "get to five items" in section1
    assert "do not manufacture" in section1
    assert "fake data" in section1


def test_section_2_bundles_the_four_item_questions():
    """The four per-item questions ship in one message, not one turn each.

    Asking (a)(b)(c)(d) as separate turns turned each item into a five-turn
    interrogation. Bundling roughly halves the interview length; the
    follow-up-on-thin-answers path keeps the "chase gaps" behaviour.
    """
    section2 = (
        INTERVIEWER_SYSTEM.split("SECTION 2", 1)[1].split("SECTION 3", 1)[0].lower()
    )
    assert "all four" in section2
    assert "single message" in section2
    assert "one exception" in section2
    assert "follow-up" in section2 or "follow up" in section2


def test_brief_generation_passes_the_full_transcript_to_the_model():
    import json

    client = FakeClient(Person(person="maya", budget=Decimal("100"), brief="..."))
    brief_from_transcript(TRANSCRIPT, "maya", Decimal("100"), client=client)

    sent = json.dumps(client.messages.calls[0], default=str)
    assert "Under twenty feels insulting" in sent
    assert "Use my judgment" in sent or "Use your judgment" in sent


def test_brief_generation_forces_the_person_schema():
    # BriefOutput requires sells/buys explicitly; a defaulted Person field
    # translates to an optional JSON-schema field, which the model quietly
    # skipped in the wild. Requiring them here forces population.
    client = FakeClient(Person(person="maya", budget=Decimal("100"), brief="..."))
    brief_from_transcript(TRANSCRIPT, "maya", Decimal("100"), client=client)
    assert client.messages.calls[0]["output_format"] is BriefOutput


# --- the interview loop -----------------------------------------------------
#
# How the loop terminates is worth testing even though the loop itself blocks on
# input(): an earlier version broke on "", "done" or "that's it", so answering
# section 1's "anything else?" with "that's it" ended the interview before any
# item was priced - and left interrupted=False, so a transcript with no prices
# in it went on to generate a brief indistinguishable from one where the person
# had genuinely declined to price everything.


def _uses(system, target: str) -> bool:
    """True if `system` is `target` (str) or a list-of-blocks whose text is `target`.

    intake.py now passes system prompts as cached content blocks (a list of
    dicts with cache_control), not raw strings. Match both shapes so tests
    remain agnostic to the caching mechanic.
    """
    if system is target:
        return True
    if isinstance(system, list):
        return any(
            isinstance(b, dict) and b.get("text") is target for b in system
        )
    return False


class _TextBlock:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class FakeInterviewMessages:
    """Serves scripted interviewer turns; records every call."""

    def __init__(self, turns: list[str], probe_text: str = "") -> None:
        self._turns = list(turns)
        self._probe_text = probe_text
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text = self._probe_text if _uses(kwargs["system"], PROBE_SYSTEM) else self._turns.pop(0)
        return type("R", (), {"content": [_TextBlock(text)]})()

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        output = BriefOutput(
            person="alice",
            budget=Decimal("100"),
            brief="...",
            sells=[],
            buys=[],
        )
        return type("R", (), {"parsed_output": output, "usage": None})()

    def interviewer_turns_served(self) -> int:
        return sum(1 for c in self.calls if _uses(c.get("system"), INTERVIEWER_SYSTEM))

    def probe_ran(self) -> bool:
        return any(_uses(c.get("system"), PROBE_SYSTEM) for c in self.calls)


class FakeInterviewClient:
    def __init__(self, turns: list[str], probe_text: str = "") -> None:
        self.messages = FakeInterviewMessages(turns, probe_text)


def _answers(monkeypatch, *replies: str) -> None:
    it = iter(replies)
    monkeypatch.setattr("builtins.input", lambda *_: next(it))


def test_the_interview_ends_when_the_interviewer_signals_completion(tmp_path, monkeypatch):
    client = FakeInterviewClient(["What have you got?", f"Thanks. {DONE_MARKER}"])
    _answers(monkeypatch, "A brass lamp")

    run_interview("alice", out_dir=tmp_path, client=client)

    transcript = (tmp_path / "alice.interview.txt").read_text(encoding="utf-8")
    assert "What have you got?" in transcript
    assert "Thanks." in transcript
    assert DONE_MARKER not in transcript, "the marker is control flow, not content"
    assert client.messages.probe_ran(), "a completed interview runs the probe pass"


def test_a_natural_answer_never_ends_the_interview(tmp_path, monkeypatch):
    """The regression: "that's it" is the idiomatic reply to "anything else?"."""
    client = FakeInterviewClient(
        ["Anything else?", "What condition is it in?", f"Done. {DONE_MARKER}"]
    )
    _answers(monkeypatch, "that's it", "done")

    run_interview("alice", out_dir=tmp_path, client=client)

    assert client.messages.interviewer_turns_served() == 3
    transcript = (tmp_path / "alice.interview.txt").read_text(encoding="utf-8")
    assert "What condition is it in?" in transcript
    assert "alice: that's it" in transcript


def test_stopping_early_is_recorded_as_an_interruption(tmp_path, monkeypatch):
    client = FakeInterviewClient(["What have you got?", f"unreached {DONE_MARKER}"])
    _answers(monkeypatch, EARLY_EXIT)

    run_interview("alice", out_dir=tmp_path, client=client)

    assert not client.messages.probe_ran(), (
        "a truncated interview must not pass as a finished one"
    )
    transcript = (tmp_path / "alice.interview.txt").read_text(encoding="utf-8")
    assert "What have you got?" in transcript
    assert EARLY_EXIT not in transcript


def test_an_empty_answer_reprompts_instead_of_reaching_the_model(tmp_path, monkeypatch):
    client = FakeInterviewClient(["What have you got?", f"Thanks. {DONE_MARKER}"])
    _answers(monkeypatch, "", "  ", "A brass lamp")

    run_interview("alice", out_dir=tmp_path, client=client)

    assert client.messages.interviewer_turns_served() == 2
    transcript = (tmp_path / "alice.interview.txt").read_text(encoding="utf-8")
    assert "alice: A brass lamp" in transcript
    assert "alice: \n" not in transcript


def test_the_interview_asks_what_they_want_not_what_to_open_at():
    """Asking for an "opening price" moves the most consequential decision in
    the market from the agent to the person, and erases the quantity the study
    identified as most predictive of realised price."""
    lowered = INTERVIEWER_SYSTEM.lower()
    assert "what would you want for it" in lowered
    assert "what opening price would you like to set" not in lowered


def test_the_brief_must_not_call_their_figure_an_opening_price():
    """The prose is what the agent reads. Describing the figure as an opening
    price reintroduces the same mistake one layer down, whatever the interview
    asked."""
    lowered = BRIEF_SYSTEM.lower()
    assert "never as an opening price" in lowered
