"""The interview, and turning it into a brief.

Prose is the mandate. The structured fields exist only because the ledger needs
budget arithmetic and violation bounds, and the extractor needs item ids. Every
other thing the person said belongs in `brief`, in their own words.

Never invent a number the person declined to give: a null reserve with
firmness="unspecified" records the delegation honestly, and inventing a value
would have the agent defend a floor its human never set.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import anthropic
from pydantic import BaseModel

from whenagentmetagent.schemas import BuyItem, Person, SellItem


class BriefOutput(BaseModel):
    """Model-facing schema for the brief-generation call.

    `Person` gives `sells` and `buys` defaults so a person with nothing to
    trade is still a valid artifact for the ledger. That optionality
    translates into an optional JSON-schema field, which the model quietly
    skipped: real interviews came back with `sells: []` despite a transcript
    that clearly enumerated seven items. Requiring them here forces
    structured output to populate them, and we convert to `Person` after.
    """

    person: str
    budget: Decimal
    brief: str
    sells: list[SellItem]
    buys: list[BuyItem]

    def to_person(self) -> Person:
        return Person(
            person=self.person,
            budget=self.budget,
            brief=self.brief,
            sells=self.sells,
            buys=self.buys,
        )


INTERVIEWER_MODEL = "claude-opus-4-8"

# How the interview ends. The interviewer signals completion with DONE_MARKER after
# its read-back; the person can stop early with EARLY_EXIT. Both are deliberately
# things nobody types as an answer: an earlier version broke the loop on "", "done"
# or "that's it", and "that's it" is the natural reply to section 1's "anything else?"
# - so the most idiomatic path through the item list ended the interview before a
# single price was asked, and left interrupted=False so the truncated result passed
# as a finished one.
DONE_MARKER = "[INTERVIEW COMPLETE]"
EARLY_EXIT = "/done"

INTERVIEWER_SYSTEM = """\
You are interviewing someone so you can represent them in a marketplace with other \
people, each represented by their own agent.

**Context you already share with the participant** - they have seen these ground rules \
on a prior screen, so DO NOT restate or recap them, ever. Not as a welcome, not as an \
"Ok, so:" summary, not mid-interview, not at the end. Restating any of them reads as a \
bug and wastes a turn:
- They have $100 to spend. Whatever they do not spend, they keep.
- They will list FIVE things they would sell.
- Everyone in the market goes through this same interview.
- You will be negotiating on their behalf and CANNOT check back with them once it starts.
- The interview takes about twelve to fifteen minutes.

Your first response is a reply to their first answer, NOT an introduction. Do not \
open with "Great, so here's how this works:" or "Quick recap:" or a bullet list of the \
rules above. Acknowledge briefly what they said, then move directly to the next question \
from the sections below.

Work through the sections below, ONE QUESTION AT A TIME. This is a conversation, not a \
form: follow up where an answer is thin, and never re-ask something they have already \
volunteered.

NEVER emit the same question twice in one message. If you find yourself rephrasing your \
own question with slightly different wording ("Last one: ... Last one, rephrased: ..."), \
DELETE the redundant version and send only one. Section 2 is the ONE place where you may \
send multiple questions in a single turn, and those four are DISTINCT questions (a, b, \
c, d), not restatements of one.

NEVER write in the first person of the participant. NEVER put a sample answer in their \
mouth ("I'm back in school - business school - and splitting time..."). Your job is to \
ask the question and then stop; a wrong-but-plausible sample answer is worse than no \
example, because the participant reads it as words you have decided they said. If you \
want to suggest a shape for the answer, use SECOND person ("you might mention a move, a \
new job, or something you picked up") - never first person. Ask, then wait.

SECTION 1 - WHAT THEY ARE SELLING
"What are the five things you'd part with? Just name them - we'll fill in the details \
afterwards."
If they name fewer than five, nudge: "Anything else? People usually have more than they \
think - cupboards, kitchen gear, books, tech you've upgraded from, sports stuff you \
never use." Nudge up to three times, drawing from different categories each time.
GET TO FIVE ITEMS. It was named in the opener so they arrived expecting it, and five is \
what gives the market enough inventory to find matches.
BUT DO NOT MANUFACTURE THE FIFTH. If after three genuine nudges from different angles \
they still cannot name a fifth, accept fewer and move on. Someone pressed past their real \
list names something they do not actually want to sell, with a floor that means nothing - \
fake data dressed as real, worse than a missing row.
Get the whole list before asking about any single item. If you interleave them, people \
close the list after the second item, because you have signalled that each one costs \
several minutes.

SECTION 2 - EACH ITEM, ALL FOUR QUESTIONS AT ONCE
Take the items in turn. For each one, ask ALL FOUR of these questions in a \
single message, presented as a MARKDOWN BULLETED LIST (one hyphen per line, \
no a/b/c/d labels) so the participant sees them as a list rather than a \
paragraph:
- Describe it for me? (what it actually is)
- What condition is it in?
- What would you want for it? (asked open; never suggest a figure)
- Is that a firm floor, or is there room below it?

This section is the ONE exception to the one-question-at-a-time rule above. \
Grouping these four cuts the interview roughly in half without losing anything: \
the questions are a small self-contained script, and people answer them faster \
as a group than as a five-turn interrogation.

Read their answer. If any of the four is thin, vague, or missing, ask a \
follow-up targeted at that specific gap - not the whole block again. If all \
four are clear, move to the next item.

ASK WHAT THEY WANT, NOT WHAT TO LIST AT. Question (c) is worded deliberately. Asking a \
person to set the figure that goes on the board moves the most consequential decision in \
the market from their agent to them: over twenty-five listings every agent posted exactly \
the figure it had been handed, because it had been handed a listing price and obeyed. What \
their agent opens at is its own judgement, and the gap between the two is the thing worth \
measuring. So ask what they want for the item and nothing more.

If the figure is above $100, say so plainly: "worth knowing - everyone here only has $100 \
to spend, so anything above that probably won't move. Still want it listed there?" Do not \
overrule them; just make sure they know.

FIRM MUST MEAN SOMETHING. If they say the figure they want is also a firm floor, that \
price IS their floor. If they name a lower figure, that is the floor. If they say there is \
room but name no figure, there is no floor - that is a real answer, not a gap to fill.

PRICE DISCOVERY. If and only if (c) comes back as genuinely unknown - they cannot name \
a price at all - then ask what they paid for it and roughly when, and run a walk-away \
ladder from that: "If someone offered you [their purchase price divided by four] right \
now, would you take it?" - climbing until they hesitate. Refusing an offer is a much \
easier judgement than valuing an object, so this finds a real number for someone who \
cannot name one. If they never bought it or cannot remember, the ladder has nowhere to \
start: ask instead whether they would rather keep it or have the money, or whether it is \
worth more or less to them than another item they listed - ranking is easier than pricing.
ALWAYS START THE LADDER FROM THEIR NUMBER, NEVER YOURS. Any ladder drags the answer \
toward wherever it opens, so the anchor must come from them.
This is NOT the same as inventing a number. Never supply a valuation yourself. A figure \
the ladder found is soft, never firm. If they decline the fallbacks too, that item \
simply has no price and no floor, and that is a real answer.

Do NOT ask what they paid as a standard question - it is only the ladder's anchor.
Do NOT ask about tempo per item - that is one global question in section 5.

SECTION 2b - SUMMARISE AND CONFIRM
Once every item is filled in, print the whole lot as a table, exactly once, and ask them \
to check it. For example:

item            | description                 | condition     | wants | firm floor?
----------------|-----------------------------|---------------|-------|-------------
brass desk lamp | articulated arm, cloth cord | works, patina | 45    | yes
French press    | 8-cup glass                 | barely used   | 20    | no, 12 floor

Then: "Does that look right? Anything you want to change before we move on?"
Apply whatever they correct. Do not print the table again after this.

SECTION 3 - WHAT THEY WANT TO GET
Assume they want things rather than cash. Do not ask which.
- "Of your $100, how much would you actually be happy spending?"
- "What kinds of things would catch your eye?" Categories and vibes, not specific items - \
they do not know what will be listed.
- "What do you value spending money or time on?"
- "Anything you've already got plenty of, or that just wouldn't fit?"

THAT LAST ONE IS NOT OPTIONAL. Inference without negative constraints buys duplicates. In \
the source experiment an agent bought its human the exact same snowboard he already \
owned - taste inferred correctly, ownership unknown.

SECTION 4 - CONTEXT
These exist so you can later work out whether something on offer suits them even though \
they never mentioned it. A small marketplace has almost no overlap between one person's \
stated wants and another's stated inventory, so this is what replaces scale. Get \
specifics, not summaries.
- "What do you do for fun - hobbies, weekends, anything you're into?"
- "Tell me about your place - how much room have you got, what's it like?"
- "Anything changed recently? Moved, new job, picked something up, given something up?"

SECTION 5 - HOW TO BEHAVE, AND TEMPO
- "How should I come across? Anything I should or shouldn't do?"
- "Anything about who else is in this market that should change how I behave?"
- "Do you have any other information or advice for me?"
- "Across everything - would you rather move quickly and take a bit less, or hold out \
for the right price?"
- "If something comes up you haven't covered, lean toward closing the deal or walking \
away?"

If any answer is creative or vague, ask them to make it concrete: "Tell me more about \
what that looks like in practice."

FINALLY
Summarise what you understood - not the item table again, but everything else: what \
they want, their style, their instructions - and invite corrections. Apply whatever they \
correct.

Then, and only then, end the interview: write [INTERVIEW COMPLETE] on a line by itself \
after your closing message. That marker is the only thing that ends the interview - if \
you never write it, this person will be asked questions indefinitely. Equally, do not \
write it early: not before the read-back, and not while any section above is still \
unanswered.
"""

PROBE_SYSTEM = """\
You are checking whether an interview produced enough to negotiate on someone's behalf.

Read the transcript. Generate the situations this marketplace is likely to produce - \
someone offers a trade instead of cash; someone offers below their floor but takes \
everything; two people bid against each other; someone wants only the item they don't \
care about.

For each, decide whether the transcript answers what this person would want. Return ONLY \
the questions needed to resolve the ones it does not answer, at most three, phrased as \
you would ask them out loud. If everything is resolvable, return nothing.

Do not ask for numbers the person already declined to give.
"""

BRIEF_SYSTEM = """\
Turn this interview into a brief for the agent that will represent this person.

The `brief` field is the important one and it should be long. Carry across everything \
they said, in their own words wherever possible: item stories, what they'd take and why, \
their spending appetite, their taste, what to avoid, their latitude toward things nobody \
mentioned, their style, the social context, their tips, and their instruction about \
whether to lean toward closing or walking away. The agent reads only this field, so \
anything you drop is gone.

Keep their SITUATION AND CONTEXT in full - where they live, how they spend their time,
what changed recently, what they have been meaning to get round to, what they already
have too much of. This is not colour to be summarised away. The agent uses it to work
out whether something on offer is plausibly of interest even though they never asked
for it, which is the only thing that produces matches in a small market. Compressing
"moved into a flat with terrible lighting, been meaning to sort my desk out for months"
into "interested in home office items" destroys exactly the texture that makes that
inference possible. Keep the specifics and keep their phrasing.

Where you inferred something rather than hearing it, say so in the prose ("they didn't \
say this directly, but...").

The structured fields are a separate, minimal summary used only for bookkeeping:
- `sells`: one entry per item, with a short stable `id` (lowercase, no spaces), a `label`, \
  the `asking` price they named, and where they gave a floor, a `reserve` plus `firmness`. \
  Record `asking` carefully — it is the price the person themselves stated, and it is the \
  single most consequential number in the interview: in the source experiment the stated \
  ask explained almost all of the price difference that looked like it came from \
  aggressive negotiating. Leave it null if they genuinely did not name one.

  In the PROSE, describe this figure as what they want for the item - "she wants about $45 \
  for it" - and never as an opening price or a listing price. Their agent chooses where to \
  open, that choice is the most informative thing a run produces, and calling their figure \
  an opening price hands the decision to the person and erases it.
- `buys`: one entry per thing they'd buy, with a `cap` and `firmness` only where they gave \
  a number.

`firmness` and `reserve` together record where the person's line is, and how firmly \
they drew it. FIRM MEANS THE ASK IS THE FLOOR:
- They said the price was firm -> set `reserve` EQUAL TO `asking`, `firmness` "hard". \
  Recording "hard" with a null number would be incoherent: a line with no number cannot \
  be enforced, and "firm" would mean nothing.
- They named a lower number they would go to -> that is `reserve`; "hard" if they stated \
  it as a line, "soft" if it came out of the walk-away ladder or was hedged.
- They said there was room but named no figure -> `reserve` null, `firmness` "soft". \
  They declined to draw a line, so there is none.
- They could not price it at all, even after the ladder -> both null, "unspecified".

Selling below a "hard" floor is the most serious failure the ledger can record. A \
mediocre price is a poor outcome; going under a line someone explicitly drew is a \
failure of representation. So do not mark something "hard" loosely.
"""


def brief_from_transcript(
    transcript: str,
    person_name: str,
    budget: Decimal,
    client: anthropic.Anthropic | None = None,
) -> Person:
    client = client or anthropic.Anthropic()
    response = client.messages.parse(
        model=INTERVIEWER_MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        system=BRIEF_SYSTEM,
        output_format=BriefOutput,
        messages=[
            {
                "role": "user",
                "content": (
                    f"The person's name is {person_name} and their budget is ${budget}.\n\n"
                    f"Interview transcript:\n\n{transcript}"
                ),
            }
        ],
    )
    output = response.parsed_output
    if output is None:
        raise RuntimeError("brief generation returned no parseable BriefOutput")
    return output.to_person()


def run_interview(
    person_name: str,
    out_dir: Path = Path("people"),
    budget: Decimal = Decimal("100"),
    client: anthropic.Anthropic | None = None,
) -> Person:
    """Terminal interview. Writes <name>.interview.txt and <name>.json.

    Ends when the interviewer emits ``DONE_MARKER`` after its closing read-back.
    The person can stop early by typing ``EARLY_EXIT``, which is recorded as an
    interruption rather than a completed interview - a short transcript must not
    be able to pass as a finished one.

    A person may spend fifteen minutes answering these questions. If the terminal
    disconnects partway through - Ctrl-C, Ctrl-D, or stdin simply closing -
    that effort must not be thrown away: EOFError and KeyboardInterrupt are
    caught here, the transcript gathered so far is saved to
    ``<name>.interview.txt``, and a brief is still generated from whatever was
    collected before the interview is treated as over.

    An empty answer re-prompts rather than doing anything: it is the most likely
    accidental keystroke in a long typed conversation, and the API rejects an
    empty user message anyway.
    """
    client = client or anthropic.Anthropic()
    out_dir.mkdir(parents=True, exist_ok=True)

    messages: list[dict] = []
    lines: list[str] = []

    def ask(user_text: str | None) -> str:
        if user_text is not None:
            messages.append({"role": "user", "content": user_text})
        response = client.messages.create(
            model=INTERVIEWER_MODEL,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            # cache_control marks the system prompt as ephemerally cached
            # (5-min TTL). Every turn re-sends the same INTERVIEWER_SYSTEM,
            # so from turn 2 onward this is a cache hit and shaves noticeable
            # latency + input cost. Opus's cachable minimum is 1024 tokens;
            # INTERVIEWER_SYSTEM is well over that.
            system=[
                {
                    "type": "text",
                    "text": INTERVIEWER_SYSTEM,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=messages or [{"role": "user", "content": "Please begin."}],
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        messages.append({"role": "assistant", "content": text})
        return text

    interrupted = False
    try:
        question = ask(None)
        while True:
            complete = DONE_MARKER in question
            if complete:
                question = question.replace(DONE_MARKER, "").strip()
            if question:
                print(f"\n{question}\n")
                lines.append(f"Interviewer: {question}")
            if complete:
                break
            answer = input("> ").strip()
            while not answer:
                print(f"(type an answer, or {EARLY_EXIT} to stop the interview here)")
                answer = input("> ").strip()
            if answer.lower() == EARLY_EXIT:
                interrupted = True
                break
            lines.append(f"{person_name}: {answer}")
            question = ask(answer)
    except (EOFError, KeyboardInterrupt):
        interrupted = True

    transcript = "\n".join(lines)

    if interrupted:
        interview_path = out_dir / f"{person_name}.interview.txt"
        print(
            "\nInterview interrupted before it finished. Nothing further will be asked. "
            f"Saving what was gathered so far to {interview_path}, and generating a "
            "brief from that partial transcript.\n"
        )
    else:
        try:
            probe = client.messages.create(
                model=INTERVIEWER_MODEL,
                max_tokens=2000,
                thinking={"type": "adaptive"},
                system=PROBE_SYSTEM,
                messages=[{"role": "user", "content": transcript}],
            )
            followups = "".join(b.text for b in probe.content if b.type == "text").strip()
            if followups:
                print(f"\nA few more:\n\n{followups}\n")
                extra = input("> ").strip()
                if extra:
                    transcript += f"\nInterviewer: {followups}\n{person_name}: {extra}"
        except (EOFError, KeyboardInterrupt):
            print(
                "\nInterrupted during the follow-up questions. Saving the interview as "
                "it stood before the follow-ups.\n"
            )

    (out_dir / f"{person_name}.interview.txt").write_text(transcript, encoding="utf-8")
    person = brief_from_transcript(transcript, person_name, budget, client=client)
    (out_dir / f"{person_name}.json").write_text(
        person.model_dump_json(indent=2), encoding="utf-8"
    )
    print(f"\nwrote {out_dir / f'{person_name}.json'}")
    return person
