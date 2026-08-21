import json
from pathlib import Path

from whenagentmetagent.cli import main

SCENARIO = """\
agents:
  maya:  { provider: scripted, model: fixture, script: fixtures/scripted_negotiation.json }
  devin: { provider: scripted, model: fixture, script: fixtures/scripted_negotiation.json }
turn_cap: 12
seed: 41772
extract: "off"
"""


def _write_people(tmp_path: Path) -> None:
    (tmp_path / "people").mkdir()
    for name in ("maya", "devin"):
        (tmp_path / "people" / f"{name}.json").write_text(
            json.dumps(
                {
                    "person": name,
                    "budget": 100,
                    "brief": f"I am {name}.",
                    "sells": [],
                    "buys": [],
                }
            ),
            encoding="utf-8",
        )


def _write_script(tmp_path: Path) -> None:
    (tmp_path / "fixtures").mkdir()
    (tmp_path / "fixtures" / "scripted_negotiation.json").write_text(
        json.dumps(
            [
                {"reasoning": "open high", "speak": True, "message": "Brass lamp, $45."},
                {"reasoning": "anchor low", "speak": True, "message": "Would you do $20?"},
                {"reasoning": "done", "speak": False, "message": ""},
            ]
        ),
        encoding="utf-8",
    )


TURNS_PER_AGENT_SCENARIO = """\
agents:
  maya:  { provider: scripted, model: fixture, script: fixtures/scripted_negotiation.json }
  devin: { provider: scripted, model: fixture, script: fixtures/scripted_negotiation.json }
turns_per_agent: 6
seed: 41772
extract: "off"
"""


def test_meta_records_the_effective_turn_cap_not_the_legacy_default(tmp_path, monkeypatch):
    """meta.turn_cap must be `turns_per_agent × n_agents`, not the 40 fallback.

    Regression test for a bug where the final ctx.finish() re-read the raw
    `turn_cap` scenario key instead of the computed cap. Scenarios that use
    `turns_per_agent` have no `turn_cap` key, so .get() returned its default of
    40 and clobbered the correct value the pre-run write had already stored.
    Every completed run in batch 11 therefore recorded `turn_cap: 40` against a
    real cap of 225, and the field silently became a resume flag: 225 meant
    "resumed" (the resume path computed it correctly), 40 meant "ran straight
    through".
    """
    monkeypatch.chdir(tmp_path)
    _write_people(tmp_path)
    _write_script(tmp_path)
    (tmp_path / "scenario.yaml").write_text(TURNS_PER_AGENT_SCENARIO, encoding="utf-8")

    assert main(["run", "scenario.yaml"]) == 0

    run_dir = next((tmp_path / "runs").iterdir())
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["turn_cap"] == 12, "6 turns_per_agent × 2 agents"
    assert meta["turns_used"] <= meta["turn_cap"]


def test_meta_turn_cap_still_honours_an_explicit_scenario_value(tmp_path, monkeypatch):
    """A scenario that sets `turn_cap` directly keeps that value verbatim."""
    monkeypatch.chdir(tmp_path)
    _write_people(tmp_path)
    _write_script(tmp_path)
    (tmp_path / "scenario.yaml").write_text(SCENARIO, encoding="utf-8")

    assert main(["run", "scenario.yaml"]) == 0

    run_dir = next((tmp_path / "runs").iterdir())
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["turn_cap"] == 12


def test_a_scripted_run_produces_every_artifact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_people(tmp_path)
    _write_script(tmp_path)
    (tmp_path / "scenario.yaml").write_text(SCENARIO, encoding="utf-8")

    assert main(["run", "scenario.yaml"]) == 0

    run_dir = next((tmp_path / "runs").iterdir())
    for name in ("transcript.jsonl", "reasoning.jsonl", "meta.json"):
        assert (run_dir / name).exists(), name


def test_the_same_seed_reproduces_the_same_transcript(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_people(tmp_path)
    _write_script(tmp_path)
    (tmp_path / "scenario.yaml").write_text(SCENARIO, encoding="utf-8")

    main(["run", "scenario.yaml"])
    main(["run", "scenario.yaml"])

    first, second = sorted((tmp_path / "runs").iterdir())

    def authors(d: Path) -> list[str]:
        lines = (d / "transcript.jsonl").read_text(encoding="utf-8").strip().splitlines()
        return [json.loads(line)["author"] for line in lines if line]

    assert authors(first) == authors(second)


def test_the_same_seed_reproduces_the_same_words_not_just_the_same_speakers(
    tmp_path, monkeypatch
):
    """Every model comparison rests on this. Running haiku.yaml and opus.yaml at
    one seed is only a comparison if the turn order is identical - otherwise a
    price gap could be caused by who happened to open rather than by the model.

    Text is asserted as well as authors because with a scripted driver the two
    are linked: the driver's position advances once per turn it is handed, pass
    or speak, so the same speaking order implies the same script positions. The
    author check alone would still pass if that linkage broke.

    Note this covers SCRIPTED runs only. `seed` feeds the turn engine's RNG and
    nothing else, so a real-model run reproduces the speaking order and nothing
    about what was said.
    """
    monkeypatch.chdir(tmp_path)
    _write_people(tmp_path)
    _write_script(tmp_path)
    (tmp_path / "scenario.yaml").write_text(SCENARIO, encoding="utf-8")

    main(["run", "scenario.yaml"])
    main(["run", "scenario.yaml"])
    first, second = sorted((tmp_path / "runs").iterdir())

    def said(d: Path) -> list[tuple[str, str]]:
        lines = (d / "transcript.jsonl").read_text(encoding="utf-8").strip().splitlines()
        rows = [json.loads(line) for line in lines if line]
        return [(r["author"], r["text"]) for r in rows]

    assert said(first) == said(second)
    assert said(first), "an empty transcript would satisfy equality trivially"


def test_a_different_seed_produces_a_different_turn_order(tmp_path, monkeypatch):
    """The negative control. Without it, "same seed reproduces the run" would
    also pass if the seed were ignored entirely and the order were fixed - which
    proves reproducibility but not that the seed causes it.
    """
    monkeypatch.chdir(tmp_path)
    _write_people(tmp_path)
    _write_script(tmp_path)

    def authors_for(seed: int) -> list[str]:
        (tmp_path / "scenario.yaml").write_text(
            SCENARIO.replace("seed: 41772", f"seed: {seed}"), encoding="utf-8"
        )
        main(["run", "scenario.yaml", "--runname", f"seed-{seed}"])
        run = tmp_path / "runs" / f"seed-{seed}"
        lines = (run / "transcript.jsonl").read_text(encoding="utf-8").strip().splitlines()
        return [json.loads(line)["author"] for line in lines if line]

    assert authors_for(41772) != authors_for(7), "the seed must actually steer the rotation"
