import json
from datetime import UTC, datetime

import pytest

from whenagentmetagent.runctx import RunContext


def test_creates_a_timestamped_run_directory(tmp_path):
    ctx = RunContext(root=tmp_path)
    assert ctx.dir.parent == tmp_path
    assert ctx.dir.is_dir()


def test_board_posts_land_in_the_run_transcript(tmp_path):
    ctx = RunContext(root=tmp_path)
    ctx.board.post("Maya's agent", "Lamp, $45.")
    lines = (ctx.dir / "transcript.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert json.loads(lines[0])["text"] == "Lamp, $45."


def test_reasoning_goes_to_its_own_file_not_the_transcript(tmp_path):
    ctx = RunContext(root=tmp_path)
    ctx.record_reasoning("Maya's agent", 1, "my floor is 18")

    reasoning = (ctx.dir / "reasoning.jsonl").read_text(encoding="utf-8")
    assert "my floor is 18" in reasoning
    assert "my floor is 18" not in (ctx.dir / "transcript.jsonl").read_text(encoding="utf-8")


def test_finish_writes_meta_with_seed_and_per_agent_provider_and_model(tmp_path):
    ctx = RunContext(root=tmp_path)
    ctx.finish(
        agents_meta={"Maya's agent": {"provider": "scripted", "model": "fixture"}},
        people=["people/maya.json"],
        seed=41772,
        turn_cap=40,
        turns_used=23,
        end_reason="quiescence",
        usage={"input": 10, "cache_read": 5, "output": 3},
    )
    meta = json.loads((ctx.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["turn_seed"] == 41772
    assert meta["agents"]["Maya's agent"]["model"] == "fixture"
    assert meta["end_reason"] == "quiescence"


def test_a_runname_replaces_the_timestamp_entirely(tmp_path):
    """The directory is the label you chose, not the label buried in metadata."""
    ctx = RunContext(root=tmp_path, name="Staging fix / baseline")
    assert ctx.dir.name == "Staging-fix-baseline"


def test_an_unnamed_run_falls_back_to_the_timestamp(tmp_path):
    ctx = RunContext(root=tmp_path)
    assert ctx.dir.name[:4].isdigit()
    assert ctx.dir.name.count("-") >= 3


def test_reusing_a_name_refuses_rather_than_appending_to_the_old_run(tmp_path):
    """Board opens transcript.jsonl in append mode, so silently reusing a
    directory would interleave two runs into one transcript that never
    happened - worse than an error, because nothing downstream could tell."""
    first = RunContext(root=tmp_path, name="baseline")
    first.board.post("Alice's agent", "Lamp, $45.")

    with pytest.raises(FileExistsError, match="already holds a run"):
        RunContext(root=tmp_path, name="baseline")


def test_a_name_may_be_reused_once_nothing_was_written(tmp_path):
    """An aborted run that never posted leaves an empty directory; that should
    not block the name forever."""
    RunContext(root=tmp_path, name="baseline")
    assert RunContext(root=tmp_path, name="baseline").dir.name == "baseline"


def test_meta_records_the_name_as_typed_not_slugified(tmp_path):
    """meta.json is the grouping surface for comparing runs, so the label you
    filter on should be the one you actually entered."""
    ctx = RunContext(root=tmp_path, name="Staging fix")
    ctx.finish(
        agents_meta={},
        people=[],
        seed=1,
        turn_cap=10,
        turns_used=2,
        end_reason="quiescence",
        usage={},
    )
    meta = json.loads((ctx.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["name"] == "Staging fix"


def test_an_unnamed_run_records_a_null_name(tmp_path):
    ctx = RunContext(root=tmp_path)
    ctx.finish(
        agents_meta={},
        people=[],
        seed=1,
        turn_cap=10,
        turns_used=2,
        end_reason="quiescence",
        usage={},
    )
    meta = json.loads((ctx.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["name"] is None


# ------------------------------------------------------- default run names


def test_the_default_name_is_date_model_participants(tmp_path):
    """`ls runs/` should read as an experiment log. A bare timestamp says when a
    run happened and nothing about what it was."""
    ctx = RunContext(
        root=tmp_path,
        now=datetime(2026, 7, 28, 20, 50, tzinfo=UTC),
        models=["claude-haiku-4-5", "claude-haiku-4-5"],
        participants=["alice", "bob"],
    )
    assert ctx.dir.name == "07-28-hai45-ali-bob"


def test_a_mixed_model_run_names_both_sides(tmp_path):
    """The whole point of a run is often which model sat in which chair, so a
    mixed room says so."""
    ctx = RunContext(
        root=tmp_path,
        now=datetime(2026, 7, 28, tzinfo=UTC),
        models=["claude-opus-4-8", "claude-haiku-4-5"],
        participants=["bob", "alice"],
    )
    assert ctx.dir.name == "07-28-hai45-vs-opu48-ali-bob"


def test_repeating_a_run_the_same_day_suffixes_rather_than_failing(tmp_path):
    """Same scenario twice in one day is the normal case - a baseline and a
    re-run after a prompt change - so a derived name must not block the second."""
    kwargs = dict(
        root=tmp_path,
        now=datetime(2026, 7, 28, tzinfo=UTC),
        models=["claude-haiku-4-5"],
        participants=["alice", "bob"],
    )
    first = RunContext(**kwargs)
    first.board.post("Alice's agent", "Lamp, $45.")
    second = RunContext(**kwargs)
    assert second.dir.name.endswith("-2")
    assert first.dir != second.dir


def test_an_explicit_name_still_wins_over_the_derived_one(tmp_path):
    ctx = RunContext(
        root=tmp_path,
        name="opus baseline",
        models=["claude-opus-4-8"],
        participants=["alice"],
    )
    assert ctx.dir.name == "opus-baseline"


def test_a_run_with_no_context_at_all_still_falls_back_to_a_timestamp(tmp_path):
    assert RunContext(root=tmp_path).dir.name[:4].isdigit()


def test_a_model_abbreviates_to_family_and_version(tmp_path):
    """opus-4-8 and opus-5 must stay distinguishable - that is a comparison
    someone will want to make - so the digits are kept even when the family is
    cut to three letters."""

    def name(model: str) -> str:
        return RunContext(
            root=tmp_path / model,
            now=datetime(2026, 7, 29, tzinfo=UTC),
            models=[model],
            participants=["ann"],
        ).dir.name

    assert name("claude-opus-4-8") == "07-29-opu48-ann"
    assert name("claude-opus-5") == "07-29-opu5-ann"
    assert name("claude-sonnet-4-6") == "07-29-son46-ann"
