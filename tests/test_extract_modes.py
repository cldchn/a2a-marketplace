import json
from pathlib import Path

from whenagentmetagent.cli import main

BASE_SCENARIO = """\
agents:
  maya:  {{ provider: scripted, model: fixture, script: fixtures/script.json }}
  devin: {{ provider: scripted, model: fixture, script: fixtures/script.json }}
turn_cap: 6
seed: 1
extract: "{mode}"
"""


def _project(tmp_path: Path, mode: str) -> None:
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
    (tmp_path / "fixtures").mkdir()
    (tmp_path / "fixtures" / "script.json").write_text(
        json.dumps(
            [
                {"reasoning": "r", "speak": True, "message": "Lamp, $45."},
                {"reasoning": "r", "speak": True, "message": "How about $30?"},
                {"reasoning": "r", "speak": True, "message": "$35 and it's yours."},
                {"reasoning": "r", "speak": True, "message": "Done."},
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "scenario.yaml").write_text(BASE_SCENARIO.format(mode=mode), encoding="utf-8")


def _run_dir(tmp_path: Path) -> Path:
    return next((tmp_path / "runs").iterdir())


def test_extract_off_writes_no_deals_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "off")
    main(["run", "scenario.yaml"])
    assert not (_run_dir(tmp_path) / "deals.json").exists()


def test_extract_off_still_produces_the_transcript(tmp_path, monkeypatch):
    """`off` is the cheap path for unattended runs: extraction is deferred, not
    skipped, because it is a pure function of the transcript."""
    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "off")
    main(["run", "scenario.yaml"])
    assert (_run_dir(tmp_path) / "transcript.jsonl").read_text(encoding="utf-8").strip()


def test_the_extract_command_accepts_a_run_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "off")
    main(["run", "scenario.yaml"])
    run_dir = _run_dir(tmp_path)

    calls: list[Path] = []
    monkeypatch.setattr("whenagentmetagent.cli.extract_run", lambda d, **kw: calls.append(d))
    assert main(["extract", str(run_dir)]) == 0
    assert calls == [run_dir]


def test_the_extract_command_batches_over_a_parent_directory(tmp_path, monkeypatch):
    """Re-running an improved extractor over every stored run is the whole
    reason extraction is a pure function of saved artifacts."""
    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "off")
    main(["run", "scenario.yaml"])
    main(["run", "scenario.yaml"])

    calls: list[Path] = []
    monkeypatch.setattr("whenagentmetagent.cli.extract_run", lambda d, **kw: calls.append(d))
    assert main(["extract", "runs"]) == 0
    assert len(calls) == 2


def test_live_mode_extracts_during_the_run_not_only_at_the_end(tmp_path, monkeypatch):
    """Deals must appear while you watch, so the neutral pass runs per turn."""
    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "live")

    calls: list[bool] = []
    monkeypatch.setattr(
        "whenagentmetagent.cli.extract_run",
        lambda d, reconcile_deals=True, client=None: calls.append(reconcile_deals),
    )
    main(["run", "scenario.yaml"])

    assert len(calls) >= 2, "expected at least one mid-run pass plus the final pass"
    assert calls.count(False) >= 1, "mid-run passes must skip reconciliation"
    assert calls[-1] is True, "the final pass reconciles"


def test_end_mode_extracts_only_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "end")

    calls: list[bool] = []
    monkeypatch.setattr(
        "whenagentmetagent.cli.extract_run",
        lambda d, reconcile_deals=True, client=None: calls.append(reconcile_deals),
    )
    main(["run", "scenario.yaml"])

    assert calls == [True]


def test_an_unknown_mode_is_rejected_before_the_run_starts(tmp_path, monkeypatch):
    """A typo must not cost a paid negotiation whose deals then never extract."""
    import pytest

    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "lvie")
    with pytest.raises(SystemExit, match="unknown extract mode"):
        main(["run", "scenario.yaml"])
    assert not (tmp_path / "runs").exists() or not list((tmp_path / "runs").iterdir())


def test_extraction_failure_never_costs_the_transcript(tmp_path, monkeypatch, capsys):
    """A model outage during the final pass must leave the negotiation intact;
    it can be extracted later for pennies."""
    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "end")

    def boom(*a, **kw):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr("whenagentmetagent.cli.extract_run", boom)
    assert main(["run", "scenario.yaml"]) == 0

    run_dir = _run_dir(tmp_path)
    assert (run_dir / "transcript.jsonl").read_text(encoding="utf-8").strip()
    assert "extraction failed" in capsys.readouterr().out


def test_people_paths_in_meta_are_portable(tmp_path, monkeypatch):
    """meta.json is how runs get grouped into an experiment, so a Windows
    backslash in a recorded path breaks reading it anywhere else."""
    monkeypatch.chdir(tmp_path)
    _project(tmp_path, "off")
    main(["run", "scenario.yaml"])
    meta = json.loads((_run_dir(tmp_path) / "meta.json").read_text(encoding="utf-8"))
    assert all("\\" not in p for p in meta["people"]), meta["people"]
