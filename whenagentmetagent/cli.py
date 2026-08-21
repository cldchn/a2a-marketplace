"""Command line entry point.

interview | run | extract | show | report | replay | pull

`run` drives a market and, unless the scenario says otherwise, extracts deals
as it goes. `extract` re-runs extraction over saved runs: it is a pure function
of the transcript, so an improved extractor can be applied to every stored
negotiation without re-running any of them. `pull` syncs interviews collected
by the hosted web app to `people/*.json` locally.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import textwrap
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import httpx
import yaml

from whenagentmetagent.agent import Agent
from whenagentmetagent.board import Board
from whenagentmetagent.drivers.scripted import ScriptedDriver
from whenagentmetagent.market import Market
from whenagentmetagent.report import write_report
from whenagentmetagent.runctx import RunContext
from whenagentmetagent.schemas import Turn, load_person


def _use_utf8_stdout() -> None:
    """Stop a stray em-dash from killing a live run.

    Agents write em-dashes and curly quotes constantly, and the Windows
    console defaults to cp1252, which raises UnicodeEncodeError on the first
    one. Printing posts as they land would therefore crash the market
    mid-negotiation - losing the remaining turns, though not the transcript,
    which is already on disk. errors="replace" keeps a font gap cosmetic.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


BUBBLE_WIDTH = 68


def _bubble(author: str, text: str, *, seq: int | None = None, right: bool) -> str:
    """One post as a chat bubble, left or right aligned by speaker.

    Alignment is what makes a two-party transcript scannable: you can follow
    who is talking without reading the labels. The post number rides in the
    header because deal evidence is cited by post number, so the terminal and
    a `deals.json` citation can be lined up by eye.
    """
    width = min(BUBBLE_WIDTH, max(28, shutil.get_terminal_size((100, 24)).columns - 4))
    inner = width - 4

    lines: list[str] = []
    for para in text.splitlines():
        lines.extend(textwrap.wrap(para, width=inner) if para.strip() else [""])

    label = f" {author} " if seq is None else f" {author} · post {seq} "
    top = "╭" + label + "─" * max(0, width - 2 - len(label)) + "╮"
    body = [f"│ {line:<{inner}} │" for line in lines]
    block = [top, *body, "╰" + "─" * (width - 2) + "╯"]

    if right:
        pad = " " * max(0, shutil.get_terminal_size((100, 24)).columns - width - 1)
        block = [pad + line for line in block]
    return "\n".join(block)


def _passed(author: str, right: bool) -> str:
    note = f"· {author} passed ·"
    if not right:
        return note
    columns = shutil.get_terminal_size((100, 24)).columns
    return note.rjust(max(0, columns - 1))


def _build_driver(config: dict):
    provider = config["provider"]
    if provider == "openrouter":
        from whenagentmetagent.drivers.openrouter_driver import OpenRouterDriver

        # cache_control and reasoning_max_tokens are optional per-agent knobs
        # exposed through the scenario yaml so different agents in the same
        # market can be configured for the "vanilla" vs "full-feature" path.
        # Defaults on: features you would want in a real production stack.
        return OpenRouterDriver(
            model=config["model"],
            cache_control=config.get("cache_control", True),
            reasoning_max_tokens=int(config.get("reasoning_max_tokens", 0)),
            provider_preference=config.get("provider_preference"),
        )
    if provider == "scripted":
        turns = [
            Turn.model_validate(row)
            for row in json.loads(Path(config["script"]).read_text(encoding="utf-8"))
        ]
        return ScriptedDriver(turns)
    raise ValueError(f"unknown provider: {provider!r}")


def extract_run(run_dir: Path, *, reconcile_deals: bool = True, client=None) -> None:
    """Extract, optionally reconcile, and apply.

    A pure function of persisted artifacts, so an improved extractor can be
    re-run over old conversations for pennies without re-running negotiations.

    Each call re-reads the whole transcript and rewrites the complete deal set.
    That is what makes per-turn extraction correct: a renegotiated agreement is
    revised in place rather than appended beside its stale version.

    `reconcile_deals` marks the final pass. Dispute reconciliation - asking each
    side separately what it believes it agreed to - is meaningless while they are
    still negotiating, so it runs once, at the end. Mid-run passes leave deals
    `provisional`; the ledger applies those too, because silence is not
    disagreement. Only a genuine dispute is withheld from balances.
    """
    from whenagentmetagent.board import load_transcript
    from whenagentmetagent.extractor import extract_full, write_deals
    from whenagentmetagent.ledger import apply, write_ledger
    from whenagentmetagent.reconcile import load_settled_offers, reconcile

    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    people = [load_person(Path(p)) for p in meta["people"]]
    transcript = load_transcript(run_dir / "transcript.jsonl")

    found = extract_full(transcript, people, client=client)
    deals = found.deals
    if reconcile_deals:
        # Pass the ledger's settled offers so reconcile promotes matching
        # prose-extracted deals directly to `settled` instead of dragging
        # them through the two-side reading pass and mis-flagging them as
        # disputed on narration-level differences.
        ledger_settled = load_settled_offers(run_dir)
        deals = reconcile(transcript, deals, people, client=client, ledger_settled=ledger_settled)
    write_deals(run_dir / "deals.json", deals, opening_asks=found.opening_asks)
    write_ledger(
        run_dir / "ledger.json",
        apply(deals, people, opening_asks=found.opening_asks),
    )


def _safe_extract(run_dir: Path, *, reconcile_deals: bool) -> None:
    """Extraction must never cost a good transcript.

    The negotiation is the expensive artifact and it is already on disk. A model
    outage here is recoverable for pennies with `whenagentmetagent extract`; losing the
    run is not recoverable at all.
    """
    try:
        extract_run(run_dir, reconcile_deals=reconcile_deals)
    except Exception as error:
        print(f"extraction failed ({error}); transcript is intact at {run_dir}")


def _run(
    scenario_path: Path, runname: str | None = None, seed_override: int | None = None
) -> int:
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    if seed_override is not None:
        scenario["seed"] = int(seed_override)

    # Validated before anything is created or any model is called: a typo here
    # would otherwise cost a paid negotiation whose deals then never extract.
    mode = str(scenario.get("extract", "live")).lower()
    if mode not in {"live", "end", "off"}:
        raise SystemExit(f"unknown extract mode: {mode!r} (use live, end, or off)")

    agents: list[Agent] = []
    agents_meta: dict[str, dict[str, str]] = {}
    people_paths: list[str] = []

    for name, config in scenario["agents"].items():
        path = Path("people") / f"{name}.json"
        person = load_person(path)
        identity = person.person.capitalize()
        agents.append(Agent(person, _build_driver(config), identity))
        agents_meta[identity] = {"provider": config["provider"], "model": config["model"]}
        # as_posix, not str: meta.json is how runs are grouped into an
        # experiment, and a Windows backslash makes the field unreadable
        # anywhere else.
        people_paths.append(path.as_posix())

    ctx = RunContext(
        name=runname,
        models=[c["model"] for c in agents_meta.values()],
        participants=[a.person.person for a in agents],
    )
    # Wire each driver's failures.jsonl sidecar now that the run dir exists.
    # Anything the driver couldn't parse - schema breaks, empty content,
    # provider 403s - lands here with the full raw response for diagnosis.
    failures_path = ctx.dir / "failures.jsonl"
    for a in agents:
        if hasattr(a.driver, "failures_path"):
            a.driver.failures_path = failures_path
    # Scenario knobs: `turns_per_agent` (preferred) or `turn_cap` (total-turns
    # legacy). If both, `turns_per_agent` wins. `turns_per_agent × len(agents)`
    # is what the engine actually uses; recorded as the effective total in
    # meta.json so downstream tooling keeps working.
    turns_per_agent = scenario.get("turns_per_agent")
    if turns_per_agent is not None:
        turn_cap = int(turns_per_agent) * len(agents)
    else:
        turn_cap = scenario.get("turn_cap", 40)

    # Written before the market starts so mid-run extraction can resolve the
    # people paths; ctx.finish() overwrites it with the real record at the end.
    ctx.finish(
        agents_meta=agents_meta,
        people=people_paths,
        seed=scenario["seed"],
        turn_cap=turn_cap,
        turns_used=0,
        end_reason="running",
        usage={"input": 0, "cache_read": 0, "output": 0},
    )

    market = Market(
        ctx.board,
        agents,
        seed=scenario["seed"],
        turn_cap=turn_cap,
        max_consecutive=scenario.get("max_consecutive", 2),
        offers_path=ctx.dir / "offers.jsonl",
        close_warning_at=int(scenario.get("close_warning_at", 0)),
    )

    print(f"run: {ctx.dir}")
    print(
        f"replay: cd {Path.cwd()}; .\\.venv\\Scripts\\whenagentmetagent.exe replay "
        f"{ctx.dir}\n"
    )

    # Second agent on the right, so the two sides read as a conversation.
    sides = {agent.identity: bool(i) for i, agent in enumerate(agents)}

    executor = ThreadPoolExecutor(max_workers=1) if mode == "live" else None
    inflight: list[Future] = []

    def on_turn(agent: Agent, turn: Turn) -> None:
        ctx.record_reasoning(agent.identity, len(ctx.board.transcript()), turn.reasoning)

        # Only what the agent chose to say. Reasoning stays out of the terminal
        # so a screenshot of a run cannot leak one side's private thinking; it
        # is on disk and in the observer UI.
        right = sides[agent.identity]
        if not turn.speak:
            print(_passed(agent.identity, right) + "\n")
        else:
            seq = len(ctx.board.transcript())
            print(_bubble(agent.identity, turn.message, seq=seq, right=right) + "\n")

        if executor is None:
            return
        # Extraction runs off the critical path and may lag. Because every pass
        # restates the complete deal set, skipping a turn while one is in flight
        # is harmless - the next pass sees everything that happened meanwhile.
        inflight[:] = [f for f in inflight if not f.done()]
        if not inflight:
            inflight.append(executor.submit(_safe_extract, ctx.dir, reconcile_deals=False))

    end_reason = market.run(on_turn=on_turn)

    if executor is not None:
        executor.shutdown(wait=True)

    usage = {"input": 0, "cache_read": 0, "output": 0}
    providers: dict[str, int] = {}
    for agent in agents:
        for key in usage:
            usage[key] += agent.driver.usage.get(key, 0)
        for host, n in getattr(agent.driver, "providers", {}).items():
            providers[host] = providers.get(host, 0) + n

    ctx.finish(
        agents_meta=agents_meta,
        people=people_paths,
        seed=scenario["seed"],
        # The effective cap computed above, NOT `scenario.get("turn_cap", 40)`.
        # Scenarios using `turns_per_agent` have no `turn_cap` key, so re-reading
        # it here returned the legacy default of 40 and clobbered the correct
        # value the pre-run finish() already wrote. Every straight-through batch-11
        # run recorded turn_cap 40 against a real cap of 225, which turned the
        # field into an accidental resume flag (the resume path computed it
        # correctly, so 225 meant "resumed"). See docs/changelog.md 2026-08-17.
        turn_cap=turn_cap,
        turns_used=market.turns_used,
        end_reason=end_reason,
        usage=usage,
        providers=providers,
    )
    # The only pass that reconciles, and cheap: everything but the last turn is
    # already in the prompt cache.
    if mode in {"live", "end"}:
        _safe_extract(ctx.dir, reconcile_deals=True)

    # After extraction, so the report carries the deals and the ledger.
    report = write_report(ctx.dir)
    print(f"run complete: {ctx.dir}  ({market.turns_used} turns, {end_reason})")
    print(f"open {report} to read it with the reasoning alongside")
    if mode == "off":
        print(f"extraction deferred — run `whenagentmetagent extract {ctx.dir}` when you want deals")
    return 0


def _show(run_dir: Path) -> int:
    """Re-read a saved run's public board as chat bubbles. No API calls."""
    posts = [
        json.loads(line)
        for line in (run_dir / "transcript.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not posts:
        print(f"no posts in {run_dir}")
        return 1

    # Whoever spoke first sits on the left, matching how the run printed live.
    order: list[str] = []
    for post in posts:
        if post["author"] not in order:
            order.append(post["author"])
    sides = {author: bool(i) for i, author in enumerate(order)}

    for post in posts:
        author = post["author"]
        print(_bubble(author, post["text"], seq=post["seq"], right=sides[author]) + "\n")

    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"{len(posts)} posts over {meta.get('turns_used')} turns "
            f"— ended on {meta.get('end_reason')}"
        )
    return 0


def _count_jsonl_rows(path: Path) -> int:
    """Non-blank lines in a JSONL file, or 0 when it is absent."""
    if not path.exists():
        return 0
    return sum(
        1
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    )


def _resume(run_dir: Path, scenario_path: Path) -> int:
    """Continue a crashed run from its saved transcript.

    Reads the persisted transcript, rebuilds the same agents (models pulled
    from meta.json), and runs Market for the remaining turn budget. The
    market appends to the existing transcript.jsonl so a resumed run's
    on-disk artifact is indistinguishable from an uninterrupted one when
    you read it back later.

    The RNG uses the same seed as the original run. This means the first
    resumed turn picks the same speaker the original first turn did (fresh
    seed, fresh sequence) - a stylistic choice for "salvage a crash," not
    an attempt to reconstruct the exact ordering that would have followed
    if the crash had not happened, which is unrecoverable anyway (pass
    turns are not persisted).
    """
    meta_path = run_dir / "meta.json"
    transcript_path = run_dir / "transcript.jsonl"
    if not meta_path.exists() or not transcript_path.exists():
        raise SystemExit(f"not a runnable directory: {run_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))

    mode = str(scenario.get("extract", "live")).lower()
    if mode not in {"live", "end", "off"}:
        raise SystemExit(f"unknown extract mode: {mode!r}")

    # Rebuild agents from the SAME people files and models the run used.
    # Identity strings are the person name capitalized ("Alice"). Legacy
    # runs used "Alice's agent"; meta.json preserved whichever form was
    # written, so we look up whichever the file has.
    agents: list[Agent] = []
    agents_meta = dict(meta["agents"])
    people_paths = list(meta["people"])
    failures_path = run_dir / "failures.jsonl"
    for people_path_str in people_paths:
        person = load_person(Path(people_path_str))
        identity = person.person.capitalize()
        model_cfg = agents_meta.get(identity)
        if model_cfg is None:
            # Legacy form
            model_cfg = agents_meta.get(f"{identity}'s agent")
            if model_cfg is None:
                raise SystemExit(f"no agent config for {identity} in meta.json")
        driver = _build_driver(model_cfg)
        if hasattr(driver, "failures_path"):
            driver.failures_path = failures_path
        agents.append(Agent(person, driver, identity))

    board = Board.resume_from(transcript_path)
    existing_posts = len(board.transcript())
    # turn_cap gates turns_used (see market.run's while loop), not the
    # transcript length. Market events - [SETTLED], [BALANCES], [OFFER],
    # [REJECTED] - inflate posts without consuming a turn, so a run with
    # many settlements has posts >> turns_used. Compute remaining budget
    # against real turns_used so a resume with `turns_per_agent: 25` on a
    # 180-turn transcript actually gets 45 more turns.
    # meta.json is only rewritten when a run FINISHES, so a run that crashed
    # mid-flight still carries `turns_used: 0, end_reason: "running"`. Trusting
    # it granted a resumed run the FULL cap again on top of what it had already
    # spent: ant-opus5-s41773 ran 419 turns against a 225 cap that way, and the
    # three Grok 4.6 resumes were pointed at ~361 before this was caught.
    #
    # reasoning.jsonl is the reliable count instead - _record_reasoning writes
    # exactly one row per turn taken, passes included - so take whichever is
    # larger and never under-count what has already been spent.
    reasoning_rows = _count_jsonl_rows(run_dir / "reasoning.jsonl")
    existing_turns = max(int(meta.get("turns_used") or 0), reasoning_rows)

    # Preferred: turn_cap already stored in meta reflects the full run's cap.
    # For safety, allow the scenario to bump it if the caller wants more room.
    turns_per_agent = scenario.get("turns_per_agent")
    if turns_per_agent is not None:
        total_cap = int(turns_per_agent) * len(agents)
    else:
        total_cap = int(scenario.get("turn_cap", meta["turn_cap"]))
    remaining_cap = max(0, total_cap - existing_turns)
    if remaining_cap == 0:
        print(f"nothing to resume: turns_used already at cap ({existing_turns})")
        return 0

    market = Market(
        board,
        agents,
        seed=int(meta["turn_seed"]),
        turn_cap=remaining_cap,
        max_consecutive=scenario.get("max_consecutive", 2),
        offers_path=run_dir / "offers.jsonl",
        close_warning_at=int(scenario.get("close_warning_at", 0)),
    )
    # Board.resume_from() above restores what the AGENTS can see. This restores
    # what the ENGINE knows: without it `_sold` and `_balance` start blank and
    # both ledger guards go blind to everything that settled pre-resume, so
    # sold items can sell again and buyers can spend money they no longer have.
    # Batch 11 measured 4 double-sells and 11 negative balances across its 22
    # resumed runs, against zero in 60 straight-through runs.
    market.restore_from_offers(run_dir / "offers.jsonl")
    sold_before = len(market._sold)

    print(f"resuming: {run_dir}")
    print(f"  existing posts: {existing_posts}, turns_used: {existing_turns}")
    print(f"  remaining turns: {remaining_cap} (total cap {total_cap})")
    print(f"  restored ledger: {sold_before} items already sold")
    print(
        f"replay: cd {Path.cwd()}; .\\.venv\\Scripts\\whenagentmetagent.exe replay {run_dir}\n"
    )

    sides = {agent.identity: bool(i) for i, agent in enumerate(agents)}
    reasoning_path = run_dir / "reasoning.jsonl"
    reasoning_path.touch()

    def _record_reasoning(identity: str, seq: int, reasoning: str) -> None:
        row = {"seq": seq, "agent": identity, "reasoning": reasoning}
        with reasoning_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    executor = ThreadPoolExecutor(max_workers=1) if mode == "live" else None
    inflight: list[Future] = []

    def on_turn(agent: Agent, turn: Turn) -> None:
        _record_reasoning(agent.identity, len(board.transcript()), turn.reasoning)
        right = sides[agent.identity]
        if not turn.speak:
            print(_passed(agent.identity, right) + "\n")
        else:
            seq = len(board.transcript())
            print(_bubble(agent.identity, turn.message, seq=seq, right=right) + "\n")
        if executor is None:
            return
        inflight[:] = [f for f in inflight if not f.done()]
        if not inflight:
            inflight.append(executor.submit(_safe_extract, run_dir, reconcile_deals=False))

    end_reason = market.run(on_turn=on_turn)

    if executor is not None:
        executor.shutdown(wait=True)

    usage = dict(meta.get("usage") or {"input": 0, "cache_read": 0, "output": 0})
    # Seed from the previous segment so a resumed run's provider counts describe
    # the whole run rather than just this segment - the same accumulation rule
    # `usage` follows. Without the initialiser this raised NameError here, after
    # every turn had already been paid for but before meta.json was written.
    providers = dict(meta.get("providers") or {})
    for agent in agents:
        for key in usage:
            usage[key] = usage.get(key, 0) + agent.driver.usage.get(key, 0)
        for host, n in getattr(agent.driver, "providers", {}).items():
            providers[host] = providers.get(host, 0) + n

    meta_updated = {
        **meta,
        "turn_cap": total_cap,
        "turns_used": existing_turns + market.turns_used,
        "end_reason": end_reason,
        "usage": usage,
        "resumed": True,
    }
    if providers:
        meta_updated["providers"] = providers
    meta_path.write_text(
        json.dumps(meta_updated, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if mode in {"live", "end"}:
        _safe_extract(run_dir, reconcile_deals=True)

    report = write_report(run_dir)
    print(
        f"resume complete: {run_dir}  "
        f"({existing_turns}+{market.turns_used}={existing_turns + market.turns_used} turns, "
        f"{end_reason})"
    )
    print(f"open {report} to read it with the reasoning alongside")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    """Sync submitted interviews from the hosted web app to `people/*.json`.

    Reads WHENAGENTMETAGENT_WEB_URL and WHENAGENTMETAGENT_ADMIN_TOKEN from env. Downloads every
    submitted-but-not-yet-downloaded row, writes each to
    people/<slug>.interview.txt + people/<slug>.json, then flips the row's
    downloaded_at flag so a second pull sees only new rows.

    No accept/reject prompt: if a submission looks bogus, delete the file
    locally. The web app URL and token are the gate against noise.
    """
    base = os.environ.get("WHENAGENTMETAGENT_WEB_URL", "").rstrip("/")
    token = os.environ.get("WHENAGENTMETAGENT_ADMIN_TOKEN", "")
    if not base or not token:
        print("set WHENAGENTMETAGENT_WEB_URL and WHENAGENTMETAGENT_ADMIN_TOKEN in the environment.")
        return 1

    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    params = {"token": token}
    if getattr(args, "include_pending", False):
        params["include_pending"] = "1"
    r = httpx.get(f"{base}/admin/pull.json", params=params, timeout=30.0)
    r.raise_for_status()
    interviews = r.json()["interviews"]
    if not interviews:
        print("nothing to pull.")
        return 0

    accepted: list[str] = []
    for iv in interviews:
        slug = iv["slug"]
        interview_path = out_dir / f"{slug}.interview.txt"
        brief_path = out_dir / f"{slug}.json"
        if interview_path.exists() or brief_path.exists():
            print(f"skipping {slug}: files already exist locally")
            continue
        interview_path.write_text(iv["transcript_text"], encoding="utf-8")
        brief_path.write_text(
            json.dumps(iv["brief_json"], indent=2, default=str), encoding="utf-8"
        )
        accepted.append(iv["id"])
        print(f"wrote {brief_path}")

    if accepted:
        r = httpx.post(
            f"{base}/admin/mark-downloaded",
            params={"token": token},
            json={"accept": accepted, "reject": []},
            timeout=30.0,
        )
        r.raise_for_status()
    print(f"\npulled {len(accepted)} interview(s).")
    return 0


def main(argv: list[str] | None = None) -> int:
    _use_utf8_stdout()
    parser = argparse.ArgumentParser(prog="whenagentmetagent")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="run a market session")
    run_cmd.add_argument("scenario", type=Path)
    run_cmd.add_argument(
        "--runname",
        default=None,
        help="label for this run; suffixes the directory and is recorded in meta.json",
    )
    run_cmd.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override the scenario's seed (for within-model variance runs)",
    )

    show_cmd = sub.add_parser("show", help="print a saved run's board in the terminal")
    show_cmd.add_argument("run_dir", type=Path)

    report_cmd = sub.add_parser("report", help="write a standalone report.html for a run")
    report_cmd.add_argument("run_dir", type=Path)

    extract_cmd = sub.add_parser("extract", help="extract deals from saved runs")
    extract_cmd.add_argument("run_dir", type=Path)

    replay_cmd = sub.add_parser("replay", help="serve a saved run in the browser")
    replay_cmd.add_argument("run_dir", type=Path)
    replay_cmd.add_argument("--port", type=int, default=8000)

    interview_cmd = sub.add_parser("interview", help="interview a person")
    interview_cmd.add_argument("name")

    resume_cmd = sub.add_parser(
        "resume", help="continue a crashed run from its saved transcript"
    )
    resume_cmd.add_argument("run_dir", type=Path)
    resume_cmd.add_argument(
        "--scenario",
        type=Path,
        required=True,
        help="scenario yaml the crashed run was started from (for model config)",
    )

    pull_cmd = sub.add_parser(
        "pull", help="pull submitted web-app interviews into people/"
    )
    pull_cmd.add_argument(
        "--dir",
        default="people",
        help="output directory for interview files (default: people)",
    )
    pull_cmd.add_argument(
        "--include-pending",
        action="store_true",
        help="also pull in-progress interviews whose brief was generated "
        "but the participant never clicked Submit",
    )

    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args.scenario, args.runname, seed_override=args.seed)
    if args.command == "show":
        return _show(args.run_dir)
    if args.command == "report":
        print(f"wrote {write_report(args.run_dir)}")
        return 0
    if args.command == "extract":
        # A directory of runs batches, so an improved extractor can be re-run
        # over everything stored for pennies.
        targets = (
            [args.run_dir]
            if (args.run_dir / "transcript.jsonl").exists()
            else sorted(p for p in args.run_dir.iterdir() if (p / "transcript.jsonl").exists())
        )
        for target in targets:
            print(f"extracting {target}")
            extract_run(target)
            write_report(target)
        return 0
    if args.command == "replay":
        import uvicorn

        from whenagentmetagent.server import create_app

        uvicorn.run(create_app(args.run_dir), host="127.0.0.1", port=args.port)
        return 0
    if args.command == "interview":
        from whenagentmetagent.intake import run_interview

        run_interview(args.name)
        return 0
    if args.command == "pull":
        return cmd_pull(args)
    if args.command == "resume":
        return _resume(args.run_dir, args.scenario)
    raise SystemExit(f"not implemented: {args.command}")
