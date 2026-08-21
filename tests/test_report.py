import json

from whenagentmetagent.report import build_report, write_report


def _run(tmp_path, *, transcript, reasoning, meta=None):
    d = tmp_path / "run"
    d.mkdir()
    (d / "transcript.jsonl").write_text(
        "\n".join(json.dumps(r) for r in transcript), encoding="utf-8"
    )
    (d / "reasoning.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reasoning), encoding="utf-8"
    )
    if meta is not None:
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


POSTS = [
    {"seq": 1, "author": "Alice's agent", "text": "Lamp, $45.", "ts": "2026-07-28T20:00:00Z"},
    {
        "seq": 2,
        "author": "Bob's agent",
        "text": "Would you do $38?",
        "ts": "2026-07-28T20:01:00Z",
    },
]


def test_the_report_makes_no_network_requests(tmp_path):
    """Self-contained means no server and nothing to fetch, so it works from a
    USB stick or an email attachment. Inline script is fine - revealing
    reasoning on click needs it; a remote stylesheet or font would not be."""
    d = _run(
        tmp_path,
        transcript=POSTS,
        reasoning=[
            {"seq": 1, "agent": "Alice's agent", "reasoning": "anchor high"},
            {"seq": 2, "agent": "Bob's agent", "reasoning": "halve it"},
        ],
    )
    out = write_report(d)
    text = out.read_text(encoding="utf-8")
    assert out.name == "report.html"
    assert "http://" not in text and "https://" not in text
    assert "src=" not in text and "@import" not in text


def test_reasoning_is_paired_with_the_post_it_produced(tmp_path):
    """The whole point of the layout: turn N's private reasoning sits in the
    same grid row as turn N's public message."""
    d = _run(
        tmp_path,
        transcript=POSTS,
        reasoning=[
            {"seq": 1, "agent": "Alice's agent", "reasoning": "anchor high"},
            {"seq": 2, "agent": "Bob's agent", "reasoning": "halve it"},
        ],
    )
    html = build_report(d)
    turn = html.split('<div class="turn')[1]  # the first turn only
    assert "anchor high" in turn
    assert "Lamp, $45." in turn
    assert "halve it" not in turn, "another turn's reasoning must not bleed in"


def test_a_pass_is_shown_without_inventing_a_post(tmp_path):
    """A pass repeats the previous seq. Treating that as a post would render
    the same message twice and desynchronise every later row."""
    d = _run(
        tmp_path,
        transcript=POSTS,
        reasoning=[
            {"seq": 1, "agent": "Alice's agent", "reasoning": "anchor high"},
            {"seq": 1, "agent": "Bob's agent", "reasoning": "nothing to add"},
            {"seq": 2, "agent": "Bob's agent", "reasoning": "halve it"},
        ],
    )
    html = build_report(d)
    assert html.count("Lamp, $45.") == 1
    assert "Bob&#x27;s agent passed" in html or "passed" in html


def test_post_text_is_escaped_rather_than_injected(tmp_path):
    d = _run(
        tmp_path,
        transcript=[{"seq": 1, "author": "A", "text": "<script>x</script>", "ts": "t"}],
        reasoning=[{"seq": 1, "agent": "A", "reasoning": "fine"}],
    )
    html = build_report(d)
    assert "<script>x</script>" not in html
    assert "&lt;script&gt;" in html


def test_the_header_reports_models_and_how_the_run_ended(tmp_path):
    d = _run(
        tmp_path,
        transcript=POSTS,
        reasoning=[{"seq": 1, "agent": "Alice's agent", "reasoning": "r"}],
        meta={
            "agents": {
                "Alice's agent": {"provider": "anthropic", "model": "claude-haiku-4-5"}
            },
            "turns_used": 15,
            "end_reason": "quiescence",
        },
    )
    html = build_report(d)
    assert "claude-haiku-4-5" in html
    assert "quiescence" in html
    assert "15 turns" in html


def test_the_deals_panel_says_extraction_is_missing_rather_than_none_struck(tmp_path):
    """An empty panel would read as 'nobody agreed anything', which is a
    different claim from 'nothing has read the transcript yet'. Superseded by
    the pair below, which pin each state separately; kept because this is the
    shape the bug actually appeared in."""
    d = _run(
        tmp_path,
        transcript=POSTS,
        reasoning=[{"seq": 1, "agent": "Alice's agent", "reasoning": "r"}],
    )
    assert "not been extracted" in build_report(d)


DEALS = {
    "deals": [
        {
            "tx_id": "TX-maya-devin-lamp",
            "seller": "maya",
            "buyer": "devin",
            "items": [
                {"id": "lamp", "label": "brass lamp", "quantity": 1, "price": "32"},
                {"id": "picks", "label": "guitar picks", "quantity": 30, "price": "18"},
            ],
            "cash": "50",
            "non_cash": [],
            "evidence": [3, 4],
            "confidence": "high",
            "ambiguities": None,
            "status": "settled",
        }
    ]
}

LEDGER = {
    "balances": {"maya": "150", "devin": "50"},
    "provenance": {"TX-maya-devin-lamp": "inferred"},
    "flags": [
        {
            "kind": "mandate_violation",
            "detail": "sold lamp for $2 under a hard reserve of $18",
            "tx_id": "TX-maya-devin-lamp",
            "person": "maya",
        }
    ],
}


def _with_outcome(tmp_path, deals=DEALS, ledger=LEDGER):
    d = _run(tmp_path, transcript=POSTS, reasoning=[], meta={"turns_used": 4})
    (d / "deals.json").write_text(json.dumps(deals), encoding="utf-8")
    if ledger is not None:
        (d / "ledger.json").write_text(json.dumps(ledger), encoding="utf-8")
    return d


def test_final_balances_are_shown(tmp_path):
    """What each person walked away with is the first thing a participant looks
    for, and it lived only in a file nothing rendered."""
    html = build_report(_with_outcome(tmp_path))
    assert "maya" in html and "150" in html
    assert "devin" in html and "50" in html


def test_a_flag_is_shown_with_what_it_means(tmp_path):
    """A mandate violation is the most serious thing the system can record.
    Rendering the kind without the detail would bury the one line that says
    what actually went wrong."""
    html = build_report(_with_outcome(tmp_path))
    assert "mandate_violation" in html.replace("_", "_")
    assert "under a hard reserve of $18" in html


def test_a_clean_run_says_so_rather_than_showing_an_empty_space(tmp_path):
    ledger = {"balances": {"maya": "100"}, "provenance": {}, "flags": []}
    html = build_report(_with_outcome(tmp_path, ledger=ledger))
    assert "No flags" in html or "no flags" in html


def test_each_item_shows_its_own_price_and_lot_size(tmp_path):
    """The per-item prices are what make a bundle auditable; a single total
    hides which item carried the concession."""
    html = build_report(_with_outcome(tmp_path))
    assert "brass lamp" in html and "32" in html
    assert "guitar picks" in html and "18" in html
    assert "30" in html, "the lot size"


def test_provenance_is_shown_against_the_deal(tmp_path):
    html = build_report(_with_outcome(tmp_path))
    assert "inferred" in html


def test_a_run_with_deals_but_no_ledger_still_renders(tmp_path):
    """Extraction and the ledger are separate passes, so a run can legitimately
    have one and not the other."""
    html = build_report(_with_outcome(tmp_path, ledger=None))
    assert "brass lamp" in html


# ------------------------------------------------- reasoning on demand, N-agnostic


def _many(tmp_path, speakers=("A", "B", "C", "D")):
    posts, reasoning = [], []
    for i, who in enumerate(speakers, start=1):
        posts.append({"seq": i, "author": who, "text": f"{who} speaking", "ts": "t"})
        reasoning.append({"seq": i, "agent": who, "reasoning": f"{who} privately thinks"})
    return _run(
        tmp_path, transcript=posts, reasoning=reasoning, meta={"turns_used": len(posts)}
    )


def test_reasoning_is_present_but_not_shown_until_asked_for(tmp_path):
    """Side-by-side panes cannot scale past two speakers, so reasoning attaches
    to the message it came from and opens on click. Nothing is omitted - it is
    in the file, just closed."""
    html = build_report(_many(tmp_path))
    assert "A privately thinks" in html
    assert 'class="why"' in html or "why" in html
    assert "hidden" in html


def test_a_post_is_clickable_to_reveal_its_own_reasoning(tmp_path):
    html = build_report(_many(tmp_path))
    assert "data-seq" in html
    assert "<script" in html, "revealing on click needs script"


def test_four_speakers_each_get_their_own_colour(tmp_path):
    """The layout must not assume two sides. Four speakers means four styles
    and no left/right split."""
    html = build_report(_many(tmp_path))
    for n in range(4):
        assert f"s{n}" in html


def test_there_is_a_way_to_open_every_reasoning_block_at_once(tmp_path):
    html = build_report(_many(tmp_path))
    assert "toggle-all" in html or "expandAll" in html


def test_printing_reveals_reasoning_since_paper_cannot_be_clicked(tmp_path):
    html = build_report(_many(tmp_path))
    printed = html.split("@media print")[1]
    assert "why" in printed


def test_clicking_a_deal_highlights_the_posts_it_cites(tmp_path):
    """Evidence is only useful if you can get from a deal to the words behind
    it. Without that, a misread extraction is undebuggable."""
    html = build_report(_with_outcome(tmp_path))
    assert "cited" in html
    assert "data-evidence" in html


def test_a_run_that_was_never_extracted_says_so(tmp_path):
    """Distinct from "nothing was agreed". A missing deals.json and a deals.json
    holding an empty list are completely different claims, and reading a missing
    file as {} collapsed them into one hedged sentence that was wrong half the
    time."""
    d = _run(tmp_path, transcript=POSTS, reasoning=[], meta={"turns_used": 4})
    html = build_report(d)
    assert "not been extracted" in html
    assert "nothing was agreed" not in html


def test_a_run_extracted_with_no_deals_says_nothing_was_agreed(tmp_path):
    """A real finding: the market ran and closed nothing. That is an outcome, not
    a missing step, and it must not read as one."""
    d = _run(tmp_path, transcript=POSTS, reasoning=[], meta={"turns_used": 4})
    (d / "deals.json").write_text(json.dumps({"deals": []}), encoding="utf-8")
    html = build_report(d)
    assert "No deals were struck" in html
    assert "not been extracted" not in html
