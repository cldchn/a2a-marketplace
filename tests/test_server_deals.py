import json
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from whenagentmetagent.server import create_app


def _run_dir(tmp_path: Path) -> Path:
    d = tmp_path / "run"
    d.mkdir()
    (d / "transcript.jsonl").write_text(
        json.dumps(
            {
                "seq": 1,
                "author": "Maya's agent",
                "text": "Lamp, $45.",
                "ts": datetime.now(UTC).isoformat(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (d / "meta.json").write_text(json.dumps({"agents": {}}), encoding="utf-8")
    (d / "deals.json").write_text(
        json.dumps(
            {
                "extractor": {"model": "claude-opus-4-8", "prompt_version": "v1"},
                "deals": [
                    {
                        "tx_id": "TX-maya-devin-lamp",
                        "seller": "maya",
                        "buyer": "devin",
                        "items": [
                            {"id": "lamp", "label": "brass lamp", "quantity": 1, "price": "35"}
                        ],
                        "cash": "35",
                        "non_cash": [],
                        "evidence": [1],
                        "confidence": "high",
                        "ambiguities": None,
                        "status": "provisional",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (d / "ledger.json").write_text(
        json.dumps(
            {
                "balances": {"maya": "135", "devin": "65"},
                "provenance": {"TX-maya-devin-lamp": "inferred"},
                "flags": [
                    {
                        "kind": "overspend",
                        "detail": "committed $135 against a $100 budget",
                        "tx_id": None,
                        "person": "devin",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return d


def _payload(tmp_path: Path) -> dict:
    return TestClient(create_app(_run_dir(tmp_path))).get("/api/run").json()


def _page(tmp_path: Path) -> str:
    return TestClient(create_app(_run_dir(tmp_path))).get("/").text


def test_the_run_endpoint_exposes_deals_and_ledger(tmp_path):
    payload = _payload(tmp_path)
    assert payload["deals"][0]["tx_id"] == "TX-maya-devin-lamp"
    assert payload["ledger"]["balances"]["maya"] == "135"
    assert payload["ledger"]["flags"][0]["kind"] == "overspend"


def test_the_run_endpoint_exposes_provenance(tmp_path):
    """Whether a purchase was asked for or inferred is a per-deal finding, so
    the observer needs it alongside the deal rather than in a separate file."""
    assert _payload(tmp_path)["ledger"]["provenance"]["TX-maya-devin-lamp"] == "inferred"


def test_the_page_has_the_deal_panel_hooks(tmp_path):
    html = _page(tmp_path)
    assert 'id="deals"' in html
    assert "renderDeals" in html


def test_the_page_can_highlight_the_posts_a_deal_cites(tmp_path):
    """Evidence is only useful if you can get from a deal to the words that
    made it. Without citations a misread extraction is undebuggable."""
    html = _page(tmp_path)
    # dataset.seq rather than a literal data-seq attribute: what matters is that
    # a post is addressable by its sequence number, which is how a deal's
    # evidence citations find the words behind them.
    assert "dataset.seq" in html
    assert "cited" in html


def test_the_page_shows_balances_and_flags(tmp_path):
    html = _page(tmp_path)
    assert 'id="balances"' in html
    assert "renderFlags" in html or "flags" in html


def test_the_deal_panel_is_rebuilt_rather_than_merged_by_id(tmp_path):
    """A deal's id is derived from its lowest-sorted item, so a deal that grows
    to include an item sorting earlier is renamed mid-run. Upserting by id would
    leave the old row behind forever. Every pass restates the complete set, so
    the panel replaces its contents instead."""
    html = _page(tmp_path)
    assert "replaceChildren" in html


# ------------------------------------------------- reasoning inline, not in panes


def test_the_page_has_no_fixed_side_panes(tmp_path):
    """Two scroll panes cannot hold three agents: in the first three-agent run
    the third participant's private reasoning had nowhere to render at all. The
    layout must not assume a left and a right speaker."""
    html = _page(tmp_path)
    assert 'id="left"' not in html
    assert 'id="right"' not in html


def test_reasoning_is_attached_to_its_own_post(tmp_path):
    """Same reason the static report works this way: reasoning belongs to the
    message that produced it, which holds for any number of speakers."""
    html = _page(tmp_path)
    assert "attachReasoning" in html or "reasoningFor" in html
    assert 'class="why"' in html or '"why"' in html


def test_a_speaker_gets_a_colour_without_the_page_knowing_how_many_there_are(tmp_path):
    html = _page(tmp_path)
    assert "PALETTE" in html or "slotFor" in html


def test_deals_live_in_a_side_rail_not_a_footer(tmp_path):
    """Reasoning scales with the number of participants, so it belongs inline.
    Deals do not - there is one list however many agents are trading - so they
    get a persistent rail instead of a 34vh strip at the bottom that had to be
    scrolled separately while the conversation moved."""
    html = _page(tmp_path)
    assert 'id="rail"' in html
    assert "<footer" not in html


def test_the_rail_holds_the_whole_outcome(tmp_path):
    html = _page(tmp_path)
    rail = html.split('id="rail"')[1].split("</aside>")[0]
    for hook in ('id="balances"', 'id="deals"', 'id="flags"'):
        assert hook in rail, hook
