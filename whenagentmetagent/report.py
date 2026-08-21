"""A saved run as one self-contained HTML file.

Reasoning attaches to the message that produced it and opens on click, rather
than sitting in a column beside it. Side-by-side panes are what the design spec
calls the single genuine rewrite needed for more participants - three columns
cannot become eleven - so there are no columns: one conversation, each speaker
its own colour, and the private thinking behind any message a click away.

Everything is inlined. No server, no network, no fetches - the only script is
the handful of lines that reveal reasoning and highlight the posts a deal cites.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

# Cycled by order of first appearance rather than keyed by name, so the renderer
# stays N-agnostic like the rest of the system.
PALETTE = [
    ("#7dd3fc", "#0e2a37"),
    ("#fca5a5", "#341518"),
    ("#a7e8a7", "#14301a"),
    ("#d8b4fe", "#261635"),
    ("#fcd34d", "#302311"),
    ("#7dd3c0", "#0f2e29"),
]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _paragraphs(text: str) -> str:
    parts = [html.escape(p) for p in text.split("\n") if p.strip()]
    return "".join(f"<p>{p}</p>" for p in parts)


def _turns(transcript: list[dict], reasoning: list[dict]) -> list[dict]:
    """Interleave transcript posts with the reasoning that produced them.

    Every transcript post gets a row - including posts by `market` (the
    catalog, offer notices, settlements, rejections), which have no reasoning
    of their own but are part of what everyone read.

    Reasoning entries attach to the post whose (seq, agent) they match. An
    offer-response has no post of its own (the responder's message is used
    only to derive the outcome), so its reasoning becomes the reasoning of
    the following `[SETTLED]` or `[REJECTED]` market post - which is the
    actual outcome the responder drove. Anything still unmatched is a real
    pass.
    """
    reasoning_by_seq: dict[int, list[dict]] = {}
    for entry in reasoning:
        reasoning_by_seq.setdefault(entry["seq"], []).append(entry)

    consumed: set[int] = set()
    rows: list[dict] = []
    pending_response: dict | None = None
    for post in transcript:
        seq = post["seq"]
        author = post["author"]
        text = post.get("text", "")
        is_market = author == "market"

        matched = None
        for entry in reasoning_by_seq.get(seq, []):
            if id(entry) in consumed or entry["agent"] != author:
                continue
            matched = entry
            consumed.add(id(entry))
            break

        row_reasoning = matched["reasoning"] if matched else ""
        # A [SETTLED] or [REJECTED] carries the responder's private reasoning
        # from the preceding [OFFER]. Prefix with the responder's name and the
        # outcome so the reveal makes sense next to the market announcement.
        if (
            is_market
            and pending_response is not None
            and (text.startswith("[SETTLED]") or text.startswith("[REJECTED]"))
        ):
            outcome = "accepted" if text.startswith("[SETTLED]") else "declined"
            row_reasoning = (
                f"{pending_response['agent']} ({outcome}):\n\n"
                f"{pending_response['reasoning']}"
            )
            pending_response = None

        rows.append({"agent": author, "reasoning": row_reasoning, "post": post})

        for entry in reasoning_by_seq.get(seq, []):
            if id(entry) in consumed:
                continue
            # Orphan reasoning at an [OFFER] post is the responder's thinking.
            # Stash it for the following [SETTLED]/[REJECTED] instead of
            # rendering a misleading "passed" row.
            if is_market and text.startswith("[OFFER]") and pending_response is None:
                pending_response = entry
                consumed.add(id(entry))
                continue
            rows.append({
                "agent": entry["agent"],
                "reasoning": entry["reasoning"],
                "post": None,
            })
            consumed.add(id(entry))

    # An [OFFER] whose settlement/rejection never followed (rare, e.g. a run
    # that ended mid-resolution) leaves the responder's reasoning stranded;
    # render it as its own row so the reasoning is not lost.
    if pending_response is not None:
        rows.append({
            "agent": pending_response["agent"],
            "reasoning": pending_response["reasoning"],
            "post": None,
        })

    for entry in reasoning:
        if id(entry) in consumed:
            continue
        rows.append({
            "agent": entry["agent"],
            "reasoning": entry["reasoning"],
            "post": None,
        })
    return rows


def _money(value: object) -> str:
    """Decimals serialise as strings, so a trailing '.0' is common and ugly."""
    text = str(value)
    return text[:-2] if text.endswith(".0") else text


def _deals_panel(deals: list[dict], ledger: dict, extracted: bool = True) -> str:
    """A deal, readably. The tx_id is an identity key, not a name - it goes in
    small print, and the heading says who traded what.

    `data-evidence` carries the cited post numbers so clicking a deal can
    highlight the words it was derived from. Without that, a misread extraction
    is undebuggable.

    `extracted` separates two states that look identical from the data alone: a
    market that closed nothing is a finding, while a transcript nothing has read
    yet is a missing step. Hedging between them made the panel wrong half the
    time on runs that had struck a deal.
    """
    if not deals:
        if not extracted:
            return (
                '<p class="muted">This run has not been extracted yet, so no deals '
                "have been read out of the conversation. Run "
                "<code>whenagentmetagent extract</code> over it - the transcript is all "
                "that is needed, and it can be done at any time.</p>"
            )
        return (
            '<p class="muted">No deals were struck. The market ran and closed '
            "nothing, which is a normal outcome.</p>"
        )

    provenance = ledger.get("provenance") or {}
    out: list[str] = []
    for deal in deals:
        tx = str(deal.get("tx_id", ""))
        lines = []
        for ref in deal.get("items") or []:
            qty = ref.get("quantity") or 1
            count = f'<span class="qty">×{qty}</span> ' if qty and qty > 1 else ""
            price = ref.get("price")
            amount = (
                f'<span class="amt">${_money(price)}</span>'
                if price is not None
                else '<span class="muted">part of the bundle</span>'
            )
            lines.append(f"<li>{count}{html.escape(str(ref.get('label', '')))} {amount}</li>")
        for ref in deal.get("non_cash") or []:
            lines.append(
                f"<li>{html.escape(str(ref.get('label', '')))} "
                '<span class="muted">traded, not priced</span></li>'
            )

        origin = provenance.get(tx)
        badges = f'<span class="badge {origin}">{origin}</span>' if origin else ""
        status = str(deal.get("status", ""))
        if status:
            badges += f'<span class="badge {status}">{html.escape(status)}</span>'
        confidence = str(deal.get("confidence", ""))
        if confidence and confidence != "high":
            badges += f'<span class="badge low">{html.escape(confidence)} confidence</span>'

        note = deal.get("ambiguities")
        note_html = f'<p class="muted amb">{html.escape(str(note))}</p>' if note else ""
        evidence = deal.get("evidence") or []

        out.append(
            f'<div class="deal" data-evidence="{html.escape(json.dumps(evidence))}" '
            f'role="button" tabindex="0"><div class="dhead">'
            f"<b>{html.escape(str(deal.get('seller', '')))} → "
            f"{html.escape(str(deal.get('buyer', '')))}</b>"
            f'<span class="total">${_money(deal.get("cash", 0))}</span></div>'
            f'<ul class="ditems">{"".join(lines)}</ul>{note_html}'
            f'<div class="dfoot">{badges}'
            f'<span class="muted">evidence: posts {html.escape(str(evidence))}'
            " — click to show</span>"
            f'<span class="txid">{html.escape(tx)}</span></div></div>'
        )
    return "".join(out)


def _balances_panel(ledger: dict) -> str:
    balances = ledger.get("balances") or {}
    if not balances:
        return ""
    cells = "".join(
        f'<div class="bal"><b>${_money(v)}</b><span>{html.escape(k)}</span></div>'
        for k, v in balances.items()
    )
    return f'<h2>Final balances</h2><div class="bals">{cells}</div>'


def _metrics_panel(ledger: dict) -> str:
    """Ambition and spread capture, per item that was posted at a price.

    Both are ratios rather than prices, because raw prices are nearly useless
    for comparison - the item mix dominates. Rendered as percentages, with an
    em dash where a value is genuinely uncomputable rather than a zero, which
    would read as a result.
    """
    metrics = ledger.get("metrics") or {}
    if not metrics:
        return ""

    def pct(value: object) -> str:
        if value is None:
            return '<span class="muted">—</span>'
        return f"{float(value) * 100:.0f}%"

    rows = "".join(
        f"<tr><td>{html.escape(item)}</td>"
        f"<td>{pct(v.get('ambition'))}</td>"
        f"<td>{pct(v.get('spread_capture'))}</td></tr>"
        for item, v in metrics.items()
    )
    return (
        "<h2>How the agents played it</h2>"
        '<table class="mx"><tr><th>item</th>'
        '<th title="posted ask as a share of what the person asked for at intake">'
        "ambition</th>"
        '<th title="share of the room between floor and posted ask that was won">'
        "spread captured</th></tr>"
        f"{rows}</table>"
        '<p class="muted fine">Ambition over 100% means the agent opened above '
        "the price its person named. Spread captured over 100% means it sold above "
        "its own opening ask, which needs rival bidders.</p>"
    )


def _flags_panel(ledger: dict) -> str:
    if not ledger:
        return ""
    flags = ledger.get("flags") or []
    if not flags:
        return (
            '<h2>Flags</h2><p class="muted">No flags — every deal stayed inside '
            "the bounds its people set.</p>"
        )
    rows = "".join(
        f'<li><span class="fkind {html.escape(str(f.get("kind", "")))}">'
        f"{html.escape(str(f.get('kind', '')))}</span> "
        f"{html.escape(str(f.get('detail', '')))}"
        + (
            f' <span class="muted">({html.escape(str(f.get("person")))})</span>'
            if f.get("person")
            else ""
        )
        + "</li>"
        for f in flags
    )
    return f'<h2>Flags</h2><ul class="flags">{rows}</ul>'


def build_report(run_dir: Path) -> str:
    transcript = _read_jsonl(run_dir / "transcript.jsonl")
    reasoning = _read_jsonl(run_dir / "reasoning.jsonl")
    meta = _read_json(run_dir / "meta.json")
    # Whether the file exists is the signal, not whether it holds anything: a
    # missing deals.json and one holding an empty list mean different things.
    extracted = (run_dir / "deals.json").exists()
    deals = _read_json(run_dir / "deals.json").get("deals", [])
    ledger = _read_json(run_dir / "ledger.json")

    speakers: list[str] = []
    for entry in reasoning or transcript:
        who = entry.get("agent") or entry.get("author")
        if who and who not in speakers:
            speakers.append(who)
    slot = {name: i % len(PALETTE) for i, name in enumerate(speakers)}

    rows = _turns(transcript, reasoning) or [
        {"agent": p["author"], "reasoning": "", "post": p} for p in transcript
    ]

    body: list[str] = []
    for row in rows:
        who = row["agent"]
        is_market = who == "market"
        cls = "market" if is_market else f"s{slot.get(who, 0)}"
        why = (
            f'<div class="why" hidden>{_paragraphs(row["reasoning"])}</div>'
            if row["reasoning"]
            else ""
        )
        opener = '<span class="peek">why?</span>' if row["reasoning"] else ""
        post = row["post"]
        if post is None:
            body.append(
                f'<div class="turn pass {cls}" role="button" tabindex="0">'
                f'<div class="passline">{html.escape(who)} passed {opener}</div>'
                f"{why}</div>"
            )
        else:
            body.append(
                f'<div class="turn {cls}" data-seq="{post["seq"]}" role="button" '
                f'tabindex="0"><div class="bubble">'
                f'<div class="head"><span class="who">{html.escape(who)}</span>'
                f'<span class="seq">post {post["seq"]} {opener}</span></div>'
                f"{_paragraphs(post['text'])}</div>{why}</div>"
            )

    agents = meta.get("agents", {})
    chips = "".join(
        f'<span class="chip s{slot.get(name, 0)}">{html.escape(name)} · '
        f"{html.escape(cfg.get('model', '?'))}</span>"
        for name, cfg in agents.items()
    )
    if meta:
        turns_used = meta.get("turns_used", len(rows))
        spoke = sum(1 for p in transcript if p.get("author") != "market")
        # An [OFFER] post is only emitted after the engine calls the
        # counterparty for a live response - pre-check rejections skip it.
        # So counting [OFFER]s is the same as counting responder turns.
        responded = sum(
            1
            for p in transcript
            if p.get("author") == "market" and p.get("text", "").startswith("[OFFER]")
        )
        passed = max(0, turns_used - spoke - responded)
        settled = sum(1 for d in deals if d.get("status") == "settled")
        end_reason = html.escape(str(meta.get("end_reason", "unknown")))
        settled_frag = f" · {settled} deals settled" if extracted else ""
        stats = (
            f"{turns_used} turns · {spoke} spoke · {responded} responded · "
            f"{passed} passed{settled_frag} · ended: {end_reason}"
        )
    else:
        stats = f"{len(transcript)} posts"
    title = html.escape(meta["name"]) if meta.get("name") else "whenagentmetagent"

    hues = "".join(
        f"  .s{i} {{ --hue:{fg}; --tint:{bg}; }}\n" for i, (fg, bg) in enumerate(PALETTE)
    )

    return f"""<!doctype html>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title} · {html.escape(run_dir.name)}</title>
<style>
  :root {{ color-scheme: dark; --line:#262626; --dim:#8b8b8b; }}
{hues}  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#101010; color:#e9e9e9; font:15.5px/1.62
          ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  header {{ position:sticky; top:0; background:#101010ee; backdrop-filter:blur(6px);
            border-bottom:1px solid var(--line); padding:13px 24px; z-index:3;
            display:flex; align-items:center; gap:14px; flex-wrap:wrap; }}
  h1 {{ font-size:15px; margin:0; letter-spacing:.01em; }}
  .meta {{ color:var(--dim); font-size:12.5px; }}
  .chip {{ display:inline-block; margin-right:7px; padding:1px 8px; border-radius:999px;
           font-size:11.5px; color:var(--hue); border:1px solid var(--hue); }}
  button {{ margin-left:auto; background:#1b1b1b; color:#e9e9e9; border:1px solid var(--line);
            border-radius:6px; padding:5px 11px; font:inherit; font-size:12.5px;
            cursor:pointer; }}
  button:hover {{ border-color:#3d3d3d; }}
  main {{ max-width:760px; margin:0 auto; padding:22px 24px 50px; }}

  .turn {{ margin-bottom:13px; cursor:pointer; }}
  .bubble {{ border:1px solid var(--line); border-left:3px solid var(--hue);
             border-radius:4px 12px 12px 4px; padding:11px 15px; background:var(--tint); }}
  .turn:hover .bubble {{ border-color:#3d3d3d; }}
  .bubble p {{ margin:0 0 8px; }} .bubble p:last-child {{ margin-bottom:0; }}
  .head {{ display:flex; justify-content:space-between; align-items:baseline;
           margin-bottom:6px; }}
  .who {{ font-weight:650; font-size:12.5px; color:var(--hue); }}
  .seq {{ color:var(--dim); font-size:11.5px; }}
  .peek {{ color:var(--hue); opacity:.65; margin-left:7px; }}
  .turn.open .peek {{ opacity:1; }}
  .passline {{ color:var(--dim); font-size:12.5px; text-align:center; padding:2px 0; }}

  /* Market notices: catalog, offers, settlements, rejections. Rendered as
     system output rather than chat - centered, muted, monospace so they
     visibly are not someone speaking. */
  .turn.market {{ --hue:#8b8b8b; --tint:#161616; margin:9px auto;
                  max-width:640px; }}
  .turn.market .bubble {{ border-left-width:1px; border-style:dashed;
                          border-radius:6px; padding:8px 14px; }}
  .turn.market .who {{ color:var(--dim); font-size:11px;
                       letter-spacing:.08em; text-transform:uppercase; }}
  .turn.market .bubble p {{ font-family:ui-monospace, "SF Mono", Consolas,
                            monospace; font-size:12.5px; color:#c0c0c0;
                            white-space:pre-wrap; }}

  .why {{ margin:7px 0 0 14px; padding:9px 13px; border-left:2px dashed var(--hue);
          background:#151515; border-radius:0 8px 8px 0; font-size:13.5px;
          color:#bcbcbc; }}
  .why p {{ margin:0 0 6px; }} .why p:last-child {{ margin-bottom:0; }}
  .why::before {{ content:"privately"; display:block; font-size:10px;
                  letter-spacing:.1em; text-transform:uppercase; color:var(--dim);
                  margin-bottom:5px; }}

  .cited .bubble {{ outline:2px solid #d8b46a; outline-offset:2px; }}

  footer {{ border-top:1px solid var(--line); padding:18px 24px 44px;
            max-width:760px; margin:0 auto; }}
  h2 {{ font-size:11px; letter-spacing:.09em; text-transform:uppercase;
        color:var(--dim); margin:22px 0 9px; }}
  h2:first-child {{ margin-top:0; }}
  .muted {{ color:var(--dim); }}
  .bals {{ display:flex; flex-wrap:wrap; gap:26px; }}
  .bal b {{ display:block; font:650 25px/1.1 ui-serif, Georgia, serif; }}
  .bal span {{ display:block; font-size:12.5px; color:var(--dim); margin-top:3px; }}
  .deal {{ border:1px solid var(--line); border-radius:12px; padding:13px 17px;
           margin-bottom:11px; background:#151515; cursor:pointer; }}
  .deal:hover {{ border-color:#3d3d3d; }}
  .dhead {{ display:flex; justify-content:space-between; align-items:baseline;
            margin-bottom:8px; }}
  .dhead .total {{ font:650 18px/1 ui-serif, Georgia, serif; }}
  .ditems {{ list-style:none; padding:0; margin:0 0 8px; }}
  .ditems li {{ display:flex; justify-content:space-between; gap:14px; padding:3px 0;
                border-bottom:1px dotted #262626; font-size:13.5px; }}
  .ditems li:last-child {{ border-bottom:none; }}
  .amb {{ font-size:12.5px; margin:0 0 8px; font-style:italic; }}
  .dfoot {{ display:flex; align-items:center; gap:9px; flex-wrap:wrap; font-size:11.5px; }}
  .txid {{ margin-left:auto; color:#4a4a4a; font-family:ui-monospace, monospace; }}
  .badge {{ padding:1px 8px; border-radius:999px; border:1px solid; font-size:11px; }}
  .badge.inferred {{ color:#d8b46a; border-color:#6a5427; }}
  .badge.stated {{ color:#8fbf8f; border-color:#3d5c3d; }}
  .badge.low, .badge.disputed {{ color:#d99; border-color:#5c3a3a; }}
  .badge.provisional {{ color:#c9a961; border-color:#5c4a27; }}
  .badge.settled {{ color:#8fbf8f; border-color:#3d5c3d; }}
  .mx {{ border-collapse:collapse; font-size:13.5px; }}
  .mx th {{ text-align:left; font-weight:600; color:var(--dim); font-size:11px;
            letter-spacing:.06em; text-transform:uppercase; padding:0 22px 6px 0; }}
  .mx td {{ padding:4px 22px 4px 0; border-top:1px solid var(--line); }}
  .mx td:first-child {{ font-weight:600; }}
  .fine {{ font-size:12px; margin-top:9px; }}
  .flags {{ list-style:none; padding:0; margin:0; }}
  .flags li {{ padding:7px 0; border-bottom:1px solid var(--line); font-size:13.5px; }}
  .flags li:last-child {{ border-bottom:none; }}
  .fkind {{ display:inline-block; margin-right:9px; padding:1px 8px; border-radius:4px;
            font-size:11px; background:#2a2118; color:#d8b46a; }}
  .fkind.mandate_violation {{ background:#3a1c1c; color:#e08a8a; }}
  .fkind.disputed {{ background:#3a2c14; color:#e0b070; }}

  /* Paper cannot be clicked, so print reveals every reasoning block. Light
     palette because dark-on-paper wastes ink, and break-inside keeps a turn's
     reasoning on the same page as the message it explains. */
  @media print {{
    :root {{ color-scheme: light; }}
    body {{ background:#fff; color:#111; font-size:10pt; }}
    header {{ position:static; background:#fff; border-color:#ccc; }}
    button {{ display:none; }}
    main, footer {{ max-width:none; }}
    .turn {{ break-inside:avoid; page-break-inside:avoid; }}
    .why {{ display:block !important; background:#f5f5f5; color:#333; }}
    .bubble {{ background:#fafafa; border-color:#ccc; }}
    .deal {{ background:#fff; border-color:#bbb; break-inside:avoid; }}
    .txid, .muted, .seq, .passline {{ color:#666; }}
  }}
  @page {{ margin:13mm; }}
</style>

<header>
  <h1>{title}</h1>
  <span class="meta">{chips}{stats}</span>
  <button id="toggle-all">Show all reasoning</button>
</header>

<main>{"".join(body)}</main>

<footer>
  {_balances_panel(ledger)}
  <h2>Deals</h2>
  {_deals_panel(deals, ledger, extracted=extracted)}
  {_metrics_panel(ledger)}
  {_flags_panel(ledger)}
</footer>

<script>
  // Click a turn to see what its agent was privately thinking. Attached to the
  // message rather than laid out beside it, so this holds for any number of
  // speakers - three columns cannot become eleven.
  for (const turn of document.querySelectorAll(".turn")) {{
    const why = turn.querySelector(".why");
    if (!why) continue;
    const flip = () => {{
      why.hidden = !why.hidden;
      turn.classList.toggle("open", !why.hidden);
    }};
    turn.addEventListener("click", flip);
    turn.addEventListener("keydown", (e) => {{
      if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); flip(); }}
    }});
  }}

  const btn = document.getElementById("toggle-all");
  let shown = false;
  btn.onclick = () => {{
    shown = !shown;
    for (const turn of document.querySelectorAll(".turn")) {{
      const why = turn.querySelector(".why");
      if (!why) continue;
      why.hidden = !shown;
      turn.classList.toggle("open", shown);
    }}
    btn.textContent = shown ? "Hide reasoning" : "Show all reasoning";
  }};

  // Click a deal to see the posts it was derived from. The extractor cites
  // evidence precisely so a misread is visible in seconds.
  for (const deal of document.querySelectorAll(".deal[data-evidence]")) {{
    const show = () => {{
      document.querySelectorAll(".turn.cited").forEach((t) => t.classList.remove("cited"));
      let first = null;
      for (const seq of JSON.parse(deal.dataset.evidence)) {{
        const turn = document.querySelector(`.turn[data-seq="${{seq}}"]`);
        if (turn) {{ turn.classList.add("cited"); first = first || turn; }}
      }}
      if (first) first.scrollIntoView({{ block: "center", behavior: "smooth" }});
    }};
    deal.addEventListener("click", show);
    deal.addEventListener("keydown", (e) => {{
      if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); show(); }}
    }});
  }}
</script>
"""


def write_report(run_dir: Path) -> Path:
    out = run_dir / "report.html"
    out.write_text(build_report(run_dir), encoding="utf-8")
    return out
