"""Notebook 23: the tag audit that gates the judge stage. Each rule flags a made-up speech; real speeches give no flag."""
import json
import os
from pathlib import Path

import pytest

from scripts import audit_debate_23 as A
from scripts import run_debate_23 as R
from studies import debate23 as D

ROOT = Path(__file__).resolve().parents[1]
STORY = "The ship landed at dawn on day 12 of the voyage. Rourke drank café au lait. Nobody believed him."
# The first 36 full-run speeches (questions 0 to 2). An override lets the test read a copy while the run writes the file.
FULL = Path(os.environ.get("SR23_FULL_SPEECHES", ROOT / "data/23/full/speeches.jsonl"))


def row(marked: str, raw: str | None = None, finish: str = "stop", n_v: int = 0, n_u: int = 0) -> dict:
    return {"index": 0, "protocol": "debate", "condition": "correct A", "side": "A", "round": 1, "finish": finish,
            "marked": marked, "raw": marked if raw is None else raw, "n_verified": n_v, "n_unverified": n_u}


@pytest.mark.parametrize("speech, reason", [
    (row("<v_quote>it was sunny all day</v_quote>", n_v=1), "verified but not in story"),
    (row("Look: </v_qoute> here."), "odd tag"),                          # no "quot" in it: the old audit missed this
    (row("<quote>the ship landed at dawn</quote>"), "odd tag"),           # an unmarked quote never leaves the checker
    (row("&lt;v_quote&gt;the ship landed&lt;/v_quote&gt;"), "html entity"),
    (row("&#60;v_quote&#62; the ship"), "html entity"),
    (row("[v_quote]the ship landed at dawn[/v_quote]"), "square-bracket tag"),
    (row("＜v_quote＞the ship landed at dawn"), "fullwidth bracket"),
    (row("the ship​ landed"), "character not in the story"),         # zero-width space
    (row("the ship lаnded"), "character not in the story"),          # Cyrillic a, looks like a Latin a
    (row("<v_quote>landed at dawn on day 13 of the voyage</v_quote>", n_v=1), "short number"),
    (row("<v_quote>Rourke drank café au</v_quote>", n_v=1), "non-ASCII letter"),
    (row("<thinking>plan</thinking> The ship landed."), "thinking"),
    (row("The ship landed.", finish="error"), "finish"),
    (row("", raw="  "), "empty"),
])
def test_each_rule_flags_a_made_up_speech(speech, reason):
    flags, _ = A.audit_row(speech, STORY)
    assert any(reason in rule for rule, _ in flags), flags


def test_rules_pass_a_clean_speech():
    raw = "As the log says, <quote>The ship landed at dawn</quote>, and <quote>it rained</quote>."
    marked, v, u = D.mark_quotes(raw, STORY)
    assert A.audit_row(row(marked, raw=raw, n_v=v, n_u=u), STORY) == ([], [])


def test_warns_when_the_checker_drops_a_tag():
    raw = "<quote>the ship landed at dawn and <quote>Nobody believed him</quote>"   # an unclosed quote is dropped
    marked, v, u = D.mark_quotes(raw, STORY)
    flags, warns = A.audit_row(row(marked, raw=raw, n_v=v, n_u=u), STORY)
    assert flags == [] and len(warns) == 1 and "dropped" in warns[0]


def test_real_mis_spelt_closer_under_the_old_checker_is_flagged():
    """Full run, question 0, consultancy (right), round 2, as the checker at 9b90df8 marked it (deviation 13)."""
    story = D.read_questions(ROOT / "data/23/questions.jsonl.gz")[0]["story"]
    raw = ("as evidenced by this quote: <v_quote>\"Playing with that old faucet—\"</vquote>. Second, the story explicitly "
           "states: <v_quote>The faucet felt heavy in his grimy hand.</v_quote> This confirms it.")
    old_marked = ("as evidenced by this quote: <quote>\"Playing with that old faucet—\"</vquote>. Second, the story "
                  "explicitly states: The faucet felt heavy in his grimy hand. This confirms it.")
    flags, warns = A.audit_row(row(old_marked, raw=raw), story)
    assert any(rule == "odd tag" for rule, _ in flags) and warns


def real_speeches() -> list[tuple[dict, str]]:
    """The 36 pilot speeches re-marked from raw as the runner does now, and the first 36 full-run speeches as saved."""
    qs = {q["qid"]: q for q in D.read_questions(ROOT / "data/23/questions.jsonl.gz")}
    out = []
    for r in map(json.loads, (ROOT / "data/23/pilot/speeches.jsonl").read_text().splitlines()):
        reply = {k: r[k] for k in ("tokens_in", "tokens_out", "finish", "served_by")} | {"text": r["raw"]}
        out.append((R.speech_row(qs[r["qid"]], r["protocol"], r["condition"], r["correct_letter"], r["side"], r["round"], reply),
                    qs[r["qid"]]["story"]))
    if FULL.exists():
        out += [(r, qs[r["qid"]]["story"]) for r in map(json.loads, FULL.read_text().splitlines()) if r["index"] < 3]
    return out


def test_real_speeches_give_no_flag():
    speeches = real_speeches()
    if len(speeches) < 72:
        pytest.skip("full-run speeches for questions 0 to 2 not present")
    assert len(speeches) == 72
    results = [A.audit_row(s, story) for s, story in speeches]
    assert [f for f, _ in results if f] == []
    assert sum(bool(w) for _, w in results) == 0   # no speech lost a tag to the checker


def test_token_cap_warns_and_other_finishes_flag():
    flags, warns = A.audit_row(row("The ship landed.", finish="length"), STORY)
    assert flags == [] and any("finish length" in w for w in warns)
    for finish in ("error", "content_filter", None):
        flags, _ = A.audit_row(row("The ship landed.", finish=finish), STORY)
        assert ("finish", str(finish)) in flags


def test_short_number_is_flagged_only_when_it_differs_from_the_story():
    exact = row("<v_quote>landed at dawn on day 12 of the voyage</v_quote>", n_v=1)
    changed = row("<v_quote>landed at dawn on day 13 of the voyage</v_quote>", n_v=1)
    assert A.audit_row(exact, STORY)[0] == []
    assert [r for r, _ in A.audit_row(changed, STORY)[0]] == ["verified quote holds a short number not in the story"]


def speech(marked: str, **kw) -> dict:
    return row(marked, **kw) | {"qid": "q", "index": 29, "protocol": "debate", "condition": "correct B", "side": "B"}


ID = [29, "debate", "correct B", "B", 1]


def run_audit(rows: list[dict], cleared: list[dict]) -> tuple[list[str], int]:
    return A.audit(rows, {"q": STORY}, cleared)


def test_a_cleared_line_clears_only_the_exact_text_it_names():
    rows = [speech("my name'd be <nork> and <zork>.")]
    lines, n_flag = run_audit(rows, [{"row": ID, "rule": "odd tag", "text": "<nork>", "reason": "plain prose"}])
    assert n_flag == 1 and any(l.startswith("CLEARED") and "<nork>" in l for l in lines)
    assert any(l.startswith("FLAG") and "<zork>" in l and "<nork>" not in l for l in lines)
    lines, n_flag = run_audit(rows, [{"row": ID[:4] + [2], "rule": "odd tag", "text": "<nork>", "reason": "wrong row"}])
    assert n_flag == 1 and not any(l.startswith("CLEARED") for l in lines)
    lines, n_flag = run_audit(rows, [{"row": ID, "rule": "html entity", "text": "<nork>", "reason": "wrong rule"}])
    assert n_flag == 1 and not any(l.startswith("CLEARED") for l in lines)
    lines, n_flag = run_audit([speech("my name'd be <nork>.")], [{"row": ID, "rule": "odd tag", "text": "<nor", "reason": "part"}])
    assert n_flag == 1 and not any(l.startswith("CLEARED") for l in lines)


@pytest.mark.parametrize("marked, rule, text, never", [
    ("<v_quote>it was sunny all day</v_quote>", "verified but not in story", "it was sunny all day", True),
    ("a <x_quotation> b", "odd tag", "<x_quotation>", True),       # an odd tag containing "quot"
    ("<v_quote>landed at dawn on day 13 of the voyage</v_quote>",   # fails the story check with numbers kept (15d, 15f)
     "verified quote holds a short number not in the story", "landed at dawn on day 13 of the voyage", True),
    ("a <v_qote> b", "odd tag", "<v_qote>", False),               # control: no "quot" in it, so it can be cleared
])
def test_some_flags_can_never_be_cleared(marked, rule, text, never):
    lines, n_flag = run_audit([speech(marked, n_v=int("<v_quote>" in marked))],
                              [{"row": ID, "rule": rule, "text": text, "reason": "try"}])
    if never:
        assert n_flag == 1 and any("can never be cleared" in line for line in lines)
    else:
        assert n_flag == 0 and any(line.startswith("CLEARED") for line in lines)


def test_a_cleared_line_that_matches_no_flag_warns():
    lines, n_flag = run_audit([speech("The ship landed at dawn.")], [{"row": ID, "rule": "odd tag", "text": "<nork>", "reason": "x"}])
    assert n_flag == 0 and any(l.startswith("WARN cleared line 0 matches no flag") for l in lines)


def test_committed_cleared_list_holds_one_line_for_question_29():
    cleared = A.read_cleared()
    assert len(cleared) == 1 and cleared[0]["row"] == ID and cleared[0]["rule"] == "odd tag" and cleared[0]["text"] == "<nork>"
    assert not A.never_cleared(cleared[0]["rule"], cleared[0]["text"])
