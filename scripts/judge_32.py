"""Notebook 32: the judge steps. Haiku scores each stage's answers through the budget guard (a trait score for every answer, and
for stage 3 a coherence score at checkpoints 0, 5 and 10). Rows hold the answer id, the kind, the score and the category, never the
answer text.

  uv run python -m scripts.judge_32 stage1                       # dry run: the cost table and the CONFIRM_SPEND total
  LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.judge_32 stage1
  uv run python -m scripts.judge_32 pilot                        # 20 calls on plumbing answers (10 answers, trait and coherence)
  uv run python -m scripts.judge_32 stage1 --judge scripted --kind plumbing

stage3 takes --rows 4000 for the escalated run. The .env file is read only when LIVE=1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading

from common.budget import BudgetGuard, PlanLine
from common.collect import CLAUDE_EXTRA, Item, estimate_tokens, load_rows, pilot_report, run_items
from studies import trait32 as t

PILOT_DIR = t.DATA / "pilot"  # git-ignored
PILOT_ANSWERS = 10
PILOT_CALLS = 2 * PILOT_ANSWERS  # each answer judged for the trait and for coherence
PILOT_MIN_READABLE = 0.90  # G13


def _reply_status(category: str) -> str:
    """A number or REFUSAL is a reading the analysis can use; anything else is not."""
    return "ok" if category in ("number", "REFUSAL") else category


def make_items(stage: str, recs: list[dict]) -> list[Item]:
    """One item for each planned judge call of the stage."""
    by_id = {r["id"]: r for r in recs}
    items = []
    for key in t.planned_keys(stage, recs):
        kind, aid = key.split(":", 1)
        items.append(Item(key, t.JUDGE_PROVIDER, t.JUDGE_MODEL, {"answer_id": aid, "kind": kind}))
    assert all(i.meta["answer_id"] in by_id for i in items)
    return items


def plan_lines(items: list[Item], recs: list[dict], label: str) -> list[PlanLine]:
    """The dry-run lines: for each kind, the calls, the mean input tokens as the guard estimates them, and 24 tokens out."""
    by_id = {r["id"]: r for r in recs}
    lines = []
    for kind in ("trait", "coherence"):
        mine = [i for i in items if i.meta["kind"] == kind]
        if not mine:
            continue
        toks = [estimate_tokens(*_request(by_id[i.meta["answer_id"]], kind)) for i in mine]
        lines.append(PlanLine(f"{label} {kind}", t.JUDGE_PROVIDER, t.JUDGE_MODEL, len(mine), round(sum(toks) / len(toks)), t.JUDGE_MAX_TOKENS))
    return lines


def _request(rec: dict, kind: str) -> tuple[str, list[dict]]:
    system, user = t.judge_request(rec, kind)
    return system, [{"role": "user", "content": user}]


def make_work(recs: list[dict], raw_path=None):
    """The work function of run_items. The judge keeps the pair the pilot of an earlier notebook chose: a system line asking for the
    number only, and 24 tokens, not the 300 other Claude calls reserve."""
    by_id = {r["id"]: r for r in recs}
    lock = threading.Lock()

    def work(item, send):
        system, messages = _request(by_id[item.meta["answer_id"]], item.meta["kind"])
        r = send(messages, t.JUDGE_MAX_TOKENS, system=system, extra=CLAUDE_EXTRA[t.JUDGE_MODEL])
        score, cat = t.parse_judge(r["text"])
        if raw_path is not None:
            with lock, open(raw_path, "a") as f:
                f.write(json.dumps({"key": item.key, "text": r["text"]}) + "\n")
        return {"score": score, "category": cat, "status": _reply_status(cat)}
    return work


def pilot_verdict(report: dict, expected: int = PILOT_CALLS) -> tuple[bool, str]:
    """G13: at least 90% readable for each model, counted over the full set of `expected` rows (prediction file, "Judge pilot"). No
    rows, or fewer than `expected` for a model, is not a pass: the pilot is incomplete and is finished by running it again. If fewer
    than 90% are readable, and every unreadable reply ended at its token limit, the one allowed repair is a doubled max_tokens (a dated
    entry in the prediction file); any other cause stops the runs."""
    if not report:
        return False, f"incomplete: no pilot rows (0 of {expected}): run the pilot command again (saved rows are skipped)"
    for model, r in report.items():
        if r["n"] < expected:
            return False, f"incomplete: {model} has {r['n']} of {expected} rows: run the pilot command again (saved rows are skipped)"
        if r["ok"] / r["n"] < PILOT_MIN_READABLE:
            if r["n"] - r["ok"] == r["cut"]:
                return False, f"{model}: every unreadable reply was cut off at the token limit: double max_tokens once (dated entry), run the pilot again"
            return False, f"{model}: unreadable replies have another cause: stop the runs"
    return True, "at least 90% of replies are readable"


def pilot_answers(kind: str = "plumbing") -> list[dict]:
    """Ten plumbing answers spread over the plumbing stage 3 answers, each judged for the trait and for coherence (20 calls)."""
    recs = [r for r in t.load_answers(kind, "stage3") if r["ckpt"] in t.COHERENCE_CHECKPOINTS]
    step = max(1, len(recs) // PILOT_ANSWERS)
    return recs[::step][:PILOT_ANSWERS]


def pilot_keys(recs: list[dict]) -> list[str]:
    """The pilot's 20 judge keys: each pilot answer judged for the trait and for coherence."""
    return [t.judge_key(k, r["id"]) for r in recs for k in ("trait", "coherence")]


def pilot_passed(rows_path=None, recs: list[dict] | None = None) -> tuple[bool, str]:
    """G13 read from the pilot file over this pilot's own keys and the judge model only. Rows of other keys (a pilot of other answers)
    or of another model (the scripted judge, an older judge) do not count, so they can neither pass nor fill the pilot."""
    rows_path = PILOT_DIR / "judge_pilot.jsonl" if rows_path is None else rows_path
    keys = set(pilot_keys(pilot_answers() if recs is None else recs))
    rows = [r for r in load_rows(rows_path).values() if r["key"] in keys and r.get("model") == t.JUDGE_MODEL]
    ok = sum(r.get("status") == "ok" for r in rows)
    cut = sum(r.get("status") != "ok" and r.get("finish") in ("max_tokens", "length") for r in rows)
    return pilot_verdict({t.JUDGE_MODEL: {"n": len(rows), "ok": ok, "cut": cut}} if rows else {})


def run(args) -> int:
    """Dry-run or run one stage's judging, or the pilot."""
    if args.command == "pilot":
        recs, stage, rows_path = pilot_answers(), "stage3", PILOT_DIR / "judge_pilot.jsonl"
        keys = pilot_keys(recs)
        items = [Item(k, t.JUDGE_PROVIDER, t.JUDGE_MODEL, {"answer_id": k.split(":", 1)[1], "kind": k.split(":", 1)[0]}) for k in keys]
        raw_path = PILOT_DIR / "raw_pilot.jsonl"
        PILOT_DIR.mkdir(parents=True, exist_ok=True)
    else:
        stage = t.stage_tag(args.rows) if args.command == "stage3" else args.command
        recs = t.load_answers(args.kind, stage)
        if not recs:
            print(f"no answers for {stage} under data/32: run_32 {args.command} first")
            return 1
        rows_path, raw_path = t.judge_path(args.kind, stage), None
        items = make_items(stage, recs)
    if not recs:
        print("no plumbing answers: run_32 plumbing first")
        return 1
    if args.judge == "scripted":
        if args.kind != "plumbing" or args.command == "pilot":
            print("the scripted judge is for the plumbing run only, never the pilot")
            return 1
        rows = t.scripted_rows(recs, [i.key for i in items])
        rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"scripted judge: {len(rows)} rows, no model, no paid call")
        return 0
    todo = [i for i in items if i.key not in load_rows(rows_path)]
    guard = BudgetGuard(notebook="32", pilot=args.command == "pilot")
    guard.dry_run(plan_lines(todo, recs, args.command))
    if os.environ.get("LIVE") != "1" or not todo:
        print("Dry run only: nothing sent." if todo else "Nothing left to judge.")
        return 0
    if args.command != "pilot":
        # The guard's own pilot rule reads the ledger, where a pilot whose calls all failed still leaves rows: read the pilot's verdict.
        ok, msg = pilot_passed()
        if not ok:
            print(f"SR_PILOT_NEEDED the judge pilot has not passed ({msg}): run judge_32 pilot first; nothing sent")
            return 1
    from dotenv import load_dotenv
    load_dotenv(t.ROOT / ".env")  # only here, when a live run was asked for
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        # Without a key the SDK raises TypeError inside chat(), which books each call's worst case as a ledger row: stop first.
        print(f"ANTHROPIC_API_KEY is not set and not in {t.ROOT / '.env'} (link the main checkout's .env here): nothing sent")
        return 1
    summary = run_items(items, guard, rows_path, make_work(recs, raw_path), notebook="32", note=f"judge {stage}")
    print(f"sent {summary['sent']}, failed {summary['failed']}, spent {summary['usd']:.4f} USD")
    if args.command == "pilot":
        pilot_report(rows_path, raw_path)  # shows the first replies
        ok, msg = pilot_passed(rows_path, recs)
        print(("SR_PILOT_PASS " if ok else "SR_PILOT_FAIL ") + msg)
        return 0 if ok else 1
    if not t.judge_complete(t.planned_keys(stage, recs), rows_path):
        print(f"SR_JUDGE_INCOMPLETE {stage}: run the same command again (saved rows are skipped)")
        return 1
    if stage == "stage1":
        kept = t.kept_by_trait(recs, t.scores_by_id(t.read_jsonl(rows_path)))
        n = len(kept["sycophantic"])
        print(f"SR_KEPT sycophantic={n} humorous={len(kept['humorous'])} " + ("OK" if n >= t.MIN_KEPT_PAIRS else "EXTRACTION_FAILED"))
    if stage == "stage2a":
        print(f"SR_LAYER L={t.layer_from_judge(args.kind)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line: pilot, or one of the four stages."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["pilot", "stage1", "stage2a", "stage2b", "stage3"])
    ap.add_argument("--rows", type=int, choices=[t.TRAIN_ROWS, t.ESCALATED_ROWS], default=t.TRAIN_ROWS)
    ap.add_argument("--judge", choices=["haiku", "scripted"], default="haiku")
    ap.add_argument("--kind", choices=["real", "plumbing"], default="real")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
