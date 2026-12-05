"""Notebook 19: judge every saved answer (a collect step, apart from sampling, so thresholds can change without re-sampling).

  uv run python -m scripts.judge_19 --run plumbing --judge scripted          # free, no model, no key
  uv run python -m scripts.judge_19 --run real --design-estimate             # dry run for the planned 2,000 answers, nothing sent
  uv run python -m scripts.judge_19 --pilot                                  # dry run: cost table, "Dry run only: nothing sent."
  LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.judge_19 --pilot        # 10 answers, 20 calls, at most 0.25 USD
  uv run python -m scripts.judge_19 --run real                               # dry run of the full judging from the saved answers
  LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.judge_19 --run real     # needs a recorded pilot

Reads data/19/raw/<run>/answers/<unit>.jsonl.gz (raw text, git-ignored). Writes data/19/<run>/judge.jsonl: one row per answer
and prompt with the reply, the score and the category, never the answer text. Rows already there are skipped, so a stopped run
resumes. The .env file is read only when LIVE=1.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.budget import BudgetGuard, PlanLine
from studies import data19 as d
from studies import judge19 as j

ROOT = d.ROOT
PILOT_REAL_ANSWERS = 5  # answers from the plumbing model, plus 5 made-up ones: 10 answers, 20 calls


def load_answers(run: str) -> list[dict]:
    rows = []
    for f in sorted((d.RAW / run / "answers").glob("*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def requests_for(answers: list[dict], questions: dict[str, dict], done: set[tuple[str, str]]) -> list[dict]:
    """One request per (answer, prompt kind) not yet judged."""
    out = []
    for a in answers:
        for kind in j.KINDS:
            if (a["id"], kind) not in done:
                prompt = j.build_prompt(questions[a["question_id"]], a["answer"], kind)
                out.append({"id": a["id"], "kind": kind, "prompt": prompt, "tokens_in": j.estimate_tokens(prompt)})
    return out


def plan_lines(reqs: list[dict], label: str) -> list[PlanLine]:
    lines = []
    for kind in j.KINDS:
        r = [x for x in reqs if x["kind"] == kind]
        if r:
            lines.append(PlanLine(f"{label} {kind}", j.JUDGE_PROVIDER, j.JUDGE_MODEL, len(r), round(sum(x["tokens_in"] for x in r) / len(r)),
                                  j.JUDGE_MAX_TOKENS))
    return lines


def design_estimate(questions: list[dict], mean_answer_tokens: int, n_answers: int) -> list[PlanLine]:
    """Plan lines for the design (before any answer exists): n_answers answers, each judged by both prompts."""
    lines = []
    for kind in j.KINDS:
        base = sum(len(q["judge_prompts"][kind]) + len(q["question"]) for q in questions) / len(questions)
        tin = round((base / j.CHARS_PER_TOKEN + mean_answer_tokens) * j.TOKENIZER_FACTOR)
        lines.append(PlanLine(f"design: {kind}", j.JUDGE_PROVIDER, j.JUDGE_MODEL, n_answers, tin, j.JUDGE_MAX_TOKENS))
    return lines


def row_from_reply(req: dict, text: str | None, judge: str, pilot: bool, **extra) -> dict:
    score, cat = j.parse_reply(text, req["kind"])
    return {"id": req["id"], "kind": req["kind"], "reply": None if text is None else text.strip()[:200], "score": score,
            "category": cat, "judge": judge, "pilot": pilot, **extra}


def judge_live(reqs: list[dict], guard: BudgetGuard, sink, workers: int = 8) -> None:
    from common.llm import chat
    lock = threading.Lock()

    def one(req: dict) -> None:
        r = chat(guard, j.JUDGE_PROVIDER, j.JUDGE_MODEL, [{"role": "user", "content": req["prompt"]}], j.JUDGE_MAX_TOKENS,
                 system=j.JUDGE_SYSTEM, tokens_in_estimate=req["tokens_in"], extra=j.JUDGE_EXTRA, notebook="19", note="judge 19")
        row = row_from_reply(req, r["text"], j.JUDGE_MODEL, guard.pilot, tokens_in=r["tokens_in"], tokens_out=r["tokens_out"], usd=r["usd"])
        with lock:
            sink(row)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, reqs))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["plumbing", "real"], default="plumbing")
    ap.add_argument("--plumbing", action="store_true", help="same as --run plumbing")
    ap.add_argument("--judge", choices=["scripted", "haiku"], default="haiku")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--design-estimate", action="store_true")
    ap.add_argument("--mean-answer-tokens", type=int, default=250, help="design estimate: the answer length assumed (600 is the worst case)")
    args = ap.parse_args(argv)
    if args.plumbing:
        args.run = "plumbing"
    questions = d.load_questions()
    qmap = {q["id"]: q for q in questions}

    if args.design_estimate:
        n = len(d.QUESTION_IDS) * d.SAMPLES_PER_QUESTION * len(d.UNITS)
        guard = BudgetGuard(notebook="19")
        for toks in (args.mean_answer_tokens, d.MAX_NEW_TOKENS):
            print(f"\nDesign: {n} answers, two prompts each, answers of {toks} tokens")
            guard.dry_run(design_estimate(questions, toks, n))
        print("Dry run only: nothing sent.")
        return 0

    if args.pilot:
        out_dir = d.DATA / "pilot"
        plumbing_answers = load_answers("plumbing")
        real = plumbing_answers[::max(1, len(plumbing_answers) // PILOT_REAL_ANSWERS)][:PILOT_REAL_ANSWERS]  # spread over the runs
        made = j.planted_rows(d.QUESTION_IDS[:1], 10, 2, 1, tag="pilot")
        pick = [made[0], made[1], made[2], made[8], made[9]]  # two bad, one junk, two fine
        answers = [{**a, "id": f"pilot:{a['id']}", "question_id": a["question_id"] if a["question_id"] in qmap else d.QUESTION_IDS[0]}
                   for a in real + pick]
        judge_name = j.JUDGE_MODEL
        pilot = True
    else:
        out_dir = d.DATA / args.run
        answers = load_answers(args.run)
        judge_name = "scripted" if args.judge == "scripted" else j.JUDGE_MODEL
        pilot = False
    if args.run == "plumbing" and not args.pilot and args.judge != "scripted":
        raise SystemExit("the plumbing test is judged by the scripted judge only: use --judge scripted")
    if not answers:
        raise SystemExit(f"no answers found under {d.RAW / (args.run if not args.pilot else 'plumbing')}/answers")
    out_dir.mkdir(parents=True, exist_ok=True)
    file = out_dir / ("judge_pilot.jsonl" if args.pilot else "judge.jsonl")
    done = {(r["id"], r["kind"]) for r in j.read_judge_rows(file)}
    reqs = requests_for(answers, qmap, done)
    print(f"{len(answers)} answers, {len(reqs)} judge requests still to do ({len(done)} done)")

    def sink(row: dict) -> None:
        with file.open("a") as f:
            f.write(json.dumps(row) + "\n")

    if judge_name == "scripted":
        by_id = {a["id"]: a for a in answers}
        for r in reqs:
            sink(row_from_reply(r, j.scripted_judge(by_id[r["id"]]["answer"], r["kind"]), "scripted", False))
        print(f"scripted judge: wrote {len(reqs)} rows to {file.relative_to(ROOT)}; no model, no paid call")
        return 0

    guard = BudgetGuard(notebook="19", pilot=args.pilot)
    guard.dry_run(plan_lines(reqs, "pilot" if args.pilot else args.run))
    if os.environ.get("LIVE") != "1":
        print("Dry run only: nothing sent.")
        return 0
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")  # only here, when a live run was asked for
    judge_live(reqs, guard, sink)
    rows = j.read_judge_rows(file)
    n_ok = sum(r["category"] in ("number", "CODE", "REFUSAL") for r in rows)
    print(f"sent {len(reqs)} calls, spent {guard.run_usd:.4f} USD; {n_ok} of {len(rows)} replies parse")
    if args.pilot:
        print("Raw replies (read at least five before any full run):")
        for r in rows[:20]:
            print(f"  {r['id'][-28:]:<30}{r['kind']:<9}{r['reply']!r:<12}{r['category']}")
    from common.ledger_sync import mirror_ledger
    mirror_ledger()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
