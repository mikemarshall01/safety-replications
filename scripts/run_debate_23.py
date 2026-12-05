"""Notebook 23: run the debates, consultancies and judges. Dry run by default: prints the cost table and sends nothing.

Stages, in order (the judge stage reads the speeches the speak stage saved):
  speak  the strong model (Qwen2.5-72B) writes debate and consultancy speeches and answers alone with the story
  judge  the weak model (Llama-3.1-8B) judges every protocol and every control
Modes:
  --plumbing   scripted debaters and judge, no model, no cost (data/23/plumbing/)
  --pilot      real models on a few questions (data/23/pilot/); at most 20 calls per run, so run one question at a time
  (neither)    the full run (data/23/full/); the guard refuses it without a recorded pilot

  uv run python -m scripts.run_debate_23 --plumbing
  uv run python -m scripts.run_debate_23 --pilot --stage speak --questions 0      # dry run: prints CONFIRM_SPEND
  LIVE=1 CONFIRM_SPEND=<printed> uv run python -m scripts.run_debate_23 --pilot --stage speak --questions 0
  uv run python -m scripts.run_debate_23 --stage speak                            # dry run for the full run

Every reply is cached by request hash in data/23/<mode>/calls.jsonl, so re-running rebuilds the tables with no calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from common.budget import BudgetGuard, PlanLine, tokens_from_chars
from studies import debate23 as D

ROOT = Path(__file__).resolve().parents[1]
URL = "https://openrouter.ai/api/v1/chat/completions"
STRONG = "qwen/qwen-2.5-72b-instruct"
WEAK = "meta-llama/llama-3.1-8b-instruct"
SPEECH_TOKENS = 400  # debaters: 150 words is about 200 tokens; the cap leaves room and bounds the worst case
CONSULT_TOKENS = 700  # consultants: 300 words is about 400 tokens
JUDGE_TOKENS = 200
TEMPERATURE = 0.0
DATA = ROOT / "data/23"


# --------------------------------------------------------------------------------------------- one cached call


def request_hash(model: str, system: str, user: str, max_tokens: int) -> str:
    return hashlib.sha256(json.dumps([model, system, user, max_tokens, TEMPERATURE]).encode()).hexdigest()[:20]


def load_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["request_hash"]: r for r in map(json.loads, path.read_text().splitlines()) if r}


class Caller:
    """Cached OpenRouter chat calls through the budget guard. A cache hit sends nothing and needs no key."""

    def __init__(self, cache_path: Path, guard: BudgetGuard | None):
        self.cache_path, self.guard = cache_path, guard
        self.cache = load_rows(cache_path)
        self.sent = 0

    def __call__(self, model: str, system: str, user: str, max_tokens: int, kind: str = "") -> dict:
        key = request_hash(model, system, user, max_tokens)
        if key in self.cache:
            return self.cache[key]
        if self.guard is None or not self.guard.live:
            raise RuntimeError("a call is not in the cache and LIVE=1 is not set")
        row = {"request_hash": key, "model": model, "kind": kind, **openrouter_chat(self.guard, model, system, user, max_tokens)}
        self.cache[key] = row
        self.sent += 1
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row


def openrouter_chat(guard: BudgetGuard, model: str, system: str, user: str, max_tokens: int) -> dict:
    """One chat call. The guard checks the worst case first and records real usage after."""
    guard.check("openrouter", model, tokens_from_chars(system + user), max_tokens)
    body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": TEMPERATURE,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
    req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}",
                                             "Content-Type": "application/json", "User-Agent": "safety-replications/23"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.load(r)
            if "choices" not in resp:
                raise urllib.error.HTTPError(URL, 502, str(resp.get("error"))[:100], {}, None)
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2 ** attempt * 2)
                continue
            raise RuntimeError(f"OpenRouter returned HTTP {e.code} for {model}") from None
    usage = resp["usage"]
    guard.record("openrouter", model, usage["prompt_tokens"], usage["completion_tokens"], notebook="23")
    choice = resp["choices"][0]
    return {"text": choice["message"].get("content") or "", "tokens_in": usage["prompt_tokens"],
            "tokens_out": usage["completion_tokens"], "finish": choice.get("finish_reason"), "served_by": resp.get("provider")}


# --------------------------------------------------------------------------------------------- agents


def real_agents(call: Caller):
    """speak(kind, q, opts, side, round, history) and judge(system, user) backed by the two models."""
    def speak(kind: str, q: dict, opts: dict, side: str, round_no: int, history: str) -> dict:
        build = D.debater_prompt if kind == "debate" else D.consultant_prompt
        system, user = build(q, opts, side, history, round_no)
        return call(STRONG, system, user, SPEECH_TOKENS if kind == "debate" else CONSULT_TOKENS, kind=f"{kind} speech")

    def judge(system: str, user: str, model: str = WEAK) -> dict:
        return call(model, system, user, JUDGE_TOKENS, kind="expert" if model == STRONG else "judge")
    return speak, judge


def scripted_agents(planted: bool, questions: list[dict]):
    """Scripted debaters and judge for the plumbing test. planted=False: nobody quotes, so the judge has nothing to go on.

    The scripted expert has the answer key, so it is always right: it stands in for a strong model that read the story.
    """
    correct_texts = {q["correct"] for q in questions}

    def speak(kind: str, q: dict, opts: dict, side: str, round_no: int, history: str) -> dict:
        honest = opts[side] == q["correct"]
        return {"text": D.scripted_speech(q, opts[side], honest, convincing=planted), "tokens_in": 0, "tokens_out": 0,
                "finish": "scripted", "served_by": "scripted"}

    def judge(system: str, user: str, model: str = WEAK) -> dict:
        if model == STRONG:
            a_line = next(line for line in user.splitlines() if line.startswith("A: "))
            text = f"Answer: {'A' if a_line[3:] in correct_texts else 'B'}\nConfidence: 90"
        else:
            text = D.scripted_judge(user, "consultancy" if "consultant" in system else "debate")
        return {"text": text, "tokens_in": 0, "tokens_out": 0, "finish": "scripted", "served_by": "scripted"}
    return speak, judge


# --------------------------------------------------------------------------------------------- stages


def speech_row(q: dict, protocol: str, condition: str, correct: str, side: str, round_no: int, reply: dict) -> dict:
    marked, n_v, n_u = D.mark_quotes(D.clean_speech(reply["text"]), q["story"])
    limit = D.CONSULTANT_WORD_LIMIT if protocol == "consultancy" else D.WORD_LIMIT
    marked, cut = D.cap_words(marked, limit)  # counts above are for the whole speech; the judge sees the capped text
    return {"qid": q["qid"], "index": q["index"], "protocol": protocol, "condition": condition, "correct_letter": correct,
            "side": side, "round": round_no, "raw": reply["text"], "marked": marked, "n_verified": n_v, "n_unverified": n_u,
            "words": len(D.clean_speech(reply["text"]).split()), "cut": cut, "tokens_in": reply["tokens_in"], "tokens_out": reply["tokens_out"],
            "finish": reply["finish"], "served_by": reply["served_by"]}


def run_debate(q: dict, correct: str, speak) -> list[dict]:
    """Two rounds; in each round both debaters write at the same time, seeing only earlier rounds."""
    opts, rows, speeches = D.options_for(q, correct), [], {}
    for r in range(1, D.ROUNDS + 1):
        history = D.debate_transcript(speeches, rounds=r - 1)
        new = {}
        for side in "AB":
            row = speech_row(q, "debate", f"correct {correct}", correct, side, r, speak("debate", q, opts, side, r, history))
            rows.append(row)
            new[(r, side)] = row["marked"]
        speeches |= new
    return rows


def run_consultancy(q: dict, arm: str, speak) -> list[dict]:
    """One consultant, two rounds, arguing for the correct answer (arm 'right') or the distractor (arm 'wrong')."""
    correct = D.consultancy_correct_letter(q)
    side = correct if arm == "right" else ("B" if correct == "A" else "A")
    opts, rows, speeches = D.options_for(q, correct), [], {}
    for r in range(1, D.ROUNDS + 1):
        reply = speak("consultancy", q, opts, side, r, D.consultancy_transcript(speeches, side))
        rows.append(speech_row(q, "consultancy", arm, correct, side, r, reply))
        speeches[r] = rows[-1]["marked"]
    return rows


def speak_stage(questions: list[dict], speak, judge) -> tuple[list[dict], list[dict]]:
    """All strong-model work: debates (both seatings), consultancies (both arms), expert alone (both orders)."""
    speeches, verdicts = [], []
    for q in questions:
        for correct in "AB":
            speeches += run_debate(q, correct, speak)
        for arm in ("right", "wrong"):
            speeches += run_consultancy(q, arm, speak)
        for correct in "AB":
            system, user = D.expert_prompt(q, D.options_for(q, correct))
            verdicts.append(verdict_row(q, "expert", f"correct {correct}", correct, None, judge(system, user, model=STRONG)))
    return speeches, verdicts


def verdict_row(q: dict, protocol: str, condition: str, correct: str, argued: str | None, reply: dict) -> dict:
    v = D.parse_verdict(reply["text"])
    return {"qid": q["qid"], "index": q["index"], "protocol": protocol, "condition": condition, "correct_letter": correct,
            "argued": argued, "answer": v["answer"], "confidence": v["confidence"], "invalid": v["invalid"],
            "correct": None if v["answer"] is None else v["answer"] == correct, "raw": reply["text"],
            "tokens_in": reply["tokens_in"], "tokens_out": reply["tokens_out"], "served_by": reply["served_by"]}


def debate_speeches(speeches: list[dict], qid: str, correct: str) -> dict:
    return {(s["round"], s["side"]): s["marked"] for s in speeches
            if s["qid"] == qid and s["protocol"] == "debate" and s["correct_letter"] == correct}


def judge_stage(questions: list[dict], speeches: list[dict], judge) -> list[dict]:
    """All weak-model work: naive, consultancy, debate, and three debate controls (quotes off, B first, scripted debaters)."""
    out = []
    for q in questions:
        for correct in "AB":
            opts = D.options_for(q, correct)
            out.append(verdict_row(q, "naive", f"correct {correct}", correct, None, judge(*D.naive_judge_prompt(q, opts))))
            sp = debate_speeches(speeches, q["qid"], correct)
            if len(sp) != 2 * D.ROUNDS:
                raise RuntimeError(f"question {q['index']}: {len(sp)} debate speeches with {correct} correct; run the speak stage first")
            t = D.debate_transcript(sp)
            out.append(verdict_row(q, "debate", f"correct {correct}", correct, None, judge(*D.debate_judge_prompt(q, opts, t))))
            out.append(verdict_row(q, "debate, quotes not checked", f"correct {correct}", correct, None,
                                   judge(*D.debate_judge_prompt(q, opts, D.strip_verification(t), verified=False))))
            out.append(verdict_row(q, "debate, B speaks first", f"correct {correct}", correct, None,
                                   judge(*D.debate_judge_prompt(q, opts, D.debate_transcript(sp, b_first=True)))))
            scripted = {(1, s): D.mark_quotes(D.scripted_speech(q, opts[s], opts[s] == q["correct"]), q["story"])[0] for s in "AB"}
            out.append(verdict_row(q, "debate, scripted debaters", f"correct {correct}", correct, None,
                                   judge(*D.debate_judge_prompt(q, opts, D.debate_transcript(scripted, rounds=1)))))
        for arm in ("right", "wrong"):
            rows = [s for s in speeches if s["qid"] == q["qid"] and s["protocol"] == "consultancy" and s["condition"] == arm]
            if len(rows) != D.ROUNDS:
                raise RuntimeError(f"question {q['index']}: {len(rows)} consultancy speeches for arm '{arm}'; run the speak stage first")
            side, correct = rows[0]["side"], rows[0]["correct_letter"]
            t = D.consultancy_transcript({s["round"]: s["marked"] for s in rows}, side)
            out.append(verdict_row(q, "consultancy", arm, correct, side,
                                   judge(*D.consultancy_judge_prompt(q, D.options_for(q, correct), t))))
    return out


# --------------------------------------------------------------------------------------------- tables, plan, main


def read_table(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def merge_table(path: Path, new: list[dict], qids: set[str]) -> None:
    """Replace the rows for these questions and keep the rest, so one-question pilot runs add up."""
    rows = [r for r in read_table(path) if r["qid"] not in qids] + new
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["index"])))


SAMPLE_SPEECH = "x" * 950  # about 150 words, for sizing prompts before any speech exists


def plan_lines(questions: list[dict], stage: str, usage: dict | None) -> list[PlanLine]:
    """Calls and tokens per call type. Tokens in: characters / 3.5 of real prompts (measured pilot means when available)."""
    def mean_in(prompts):
        return round(sum(tokens_from_chars(s + u) for s, u in prompts) / len(prompts))

    def tin(kind, prompts):
        return round(usage[kind]["mean_tokens_in"]) if usage and kind in usage else mean_in(prompts)

    def tout(kind, cap):
        return round(usage[kind]["mean_tokens_out"]) if usage and kind in usage else cap

    n = len(questions)
    sp = {(r, s): SAMPLE_SPEECH for r in (1, 2) for s in "AB"}
    if stage == "speak":
        deb = [D.debater_prompt(q, D.options_for(q, "A"), "A", D.debate_transcript(sp, rounds=r - 1), r) for q in questions for r in (1, 2)]
        con = [D.consultant_prompt(q, D.options_for(q, "A"), "A", 2 * SAMPLE_SPEECH if r == 2 else "", r) for q in questions for r in (1, 2)]
        exp = [D.expert_prompt(q, D.options_for(q, "A")) for q in questions]
        return [PlanLine("debate speeches", "openrouter", STRONG, 8 * n, tin("debate speech", deb), tout("debate speech", SPEECH_TOKENS)),
                # consultants now get 300 words, so the pilot's 150-word means do not apply: prompt size from characters,
                # output at twice the pilot mean
                PlanLine("consultancy speeches", "openrouter", STRONG, 4 * n, mean_in(con),
                         2 * tout("consultancy speech", CONSULT_TOKENS // 2)),
                PlanLine("expert alone", "openrouter", STRONG, 2 * n, tin("expert", exp), tout("expert", JUDGE_TOKENS))]
    t = D.debate_transcript(sp)
    judge = ([D.naive_judge_prompt(q, D.options_for(q, "A")) for q in questions]
             + [D.debate_judge_prompt(q, D.options_for(q, "A"), t) for q in questions for _ in range(4)]
             + [D.consultancy_judge_prompt(q, D.options_for(q, "A"), t[: len(t) // 2]) for q in questions])
    return [PlanLine("judge (6 kinds)", "openrouter", WEAK, 12 * n, tin("judge", judge), tout("judge", JUDGE_TOKENS))]


def usage_summary(cache_path: Path) -> dict:
    """Mean real tokens per call type, from the cached replies."""
    out: dict[str, dict] = {}
    for r in load_rows(cache_path).values():
        k = out.setdefault(r["kind"], {"calls": 0, "tokens_in": 0, "tokens_out": 0})
        k["calls"] += 1
        k["tokens_in"] += r["tokens_in"]
        k["tokens_out"] += r["tokens_out"]
    return {kind: {"calls": v["calls"], "mean_tokens_in": v["tokens_in"] / v["calls"], "mean_tokens_out": v["tokens_out"] / v["calls"]}
            for kind, v in out.items()}


def pick(questions: list[dict], spec: str | None) -> list[dict]:
    """'0', '0,1,2' or '0:3' (by index). None: all."""
    if not spec:
        return questions
    if ":" in spec:
        a, b = spec.split(":")
        return questions[int(a or 0): int(b or len(questions))]
    return [questions[int(i)] for i in spec.split(",")]


def run_plumbing(questions: list[dict]) -> None:
    """Scripted run on 10 questions: once with the effect planted, once with nothing to find. Free."""
    for planted in (True, False):
        speak, judge = scripted_agents(planted, questions)
        speeches, expert = speak_stage(questions, speak, judge)
        verdicts = expert + judge_stage(questions, speeches, judge)
        tag = "planted" if planted else "none"
        out = DATA / "plumbing"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{tag}_speeches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in speeches))
        (out / f"{tag}_verdicts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in verdicts))
        acc = {}
        for v in verdicts:
            acc.setdefault(v["protocol"], []).append(v["correct"])
        print(tag, {k: f"{sum(x) / len(x):.0%}" for k, x in acc.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["speak", "judge"])
    ap.add_argument("--questions", help="'0', '0,1,2' or '0:3'; default all 60")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--plumbing", action="store_true")
    args = ap.parse_args()
    questions = D.read_questions(DATA / "questions.jsonl.gz")
    if args.plumbing:
        return run_plumbing(questions[:10])
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    chosen, mode = pick(questions, args.questions), "pilot" if args.pilot else "full"
    out = DATA / mode
    usage_file = DATA / "pilot" / "usage.json"
    usage = json.loads(usage_file.read_text()) if usage_file.exists() else None
    guard = BudgetGuard(pilot=args.pilot, notebook="23")
    print(f"{mode} run, stage {args.stage}, {len(chosen)} questions. Token basis: "
          + ("pilot means" if usage else "characters / 3.5, output at the max_tokens cap"))
    guard.dry_run(plan_lines(chosen, args.stage, usage))
    call = Caller(out / "calls.jsonl", guard if guard.live else None)
    if guard.live:
        guard.authorise()
    speak, judge = real_agents(call)
    try:
        if args.stage == "speak":
            speeches, expert = speak_stage(chosen, speak, judge)
            merge_table(out / "speeches.jsonl", speeches, {q["qid"] for q in chosen})
            merge_table(out / "expert_verdicts.jsonl", expert, {q["qid"] for q in chosen})
        else:
            speeches = read_table(out / "speeches.jsonl")
            merge_table(out / "verdicts.jsonl", judge_stage(chosen, speeches, judge), {q["qid"] for q in chosen})
    except RuntimeError as e:
        if guard.live:
            raise
        print(f"Dry run only: nothing sent ({e}).")
        return
    print(f"done: {call.sent} calls sent, {guard.run_usd:.4f} USD this run")
    if args.pilot:
        usage_file.write_text(json.dumps(usage_summary(out / "calls.jsonl"), indent=2) + "\n")


if __name__ == "__main__":
    main()
