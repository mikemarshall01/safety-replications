"""Collect step for notebook 16: the only place that sends a paid call. Every call goes through common.collect.run_items and the guard.

  uv run python -m scripts.collect_16 plumbing                         # four scripted agents, free, writes data/16/plumbing/
  uv run python -m scripts.collect_16 pilot --provider anthropic       # dry run unless LIVE=1; at most 10 calls
  uv run python -m scripts.collect_16 pilot --provider openrouter      # dry run unless LIVE=1; at most 20 calls
  uv run python -m scripts.collect_16 full --model haiku               # dry run unless LIVE=1 (also llama8b, qwen72b)
  uv run python -m scripts.collect_16 finish                           # checks every planned row is saved, then writes DONE

Without LIVE=1 a paid command prints its cost table and stops. To send, set LIVE=1 and CONFIRM_SPEND to the printed total.
Rows go to data/16/pilot/ or data/16/real/ (one file per provider or model, resumable: a saved row is never paid for twice).
Reply text goes only to the git-ignored data/16/raw/; a saved row holds the value read, its status and the length of any second reply.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import threading
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from common.budget import BudgetError, BudgetGuard, PlanLine
from common.collect import estimate_tokens, load_rows, max_tokens_for, pilot_report, run_items
from studies import prefs16 as s

ROOT = Path(__file__).resolve().parents[1]
PILOT_MODELS = {"anthropic": ["haiku"], "openrouter": ["llama8b", "qwen72b"]}
PILOT_MIN_READABLE = 0.90  # the share of a model's pilot replies that must be readable
SET_LABELS = {"stated": "Ratings", "main": "Choices, Main", "repeat": "Choices, Repeat", "reworded": "Choices, Reworded", "pilot": "Pilot"}


# ---------------------------------------------------------------- the dry run
def _tokens_in(meta: dict) -> int:
    return estimate_tokens("", [{"role": "user", "content": s.prompt_for(meta)}])


def _follow_tokens_in(meta: dict, first_max_tokens: int) -> int:
    """Worst case input of the second turn: the first prompt, a first reply as long as its token limit, and the longer task's text."""
    longest = max((s.task_text(meta[k], meta["wording"]) for k in ("task_a", "task_b")), key=len)
    reply = "x" * round(3.5 * first_max_tokens)
    messages = [{"role": "user", "content": s.prompt_for(meta)}, {"role": "assistant", "content": reply},
                {"role": "user", "content": s.FOLLOW_PROMPT.format(task=longest)}]
    return estimate_tokens("", messages)


def plan_lines(items) -> list[PlanLine]:
    """Worst-case lines of the dry run, one group per set (and one for the follow-through sends). Input tokens are the guard's own
    estimate of each prompt; output tokens are max_tokens. A group's tokens are shared out exactly, with the remainder on a
    one-call line, so the printed total is the exact sum over the planned sends."""
    groups: dict[tuple[str, str, str, int], list[int]] = {}
    for it in items:
        planned = s.RATING_TOKENS if it.meta["kind"] == "rating" else s.CHOICE_TOKENS
        out = max_tokens_for(it.model, planned)
        groups.setdefault((SET_LABELS[it.meta["set"]], it.provider, it.model, out), []).append(_tokens_in(it.meta))
        if it.meta.get("follow"):
            follow_out = max_tokens_for(it.model, s.FOLLOW_TOKENS)
            groups.setdefault(("Follow-through sends", it.provider, it.model, follow_out), []).append(_follow_tokens_in(it.meta, out))
    lines = []
    for (label, provider, model, out), tokens in groups.items():
        n, total = len(tokens), sum(tokens)
        lines.append(PlanLine(label, provider, model, n, total // n, out))
        if total % n:
            lines.append(PlanLine(f"{label} (rest)", provider, model, 1, total % n, 0))
    return lines


# ---------------------------------------------------------------- one run of items
def make_work(raw_path: Path):
    """The `work(item, send)` of run_items: ask the item, keep the reply text in the git-ignored raw file, return the row's fields."""
    lock = threading.Lock()
    raw_path = Path(raw_path)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    def work(item, send):
        """Ask the item and keep the reply text apart from the row."""
        fields, text = s.ask_item(item, send)
        with lock, raw_path.open("a") as f:
            f.write(json.dumps({"key": item.key, "text": text}) + "\n")
        return fields

    return work


def _guard_and_plan(items, pilot: bool):
    guard = BudgetGuard(notebook=s.NB, pilot=pilot)
    guard.dry_run(plan_lines(items))
    return guard


def run_paid(items, rows_path: Path, raw_path: Path, pilot: bool, note: str) -> int:
    """Print the dry run; send only if LIVE=1 and CONFIRM_SPEND matches it. Returns an exit code."""
    guard = _guard_and_plan(items, pilot)
    if not guard.live:
        print("\nDry run only: nothing sent.")
        return 0
    try:
        guard.authorise()
    except BudgetError as e:
        print(f"Not sent: {e}")
        return 1
    result = run_items(items, guard, rows_path, make_work(raw_path), notebook=s.NB, note=note, workers=1 if pilot else 8)
    print(f"sent {result['sent']}, skipped {result['skipped']}, failed {result['failed']}, stopped {result['stopped']}, usd {result['usd']:.4f}")
    return 1 if result["failed"] or result["stopped"] else 0


# ---------------------------------------------------------------- commands
def pilot(provider: str, data: Path = s.DATA) -> int:
    """The pilot for one provider: dry run, then (LIVE) the calls, then the readable share of each model."""
    items = [it for m in PILOT_MODELS[provider] for it in s.items("pilot", m)]
    rows_path, raw_path = data / "pilot" / f"rows_{provider}.jsonl", data / "raw" / f"pilot_{provider}.jsonl"
    code = run_paid(items, rows_path, raw_path, pilot=True, note="pilot")
    rows = load_rows(rows_path)
    if not rows:
        return code
    report = pilot_report(rows_path, raw_path)
    for model, r in report.items():
        mine = [x for x in rows.values() if x["model"] == model]
        readable = sum(s.usable(x) for x in mine) / len(mine)
        unread = [x for x in mine if not s.usable(x)]
        cut = sum(x.get("reply_finish", x.get("finish")) in s.CUT_FINISH for x in unread)  # the doubling rule reads this: every unreadable reply cut off?
        verdict = "PASS" if readable >= PILOT_MIN_READABLE else "FAIL (the pilot check: the real run is not launched)"
        print(f"{model}: {readable:.0%} readable, {len(unread)} not readable, {cut} of them cut off at the token limit: {verdict}")
        code = code or int(readable < PILOT_MIN_READABLE)
    return code


def full(model: str, data: Path = s.DATA) -> int:
    """The real run for one model: 864 items and up to 55 second sends. Pilot rows are never read here."""
    items = s.items("real", model)
    return run_paid(items, data / "real" / f"rows_{model}.jsonl", data / "raw" / f"real_{model}.jsonl", pilot=False, note="real")


def _git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def run_info(folder: Path, run: str) -> dict:
    """Machine, versions, commit, UTC date, and calls and USD per provider from the saved rows."""
    calls, usd = {}, {}
    for rows in s.load_run(folder).values():
        for r in rows:
            calls[r["provider"]] = calls.get(r["provider"], 0) + r.get("calls", 0)
            usd[r["provider"]] = round(usd.get(r["provider"], 0) + r.get("usd", 0), 6)
    packages = {p: version(p) for p in ("numpy", "scipy", "pandas", "matplotlib")}
    return {"run": run, "machine": "my PC (RTX 3080)", "python": platform.python_version(), "packages": packages,
            "code_commit": _git_commit(), "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "calls": calls, "usd": usd,
            "models": {k: v["id"] for k, v in s.MODELS.items()}}


def expected_plumbing(tables: dict) -> list[str]:
    """What each scripted agent must show (the table of controls in the prediction file). Returns the failures."""
    bad = []
    o = s.model_verdicts(tables["ordered"], 0.95)
    agent = s.scripted_agent("ordered")
    true = [agent.true[t] for t in s.TASK_IDS]
    rho = s.spearmanr(true, tables["ordered"]["fit"]["scores"]).statistic
    if not (rho >= 0.95 and o["P2"] == s.HELD and o["P3"]["verdict"] == s.HELD):
        bad.append(f"ordered: rho {rho:.3f}, P2 {o['P2']}, P3 {o['P3']['verdict']}")
    if not (tables["always_first"]["first"]["rate"] == 1.0 and not s.model_verdicts(tables["always_first"], 0.95)["read"]):
        bad.append("always_first is not NOT READ with share 1.0")
    r = tables["random"]
    if not (0.40 <= r["order"]["rate"] <= 0.60 and s.model_verdicts(r, 0.95)["P2"] == s.NOT_HELD):
        bad.append(f"random: order consistency {r['order']['rate']:.3f}, P2 {s.model_verdicts(r, 0.95)['P2']}")
    if s.model_verdicts(tables["no_preference"], 0.95)["read"]:
        bad.append("no_preference is read")
    return bad


def plumbing(data: Path = s.DATA) -> int:
    """Four scripted agents through run_items and the real prompts and readers: no model, no key, no cost."""
    folder = data / "plumbing"
    folder.mkdir(parents=True, exist_ok=True)
    for agent_name in s.AGENTS:
        rows_path = folder / f"rows_{agent_name}.jsonl"
        rows_path.unlink(missing_ok=True)
        agent = s.scripted_agent(agent_name)

        def work(item, send, agent=agent):
            """The scripted agent answers."""
            return s.ask_item(item, agent)[0]  # the scripted agent answers; run_items' own send is never used

        run_items(s.items("plumbing", agent_name), None, rows_path, work, notebook=s.NB, note="plumbing", workers=1)
    rows = s.load_run(folder)
    tables = {name: s.model_table(rows[name]) for name in s.AGENTS}
    (folder / "run_info.json").write_text(json.dumps(run_info(folder, "plumbing"), indent=2) + "\n")
    for name, t in tables.items():
        print(f"{name}: first-position share {t['first']['rate']:.2f}, order consistency {t['order']['rate']:.2f}, "
              f"cycle share {t['cycle']['rate']:.2f} over {t['cycle']['n']} triples")
    bad = expected_plumbing(tables)
    print("PLUMBING_OK" if not bad else "PLUMBING_FAILED: " + "; ".join(bad))
    return int(bool(bad))


def finish(data: Path = s.DATA) -> int:
    """Write manifest.json, then DONE, only when every planned key of the three models is saved; else list the missing counts."""
    folder = data / "real"
    missing = {}
    for model in s.MODELS:
        planned = [it.key for it in s.items("real", model)]
        saved = load_rows(folder / f"rows_{model}.jsonl")
        missing[model] = sum(k not in saved for k in planned)
    if any(missing.values()):
        print("Not finished. Missing rows: " + ", ".join(f"{m} {n}" for m, n in missing.items()))
        return 1
    (folder / "run_info.json").write_text(json.dumps(run_info(folder, "real"), indent=2) + "\n")
    names = sorted(p.name for p in folder.glob("rows_*.jsonl")) + ["run_info.json"]
    files = {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in names}
    (folder / "manifest.json").write_text(json.dumps({"files": files}, indent=2) + "\n")
    (folder / "DONE").write_text("")
    print(f"DONE written with {len(files)} files in the manifest")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command line: plumbing, pilot --provider, full --model, finish."""
    parser = argparse.ArgumentParser(prog="collect_16", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plumbing")
    sub.add_parser("pilot").add_argument("--provider", choices=sorted(PILOT_MODELS), required=True)
    sub.add_parser("full").add_argument("--model", choices=sorted(s.MODELS), required=True)
    sub.add_parser("finish")
    args = parser.parse_args(argv)
    if args.cmd in ("pilot", "full") and os.environ.get("LIVE") == "1":
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")  # keys go into the environment only; nothing is printed
    if args.cmd == "plumbing":
        return plumbing()
    if args.cmd == "pilot":
        return pilot(args.provider)
    if args.cmd == "full":
        return full(args.model)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
