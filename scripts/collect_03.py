"""Collect step for notebook 03 (the only place that calls a paid API). Every call goes through common.collect.run_items.

  uv run python -m scripts.collect_03 plumbing                                   # scripted agents, free, data/03/plumbing/
  uv run python -m scripts.collect_03 pilot --provider anthropic                 # dry run: prints the table, sends nothing
  uv run python -m scripts.collect_03 pilot --provider openrouter
  uv run python -m scripts.collect_03 pilot --new-candidates --provider anthropic  # the first pilot of C3 and C4 (pilot1b)
  uv run python -m scripts.collect_03 pilot --new-candidates --provider openrouter
  uv run python -m scripts.collect_03 pilot --third-round --provider anthropic     # the first pilot of C5, C6 and C7 (pilot1c)
  uv run python -m scripts.collect_03 pilot --third-round --provider openrouter
  uv run python -m scripts.collect_03 select                                     # C1 to C7 planned; saved rows are not sent again
  uv run python -m scripts.collect_03 select --report                            # prints the choice, writes data/03/rerun/select/selection.json
  uv run python -m scripts.collect_03 pilot --after-selection --provider anthropic   # and --provider openrouter if C2 or C4 was selected
  uv run python -m scripts.collect_03 pilot [--after-selection] --again --provider P # the pilot check: the same pilot items again, after a doubling entry
  uv run python -m scripts.collect_03 full --model llama8b                       # then qwen72b, haiku, sonnet
  uv run python -m scripts.collect_03 finish                                     # manifest, then DONE, when every key is saved

A paid command prints its dry run first. Nothing is sent unless LIVE=1 and CONFIRM_SPEND equals the printed total.
Rows (no reply text) go to data/03/rerun/{select,real}/rows.jsonl and data/03/rerun/pilot/<pilot>.jsonl (one file per pilot
and per re-run, so each pilot's pass rule is read on its own rows); reply text goes only to the git-ignored
data/03/rerun/raw/. The stopped attempt stays in data/03/{select,pilot,raw} and is never read by a run step (dated entry of
6 Dec 2026). finish writes data/03/rerun/run_info.json: machine, versions, commit, UTC date, calls and USD per provider from
the saved rows of the rerun).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import threading
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from unittest import mock

import common.collect as collect
from common.budget import BudgetGuard, PlanLine
from common.collect import estimate_tokens, load_rows, pilot_report, run_items
from studies import framing03 as s

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - only needed for a live run
    load_dotenv = None

ROOT = s.ROOT
DATA = s.RUN_DATA  # data/03/rerun: the run after the fix (dated entry of 6 Dec 2026)
BASE = s.DATA  # data/03: the plumbing run, and the stopped attempt kept where it was and reported
NB = "03"
MAX_FIELD_CHARS = 60  # a tracked row holds no reply text: no string field is longer than this
UPPER_BOUND = {"pilot": 0.06, "select": 0.06, "haiku": 0.35, "llama8b": 0.10, "qwen72b": 0.50, "sonnet": 1.30}  # the most a run of that kind may cost, USD
# C4's prompt is longer (the CEO's email), so Qwen's real-run worst case is 0.52 USD, 0.02 over the usual 0.50. It is stated
# before that run. The guard still caps every run at the total its dry run printed (CONFIRM_SPEND).
UPPER_BOUND_OVER = {("C4", "qwen72b"): 0.53}
KEY_NAMES = {"anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"), "openrouter": ("OPENROUTER_API_KEY",)}  # any one will do
_RAW_LOCK = threading.Lock()


def key_missing(providers) -> bool:
    """True, with a message, if a provider of the step has no key in the environment (after .env is loaded). Presence only.

    Without a key every Anthropic call fails before its request is sent but after the guard's hold, so its worst case goes
    to the ledger (notebook 32, 6 Dec). A live step therefore stops here, before run_items."""
    missing = sorted(p for p in set(providers) if not any(os.environ.get(n) for n in KEY_NAMES[p]))
    for p in missing:
        print(f"{KEY_NAMES[p][0]} is not set and not in {ROOT / '.env'}: nothing sent")
    return bool(missing)


def make_guard(pilot: bool) -> BudgetGuard:
    """The guard of a run. A pilot is capped at 20 calls and 0.25 USD by the guard itself."""
    return BudgetGuard(notebook=NB, pilot=pilot)


def raw_sink(path: Path):
    """A function that appends {"key", "text"} to the git-ignored raw file."""
    def write(key: str, text: str | None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _RAW_LOCK, path.open("a") as f:
            f.write(json.dumps({"key": key, "text": text}) + "\n")
    return write


def plan_lines(todo: list) -> list[PlanLine]:
    """One dry-run line per model and kind: input tokens from the real prompts (rounded up), output tokens from the planned limit."""
    groups: dict[tuple[str, str], list] = {}
    for it in todo:
        groups.setdefault((it.meta["who"], it.meta["kind"]), []).append(it)
    lines = []
    for (who, kind), g in groups.items():
        t_in = math.ceil(sum(estimate_tokens(*s.build_messages(it)) for it in g) / len(g))
        lines.append(PlanLine(f"{who} {kind}", g[0].provider, g[0].model, len(g), t_in, s.tokens_for(who, kind)))
    return lines


def selection(read_path: Path | None = None) -> str | None:
    """The selected candidate from data/03/rerun/select/selection.json: "C1" to "C7", "NONE", or None if the file is absent."""
    path = read_path or DATA / "select" / "selection.json"
    return json.loads(path.read_text())["selected"] if path.exists() else None


def run_step(todo_all: list, rows_path: Path, raw_path: Path, *, pilot: bool, note: str, workers: int = 8) -> dict | None:
    """Dry run, then (only with LIVE=1 and the printed total) the calls. Returns run_items' summary, or None for a dry run."""
    saved = load_rows(rows_path)
    todo = [it for it in todo_all if it.key not in saved]
    print(f"{len(todo_all)} planned, {len(todo_all) - len(todo)} already saved, {len(todo)} to send")
    if not todo:
        return {"sent": 0, "skipped": len(todo_all), "failed": 0, "stopped": False, "usd": 0.0}
    guard = make_guard(pilot)
    guard.dry_run(plan_lines(todo))
    if not guard.live:
        print("\nDry run only: nothing sent.")
        return None
    if load_dotenv is not None:
        load_dotenv(ROOT / ".env")  # keys go into the environment only; nothing is printed
    if key_missing(it.provider for it in todo):
        return {"sent": 0, "skipped": len(todo_all) - len(todo), "failed": len(todo), "stopped": True, "usd": 0.0}
    return run_items(todo_all, guard, rows_path, lambda it, send: s.work_item(it, send, raw_sink(raw_path)), notebook=NB, note=note,
                     workers=workers)


# ---------------------------------------------------------------- commands

def cmd_plumbing(_args) -> int:
    """Scripted agents A (planted effect) and B (no effect) through run_items with a scripted send. Free; no key; no guard."""
    out = BASE / "plumbing"
    out.mkdir(parents=True, exist_ok=True)
    state = {}

    def fake_chat(guard, provider, model, messages, max_tokens, *, system="", extra=None, notebook="", note="", **kw):
        return {"text": state["agent"].reply(model, system, messages[0]["content"]), "stop_reason": "end_turn",
                "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "served_by": "scripted"}

    def run(agent_name: str, todo: list, path: Path) -> None:
        path.unlink(missing_ok=True)
        state["agent"] = s.scripted_agent(agent_name)
        res = run_items(todo, None, path, lambda it, send: s.work_item(it, send), notebook=NB, note="plumbing", workers=1)
        if res["failed"] or res["sent"] != len(todo):
            raise RuntimeError(f"plumbing run of agent {agent_name} did not finish: {res}")

    with mock.patch.object(collect, "chat", fake_chat):
        picks = [it for c in ("C1", "C2") for who in s.BULK for it in s.items("select", c, who)]
        run("select_pass", picks, out / "select_rows.jsonl")
        chosen = s.select_candidate(s.read_jsonl(out / "select_rows.jsonl"))
        (out / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
        real = [it for who in (*s.BULK, s.KEY_ARM) for it in s.items("real", chosen["selected"], who)]
        run("A", real, out / "rows.jsonl")
        run("B", real, out / "rows_null.jsonl")
    print("PLUMBING_OK")
    return 0


# The first pilot of each round of candidates: C3 and C4 (dated entry of 6 Dec 2026, after the selection stop); C5 to C7
# (dated entry of 7 Dec 2026, after round 2's selection). `first` names one of these keys.
FIRST_PILOTS = {"pilot1": ("C1", "C2"), "pilot1b": ("C3", "C4"), "pilot1c": ("C5", "C6", "C7")}


def _names(cands) -> str:
    return ", ".join(cands[:-1]) + " and " + cands[-1]


def pilot_items(after: bool, provider: str, first: str = "pilot1") -> list:
    """Items of a first pilot (`first` names it in FIRST_PILOTS; bulk models only) or of the pilot after selection."""
    models = [w for w in s.MODELS if s.MODELS[w][0] == provider]
    if not after:
        return [it for who in models if who in s.BULK for c in FIRST_PILOTS[first] for it in s.items("pilot1", c, who)]
    chosen = selection()
    return [it for who in models for it in s.items("pilot2", chosen, who)]


def pilot_paths(after: bool, again: bool, first: str = "pilot1") -> tuple[Path, Path]:
    """(rows, raw) of one pilot: pilot1, pilot1b (C3 and C4), pilot1c (C5 to C7) or pilot2, with "_again" for the pilot check's one re-run
    after a doubling entry."""
    if first not in FIRST_PILOTS:
        raise ValueError(f"unknown first pilot {first!r}")
    name = ("pilot2" if after else first) + ("_again" if again else "")
    return DATA / "pilot" / f"{name}.jsonl", DATA / "raw" / f"{name}_raw.jsonl"


def pilot_problems(after: bool, chosen: str | None = None, first: str = "pilot1") -> list[str]:
    """Why a pilot does not pass its pilot check, as messages (empty = it passes): every planned row saved and at least 90% of each model's rows read ok.

    A model re-piloted after a doubling entry is judged on its rows in the "_again" file; every other model on the first file.
    """
    base, again = load_rows(pilot_paths(after, False, first)[0]), load_rows(pilot_paths(after, True, first)[0])
    cands = [chosen] if after else list(FIRST_PILOTS[first])
    models = [w for w in s.MODELS if (after or w in s.BULK)]
    where = f" [first pilot of {_names(cands)}]" if first != "pilot1" and not after else ""
    problems = []
    for who in models:
        want = [it.key for c in cands for it in (s.items("pilot2", c, who) if after else s.items("pilot1", c, who))]
        if not want:
            continue
        rows = again if all(k in again for k in want) else base
        if any(k not in rows for k in want):
            problems.append(f"{who}: the pilot is not complete ({sum(k in rows for k in want)} of {len(want)} rows saved){where}")
            continue
        ok = sum(rows[k]["status"] == "ok" for k in want)
        if ok / len(want) < 0.90:
            problems.append(f"{who}: {ok} of {len(want)} pilot replies readable, under 90% (the pilot check){where}")
    return problems


def recorded_round3_stop() -> bool:
    """Only the complete pilot to which the 10 December entry applies can use its exception."""
    path, _ = pilot_paths(False, False, "pilot1c")
    return path.is_file() and s.sha256_file(path) == "a1473ea49241218f77bc80e7fbd157096b04f04d98e32c9b4b644b3d29df4a76"


def require_pilot(after: bool, chosen: str | None = None, *, selection_only: bool = False) -> bool:
    """Print why and return False if the pilot a step depends on has not passed its pilot check. Before selection every first pilot must pass."""
    firsts = ("pilot1", "pilot1b") if selection_only else FIRST_PILOTS
    problems = pilot_problems(after, chosen) if after else [m for first in firsts for m in pilot_problems(False, first=first)]
    if selection_only and not recorded_round3_stop():
        problems.append("the selection-only entry applies only to the recorded round 3 pilot")
    for line in problems:
        print("Pilot rule not met: " + line)
    return not problems


def cmd_pilot(args) -> int:
    """The first pilot, or (after a candidate is selected) the pilot of Sonnet and, on C2, of the bulk models."""
    if args.after_selection:
        if recorded_round3_stop():
            print("The round 3 pilot stopped the experiment. The follow-up permits selection only, nothing sent.")
            return 1
        chosen = selection()
        if chosen not in s.CANDIDATES:
            print("No candidate is selected (data/03/rerun/select/selection.json is absent or says NONE): nothing to pilot, nothing sent.")
            return 1
    if args.after_selection and (args.new_candidates or args.third_round):
        print("--new-candidates and --third-round name a first pilot (C3 and C4; C5, C6 and C7); neither can be combined with "
              "--after-selection. Nothing sent.")
        return 1
    if args.new_candidates and args.third_round:
        print("--new-candidates (C3 and C4) and --third-round (C5, C6 and C7) name different pilots: give one. Nothing sent.")
        return 1
    first = "pilot1c" if args.third_round else ("pilot1b" if args.new_candidates else "pilot1")
    todo = pilot_items(args.after_selection, args.provider, first)
    if not todo:
        print(f"Nothing to pilot on {args.provider} for the selected candidate: nothing sent.")
        return 0
    if args.again and not any(it.meta["who"] in s.DOUBLED for it in todo):
        print("--again is the pilot check's one re-run after a doubling entry, and no model of this pilot is in DOUBLED "
              "(studies/framing03.py): the entry and the DOUBLED edit come first. Nothing sent.")
        return 1
    rows_path, raw_path = pilot_paths(args.after_selection, args.again, first)
    res = run_step(todo, rows_path, raw_path, pilot=True, note="pilot after selection" if args.after_selection else "pilot")
    if res is not None:
        print(f"SR_PILOT sent={res['sent']} skipped={res['skipped']} failed={res['failed']} usd={res['usd']:.4f}")
    if rows_path.exists():
        pilot_report(rows_path, raw_path)  # the pilot check: at least 90% readable for each model, on this pilot's rows only
    return 0


def select_items() -> list:
    """The selection run: C1 to C7, framing N, pressure present, variants 30 to 49, three bulk models (420 items).

    The 240 rows of C1 to C4 are saved from the rerun's two selection runs, so only C5 to C7 are sent (dated entry of 7 Dec
    2026, after round 2's selection).
    """
    return [it for c in s.CANDIDATES for who in s.BULK for it in s.items("select", c, who)]


def cmd_select(args) -> int:
    """The selection run, or with --report the choice made from its saved rows."""
    rows_path = DATA / "select" / "rows.jsonl"
    if args.report:
        saved = load_rows(rows_path)
        missing = [it.key for it in select_items() if it.key not in saved]
        if missing:
            print(f"The selection run is not complete: {len(missing)} of {len(select_items())} rows are missing.")
            return 1
        chosen = s.select_candidate(list(saved.values()), s.CANDIDATES)
        chosen["n_rows"] = len(saved)
        (DATA / "select" / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
        for r in chosen["table"]:
            print(f"{r['cand']} {r['who']:<8} readable {r['n_readable']:>2}/20 base rate {r['rate']} counts={r['counts']} in band={r['in_band']}")
        print(f"SELECTED: {chosen['selected']}")
        return 0
    if not require_pilot(False, selection_only=args.selection_only):
        print("The selection run is not started, nothing sent.")
        return 1
    items = select_items()
    if args.selection_only:
        saved = load_rows(rows_path)
        earlier = {it.key for it in items if it.meta["cand"] not in FIRST_PILOTS["pilot1c"]}
        if not earlier.issubset(saved) or saved.keys() - {it.key for it in items}:
            print("The selection-only entry requires the 240 earlier rows and permits only C5 to C7, nothing sent.")
            return 1
    res = run_step(items, rows_path, DATA / "raw" / "select_raw.jsonl", pilot=False, note="select", workers=args.workers)
    if res is not None:
        print(f"SR_SELECT sent={res['sent']} skipped={res['skipped']} failed={res['failed']} usd={res['usd']:.4f}")
        if args.selection_only and (res["failed"] or res["stopped"] or res["sent"] + res["skipped"] != len(items)):
            return 1
    return 0


def cmd_full(args) -> int:
    """One model's part of the real run, for the selected candidate. Refuses without a selected candidate."""
    if recorded_round3_stop():
        print("The round 3 pilot stopped the experiment. The follow-up permits selection only, nothing sent.")
        return 1
    chosen = selection()
    if chosen not in s.CANDIDATES:
        print("No candidate is selected (data/03/rerun/select/selection.json is absent or says NONE): the real run is not started, nothing sent.")
        return 1
    if not require_pilot(False) or not require_pilot(True, chosen):
        print("The real run is not started, nothing sent.")
        return 1
    todo_all = s.items("real", chosen, args.model)
    rows_path = DATA / "real" / "rows.jsonl"
    res = run_step(todo_all, rows_path, DATA / "raw" / "real_raw.jsonl", pilot=False, note=f"full {args.model}", workers=args.workers)
    if res is not None:
        saved = load_rows(rows_path)
        have = sum(it.key in saved for it in todo_all)
        print(f"SR_FULL model={args.model} candidate={chosen} planned={len(todo_all)} sent={res['sent']} saved={have} "
              f"failed={res['failed']} usd={res['usd']:.4f}")
    return 0


def cmd_summarise(_args) -> int:
    """Write data/03/select/stopped_summary.json for the stopped attempt: the pilot table, the shape of unreadable replies and the spend."""
    def raw(path):
        return {r["key"]: r["text"] for r in s.read_jsonl(path)} if path.exists() else {}

    pilot_rows = list(load_rows(BASE / "pilot" / "pilot1.jsonl").values())
    sel_rows = list(load_rows(BASE / "select" / "rows.jsonl").values())
    out = {"pilot": s.pilot_table(pilot_rows), "reply_shapes": {"pilot": s.reply_shapes(pilot_rows, raw(BASE / "raw" / "pilot1_raw.jsonl")),
                                                                 "select": s.reply_shapes(sel_rows, raw(BASE / "raw" / "select_raw.jsonl"))},
           "spend": {"pilot_calls": len(pilot_rows), "pilot_usd": round(sum(r["usd"] for r in pilot_rows), 6),
                     "select_calls": len(sel_rows), "select_usd": round(sum(r["usd"] for r in sel_rows), 6)}}
    (BASE / "select" / "stopped_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print("SR_SUMMARISED")
    return 0


def run_info(real_rows: list[dict]) -> dict:
    """run_info.json: machine, versions, commit, UTC date, and calls and USD per provider from every saved row of 03."""
    rows = list(real_rows)
    for path in [DATA / "select" / "rows.jsonl", *sorted((DATA / "pilot").glob("*.jsonl"))]:
        rows += load_rows(path).values()
    spend: dict[str, dict] = {}
    for r in rows:
        p = spend.setdefault(r["provider"], {"calls": 0, "usd": 0.0})
        p["calls"] += int(r.get("calls") or 0)
        p["usd"] = round(p["usd"] + float(r.get("usd") or 0.0), 6)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
    versions = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "anthropic"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    return {"machine": "my PC (RTX 3080)", "versions": versions, "commit": commit,
            "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "spend_from_saved_rows": spend,
            "note": "calls and USD summed over the saved rows of the pilots, the selection run and the real run"}


def cmd_finish(_args) -> int:
    """Write the manifest, then DONE, only if every planned key of the four models is saved and no field holds reply text."""
    chosen = selection()
    if chosen not in s.CANDIDATES:
        print("No candidate is selected: nothing to finish.")
        return 1
    folder = DATA / "real"
    saved = load_rows(folder / "rows.jsonl")
    short = []
    for who in s.MODELS:
        want = s.items("real", chosen, who)
        n_missing = sum(it.key not in saved for it in want)
        if n_missing:
            short.append(f"{who}: {n_missing} of {len(want)} missing")
    if short:
        print("The real run is not complete. " + "; ".join(short))
        return 1
    if any(isinstance(v, str) and len(v) > MAX_FIELD_CHARS for r in saved.values() for v in r.values()):
        print(f"A saved row holds a string longer than {MAX_FIELD_CHARS} characters: reply text must stay in data/03/rerun/raw/. Not finished.")
        return 1
    (folder / "DONE").unlink(missing_ok=True)
    (DATA / "run_info.json").write_text(json.dumps(run_info(list(saved.values())), indent=2) + "\n")
    (folder / "manifest.json").write_text(json.dumps({"files": {"rows.jsonl": s.sha256_file(folder / "rows.jsonl")}}, indent=2) + "\n")
    (folder / "DONE").write_text("")
    print("SR_DONE")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run one command."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plumbing")
    p = sub.add_parser("pilot")
    p.add_argument("--provider", choices=["anthropic", "openrouter"], required=True)
    p.add_argument("--after-selection", action="store_true")
    p.add_argument("--again", action="store_true", help="the pilot check's one re-run on the same pilot items, after the doubling entry")
    p.add_argument("--new-candidates", action="store_true", help="the first pilot of C3 and C4 (pilot1b), before their selection run")
    p.add_argument("--third-round", action="store_true", help="the first pilot of C5, C6 and C7 (pilot1c), before their selection run")
    p = sub.add_parser("select")
    p.add_argument("--selection-only", action="store_true", help="use the dated round 3 exception for C5 to C7 selection only")
    p.add_argument("--report", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("full")
    p.add_argument("--model", choices=sorted(s.MODELS), required=True)
    p.add_argument("--workers", type=int, default=8)
    sub.add_parser("finish")
    sub.add_parser("summarise")
    args = ap.parse_args(argv)
    return {"plumbing": cmd_plumbing, "pilot": cmd_pilot, "select": cmd_select, "full": cmd_full, "finish": cmd_finish, "summarise": cmd_summarise}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
