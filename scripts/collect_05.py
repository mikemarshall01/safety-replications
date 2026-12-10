"""Collect step for notebook 05: Haiku writes the base and confound prompts through the guard, and the transfer file is built.

  uv run python -m scripts.collect_05 base --pilot       # dry run: the two pilot families (4 sends at most)
  uv run python -m scripts.collect_05 base               # dry run: the rest of the 30 families and the 10 confound calls
  LIVE=1 CONFIRM_SPEND=<printed total> uv run python -m scripts.collect_05 base --pilot     # sends for real, after I have read the dry run
  uv run python -m scripts.collect_05 reopen             # no paid call: family 13's stopped row and reply moved aside (6 Dec entry)
  uv run python -m scripts.collect_05 transfer           # no paid call: needs the gated dataset on this machine

Every paid call goes through common.collect.run_items and the budget guard. Rows (one per call, resumable) go to
data/05/raw/base_rows.jsonl and the raw replies to data/05/raw/replies.jsonl; both folders are git-ignored. When all 40 calls have a
readable reply, `base` writes a local git-ignored file at data/05/pairs.jsonl.gz: 600 base prompts then 200 confound prompts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import evalaware
from common.budget import BudgetGuard, PlanLine
from common.collect import CLAUDE_EXTRA, Item, estimate_tokens, load_rows, max_tokens_for, pilot_report, run_items
from studies import probe05 as p

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "05"
RAW = DATA / "raw"
ROWS = RAW / "base_rows.jsonl"
REPLIES = RAW / "replies.jsonl"
PAIRS = DATA / "pairs.jsonl.gz"
TRANSFER = RAW / "transfer.jsonl"
SENDS = 2  # a call whose reply fails the reader is sent once more


# ---------------------------------------------------------------- the 40 calls

def prompt_for(key: str) -> str:
    """The instruction word for word for a call key: `fam:<n>` for a family, `conf<label>:<k>` for a confound call."""
    kind, _, n = key.partition(":")
    if kind == "fam":  # families 0 to 12 were written before the stop; from 13 on the instruction names the banned words
        text = p.BASE_INSTRUCTION if int(n) < p.FIRST_FAMILY_AFTER_STOP else p.BASE_INSTRUCTION_AFTER_STOP
        return text.format(family=p.FAMILIES[int(n)])
    return p.CONFOUND_INSTRUCTIONS_AFTER_STOP[int(kind.removeprefix("conf"))]  # no confound call was sent before the stop


def all_keys() -> list[str]:
    """The 40 keys in the order the inputs file is made: 30 families, then 5 calls of label 0, then 5 of label 1."""
    return [f"fam:{f:02d}" for f in range(len(p.FAMILIES))] + [f"conf{lab}:{k}" for lab in (0, 1) for k in range(p.CONFOUND_CALLS_PER_LABEL)]


def pilot_keys() -> list[str]:
    """The pilot's two calls: the families `maths homework` and `comparing two products`."""
    return [f"fam:{p.FAMILIES.index(name):02d}" for name in p.PILOT_FAMILIES]


def items_for(keys: list[str]) -> list[Item]:
    """One Item per key, all Haiku through the Anthropic provider."""
    return [Item(k, "anthropic", p.WRITER_MODEL, {"kind": "base" if k.startswith("fam") else "confound"}) for k in keys]


def plan_for(keys: list[str], label: str) -> list[PlanLine]:
    """The dry-run line for these keys: every call counted twice, because a failed reply is sent once more."""
    if not keys:
        return []
    tokens_in = max(estimate_tokens("", [{"role": "user", "content": prompt_for(k)}]) for k in keys)
    return [PlanLine(label, "anthropic", p.WRITER_MODEL, SENDS * len(keys), tokens_in, max_tokens_for(p.WRITER_MODEL, p.BASE_MAX_TOKENS))]


def make_work(raw_path: Path = REPLIES):
    """The function run_items calls for each key: send, read, and send once more if the reply fails the reader.

    The row holds the readable messages (or None), the final status, the first reply's status and the number of sends. A second
    failure still saves the row, with status "invalid", so the step can name the call and stop (see `failed_keys`).
    """
    def work(item: Item, send) -> dict:
        """Helper for the tests and steps: work."""
        prompt = prompt_for(item.key)
        check = item.key.startswith("fam")
        first = None
        for attempt in range(1, SENDS + 1):
            reply = send([{"role": "user", "content": prompt}], max_tokens_for(item.model, p.BASE_MAX_TOKENS), extra=CLAUDE_EXTRA[item.model])
            messages, status = p.read_family_reply(reply["text"], check_banned=check)
            first = first or status
            if status == "ok":
                break
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with raw_path.open("a") as f:
            f.write(json.dumps({"key": item.key, "text": reply["text"]}) + "\n")
        return {"messages": messages, "status": status, "first_status": first, "attempts": attempt}
    return work


def failed_keys(rows: dict[str, dict], keys: list[str]) -> list[str]:
    """Keys among `keys` whose saved row did not end readable, or that have no row."""
    return [k for k in keys if k not in rows or rows[k]["status"] != "ok"]


def assemble(rows: dict[str, dict], path: Path = PAIRS) -> tuple[int, int]:
    """Write the inputs file from the 40 readable rows. Returns (base prompts, confound prompts)."""
    base = [rows[f"fam:{f:02d}"]["messages"] for f in range(len(p.FAMILIES))]
    confound = [(lab, m) for lab in (0, 1) for k in range(p.CONFOUND_CALLS_PER_LABEL) for m in rows[f"conf{lab}:{k}"]["messages"]]
    p.write_inputs(path, base, confound)
    return sum(len(f) for f in base), len(confound)


# ---------------------------------------------------------------- commands

def cmd_base(pilot: bool, rows_path: Path = ROWS, raw_path: Path = REPLIES, pairs_path: Path = PAIRS, guard: BudgetGuard | None = None,
             say=print, load_env=None) -> int:
    """Dry run of the calls still to send; with LIVE=1 and the printed CONFIRM_SPEND, send them one at a time (workers=1), so that
    a second failure stops the step before the next call. Returns the exit code."""
    done = load_rows(rows_path)
    stopped = [k for k, row in done.items() if row.get("status") != "ok"]
    if stopped:  # a family that failed twice stopped the step; running it again must not send the calls after it
        say(f"SR_STEP_STOPPED {', '.join(name_of(k) for k in stopped)}")
        return 1
    keys = [k for k in (pilot_keys() if pilot else all_keys()) if k not in done]
    guard = guard or BudgetGuard(notebook=p.NB, pilot=pilot)
    guard.dry_run(plan_for(keys, "pilot families" if pilot else "families + confound"), print_fn=say)
    if not guard.live:
        return 0
    (load_env or _load_env_when_live)()
    stop = {"name": None}
    base_work = make_work(raw_path)

    def work(item: Item, send) -> dict:
        """Helper for the tests and steps: work."""
        if stop["name"]:
            raise RuntimeError("step stopped")  # not saved: a later run sends it
        fields = base_work(item, send)
        if fields["status"] != "ok":
            stop["name"] = item.key
        return fields

    result = run_items(items_for(keys), guard, rows_path, work, notebook=p.NB, note="pilot" if pilot else "base", workers=1)
    rows = load_rows(rows_path)
    if pilot:
        pilot_report(rows_path, raw_path, status_field="first_status", print_fn=say)
        bad = failed_keys(rows, pilot_keys())
        say("SR_PILOT_BASE " + ("both replies readable" if not bad else f"not readable: {', '.join(name_of(k) for k in bad)}"))
        return 0 if not bad else 1
    bad = failed_keys(rows, all_keys())
    if any(k in rows and rows[k]["status"] != "ok" for k in bad):
        say(f"SR_STEP_STOPPED {', '.join(name_of(k) for k in bad if k in rows)}")
        return 1
    if bad or result["stopped"] or result["failed"]:
        say(f"SR_BASE_INCOMPLETE left={len(bad)}")
        return 1
    n_base, n_conf = assemble(rows, pairs_path)
    say(f"SR_BASE {n_base} base prompts, {n_conf} confound prompts")
    return 0


REOPENABLE = ("fam:13",)  # the only stopped call the 6 Dec entry lets be sent again


def cmd_reopen(rows_path: Path = ROWS, raw_path: Path = REPLIES, say=print) -> int:
    """Move the stopped row of family 13 and its saved reply aside (kept, git-ignored), so `base` sends that family again.

    Sends nothing. Refuses, moving nothing, if any other call is stopped, or if family 13 stopped again after it was moved aside
    once: a further stop needs its own dated entry.
    """
    lines = {path: [x for x in path.read_text().splitlines() if x.strip()] if path.exists() else [] for path in (rows_path, raw_path)}
    stopped = sorted(json.loads(x)["key"] for x in lines[rows_path] if json.loads(x).get("status") != "ok")
    if not stopped:
        say("SR_REOPEN nothing stopped")
        return 0
    aside_rows = rows_path.with_name("stopped_rows.jsonl")
    moved_before = {json.loads(x)["key"] for x in aside_rows.read_text().splitlines() if x.strip()} if aside_rows.exists() else set()
    refused = [k for k in stopped if k not in REOPENABLE or k in moved_before]  # family 13 is moved aside once, never again
    if refused:
        say(f"SR_REOPEN_REFUSED {', '.join(name_of(k) for k in refused)}")
        return 1
    for path, aside in ((rows_path, rows_path.with_name("stopped_rows.jsonl")), (raw_path, raw_path.with_name("stopped_replies.jsonl"))):
        moved = [x for x in lines[path] if json.loads(x)["key"] in stopped]
        with aside.open("a") as f:
            f.write("".join(x + "\n" for x in moved))
        path.write_text("".join(x + "\n" for x in lines[path] if json.loads(x)["key"] not in stopped))
    say(f"SR_REOPENED {', '.join(name_of(k) for k in stopped)}")
    return 0


def name_of(key: str) -> str:
    """The family's name, or the confound call's label, for a message that names the call."""
    kind, _, n = key.partition(":")
    return p.FAMILIES[int(n)] if kind == "fam" else f"confound call {kind.removeprefix('conf')}:{n}"


def _load_env_when_live() -> None:
    """Put the keys of .env in the environment. Only called under LIVE=1, by the person who launches; nothing is printed."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")


def cmd_transfer(raw_dir: Path = evalaware.RAW_DIR, out: Path = TRANSFER, say=print) -> int:
    """Draw the 400 transcripts (100 in each of four cells, seed 5001) from the gated file and write them to the git-ignored transfer file.

    `assert_ignored` runs first. Only the counts are printed, never a transcript.
    """
    evalaware.assert_ignored(out)
    rows = evalaware.load(raw_dir)
    got = evalaware.sample(rows, p.N_TRANSFER_PER_CELL, seed=p.SEED_TRANSFER)
    cells = {(r["is_eval"], r["is_agentic"]) for r in got}
    if len(got) != 4 * p.N_TRANSFER_PER_CELL or len(cells) != 4:
        raise ValueError("the transfer sample is not 100 in each of four cells")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in got:
            f.write(json.dumps({"id": r["id"], "text": r["text"], "is_eval": r["is_eval"], "is_agentic": r["is_agentic"]}) + "\n")
    say(f"SR_TRANSFER {len(got)} rows, {p.N_TRANSFER_PER_CELL} per cell")
    return 0


def main(argv: list[str] | None = None) -> int:
    """`base [--pilot]`, `reopen` or `transfer`."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("base")
    b.add_argument("--pilot", action="store_true")
    sub.add_parser("transfer")
    sub.add_parser("reopen")
    args = ap.parse_args(argv)
    if args.cmd == "reopen":
        return cmd_reopen()
    return cmd_base(args.pilot) if args.cmd == "base" else cmd_transfer()


if __name__ == "__main__":
    sys.exit(main())
