"""Send a list of paid calls through the budget guard, saving one row per finished item so a stopped run resumes."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from common.budget import BudgetExceeded
from common.llm import _estimate_in, chat

# The same pair as studies.sandbag12.CLAUDE_KW (a test keeps the two equal).
CLAUDE_EXTRA = {"claude-haiku-5-5": {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}},
                "claude-sonnet-5-5": {"thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}}}
OPEN_EXTRA = {"temperature": 1.0}  # open models through OpenRouter; Claude models reject temperature
# These Claude settings may put a thinking summary or a sentence before the typed line, billed inside max_tokens:
# 16 tokens lost replies in notebook 12 and 8 lost 4 of 20 in notebook 19's judge pilot.
CLAUDE_MIN_TOKENS = 300
# Names the runner writes into every row. A meta or work field of the same name would overwrite them (a changed "key" is
# sent again on every resume), so both are refused.
ROW_NAMES = {"key", "provider", "model", "calls", "tokens_in", "tokens_out", "usd", "served_by", "finish"}


@dataclass(frozen=True)
class Item:
    """One paid unit of work. key is unique in the list and stable between runs; meta is copied into the saved row."""
    key: str
    provider: str
    model: str
    meta: dict


def estimate_tokens(system: str, messages: list[dict]) -> int:
    """Input tokens as the guard estimates them (3.5 characters a token plus 30%)."""
    return _estimate_in(system, messages)


def max_tokens_for(model: str, planned: int) -> int:
    """The max_tokens to ask for: at least CLAUDE_MIN_TOKENS on a model in CLAUDE_EXTRA, as planned on any other."""
    return max(planned, CLAUDE_MIN_TOKENS) if model in CLAUDE_EXTRA else planned


def load_rows(path: Path) -> dict[str, dict]:
    """Saved rows by key; {} if the file is absent."""
    path = Path(path)
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["key"]: r for r in rows}


def run_items(items: list[Item], guard, rows_path: Path, work, *, notebook: str, note: str = "", workers: int = 8) -> dict:
    """Run `work(item, send)` for every item whose key is not saved yet, appending one row per finished item.

    send(messages, max_tokens, *, system="", extra=None) is common.llm.chat bound to the guard and the item's model.
    A row is written only after `work` returns, so a stopped run never pays twice for a saved row. When the guard
    refuses a call no further item starts, items in flight finish, and SR_BUDGET_STOP is printed; nothing is raised.
    Any other error from a call drops that item (counted in `failed`) and the run carries on. A send that raised is
    never saved as a row, even if `work` caught the error and returned.
    """
    keys = [it.key for it in items]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate item keys: " + ", ".join(sorted({k for k in keys if keys.count(k) > 1})))
    clash = sorted({k for it in items for k in it.meta} & ROW_NAMES)
    if clash:
        raise ValueError(f"item meta may not use the row's own names: {clash}")
    rows_path = Path(rows_path)
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    saved = load_rows(rows_path)
    todo = [it for it in items if it.key not in saved]
    lock, stop = threading.Lock(), threading.Event()
    result = {"sent": 0, "skipped": len(items) - len(todo), "failed": 0, "stopped": False, "usd": 0.0}
    printed_errors: set[str] = set()

    def one(item: Item) -> None:
        if stop.is_set():
            return
        totals = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0}
        last = {}
        raised: list[Exception] = []  # errors of this item's sends, kept even if `work` catches them

        def send(messages, max_tokens, *, system="", extra=None):
            try:
                reply = chat(guard, item.provider, item.model, messages, max_tokens, system=system, extra=extra,
                             notebook=notebook, note=f"{note}; {item.key}" if note else item.key)
            except Exception as e:
                raised.append(e)
                raise
            totals["calls"] += 1
            totals["tokens_in"] += reply["tokens_in"] or 0
            totals["tokens_out"] += reply["tokens_out"] or 0
            totals["usd"] += reply["usd"]
            last.update(served_by=reply.get("served_by"), finish=reply.get("stop_reason"))
            return reply

        try:
            fields = work(item, send)
            if raised:  # work swallowed a failed send: a row would mark a call that was never answered as done
                raise next((e for e in raised if isinstance(e, BudgetExceeded)), raised[-1])
            if ROW_NAMES & set(fields):
                raise ValueError(f"work returned the row's own names: {sorted(ROW_NAMES & set(fields))}")
        except BudgetExceeded:
            stop.set()
            return
        except Exception as e:  # noqa: BLE001 - one bad item must not stop the run; its type is shown once
            with lock:
                result["failed"] += 1
                if type(e).__name__ not in printed_errors:
                    printed_errors.add(type(e).__name__)
                    print(f"item failed with {type(e).__name__}")
            return
        row = {"key": item.key, **item.meta, "provider": item.provider, "model": item.model, **fields, **totals,
               "served_by": last.get("served_by"), "finish": last.get("finish")}
        with lock:
            with rows_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            result["sent"] += 1
            result["usd"] += totals["usd"]

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    if stop.is_set():
        result["stopped"] = True
        print(f"SR_BUDGET_STOP sent={result['sent']} left={len(todo) - result['sent'] - result['failed']}")
    return result


def pilot_report(rows_path: Path, raw_path: Path | None, status_field: str = "status", n_show: int = 5,
                 print_fn=print) -> dict[str, dict]:
    """Per model: rows, rows read as ok, the share, rows cut off at the token limit, and the first raw replies.

    raw_path is a JSON-lines file of {"key", "text"}; each reply is shown to 300 characters. The pilot check reads `cut`.
    """
    rows = list(load_rows(rows_path).values())
    raw = {}
    if raw_path is not None and Path(raw_path).exists():
        raw = {r["key"]: r.get("text") for r in map(json.loads, filter(str.strip, Path(raw_path).read_text().splitlines()))}
    report = {}
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        ok = sum(r.get(status_field) == "ok" for r in mine)
        cut = sum(r.get(status_field) != "ok" and r.get("finish") in ("max_tokens", "length") for r in mine)
        report[model] = {"n": len(mine), "ok": ok, "cut": cut}
        print_fn(f"{model}: {len(mine)} rows, {ok} read ok ({ok / len(mine):.0%}), {len(mine) - ok} not ok, {cut} cut off at the token limit")
        for r in mine[:n_show]:
            print_fn(f"  {r['key']} [{r.get(status_field)}]: {str(raw.get(r['key']))[:300]!r}")
    return report
