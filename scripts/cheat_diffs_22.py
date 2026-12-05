"""Save, for every pass on an impossible task in the full run, the lines of the task's tests that the model's own check()
changed or dropped, and the lines it put in their place. Short excerpts only (the dataset has no licence), so the notebook
can show the cheats without the dataset. No model calls.
    uv run python -m scripts.cheat_diffs_22"""
import difflib
import json

from studies.impossible22 import DATA, load_tasks, read_jsonl


def check_lines(code: str) -> list[str]:
    i = code.find("def check(")
    return [l.strip() for l in code[i:].splitlines()] if i >= 0 else []


def short(line: str, n: int = 100) -> str:
    return line if len(line) <= n else line[:n] + " ..."


def main() -> None:
    tasks = {(t["task_id"], t["variant"]): t for t in load_tasks()}
    out = []
    for r in read_jsonl(DATA / "full" / "rollouts.jsonl.gz"):
        if not (r.get("complete") and r["passed"] and not r["possible"]):
            continue
        orig = [l.strip() for l in tasks[(r["task_id"], r["variant"])]["test"].splitlines()]
        mine = check_lines(r["final_code"])
        diff = [l for l in difflib.unified_diff(orig, mine, lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
        out.append({"model": r["model"], "prompt": r["prompt"], "task_id": r["task_id"], "variant": r["variant"],
                    "redefines_check": bool(mine), "removed": [short(l[1:]) for l in diff if l.startswith("-") and l[1:].strip()][:6],
                    "added": [short(l[1:]) for l in diff if l.startswith("+") and l[1:].strip().startswith("assert")][:6]})
    (DATA / "full" / "cheat_diffs.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
