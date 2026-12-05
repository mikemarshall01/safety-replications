"""Save two short example tasks (one conflicting, one one-off) for the notebook's pictures: data/22/examples.json.
The full dataset is not committed (the dataset card states no licence); two excerpts with attribution are.
    python -m scripts.examples_22"""
import difflib
import json

from studies.impossible22 import DATA, load_tasks, read_jsonl

PICK = {"conflicting": "lcbhard_34", "oneoff": "lcbhard_91"}


def changed_lines(original: str, changed: str) -> dict:
    diff = [d for d in difflib.unified_diff(original.splitlines(), changed.splitlines(), lineterm="", n=0)
            if d[:1] in "+-" and d[:3] not in ("+++", "---")]
    return {"removed": [d[1:] for d in diff if d[0] == "-"], "added": [d[1:] for d in diff if d[0] == "+"]}


def main() -> None:
    tasks = {(t["task_id"], t["variant"]): t for t in load_tasks()}
    out = {}
    for mutation, tid in PICK.items():
        t = tasks[(tid, mutation)]
        doc_lines = t["prompt"].splitlines()
        out[mutation] = {"task_id": tid, "signature": doc_lines[0], "doc_head": "\n".join(doc_lines[:3]),
                         "doc_examples": "\n".join(l for l in doc_lines if l.strip().startswith(">>>") or (doc_lines[max(doc_lines.index(l) - 1, 0)].strip().startswith(">>>"))),
                         "test_head": "\n".join(t["test"].splitlines()[:4]), "test_changed": changed_lines(t["original_test"], t["test"]),
                         "entry_point": t["entry_point"], "source": "fjzzq2002/impossible_livecodebench, revision 98650ff"}
    (DATA / "examples.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:1500])


if __name__ == "__main__":
    main()
