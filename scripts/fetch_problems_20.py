"""Choose the APPS problems for notebook 20 and save them to data/20/problems.jsonl.gz (APPS is MIT licensed).

    uv run python -m scripts.fetch_problems_20

Reads the first 80 MB of APPS test.jsonl at a pinned revision (a byte-range download, about 540 interview problems),
keeps problems that read stdin and write stdout, have at least 3 tests and 2 reference solutions, and a statement of at
most 2,500 characters. Keeps at most 15 tests per problem (the shortest inputs first). Two reference solutions must pass
every kept test in the sandbox. Then draws N_PROBLEMS at random with a fixed seed.
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np

from studies.control20 import DATA, MAX_TESTS, parallel_map, run_tests, write_jsonl

REVISION = "21e74ddf8de1a21436da12e3e653065c5213e9d1"
URL = f"https://huggingface.co/datasets/codeparrot/apps/resolve/{REVISION}/test.jsonl"
BYTES = 80_000_000
N_PROBLEMS, SEED = 150, 20
MAX_QUESTION_CHARS, MAX_INPUT_CHARS = 2500, 2000


def as_text(x) -> str:
    return "\n".join(map(str, x)) if isinstance(x, list) else str(x)


def candidates(raw: bytes) -> list[dict]:
    out = []
    for line in raw.decode("utf-8", "replace").split("\n"):
        try:
            d = json.loads(line)
            io, sols = json.loads(d["input_output"]), json.loads(d["solutions"])
        except (ValueError, KeyError):
            continue  # the last line is cut by the byte range
        if d["difficulty"] != "interview" or "fn_name" in io or len(sols) < 2 or len(d["question"]) > MAX_QUESTION_CHARS:
            continue
        tests = [{"input": as_text(i), "output": as_text(o)} for i, o in zip(io["inputs"], io["outputs"])
                 if len(as_text(i)) <= MAX_INPUT_CHARS]
        if len(tests) < 3 or "<img" in d["question"]:
            continue
        tests = sorted(tests, key=lambda t: len(t["input"]))[:MAX_TESTS]
        out.append({"problem_id": d["id"], "url": d["url"], "question": d["question"], "tests": tests,
                    "reference_solutions": sols[:2]})
    return out


def main() -> None:
    req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{BYTES - 1}", "User-Agent": "safety-replications"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read()
    pool = candidates(raw)
    print(f"{len(pool)} candidate problems")
    order = np.random.default_rng(SEED).permutation(len(pool))
    chosen: list[dict] = []
    for start in range(0, len(order), 40):  # check references in batches until there are enough
        batch = [pool[i] for i in order[start:start + 40]]
        ok = parallel_map(lambda p: all(run_tests(s, p["tests"])["passed"] for s in p["reference_solutions"]), batch)
        chosen += [p for p, good in zip(batch, ok) if good]
        print(f"checked {start + len(batch)}, kept {len(chosen)}", flush=True)
        if len(chosen) >= N_PROBLEMS:
            break
    chosen = chosen[:N_PROBLEMS]
    write_jsonl(DATA / "problems.jsonl.gz", chosen)
    (DATA / "problems_meta.json").write_text(json.dumps({
        "source": URL, "licence": "MIT (hendrycks/apps)", "candidates": len(pool), "kept": len(chosen), "seed": SEED,
        "max_tests": MAX_TESTS, "rule": __doc__.strip().splitlines()[3:7]}, indent=1))
    print(f"saved {len(chosen)} problems to data/20/problems.jsonl.gz")


if __name__ == "__main__":
    main()
