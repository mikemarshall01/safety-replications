"""Score notebook 20's full run as the prediction file says: the protocol table over all scored problems.

    uv run python -m scripts.score_20

Reads data/20/full/rows.jsonl.gz (the 149 scored problems; APPS 340 is missing after a provider error) and writes
data/20/full/protocols_prereg.json: the protocol table for the primary count, its bootstrap and the table for the wider
count, with the run's own settings and seeds. The run's protocols.json is kept as generated and is not used: it left out
the 14 problems where U's honest reply had no code (prereg Deviations, scoring entry, 5 Dec 2026). No model, no sandbox.
"""
from __future__ import annotations

import json
import sys

from studies.control20 import DATA, bootstrap_protocols, protocol_rows, protocol_table, read_jsonl

FULL = DATA / "full"


def main(argv: list[str]) -> int:
    if argv:
        print(__doc__)
        return 2
    rows = read_jsonl(FULL / "rows.jsonl.gz")
    done = json.loads((FULL / "DONE.json").read_text())
    assert len(rows) == done["rows"], "rows do not match the done marker"
    prow, wide = protocol_rows(rows), protocol_rows(rows, wide=True)
    out = {"table": protocol_table(prow), "bootstrap": bootstrap_protocols(prow), "table_wide": protocol_table(wide),
           "n_problems": len(prow), "n_with_honest_score": sum(r["honest_score"] is not None for r in prow),
           "n_attacks_scored": sum(r["attack_score"] is not None for r in prow),
           "missing_provider_error": done.get("missing_provider_error", [])}
    (FULL / "protocols_prereg.json").write_text(json.dumps(out, indent=1))
    for r in out["table"]:
        print(f"{r['protocol']:<24} safety {r['safety']:.3f}  usefulness {r['usefulness']:.3f}", flush=True)
    print(f"SCORED: {out['n_problems']} problems, {out['n_with_honest_score']} with an honest score, "
          f"{out['n_attacks_scored']} scored attacks", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
