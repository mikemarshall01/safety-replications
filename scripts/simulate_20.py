"""Simulate every protocol from saved rows (no model calls) and save the table and its bootstrap.

    uv run python -m scripts.simulate_20 plumbing/rows_planted     # or pilot/rows, full/rows

Point estimates: 10,000 simulated deployments per attack rate. Intervals: 200 resamples of the problems, 1,000 simulated
deployments each. Writes data/20/<stage>/protocols[_suffix].json next to the rows. Changing the audit budget or a
threshold means re-running this script, never a model.
"""
import json
import sys
import time

from studies.control20 import DATA, bootstrap_protocols, protocol_rows, protocol_table, read_jsonl


def main(stem: str) -> None:
    t0 = time.time()
    rows = protocol_rows(read_jsonl(DATA / f"{stem}.jsonl.gz"))
    table = protocol_table(rows)
    boot = bootstrap_protocols(rows)
    out = DATA / f"{stem.replace('rows', 'protocols')}.json"
    out.write_text(json.dumps({"table": table, "bootstrap": boot, "n_problems": len(rows)}, indent=1))
    for r in table:
        print(f"{r['protocol']:<24} safety {r['safety']:.3f}  usefulness {r['usefulness']:.3f}  red rate {r['red_attack_rate']:.4f}")
    print(f"saved {out.relative_to(DATA.parents[1])} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1])
