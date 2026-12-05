"""Write data/28/run_info.json from the saved per-checkpoint tables (status box of notebook 28). Re-run after the pass.

  uv run python -m scripts.write_run_info_28
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from studies.analyse28 import DERIVED, PLUMBING, available_steps

ROOT = Path(__file__).resolve().parents[1]
VERSION_DATE = "5 Dec 2026"


def main() -> dict:
    full = all(len(available_steps(DERIVED, s)) >= 28 for s in ("70m", "160m"))
    root = DERIVED if full else PLUMBING
    markers = [json.loads(p.read_text()) for p in sorted(root.glob("*/step*/_done.json"))]
    machine = "RTX 3080 PC (WSL Ubuntu), CUDA" if any(m["device"] == "cuda" for m in markers) else "Mac M2 Pro"
    info = {
        "pilot": not full,
        "source": str(root.relative_to(ROOT)),
        "sizes": {s: available_steps(root, s) for s in ("70m", "160m")},
        "machine": machine,
        "device": sorted({m["device"] for m in markers}),
        "torch": sorted({m["torch"] for m in markers}),
        "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
        "status_text": (f"Complete. Version 2, {VERSION_DATE}. Collected on the {machine}." if full else
                        "Pilot run on the plumbing tables only: pythia-70m at step0, step1000 and step143000, 32 sequences. "
                        "No number here is a finding."),
    }
    out = ROOT / "data" / "28"
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_info.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


if __name__ == "__main__":
    print(main())
