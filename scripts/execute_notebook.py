"""Execute a notebook source (src/NN_name.py) top to bottom from the cache and write the .ipynb. Same step for every notebook.

  make nb N=06                      # or: uv run python -m scripts.execute_notebook src/06_finding_a_circuit.py

What it does, in order:
1. Strips API keys, LIVE and CONFIRM_SPEND from the environment, so the run cannot call a paid API.
2. Converts the jupytext source to a notebook and executes every cell in the repo root (kernel cwd).
3. Fails on any error output or Traceback, on anything that looks like a secret (the values in .env, or common key formats)
   in the source and the text outputs, and on this machine's host name in the outputs (say "my PC" and the GPU instead).
   Embedded pictures are not scanned: their base64 text can match a key format by chance.
4. Re-saves embedded PNGs losslessly (same pixels, same colours). It does not touch figures/NN/: save_fig writes those.
5. Writes the executed notebook (default: notebooks/<name>.ipynb).
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import os
import re
import socket
import sys
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SECRET_ENV = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|LIVE|CONFIRM_SPEND|ENDPOINT", re.I)
SECRET_PATTERNS = [re.compile(p) for p in (r"sk-ant-[A-Za-z0-9_-]{10,}", r"sk-[A-Za-z0-9]{20,}", r"hf_[A-Za-z0-9]{20,}",
                                           r"AKIA[0-9A-Z]{16}", r"AIza[0-9A-Za-z_-]{30,}", r"rpa_[A-Za-z0-9]{20,}")]


def env_secret_values(env_file: Path = ROOT / ".env") -> list[str]:
    """Values in .env long enough to be a secret. Never printed."""
    if not env_file.exists():
        return []
    vals = []
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            v = line.split("=", 1)[1].strip().strip("'\"")
            if len(v) >= 8:
                vals.append(v)
    return vals


def find_secrets(text: str, secret_values: list[str]) -> list[str]:
    """Return labels (never the secret itself) for anything in text that looks like a secret."""
    hits = [f"value from .env (#{i})" for i, v in enumerate(secret_values) if v in text]
    hits += [f"pattern {p.pattern[:12]}" for p in SECRET_PATTERNS if p.search(text)]
    return hits


def compress_png(data: bytes) -> bytes:
    """The same image re-saved losslessly with the strongest compression: every pixel and colour is kept.

    Returns the original bytes if that is not smaller.
    """
    buf = io.BytesIO()
    Image.open(io.BytesIO(data)).save(buf, format="PNG", optimize=True)
    return buf.getvalue() if buf.tell() < len(data) else data


def text_to_scan(nb) -> str:
    """The notebook as text with embedded pictures taken out, for the secret and host-name scans."""
    scan = copy.deepcopy(nb)
    for cell in scan.cells:
        for out in cell.get("outputs", []):
            for kind in [k for k in out.get("data", {}) if k.startswith("image/") and k != "image/svg+xml"]:
                del out["data"][kind]
    return nbformat.writes(scan)


def host_name_found(text: str, host: str | None = None) -> bool:
    """True if this machine's host name appears as a word in text. Status tables say "my PC" and the GPU instead."""
    host = (host or socket.gethostname()).split(".")[0]
    return len(host) >= 4 and re.search(rf"\b{re.escape(host)}\b", text, re.I) is not None


def check_outputs(nb) -> list[str]:
    """Problems found in the executed notebook: error outputs, tracebacks."""
    problems = []
    for i, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            if out.output_type == "error":
                problems.append(f"cell {i}: {out.ename}: {out.evalue}")
            text = out.get("text", "") if out.output_type == "stream" else ""
            if "Traceback (most recent call last)" in text:
                problems.append(f"cell {i}: traceback in {out.get('name')} output")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--out", help="output .ipynb (default notebooks/<name>.ipynb)")
    ap.add_argument("--timeout", type=int, default=900)
    args = ap.parse_args()
    src = Path(args.source).resolve()
    secrets = env_secret_values()
    for k in [k for k in os.environ if SECRET_ENV.search(k)]:
        del os.environ[k]  # the kernel inherits this environment: no keys, no LIVE

    nb = jupytext.read(src)
    client = NotebookClient(nb, timeout=args.timeout, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    client.execute()

    problems = check_outputs(nb)
    scan = text_to_scan(nb)
    for hit in find_secrets(scan, secrets):
        problems.append(f"secret in source or outputs: {hit}")
    if host_name_found(scan):
        problems.append("this machine's host name is in the notebook: print \"my PC\" and the GPU instead")
    if problems:
        print("FAILED:\n  " + "\n  ".join(problems))
        return 1

    for cell in nb.cells:
        for out in cell.get("outputs", []):
            png = out.get("data", {}).get("image/png")
            if png:
                out["data"]["image/png"] = base64.b64encode(compress_png(base64.b64decode(png))).decode()

    out_path = Path(args.out) if args.out else ROOT / "notebooks" / f"{src.stem}.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out_path)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB), {len(nb.cells)} cells, no errors, no secrets found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
