"""Notebook 08, on the pod: download the model's weights into the Hugging Face cache, then stop.

  python -m scripts.download_08 --model meta-llama/Llama-2-7b-chat-hf
  python -m scripts.download_08 --plumbing        # no network: checks the argument handling only

The huggingface_hub library reads the access token from the environment by itself. This script never reads, prints or writes
it, and prints only a count of files. The cache is wherever HF_HOME points (the pod job sets a folder outside out/).
"""
from __future__ import annotations

import argparse
import sys

PATTERNS = ["*.safetensors", "*.json", "tokenizer.model", "*.txt"]  # weights as safetensors, config, tokenizer; no duplicate .bin files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-2-7b-chat-hf")
    ap.add_argument("--plumbing", action="store_true")
    args = ap.parse_args(argv)
    if args.plumbing:
        print(f"plumbing: would download {args.model} with patterns {PATTERNS}")
        return 0
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(args.model, allow_patterns=PATTERNS)
    except Exception as e:  # print the kind of failure only: a message could echo a request header
        print(f"SR_DOWNLOAD_FAILED {type(e).__name__}")
        return 13
    from pathlib import Path
    print(f"SR_DOWNLOAD_OK {len(list(Path(path).glob('*')))} files revision={Path(path).name}")  # the snapshot folder is named by its commit
    return 0


if __name__ == "__main__":
    sys.exit(main())
