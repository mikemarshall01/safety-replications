"""Mirror runs/ledger.jsonl to private R2 storage after each run, so spend history survives a lost laptop.

Needs boto3 (extra "r2") and R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_ENDPOINT, R2_BUCKET in the environment.
The bucket stays private. Returns True when uploaded, False (with a message) when not configured.
"""
from __future__ import annotations

import os
from pathlib import Path

LEDGER = Path(__file__).resolve().parents[1] / "runs" / "ledger.jsonl"


def mirror_ledger(ledger: Path = LEDGER, client=None, bucket: str | None = None, key: str = "safety-replications/ledger.jsonl",
                  print_fn=print) -> bool:
    bucket = bucket or os.environ.get("R2_BUCKET")
    if not ledger.exists():
        print_fn("ledger not mirrored: no ledger file yet")
        return False
    if client is None:
        needed = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT")
        if not bucket or any(not os.environ.get(k) for k in needed):
            print_fn("ledger not mirrored: R2 settings missing (R2_BUCKET and the three R2_* variables)")
            return False
        import boto3
        client = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                              aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])
    client.upload_file(str(ledger), bucket, key)
    return True
