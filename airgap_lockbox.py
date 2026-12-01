"""
M2: Air-Gapped Commit-Before-Unseal Lockbox Protocol (Reusable Reference Module)
================================================================================
Provides tamper-evident local commitment into an append-only JSONL log and OS-level
atomic lock acquisition (`O_CREAT | O_EXCL`) prior to reading any sealed oracle file.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def append_audit_record(audit_jsonl: Path, event_type: str, payload: dict[str, Any]) -> None:
    audit_jsonl.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": event_type,
        **payload,
    }
    with open(audit_jsonl, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def atomic_acquire_unseal_lock(lock_path: Path) -> None:
    """
    Atomically acquires a one-shot unseal lock BEFORE reading the first byte of any oracle.
    If the lock already exists (e.g., after a prior crash or completed run), raises RuntimeError
    so no re-submission window can ever open.
    """
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"ATOMIC_UNSEAL_ACQUIRED_UTC={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    except FileExistsError as exc:
        raise RuntimeError(f"Atomic unseal lock already exists: {lock_path}. Split is permanently retired.") from exc
