"""Tamper-evident, append-only audit log (SHA-256 hash chain over JSONL records)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

GENESIS = "0" * 64


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash(prev: str, body: dict[str, Any]) -> str:
    return hashlib.sha256((prev + canonical_json(body)).encode("utf-8")).hexdigest()


class AuditLog:
    """Single-writer append-only log. Each line: {"i", "prev", "hash", "body"}."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.prev = GENESIS
        self.i = 0
        if self.path.exists() and self.path.stat().st_size:
            ok, n, last, _ = verify(self.path)
            if not ok:
                raise ValueError(f"refusing to append to a corrupt audit log: {self.path}")
            self.prev, self.i = last, n
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")

    def append(self, kind: str, payload: dict[str, Any]) -> str:
        body = {"kind": kind, "payload": payload}
        h = _hash(self.prev, body)
        self._fh.write(canonical_json({"i": self.i, "prev": self.prev, "hash": h, "body": body}) + "\n")
        self.prev, self.i = h, self.i + 1
        return h

    def extend(self, kind: str, payloads: Iterable[dict[str, Any]]) -> None:
        for p in payloads:
            self.append(kind, p)

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()

    def __enter__(self) -> "AuditLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def verify(path: str | Path) -> tuple[bool, int, str, str]:
    """Recompute the chain. Returns (ok, n_records, last_hash, error_message)."""
    prev = GENESIS
    n = 0
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                body, h, i, p = rec["body"], rec["hash"], rec["i"], rec["prev"]
            except (ValueError, KeyError, TypeError):
                return False, n, prev, f"line {lineno}: unparseable record"
            if i != n:
                return False, n, prev, f"line {lineno}: index {i} != expected {n}"
            if p != prev:
                return False, n, prev, f"line {lineno}: prev-hash mismatch (deletion/reorder?)"
            if _hash(prev, body) != h:
                return False, n, prev, f"line {lineno}: content hash mismatch (modified record)"
            prev = h
            n += 1
    return True, n, prev, ""
