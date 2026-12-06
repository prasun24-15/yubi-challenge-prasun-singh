"""Configuration loading. The config hash is stamped into every report."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "policies.json"

_DEFAULTS: dict[str, Any] = {
    "policies": {},
    "limits": {
        "max_text_chars": 2000,
        "max_events_per_call": 2000,
        "max_open_calls": 50000,
        "max_findings_per_policy": 10,
        "max_tombstones": 500000,
        "max_customers": 1000000,
        "max_reports_retained": 500000,
    },
    "timeouts": {
        "gap_timeout_s": 120,
        "idle_timeout_s": 900,
        "amend_window_s": 3600,
        "ledger_retention_s": 691200,
    },
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    def __init__(self, data: dict[str, Any]):
        self.data = _merge(_DEFAULTS, data)
        lim, to = self.data["limits"], self.data["timeouts"]
        for k, v in list(lim.items()) + list(to.items()):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                raise ValueError(f"config value {k} must be a positive number")
        self.hash = hashlib.sha256(
            json.dumps(self.data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]

    def policy(self, pid: str) -> dict[str, Any]:
        return self.data["policies"].get(pid, {"enabled": True})

    def enabled(self, pid: str) -> bool:
        return bool(self.policy(pid).get("enabled", True))

    @property
    def limits(self) -> dict[str, Any]:
        return self.data["limits"]

    @property
    def timeouts(self) -> dict[str, Any]:
        return self.data["timeouts"]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        with open(p, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def with_overrides(self, override: dict[str, Any]) -> "Config":
        return Config(_merge(self.data, override))
