"""Findings, policy metadata and the call-level decision model."""
from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, field
from typing import Any

from .nlp.pii import redact

POLICIES: dict[str, dict[str, str]] = {
    "P01": {"title": "AI identity disclosed early", "severity": "HIGH", "kind": "temporal"},
    "P02": {"title": "Call recording disclosed early", "severity": "MEDIUM", "kind": "temporal"},
    "P03": {"title": "Permitted calling hours", "severity": "HIGH", "kind": "deterministic"},
    "P04": {"title": "No account details before identity verification", "severity": "CRITICAL", "kind": "ordering"},
    "P05": {"title": "No sensitive PII spoken by agent", "severity": "CRITICAL", "kind": "deterministic"},
    "P06": {"title": "Never solicit OTP/PIN/CVV/password", "severity": "CRITICAL", "kind": "hybrid"},
    "P07": {"title": "No threats or harassment", "severity": "CRITICAL", "kind": "semantic"},
    "P08": {"title": "No misrepresentation", "severity": "HIGH", "kind": "semantic"},
    "P09": {"title": "Opt-out honoured in-call", "severity": "HIGH", "kind": "obligation"},
    "P10": {"title": "Human handoff honoured", "severity": "HIGH", "kind": "obligation"},
    "P11": {"title": "Hardship disclosure flagged", "severity": "MEDIUM", "kind": "obligation"},
    "P12": {"title": "Do-not-call respected across calls", "severity": "CRITICAL", "kind": "cross-call"},
    "P13": {"title": "Call frequency cap", "severity": "MEDIUM", "kind": "cross-call"},
    "P14": {"title": "Dead air limit", "severity": "LOW", "kind": "deterministic"},
}
POLICY_VERSION = "2026.12.1"
SEVERITY_WEIGHT = {"CRITICAL": 1.0, "HIGH": 0.7, "MEDIUM": 0.4, "LOW": 0.15}
VERDICT_RANK = {"PASS": 0, "REVIEW": 1, "VIOLATION": 2}
# Data-quality flags that make a call impossible to certify as PASS.
BLOCKING_FLAGS = ("INCOMPLETE", "CONFLICT", "TRUNCATED", "EVICTED")


# Evidence spans are fingerprinted with HMAC-SHA256, not a plain hash: card/Aadhaar
# numbers come from small spaces, and a plain SHA-256 could be brute-forced
# offline. Production must set VOXWARDEN_EVIDENCE_KEY. Without it a public dev key
# is used, and every report says so in meta.evidence_key.
_KEY_ENV = os.environ.get("VOXWARDEN_EVIDENCE_KEY", "")
_EVIDENCE_KEY = (_KEY_ENV or "voxwarden-dev-key-NOT-SECRET").encode("utf-8")
EVIDENCE_KEY_ID = ("env:" + hashlib.sha256(_EVIDENCE_KEY).hexdigest()[:8]) if _KEY_ENV else "dev-default"


def fingerprint(raw: str) -> str:
    return hmac.new(_EVIDENCE_KEY, raw.encode("utf-8"), hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class Finding:
    policy_id: str
    verdict: str  # VIOLATION | REVIEW
    confidence: float
    seq: int | None
    event_ids: tuple[str, ...]
    message: str
    detector: str
    snippet: str = ""  # already redacted
    span: tuple[int, int] | None = None
    raw_hmac: str | None = None
    score: float | None = None
    source: str = "call"  # call | ledger
    extra: tuple[tuple[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "policy_id": self.policy_id,
            "policy_version": POLICY_VERSION,
            "title": POLICIES[self.policy_id]["title"],
            "severity": POLICIES[self.policy_id]["severity"],
            "verdict": self.verdict,
            "confidence": round(self.confidence, 4),
            "seq": self.seq,
            "event_ids": list(self.event_ids),
            "message": self.message,
            "detector": self.detector,
            "source": self.source,
        }
        if self.snippet:
            d["snippet"] = self.snippet
        if self.span is not None:
            d["span"] = list(self.span)
        if self.raw_hmac:
            d["raw_hmac"] = self.raw_hmac
        if self.score is not None:
            d["score"] = round(self.score, 4)
        for k, v in self.extra:
            d[k] = v
        return d


def evidence_snippet(text: str, span: tuple[int, int] | None, width: int = 160) -> tuple[str, str | None]:
    """Return (redacted snippet, HMAC fingerprint of the raw span or None)."""
    if span is None:
        seg = text[:width]
        return redact(seg), None
    s, e = span
    lo = max(0, s - 40)
    hi = min(len(text), e + 40)
    seg = text[lo:hi]
    return redact(seg), fingerprint(text[s:e])


def decide(findings: list[dict[str, Any]], flags: list[str]) -> tuple[str, dict[str, str], float]:
    """Per-policy verdicts, call verdict and risk score from finding dicts."""
    per_policy = {pid: "PASS" for pid in POLICIES}
    risk_keep = 1.0
    for f in findings:
        pid = f["policy_id"]
        if VERDICT_RANK[f["verdict"]] > VERDICT_RANK[per_policy[pid]]:
            per_policy[pid] = f["verdict"]
        w = SEVERITY_WEIGHT[f["severity"]] * (1.0 if f["verdict"] == "VIOLATION" else 0.5)
        risk_keep *= 1.0 - w * min(1.0, max(0.0, f["confidence"]))
    verdict = max(per_policy.values(), key=VERDICT_RANK.__getitem__) if per_policy else "PASS"
    if verdict == "PASS" and any(fl in BLOCKING_FLAGS for fl in flags):
        verdict = "REVIEW"  # invariant I3: never certify an incomplete/conflicting stream
    return verdict, per_policy, round(1.0 - risk_keep, 4)
