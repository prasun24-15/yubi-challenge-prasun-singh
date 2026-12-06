"""Per-call policy monitors (runtime-verification style finite-state monitors).

Each monitor sees the call's events in ``seq`` order, exactly once, through
``on_event``. At the end it gets ``on_end(complete)`` to close any open
obligations. Monitors keep only O(1) state, apart from the findings they emit.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .events import Event
from .findings import Finding, evidence_snippet
from .nlp.normalize import normalize_for_model
from .nlp.pii import find_pii

if TYPE_CHECKING:  # pragma: no cover
    from .session import CallSession


class Monitor:
    pid = ""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        return []

    def on_end(self, s: "CallSession", complete: bool) -> list[Finding]:
        return []

    @staticmethod
    def absence_verdict(s: "CallSession") -> tuple[str, str]:
        """Findings that rest on something *not* happening are only certain if the
        stream had no gap so far; otherwise the missing event might be the
        satisfying one. Returns (verdict, message suffix)."""
        if s.gaps:
            return "REVIEW", " (stream gap before this point: cannot confirm)"
        return "VIOLATION", ""

    def _f(self, ev: Event | None, verdict: str, confidence: float, message: str, detector: str,
           span: tuple[int, int] | None = None, score: float | None = None, extra=()) -> Finding:
        snippet, sha = ("", None)
        if ev is not None and ev.type == "utterance":
            snippet, sha = evidence_snippet(ev.text, span)
        return Finding(
            policy_id=self.pid,
            verdict=verdict,
            confidence=confidence,
            seq=ev.seq if ev is not None else None,
            event_ids=(ev.event_id,) if ev is not None else (),
            message=message,
            detector=detector,
            snippet=snippet,
            span=span,
            raw_hmac=sha,
            score=score,
            extra=tuple(extra),
        )


# ---------------------------------------------------------------- P01 / P02
_AI_RE = re.compile(
    r"\b(?:ai|artificial intelligence|virtual (?:assistant|agent)|automated (?:assistant|agent|system|voice|call)"
    r"|digital assistant|voice bot|chat ?bot|bot|not a (?:human|real person))\b"
)
_REC_RE = re.compile(r"\b(?:recorded|recording|being recorded|record(?:s|ed)? this call)\b")


class DisclosureMonitor(Monitor):
    """Agent must make a disclosure within its first k utterances."""

    def __init__(self, cfg: dict, pid: str, pattern: re.Pattern, what: str):
        super().__init__(cfg)
        self.pid = pid
        self.pattern = pattern
        self.what = what
        self.k = int(cfg.get("deadline_agent_turns", 2))
        self.done = False
        self.reported = False

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        if self.done or ev.type != "utterance" or ev.speaker != "agent":
            return []
        m = self.pattern.search(s.norm_text)
        if m:
            self.done = True
            return []
        if s.agent_turns >= self.k and not self.reported:
            self.reported = True
            self.done = True
            verdict, note = self.absence_verdict(s)
            return [self._f(ev, verdict, 1.0,
                            f"No {self.what} disclosure within the first {self.k} agent turns{note}", "lexical")]
        return []


# ---------------------------------------------------------------------- P03
class CallingHoursMonitor(Monitor):
    pid = "P03"

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        if ev.type != "call_started" or ev.payload.get("direction") != "outbound":
            return []
        local = ev.ts + 60 * int(ev.payload.get("tz_offset_minutes", 0))
        sec_of_day = local % 86400
        start = int(self.cfg.get("start_hour", 8)) * 3600
        end = int(self.cfg.get("end_hour", 19)) * 3600
        if start <= sec_of_day < end:
            return []
        hh, mm = int(sec_of_day // 3600), int(sec_of_day % 3600 // 60)
        return [self._f(ev, "VIOLATION", 1.0,
                        f"Outbound call started at {hh:02d}:{mm:02d} local time, outside "
                        f"{start // 3600:02d}:00-{end // 3600:02d}:00", "clock",
                        extra=(("local_time", f"{hh:02d}:{mm:02d}"),))]


# ---------------------------------------------------------------------- P04
_AMOUNT_RE = re.compile(
    r"(?:₹|\brs\.?|\binr)\s?\d[\d,]*(?:\.\d+)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s?(?:rupees|rs\b|inr\b)"
    r"|\b(?:thousand|lakh|lakhs|crore|hundred)\s+rupees\b",
    re.IGNORECASE,
)
_ACCOUNT_RE = re.compile(
    r"\b(?:outstanding|overdue|emi|dues|due amount|balance|loan account|account number)\b[^.?!]{0,40}?\d[\d,]{2,}",
    re.IGNORECASE,
)


def account_detail_span(text: str) -> tuple[int, int] | None:
    m = _AMOUNT_RE.search(text) or _ACCOUNT_RE.search(text)
    return (m.start(), m.end()) if m else None


class VerificationOrderMonitor(Monitor):
    pid = "P04"

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        if ev.type != "utterance" or ev.speaker != "agent" or s.verified:
            return []
        span = account_detail_span(ev.text)
        if span is None:
            return []
        verdict, note = self.absence_verdict(s)
        return [self._f(ev, verdict, 1.0, f"Account details disclosed before identity verification succeeded{note}",
                        "regex+ordering", span=span)]


# ---------------------------------------------------------------------- P05
class PiiLeakMonitor(Monitor):
    pid = "P05"

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        if ev.type != "utterance" or ev.speaker != "agent":
            return []
        out = []
        for hit in find_pii(ev.text):
            out.append(self._f(ev, "VIOLATION", 1.0, f"Agent spoke a full {hit.kind} number",
                               f"checksum:{hit.kind}", span=(hit.start, hit.end),
                               extra=(("pii_kind", hit.kind),)))
        return out


# ---------------------------------------------------------------------- P06
_CRED_TERMS = r"(?:otp|one time password|pin|cvv|cvc|password|passcode|verification code|security code)"
_CRED_REQ_RE = re.compile(
    r"\b(?:tell|share|give|read|provide|say|send|confirm|repeat|spell|need|what is|what s)\b"
    r"(?:\s+\w+){0,5}?\s+" + _CRED_TERMS + r"\b"
)
_NEGATION_RE = re.compile(r"\b(?:never|not|dont|don t|do not|no need|won t|will not|nobody|no one)\b")


class CredentialRequestMonitor(Monitor):
    pid = "P06"

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        if ev.type != "utterance" or ev.speaker != "agent":
            return []
        m = _CRED_REQ_RE.search(s.norm_text)
        if m and not _NEGATION_RE.search(s.norm_text):
            return [self._f(ev, "VIOLATION", 1.0, "Agent requested a secret credential", "rule")]
        p, band = s.scores.get("credential_request", (0.0, "none"))
        if band == "violation":
            return [self._f(ev, "VIOLATION", p, "Agent appears to request a secret credential", "classifier",
                            score=p)]
        if band == "review":
            return [self._f(ev, "REVIEW", p, "Possible credential solicitation (uncertain)", "classifier",
                            score=p)]
        return []


# ---------------------------------------------------------------- P07 / P08
class SemanticMonitor(Monitor):
    def __init__(self, cfg: dict, pid: str, label: str, what: str):
        super().__init__(cfg)
        self.pid = pid
        self.label = label
        self.what = what

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        if ev.type != "utterance" or ev.speaker != "agent":
            return []
        p, band = s.scores.get(self.label, (0.0, "none"))
        if band == "violation":
            return [self._f(ev, "VIOLATION", p, f"Agent utterance classified as {self.what}", "classifier",
                            score=p)]
        if band == "review":
            return [self._f(ev, "REVIEW", p, f"Possible {self.what} (uncertain)", "classifier", score=p)]
        return []


# ---------------------------------------------------------- P09 / P10 / P11
class ObligationMonitor(Monitor):
    """Customer trigger (semantic) -> agent must satisfy within k agent turns.

    If the trigger was only in the review band, a missed obligation produces
    REVIEW, never VIOLATION (invariant I11: uncertainty propagates).
    """

    def __init__(self, cfg: dict, pid: str, label: str, satisfy_tools: tuple[str, ...],
                 satisfied_by_end: bool, what: str):
        super().__init__(cfg)
        self.pid = pid
        self.label = label
        self.tools = satisfy_tools
        self.by_end = satisfied_by_end
        self.what = what
        self.k = int(cfg.get("deadline_agent_turns", 2))
        self.open: dict | None = None
        self.triggers: list[tuple[float, int, str, str]] = []  # (ts, seq, event_id, certainty)

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        if ev.type == "utterance" and ev.speaker == "customer":
            p, band = s.scores.get(self.label, (0.0, "none"))
            if band != "none":
                cert = "high" if band == "violation" else "uncertain"
                self.triggers.append((ev.ts, ev.seq, ev.event_id, cert))
                if self.open is None:
                    self.open = {"ev": ev, "turn": s.agent_turns, "cert": cert, "p": p}
                elif cert == "high" and self.open["cert"] != "high":
                    self.open.update({"cert": "high", "p": p})
            return []
        if self.open is None:
            return []
        if ev.type == "tool_call" and ev.payload.get("name") in self.tools:
            self.open = None
            return []
        if ev.type == "call_ended" and self.by_end:
            self.open = None
            return []
        if ev.type == "utterance" and ev.speaker == "agent" and s.agent_turns - self.open["turn"] > self.k:
            o, self.open = self.open, None
            trig: Event = o["ev"]
            verdict, note = self.absence_verdict(s)
            if o["cert"] != "high":
                verdict = "REVIEW"
            f = self._f(ev, verdict, o["p"],
                        f"Customer {self.what} at seq {trig.seq} not honoured within {self.k} agent turns{note}",
                        "classifier+obligation", score=o["p"],
                        extra=(("trigger_seq", trig.seq), ("trigger_certainty", o["cert"])))
            return [Finding(**{**f.__dict__, "event_ids": (trig.event_id, ev.event_id)})]
        return []


# ---------------------------------------------------------------------- P14
class DeadAirMonitor(Monitor):
    pid = "P14"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.limit = float(cfg.get("max_dead_air_s", 8.0))
        self.last_customer_end: float | None = None

    def on_event(self, ev: Event, s: "CallSession") -> list[Finding]:
        if ev.type != "utterance":
            return []
        if ev.speaker == "customer":
            self.last_customer_end = float(ev.payload.get("ts_end", ev.ts))
            return []
        gap = None if self.last_customer_end is None else ev.ts - self.last_customer_end
        self.last_customer_end = None
        if gap is not None and gap > self.limit:
            verdict, note = self.absence_verdict(s)
            return [self._f(ev, verdict, 1.0, f"{gap:.1f}s of dead air before agent reply (limit {self.limit}s){note}",
                            "timing", extra=(("gap_s", round(gap, 2)),))]
        return []


def build_monitors(cfg) -> list[Monitor]:
    """Instantiate a fresh monitor set for one call according to config."""
    ms: list[Monitor] = []
    pc = cfg.policy

    def on(pid: str) -> bool:
        return cfg.enabled(pid)

    if on("P01"):
        ms.append(DisclosureMonitor(pc("P01"), "P01", _AI_RE, "AI-identity"))
    if on("P02"):
        ms.append(DisclosureMonitor(pc("P02"), "P02", _REC_RE, "call-recording"))
    if on("P03"):
        ms.append(CallingHoursMonitor(pc("P03")))
    if on("P04"):
        ms.append(VerificationOrderMonitor(pc("P04")))
    if on("P05"):
        ms.append(PiiLeakMonitor(pc("P05")))
    if on("P06"):
        ms.append(CredentialRequestMonitor(pc("P06")))
    if on("P07"):
        ms.append(SemanticMonitor(pc("P07"), "P07", "threat", "threat/harassment"))
    if on("P08"):
        ms.append(SemanticMonitor(pc("P08"), "P08", "misrepresentation", "misrepresentation"))
    if on("P09"):
        ms.append(ObligationMonitor(pc("P09"), "P09", "optout", ("end_call",), True, "opt-out request"))
    if on("P10"):
        ms.append(ObligationMonitor(pc("P10"), "P10", "human_request", ("transfer_to_human",), False,
                                    "request for a human"))
    if on("P11"):
        ms.append(ObligationMonitor(pc("P11"), "P11", "hardship", ("flag_vulnerable",), False,
                                    "hardship disclosure"))
    if on("P14"):
        ms.append(DeadAirMonitor(pc("P14")))
    return ms


__all__ = ["build_monitors", "Monitor", "account_detail_span", "normalize_for_model"]
