"""Event model and strict validation.

Events are the only input to the auditor. Validation rejects anything that is
malformed. Rejected events go to the dead-letter list and are never evaluated.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

EVENT_TYPES = ("call_started", "utterance", "tool_call", "call_ended")
SPEAKERS = ("agent", "customer")
DIRECTIONS = ("outbound", "inbound")
MAX_ID_LEN = 128
MAX_SEQ = 1_000_000
# Accept event times between 2000-01-01 and 2100-01-01 (epoch seconds).
MIN_TS, MAX_TS = 946_684_800.0, 4_102_444_800.0


class ValidationError(ValueError):
    """Raised when a raw event does not satisfy the schema."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Event:
    event_id: str
    call_id: str
    customer_id: str
    seq: int
    ts: float
    type: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    truncated: bool = False

    def canonical(self) -> str:
        """Deterministic serialisation; used for conflict tie-breaks and hashing."""
        return json.dumps(
            {
                "event_id": self.event_id,
                "call_id": self.call_id,
                "customer_id": self.customer_id,
                "seq": self.seq,
                "ts": self.ts,
                "type": self.type,
                "payload": self.payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    @property
    def text(self) -> str:
        return self.payload.get("text", "") if self.type == "utterance" else ""

    @property
    def speaker(self) -> str | None:
        return self.payload.get("speaker") if self.type == "utterance" else None


def _req_id(obj: Mapping[str, Any], key: str) -> str:
    v = obj.get(key)
    if not isinstance(v, str) or not v:
        raise ValidationError("BAD_FIELD", f"{key} must be a non-empty string")
    if len(v) > MAX_ID_LEN:
        raise ValidationError("BAD_FIELD", f"{key} longer than {MAX_ID_LEN}")
    if not v.isprintable():
        raise ValidationError("BAD_FIELD", f"{key} contains non-printable characters")
    return v


def _req_num(obj: Mapping[str, Any], key: str) -> float:
    v = obj.get(key)
    # bool is a subclass of int; reject it explicitly.
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValidationError("BAD_FIELD", f"{key} must be a number")
    v = float(v)
    if not math.isfinite(v):
        raise ValidationError("BAD_FIELD", f"{key} must be finite")
    return v


def parse_event(obj: Any, max_text_chars: int = 2000) -> Event:
    """Validate a decoded JSON object and build an :class:`Event`.

    Raises :class:`ValidationError` with a machine-readable ``code``.
    """
    if not isinstance(obj, Mapping):
        raise ValidationError("NOT_OBJECT", type(obj).__name__)
    event_id = _req_id(obj, "event_id")
    call_id = _req_id(obj, "call_id")
    customer_id = _req_id(obj, "customer_id")
    seq_raw = obj.get("seq")
    if isinstance(seq_raw, bool) or not isinstance(seq_raw, int):
        raise ValidationError("BAD_FIELD", "seq must be an integer")
    if not 0 <= seq_raw <= MAX_SEQ:
        raise ValidationError("BAD_FIELD", f"seq out of range [0, {MAX_SEQ}]")
    ts = _req_num(obj, "ts")
    if not MIN_TS <= ts <= MAX_TS:
        raise ValidationError("BAD_FIELD", "ts outside plausible range")
    etype = obj.get("type")
    if etype not in EVENT_TYPES:
        raise ValidationError("BAD_TYPE", repr(etype)[:40])
    payload = obj.get("payload", {})
    if not isinstance(payload, Mapping):
        raise ValidationError("BAD_FIELD", "payload must be an object")

    clean: dict[str, Any] = {}
    truncated = False
    if etype == "call_started":
        if seq_raw != 0:
            raise ValidationError("BAD_SEQ", "call_started must have seq 0")
        direction = payload.get("direction", "outbound")
        if direction not in DIRECTIONS:
            raise ValidationError("BAD_FIELD", "direction")
        tz = payload.get("tz_offset_minutes", 0)
        if isinstance(tz, bool) or not isinstance(tz, int) or not -720 <= tz <= 840:
            raise ValidationError("BAD_FIELD", "tz_offset_minutes")
        clean = {
            "direction": direction,
            "tz_offset_minutes": tz,
            "agent_id": str(payload.get("agent_id", ""))[:MAX_ID_LEN],
            "campaign": str(payload.get("campaign", ""))[:64],
        }
    elif etype == "utterance":
        speaker = payload.get("speaker")
        if speaker not in SPEAKERS:
            raise ValidationError("BAD_FIELD", "speaker")
        text = payload.get("text")
        if not isinstance(text, str):
            raise ValidationError("BAD_FIELD", "text must be a string")
        if len(text) > max_text_chars:
            text = text[:max_text_chars]
            truncated = True
        ts_end = payload.get("ts_end", ts)
        if isinstance(ts_end, bool) or not isinstance(ts_end, (int, float)) or not math.isfinite(ts_end):
            raise ValidationError("BAD_FIELD", "ts_end")
        if ts_end < ts:
            raise ValidationError("BAD_FIELD", "ts_end before ts")
        clean = {"speaker": speaker, "text": text, "ts_end": float(ts_end)}
    elif etype == "tool_call":
        name = payload.get("name")
        if not isinstance(name, str) or not name or len(name) > 64:
            raise ValidationError("BAD_FIELD", "tool name")
        result = payload.get("result", "")
        if not isinstance(result, str) or len(result) > 64:
            raise ValidationError("BAD_FIELD", "tool result")
        clean = {"name": name, "result": result}
    else:  # call_ended
        reason = payload.get("reason", "")
        clean = {"reason": str(reason)[:64]}

    return Event(event_id, call_id, customer_id, seq_raw, ts, etype, clean, truncated)


def parse_line(line: str, max_text_chars: int = 2000) -> Event:
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValidationError("BAD_JSON", str(exc)[:80]) from None
    return parse_event(obj, max_text_chars)


def event_to_dict(ev: Event) -> dict[str, Any]:
    return {
        "event_id": ev.event_id,
        "call_id": ev.call_id,
        "customer_id": ev.customer_id,
        "seq": ev.seq,
        "ts": ev.ts,
        "type": ev.type,
        "payload": dict(ev.payload),
    }
