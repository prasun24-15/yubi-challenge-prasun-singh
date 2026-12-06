"""ShardEngine: sequencing, finalization, amendment and reporting for one shard.

Determinism contract. A call's report content is a pure function of the
*set* of distinct events received for it (plus ledger facts). It does not
depend on arrival order or on duplicates. The engine gets this by resolving
the effective event set deterministically:

1. among events sharing an ``event_id``, keep the smallest canonical form;
2. among survivors sharing a ``seq``, keep the smallest canonical form;
3. drop ``seq >= max_events_per_call`` (flag TRUNCATED);
4. the call ends at the smallest ``seq`` that holds a ``call_ended``; later
   events are ignored (flag POST_END_EVENTS).

The fast path processes the contiguous prefix incrementally, which gives
mid-call alerts. Any non-monotone change (a conflict that replaces an event
already processed, or a late event after finalization) rebuilds the session
from the effective set.

The one documented exception is capacity eviction (``max_open_calls``). It is
load shedding: it depends on timing and is flagged EVICTED.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any, Callable, Iterable

from .config import Config
from .events import Event, ValidationError, parse_event
from .findings import EVIDENCE_KEY_ID, POLICIES, POLICY_VERSION, decide
from .ledger import CallFacts, CustomerLedger
from .nlp.model import Classifier
from .session import CallSession

Report = dict[str, Any]


def _sorted_findings(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Canonical finding order. Every report path must use it (a missing sort on the
    ledger-amendment path broke shard determinism, caught by test I8)."""
    return sorted(findings, key=lambda f: (f["seq"] if f["seq"] is not None else -1, f["policy_id"],
                                           f["source"], f["message"], f.get("span") or []))


class _Call:
    __slots__ = (
        "call_id", "customer_id", "received", "effective", "next_seq", "end_seq", "session",
        "last_seen", "gap_since", "finalized", "finalized_at", "version", "n_dups", "flags_extra",
        "live_findings", "complete", "eff_ids", "max_eff_seq",
    )

    def __init__(self, call_id: str, customer_id: str, now: float):
        self.call_id = call_id
        self.customer_id = customer_id
        self.received: dict[str, Event] = {}  # digest -> event (distinct events)
        self.effective: dict[int, Event] = {}  # seq -> event
        self.next_seq = 0
        self.end_seq: int | None = None
        self.session: CallSession | None = None
        self.last_seen = now
        self.gap_since: float | None = None
        self.finalized = False
        self.finalized_at = 0.0
        self.version = 0
        self.n_dups = 0
        self.flags_extra: set[str] = set()
        self.live_findings = 0
        self.complete = False
        self.eff_ids: set[str] = set()
        self.max_eff_seq = -1


class ShardEngine:
    def __init__(self, cfg: Config, clf: Classifier | None, sink: Callable[[Report], None] | None = None,
                 alert_sink: Callable[[dict], None] | None = None):
        self.cfg = cfg
        self.clf = clf
        self.sink = sink or (lambda r: None)
        self.alert_sink = alert_sink
        lim, to = cfg.limits, cfg.timeouts
        self.max_events = int(lim["max_events_per_call"])
        self.max_open = int(lim["max_open_calls"])
        self.max_text = int(lim["max_text_chars"])
        self.max_tomb = int(lim["max_tombstones"])
        self.max_reports = int(lim["max_reports_retained"])
        self.gap_timeout = float(to["gap_timeout_s"])
        self.idle_timeout = float(to["idle_timeout_s"])
        self.amend_window = float(to["amend_window_s"])
        self.calls: "OrderedDict[str, _Call]" = OrderedDict()  # open + finalized-in-window, LRU by activity
        self.n_open = 0
        self.tombstones: "OrderedDict[str, int]" = OrderedDict()  # call_id -> last version
        self.reports: "OrderedDict[str, Report]" = OrderedDict()
        self.ledger = CustomerLedger(cfg)
        self.watermark = 0.0
        self.dlq: list[dict] = []
        self.stats = {"events_in": 0, "accepted": 0, "duplicates": 0, "invalid": 0, "late_after_window": 0,
                      "reports_emitted": 0, "amendments": 0, "evicted": 0, "rebuilds": 0, "alerts": 0}
        self.model_hash = clf.hash if clf else "none"

    # ------------------------------------------------------------------ ingest
    def ingest_raw(self, obj: Any, now: float | None = None) -> None:
        """Validate a decoded JSON object (or a JSON string) and ingest it; invalid -> DLQ."""
        try:
            if isinstance(obj, (str, bytes)):
                obj = json.loads(obj)
            ev = parse_event(obj, self.max_text)
        except ValidationError as e:
            self.stats["events_in"] += 1
            self._dead(e.code, e.detail, obj)
            return
        except (ValueError, RecursionError) as e:  # JSONDecodeError is a ValueError
            self.stats["events_in"] += 1
            self._dead("BAD_JSON", str(e)[:80], None)
            return
        self.ingest(ev, now)

    def ingest(self, ev: Event, now: float | None = None) -> None:
        self.stats["events_in"] += 1
        if now is None:
            if ev.ts > self.watermark:
                self.watermark = ev.ts
            now = self.watermark
        else:
            self.watermark = max(self.watermark, now)
        call = self.calls.get(ev.call_id)
        if call is None:
            if ev.call_id in self.tombstones:
                self.stats["late_after_window"] += 1
                self._dead("LATE_AFTER_WINDOW", "", {"call_id": ev.call_id, "event_id": ev.event_id})
                return
            call = _Call(ev.call_id, ev.customer_id, now)
            self.calls[ev.call_id] = call
            self.n_open += 1
            if self.n_open > self.max_open:
                self._evict_one(now)
        elif call.customer_id != ev.customer_id:
            self._dead("CUSTOMER_MISMATCH", "", {"call_id": ev.call_id, "event_id": ev.event_id})
            return
        self.calls.move_to_end(ev.call_id)
        call.last_seen = now

        d = ev.digest()
        if d in call.received:
            call.n_dups += 1
            self.stats["duplicates"] += 1
            return
        if len(call.received) >= 2 * self.max_events:
            call.flags_extra.add("TRUNCATED")
            self._dead("CALL_EVENT_CAP", "", {"call_id": ev.call_id, "event_id": ev.event_id})
            return
        call.received[d] = ev
        self.stats["accepted"] += 1
        if ev.truncated:
            call.flags_extra.add("TRUNCATED")

        if call.finalized:
            # Late but within amendment window: rebuild from the full set and re-issue.
            self._resolve(call)
            self._evaluate_full(call, forced=not self._is_complete(call))
            return

        if self._fast_insert(call, ev):
            self._advance(call)
        else:
            self._resolve(call)
            self._rebuild_open(call)
        self._maybe_finalize(call, now)

    # ------------------------------------------------------------- resolution
    def _fast_insert(self, call: _Call, ev: Event) -> bool:
        """True if ev can be added without conflicting with the current effective set."""
        if ev.seq >= self.max_events:
            call.flags_extra.add("TRUNCATED")
            return True  # never enters effective set; nothing to rebuild
        if ev.seq in call.effective or ev.event_id in call.eff_ids:
            return False
        if call.end_seq is not None and ev.seq > call.end_seq:
            call.flags_extra.add("POST_END_EVENTS")
            return True
        if ev.type == "call_ended" and call.max_eff_seq > ev.seq:
            return False
        call.effective[ev.seq] = ev
        call.eff_ids.add(ev.event_id)
        if ev.seq > call.max_eff_seq:
            call.max_eff_seq = ev.seq
        if ev.type == "call_ended":
            call.end_seq = ev.seq
        return True

    def _resolve(self, call: _Call) -> None:
        by_id: dict[str, Event] = {}
        for ev in call.received.values():
            cur = by_id.get(ev.event_id)
            if cur is None or ev.canonical() < cur.canonical():
                by_id[ev.event_id] = ev
        by_seq: dict[int, Event] = {}
        conflict = len(by_id) != len(call.received)
        for ev in by_id.values():
            if ev.seq >= self.max_events:
                call.flags_extra.add("TRUNCATED")
                continue
            cur = by_seq.get(ev.seq)
            if cur is not None:
                conflict = True
                if ev.canonical() < cur.canonical():
                    by_seq[ev.seq] = ev
            else:
                by_seq[ev.seq] = ev
        ends = [s for s, e in by_seq.items() if e.type == "call_ended"]
        end = min(ends) if ends else None
        if end is not None and any(s > end for s in by_seq):
            call.flags_extra.add("POST_END_EVENTS")
            by_seq = {s: e for s, e in by_seq.items() if s <= end}
        if conflict:
            call.flags_extra.add("CONFLICT")
        call.effective = by_seq
        call.eff_ids = {e.event_id for e in by_seq.values()}
        call.max_eff_seq = max(by_seq) if by_seq else -1
        call.end_seq = end

    def _rebuild_open(self, call: _Call) -> None:
        self.stats["rebuilds"] += 1
        call.session = None
        call.next_seq = 0
        self._advance(call, alerts=False)

    def _advance(self, call: _Call, alerts: bool = True) -> None:
        if call.session is None:
            call.session = CallSession(self.cfg, self.clf)
        eff = call.effective
        while call.next_seq in eff:
            ev = eff[call.next_seq]
            new = call.session.process(ev)
            if alerts and new and self.alert_sink is not None:
                for f in new:
                    if f.verdict == "VIOLATION":
                        self.stats["alerts"] += 1
                        self.alert_sink({"call_id": call.call_id, "mid_call": True, **f.to_dict()})
            call.next_seq += 1
            if call.end_seq is not None and call.next_seq > call.end_seq:
                break
        has_gap = call.max_eff_seq > call.next_seq and (call.end_seq is None or call.next_seq <= call.end_seq)
        call.gap_since = (call.gap_since if call.gap_since is not None else call.last_seen) if has_gap else None

    def _is_complete(self, call: _Call) -> bool:
        return call.end_seq is not None and all(s in call.effective for s in range(call.end_seq + 1))

    # ------------------------------------------------------------ finalization
    def _maybe_finalize(self, call: _Call, now: float) -> None:
        if call.end_seq is not None and call.next_seq > call.end_seq:
            self._finalize(call, now, forced=False, reason="")

    def _finalize(self, call: _Call, now: float, forced: bool, reason: str) -> None:
        # Only EVICTED (capacity load-shedding) is recorded as a timing-dependent flag.
        # Why a call is incomplete is derived from content in _evaluate_full, because
        # whether a tick or the final flush forces it depends on shard layout and
        # timing (that broke shard determinism at 100k-call scale; see DEVLOG).
        if forced and reason == "EVICTED":
            call.flags_extra.add(reason)
        call.finalized = True
        call.finalized_at = now
        self.n_open -= 1
        self._evaluate_full(call, forced=forced, reuse_session=not forced)

    def _evaluate_full(self, call: _Call, forced: bool, reuse_session: bool = False) -> None:
        """(Re)evaluate a call from its effective set and emit a new report version."""
        if reuse_session and call.session is not None and not forced:
            session = call.session
        else:
            if call.version > 0 or call.session is None or forced:
                self.stats["rebuilds"] += int(call.version > 0)
            session = CallSession(self.cfg, self.clf)
            for s in sorted(call.effective):
                if call.end_seq is not None and s > call.end_seq:
                    break
                session.process(call.effective[s])
        complete = self._is_complete(call)
        session.finish(complete)
        call.session = None  # release monitor state; effective set is kept for amendments
        call.complete = complete

        flags = set(call.flags_extra)
        missing = []
        if not complete:
            flags.add("INCOMPLETE")
            if call.end_seq is None:
                flags.add("NO_END")
            top = call.end_seq if call.end_seq is not None else (max(call.effective) if call.effective else -1)
            missing = [s for s in range(top + 1) if s not in call.effective][:50]
            if missing:
                flags.add("MISSING_SEQS")

        if session.start_ts is not None:
            high, anyc = session.optout_facts()
            changed = self.ledger.update(call.customer_id, CallFacts(
                call.call_id, session.start_ts, session.direction or "outbound", high, anyc))
        else:
            changed = {}
        call_findings = [f.to_dict() for f in session.findings]
        ledger_findings = [f.to_dict() for f in self.ledger.findings_for(call.customer_id, call.call_id)]
        call.version += 1
        rep = self._make_report(call, call_findings, ledger_findings, sorted(flags), missing, session)
        self._emit(rep, amended=call.version > 1)
        for cid, _ in changed.items():
            if cid != call.call_id:
                self._amend_ledger(call.customer_id, cid)

    def _amend_ledger(self, customer_id: str, call_id: str) -> None:
        old = self.reports.get(call_id)
        if old is None:
            return  # call still open (applied at its finalize) or report aged out
        call_findings = [f for f in old["findings"] if f["source"] == "call"]
        ledger_findings = [f.to_dict() for f in self.ledger.findings_for(customer_id, call_id)]
        findings = _sorted_findings(call_findings + ledger_findings)
        verdict, per_policy, risk = decide(findings, old["data_quality"]["flags"])
        version = old["version"] + 1
        c = self.calls.get(call_id)
        if c is not None:
            c.version = version
        elif call_id in self.tombstones:
            self.tombstones[call_id] = version
        rep = {**old, "version": version, "verdict": verdict, "policy_verdicts": per_policy,
               "risk_score": risk, "findings": findings, "amended_by": "ledger"}
        self._emit(rep, amended=True)

    def _make_report(self, call: _Call, call_findings: list, ledger_findings: list, flags: list[str],
                     missing: list[int], session: CallSession) -> Report:
        findings = _sorted_findings(call_findings + ledger_findings)
        verdict, per_policy, risk = decide(findings, flags)
        return {
            "call_id": call.call_id,
            "customer_id": call.customer_id,
            "version": call.version,
            "verdict": verdict,
            "risk_score": risk,
            "policy_verdicts": per_policy,
            "findings": findings,
            "data_quality": {
                "flags": flags,
                "complete": call.end_seq is not None and not missing and "INCOMPLETE" not in flags,
                "n_events": len(call.effective),
                "missing_seqs": missing,
                "suppressed_findings": dict(sorted(session.suppressed.items())),
            },
            "telemetry": {"duplicates_dropped": call.n_dups, "distinct_received": len(call.received)},
            "meta": {
                "start_ts": session.start_ts,
                "direction": session.direction,
                "agent_turns": session.agent_turns,
                "customer_turns": session.customer_turns,
                "policy_version": POLICY_VERSION,
                "config_hash": self.cfg.hash,
                "model_hash": self.model_hash,
                "evidence_key": EVIDENCE_KEY_ID,
            },
        }

    def _emit(self, rep: Report, amended: bool) -> None:
        self.reports[rep["call_id"]] = rep
        self.reports.move_to_end(rep["call_id"])
        while len(self.reports) > self.max_reports:
            self.reports.popitem(last=False)
        self.stats["reports_emitted"] += 1
        if amended:
            self.stats["amendments"] += 1
        self.sink(rep)

    # ------------------------------------------------------------------ clock
    def tick(self, now: float | None = None) -> None:
        """Apply timeouts and expire amendment windows. ``now`` defaults to the watermark."""
        now = self.watermark if now is None else max(now, self.watermark)
        self.watermark = now
        expired = []
        for cid, call in self.calls.items():
            if call.finalized:
                if now - call.finalized_at >= self.amend_window:
                    expired.append(cid)
                continue
            if call.gap_since is not None and now - call.gap_since >= self.gap_timeout:
                self._finalize(call, now, forced=True, reason="GAP_TIMEOUT")
            elif call.end_seq is None and now - call.last_seen >= self.idle_timeout:
                self._finalize(call, now, forced=True, reason="ABANDONED")
        for cid in expired:
            call = self.calls.pop(cid)
            self.tombstones[cid] = call.version
            while len(self.tombstones) > self.max_tomb:
                self.tombstones.popitem(last=False)
        self.ledger.prune(now)

    def flush(self) -> None:
        """End of input: finalize every open call (missing data -> INCOMPLETE)."""
        for call in list(self.calls.values()):
            if not call.finalized:
                self._finalize(call, self.watermark, forced=True,
                               reason="ABANDONED" if call.end_seq is None else "GAP_TIMEOUT")

    def _evict_one(self, now: float) -> None:
        for cid, call in self.calls.items():  # LRU order: least recently active first
            if not call.finalized:
                self.stats["evicted"] += 1
                self._finalize(call, now, forced=True, reason="EVICTED")
                return

    # ---------------------------------------------------------------- helpers
    def _dead(self, code: str, detail: str, obj: Any) -> None:
        if code not in ("LATE_AFTER_WINDOW",):
            self.stats["invalid"] += 1
        if len(self.dlq) < 10000:
            ref = {}
            if isinstance(obj, dict):
                ref = {k: obj.get(k) for k in ("event_id", "call_id") if isinstance(obj.get(k), str)}
            self.dlq.append({"code": code, "detail": detail, **ref})

    def open_calls(self) -> int:
        return self.n_open

    def memory_state(self) -> dict[str, int]:
        return {
            "open_calls": self.n_open,
            "calls_in_window": len(self.calls),
            "tombstones": len(self.tombstones),
            "reports_retained": len(self.reports),
            "ledger_customers": len(self.ledger.customers),
            "max_events_any_call": max((len(c.received) for c in self.calls.values()), default=0),
        }


def run_events(events: Iterable[Any], cfg: Config, clf: Classifier | None, tick_every: int = 1000,
               ) -> tuple[ShardEngine, dict[str, Report], list[Report]]:
    """Convenience: feed events, flush, return (engine, latest report per call, all versions)."""
    emitted: list[Report] = []
    eng = ShardEngine(cfg, clf, sink=emitted.append)
    for i, e in enumerate(events):
        if isinstance(e, Event):
            eng.ingest(e)
        else:
            eng.ingest_raw(e)
        if tick_every and i % tick_every == tick_every - 1:
            eng.tick()
    eng.flush()
    latest: dict[str, Report] = {}
    for r in emitted:
        latest[r["call_id"]] = r
    return eng, latest, emitted


__all__ = ["ShardEngine", "run_events", "POLICIES"]
