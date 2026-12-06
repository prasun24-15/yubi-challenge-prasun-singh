"""Cross-call customer ledger (P12 do-not-call, P13 frequency cap).

Design: the ledger stores *facts* per call (start time, direction, earliest
opt-out). Ledger findings for a call are a **pure function of the customer's
facts**. Whenever facts change (a call is finalized or re-evaluated), every
call of that customer is recomputed and the ones whose findings changed are
returned. So the final findings are the same whatever order the calls
arrive in (invariant I10). A late opt-out or a late-arriving earlier call is
applied retroactively.
"""
from __future__ import annotations

import bisect
from collections import OrderedDict
from dataclasses import dataclass

from .config import Config
from .findings import Finding


@dataclass(frozen=True)
class CallFacts:
    call_id: str
    start_ts: float
    direction: str
    optout: tuple[float, int, str] | None  # (ts, seq, event_id) earliest high-certainty opt-out
    optout_any: tuple[float, int, str] | None = None  # earliest opt-out of any certainty (review band)


class CustomerLedger:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.max_customers = int(cfg.limits["max_customers"])
        self.retention = float(cfg.timeouts["ledger_retention_s"])
        p12, p13 = cfg.policy("P12"), cfg.policy("P13")
        self.p12_on, self.p13_on = cfg.enabled("P12"), cfg.enabled("P13")
        self.grace = float(p12.get("grace_s", 3600))
        self.max_calls = int(p13.get("max_calls", 3))
        self.window = float(p13.get("window_s", 86400))
        # customer_id -> {call_id: CallFacts}
        self.customers: "OrderedDict[str, dict[str, CallFacts]]" = OrderedDict()
        # (customer_id, call_id) -> tuple of finding dicts (current ledger findings)
        self.current: dict[tuple[str, str], tuple[Finding, ...]] = {}
        self.evicted_customers = 0

    def update(self, customer_id: str, facts: CallFacts) -> dict[str, tuple[Finding, ...]]:
        """Insert/replace facts for a call. Returns {call_id: new_findings} for calls that changed."""
        calls = self.customers.get(customer_id)
        if calls is None:
            calls = self.customers[customer_id] = {}
            while len(self.customers) > self.max_customers:
                old_cust, old_calls = self.customers.popitem(last=False)
                for cid in old_calls:
                    self.current.pop((old_cust, cid), None)
                self.evicted_customers += 1
        else:
            self.customers.move_to_end(customer_id)
        calls[facts.call_id] = facts
        return self._recompute(customer_id)

    def findings_for(self, customer_id: str, call_id: str) -> tuple[Finding, ...]:
        return self.current.get((customer_id, call_id), ())

    def _recompute(self, customer_id: str) -> dict[str, tuple[Finding, ...]]:
        calls = self.customers[customer_id]
        changed: dict[str, tuple[Finding, ...]] = {}
        # Earliest opt-out across all calls (deterministic tie-break by tuple order, then call_id).
        optouts = sorted((f.optout, f.call_id) for f in calls.values() if f.optout is not None)
        earliest = optouts[0] if optouts else None
        unsure = sorted((f.optout_any, f.call_id) for f in calls.values() if f.optout_any is not None)
        outbound = sorted((f.start_ts, f.call_id) for f in calls.values() if f.direction == "outbound")
        starts = [s for s, _ in outbound]
        for f in calls.values():
            out: list[Finding] = []
            if f.direction == "outbound":
                dnc = self._dnc(f, [x for x in optouts if x[1] != f.call_id][:1], "VIOLATION") if self.p12_on else None
                if self.p12_on and dnc is None:
                    dnc = self._dnc(f, [x for x in unsure if x[1] != f.call_id][:1], "REVIEW")
                if dnc is not None:
                    out.append(dnc)
                if self.p13_on:
                    lo = bisect.bisect_right(starts, f.start_ts - self.window)
                    hi = bisect.bisect_right(starts, f.start_ts)
                    in_window = outbound[lo:hi]
                    if len(in_window) > self.max_calls:
                        ids = [c for _, c in in_window]
                        out.append(Finding(
                            policy_id="P13", verdict="VIOLATION", confidence=1.0, seq=0, event_ids=(),
                            message=f"{len(in_window)} outbound calls within {self.window / 3600:.0f}h "
                                    f"(cap {self.max_calls})",
                            detector="ledger", source="ledger",
                            extra=(("window_call_ids", ids[:20]),),
                        ))
            key = (customer_id, f.call_id)
            new = tuple(out)
            if self.current.get(key, ()) != new:
                if new:
                    self.current[key] = new
                else:
                    self.current.pop(key, None)
                changed[f.call_id] = new
        return changed

    def _dnc(self, f: CallFacts, earliest: list, verdict: str) -> Finding | None:
        if not earliest:
            return None
        (o_ts, o_seq, o_eid), o_call = earliest[0]
        if f.start_ts <= o_ts + self.grace:
            return None
        sure = "" if verdict == "VIOLATION" else " (opt-out detection was uncertain)"
        return Finding(
            policy_id="P12", verdict=verdict, confidence=1.0 if verdict == "VIOLATION" else 0.5, seq=0,
            event_ids=(o_eid,),
            message=f"Outbound call placed {f.start_ts - o_ts:.0f}s after customer opted out in call {o_call} "
                    f"(grace {self.grace:.0f}s){sure}",
            detector="ledger", source="ledger",
            extra=(("optout_call_id", o_call), ("optout_seq", o_seq)),
        )

    def prune(self, watermark: float) -> None:
        """Drop call facts older than retention. Opt-outs are kept as long as the customer is kept."""
        cutoff = watermark - self.retention
        for cust, calls in self.customers.items():
            stale = [cid for cid, f in calls.items() if f.start_ts < cutoff and f.optout_any is None]
            for cid in stale:
                del calls[cid]
                self.current.pop((cust, cid), None)
