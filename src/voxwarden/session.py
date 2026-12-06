"""CallSession: runs one call's ordered events through its monitor set."""
from __future__ import annotations

from collections import Counter

from .config import Config
from .events import Event
from .findings import Finding
from .nlp.model import Classifier
from .nlp.normalize import normalize_for_model
from .policies import ObligationMonitor, build_monitors


class CallSession:
    def __init__(self, cfg: Config, clf: Classifier | None):
        self.cfg = cfg
        self.clf = clf
        self.monitors = build_monitors(cfg)
        self.findings: list[Finding] = []
        self.suppressed: Counter = Counter()
        self._per_policy: Counter = Counter()
        self.max_per_policy = int(cfg.limits["max_findings_per_policy"])
        self.agent_turns = 0
        self.customer_turns = 0
        self.verified = False
        self.start_ts: float | None = None
        self.direction: str | None = None
        self.scores: dict[str, tuple[float, str]] = {}
        self.norm_text = ""
        self.last_seq = -1
        self.n_processed = 0
        self.gaps = 0  # number of seq gaps seen so far (only in forced/incomplete evaluation)

    def process(self, ev: Event) -> list[Finding]:
        if ev.seq <= self.last_seq:  # defensive: the sequencer guarantees strictly increasing seq
            raise AssertionError(f"non-monotonic seq {ev.seq} after {self.last_seq}")
        if ev.seq != self.last_seq + 1:
            self.gaps += 1
        self.last_seq = ev.seq
        self.n_processed += 1
        self.scores = {}
        self.norm_text = ""
        if ev.type == "call_started":
            self.start_ts = ev.ts
            self.direction = ev.payload.get("direction")
        elif ev.type == "utterance":
            if ev.speaker == "agent":
                self.agent_turns += 1
            else:
                self.customer_turns += 1
            self.norm_text = normalize_for_model(ev.text)
            if self.clf is not None:
                self.scores = self.clf.score(ev.speaker, ev.text, self.norm_text)
        elif ev.type == "tool_call" and ev.payload.get("name") == "verify_identity":
            if ev.payload.get("result") == "success":
                self.verified = True
        new: list[Finding] = []
        for m in self.monitors:
            for f in m.on_event(ev, self):
                new.append(f)
        return self._keep(new)

    def finish(self, complete: bool) -> list[Finding]:
        new: list[Finding] = []
        for m in self.monitors:
            new.extend(m.on_end(self, complete))
        return self._keep(new)

    def _keep(self, new: list[Finding]) -> list[Finding]:
        kept = []
        for f in new:
            if self._per_policy[f.policy_id] >= self.max_per_policy:
                self.suppressed[f.policy_id] += 1
                continue
            self._per_policy[f.policy_id] += 1
            self.findings.append(f)
            kept.append(f)
        return kept

    def optout_facts(self) -> tuple[tuple[float, int, str] | None, tuple[float, int, str] | None]:
        """(earliest high-certainty opt-out, earliest opt-out of any certainty) as (ts, seq, event_id)."""
        for m in self.monitors:
            if isinstance(m, ObligationMonitor) and m.pid == "P09":
                highs = [(t, s, e) for (t, s, e, c) in m.triggers if c == "high"]
                anys = [(t, s, e) for (t, s, e, c) in m.triggers]
                return (min(highs) if highs else None, min(anys) if anys else None)
        return None, None
