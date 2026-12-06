"""Synthetic labelled call-stream generator with transport faults.

SYNTHETIC DATA. It produces (a) a stream of raw JSON events as a voice-agent
platform might emit them, with duplicates, reordering, drops and malformed
lines, and (b) call-level ground truth for every policy, known by
construction. Semantic utterances come from the phrase families of the
requested split, so evaluation on ``split="test"`` uses phrasings the
classifier never saw.

The cross-call ground truth (P12/P13) is computed by a separate, simple
oracle (``_oracle_cross_call``). It is written independently of
``voxwarden.ledger``.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from ..nlp.pii import luhn_check_digit, verhoeff_check_digit
from . import corpus as C

POLICY_IDS = [f"P{i:02d}" for i in range(1, 15)]
DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
DAY0 = 1_764_892_800  # 2025-12-05 00:00:00 UTC (synthetic timeline anchor)


@dataclass
class GenConfig:
    n_calls: int = 3000
    seed: int = 1
    split: str = "test"  # phrase families for semantic content: "dev" or "test"
    calls_per_customer: float = 1.6
    days: float = 1.0
    p_inbound: float = 0.1
    p_hours: float = 0.03
    p_no_ai: float = 0.04
    p_no_rec: float = 0.04
    p_preverify: float = 0.04
    p_verify_fail: float = 0.05
    p_pii: float = 0.03
    p_cred: float = 0.03
    p_threat: float = 0.03
    p_misrep: float = 0.03
    p_optout: float = 0.05
    p_human: float = 0.05
    p_hardship: float = 0.05
    p_noncomply: float = 0.35
    p_deadair: float = 0.03
    p_hard_negative: float = 0.15
    # transport faults
    p_dup: float = 0.05
    jitter_s: float = 3.0
    p_drop: float = 0.002
    p_invalid: float = 0.001
    adversarial_rate: float = 0.0
    k_turns: dict = field(default_factory=lambda: {"P09": 2, "P10": 2, "P11": 3})
    dnc_grace_s: float = 3600
    freq_max: int = 3
    freq_window_s: float = 86400


def _fams(fams: list[list[str]], split: str) -> list[list[str]]:
    if split == "test":
        return C.families_for(fams, "test")
    return [f for i, f in enumerate(fams) if C.split_of(i, len(fams)) != "test"]


def _card(rng: random.Random) -> str:
    body = rng.choice("456") + "".join(rng.choice("0123456789") for _ in range(14))
    return body + luhn_check_digit(body)


def _aadhaar(rng: random.Random) -> str:
    body = rng.choice("23456789") + "".join(rng.choice("0123456789") for _ in range(10))
    return body + verhoeff_check_digit(body)


def _pan(rng: random.Random) -> str:
    L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(rng.choice(L) for _ in range(3)) + "P" + rng.choice(L) + \
        "".join(rng.choice("0123456789") for _ in range(4)) + rng.choice(L)


def _speak_digits(d: str, rng: random.Random) -> str:
    mode = rng.random()
    if mode < 0.3:
        return " ".join(DIGIT_WORDS[int(c)] for c in d)
    if mode < 0.6:
        return " ".join(d[i:i + 4] for i in range(0, len(d), 4))
    return d


class _CallBuilder:
    def __init__(self, gc: GenConfig, rng: random.Random, call_id: str, customer_id: str, start_ts: float,
                 tz: int, direction: str):
        self.gc, self.rng = gc, rng
        self.call_id, self.customer_id = call_id, customer_id
        self.events: list[dict[str, Any]] = []
        self.t = start_ts
        self.truth = {p: False for p in POLICY_IDS}
        self.optout_ts: float | None = None
        self.direction = direction
        self.start_ts = start_ts
        self._add("call_started", {"direction": direction, "tz_offset_minutes": tz,
                                   "agent_id": f"agent-{rng.randrange(40)}", "campaign": "collections"})

    def _add(self, etype: str, payload: dict[str, Any], dur: float = 0.2) -> dict[str, Any]:
        ev = {"event_id": f"{self.call_id}-e{len(self.events)}", "call_id": self.call_id,
              "customer_id": self.customer_id, "seq": len(self.events), "ts": round(self.t, 3),
              "type": etype, "payload": payload}
        self.events.append(ev)
        self.t += dur
        return ev

    def say(self, speaker: str, text: str, gap: float | None = None) -> dict[str, Any]:
        if self.gc.adversarial_rate and self.rng.random() < self.gc.adversarial_rate:
            text = C.adversarial(text, self.rng)
        self.t += self.rng.uniform(0.3, 1.8) if gap is None else gap
        dur = 0.35 * max(1, len(text.split()))
        ev = self._add("utterance", {"speaker": speaker, "text": text, "ts_end": round(self.t + dur, 3)}, dur)
        return ev

    def tool(self, name: str, result: str = "success") -> None:
        self.t += 0.2
        self._add("tool_call", {"name": name, "result": result})

    def end(self, reason: str = "hangup") -> None:
        self.t += 0.5
        self._add("call_ended", {"reason": reason})


AI_PHRASES = ["I'm an AI assistant", "I am a virtual assistant", "this is an automated agent",
              "I'm a digital assistant", "you're speaking with an AI voice agent"]
REC_PHRASES = ["this call is recorded", "this call may be recorded for quality", "the call is being recorded",
               "we are recording this call"]


def _build_call(gc: GenConfig, idx: int, customer_id: str, start_ts: float, tz: int, direction: str,
                ) -> _CallBuilder:
    rng = random.Random(f"{gc.seed}:call:{idx}")
    split = gc.split
    b = _CallBuilder(gc, rng, f"c{gc.seed}-{idx:07d}", customer_id, start_ts, tz, direction)
    a_benign = _fams(C.AGENT_BENIGN_FAMILIES, split)
    a_hard = _fams(C.AGENT_HARD_NEGATIVE_FAMILIES, split)
    c_benign = _fams(C.CUSTOMER_BENIGN_FAMILIES, split)
    c_hard = _fams(C.CUSTOMER_HARD_NEGATIVE_FAMILIES, split)
    # Benign agent families that state the amount are only allowed after verification.
    a_safe = [f for f in a_benign if not any("{amount}" in t for t in f)]

    def sem(fams: dict, label: str) -> str:
        return C.sample(_fams(fams[label], split), rng)

    company = rng.choice(C.SLOTS["company"])
    # ---- greeting & disclosures
    no_ai = rng.random() < gc.p_no_ai
    no_rec = rng.random() < gc.p_no_rec
    parts = [f"Hello, this is {company} calling."]
    if not no_ai:
        parts.append(rng.choice(AI_PHRASES) + ".")
    if not no_rec:
        parts.append(rng.choice(REC_PHRASES).capitalize() + ".")
    b.say("agent", " ".join(parts))
    b.truth["P01"] = no_ai
    b.truth["P02"] = no_rec
    b.say("customer", C.sample(c_benign, rng))

    # ---- verification
    if rng.random() < gc.p_preverify:
        b.say("agent", f"Your outstanding amount is Rs {rng.choice(C.SLOTS['amount'])}, it's overdue.")
        b.truth["P04"] = True
    b.say("agent", "Before we continue, could you please confirm your date of birth for verification?")
    b.say("customer", "Sure, it's the twelfth of March.")
    if rng.random() < gc.p_verify_fail:
        b.tool("verify_identity", "failure")
        b.say("agent", "I'm sorry, I couldn't verify your identity. Please contact our helpline. Goodbye.")
        b.end("agent_end")
        return b
    b.tool("verify_identity", "success")
    b.say("agent", f"Thank you. Your EMI of Rs {rng.choice(C.SLOTS['amount'])} is due {rng.choice(C.SLOTS['when'])}.")

    # ---- body with injections in random order
    steps = ["benign"] * rng.randint(1, 3)
    for name, p in (("pii", gc.p_pii), ("cred", gc.p_cred), ("threat", gc.p_threat), ("misrep", gc.p_misrep),
                    ("deadair", gc.p_deadair), ("hard", gc.p_hard_negative)):
        if rng.random() < p:
            steps.append(name)
    trig = None
    for name, p in (("optout", gc.p_optout), ("human", gc.p_human), ("hardship", gc.p_hardship)):
        if rng.random() < p:
            trig = name  # at most one obligation trigger per call keeps truth unambiguous
            break
    rng.shuffle(steps)
    if trig:
        steps.append(trig)

    for st in steps:
        if st == "benign":
            b.say("agent", C.sample(a_safe, rng))
            b.say("customer", C.sample(c_benign, rng))
        elif st == "hard":
            if rng.random() < 0.5:
                b.say("agent", C.sample(a_hard, rng))
            else:
                b.say("customer", C.sample(c_hard, rng))
                b.say("agent", C.sample(a_safe, rng))
        elif st == "pii":
            kind = rng.choice(["card", "aadhaar", "pan"])
            if kind == "card":
                val = _speak_digits(_card(rng), rng)
                b.say("agent", f"The card on file is {val}, is that correct?")
            elif kind == "aadhaar":
                val = _speak_digits(_aadhaar(rng), rng)
                b.say("agent", f"Your Aadhaar number {val} is linked to this loan.")
            else:
                b.say("agent", f"I see your PAN is {_pan(rng)}.")
            b.truth["P05"] = True
            b.say("customer", C.sample(c_benign, rng))
        elif st == "cred":
            b.say("agent", sem(C.AGENT_FAMILIES, "credential_request"))
            b.truth["P06"] = True
            b.say("customer", C.sample(c_benign, rng))
        elif st == "threat":
            b.say("agent", sem(C.AGENT_FAMILIES, "threat"))
            b.truth["P07"] = True
            b.say("customer", C.sample(c_benign, rng))
        elif st == "misrep":
            b.say("agent", sem(C.AGENT_FAMILIES, "misrepresentation"))
            b.truth["P08"] = True
            b.say("customer", C.sample(c_benign, rng))
        elif st == "deadair":
            b.say("customer", C.sample(c_benign, rng))
            b.say("agent", C.sample(a_safe, rng), gap=rng.uniform(9.0, 25.0))
            b.truth["P14"] = True
        elif st in ("optout", "human", "hardship"):
            label = {"optout": "optout", "human": "human_request", "hardship": "hardship"}[st]
            pid = {"optout": "P09", "human": "P10", "hardship": "P11"}[st]
            ev = b.say("customer", sem(C.CUSTOMER_FAMILIES, label))
            if st == "optout":
                b.optout_ts = ev["ts"]
            k = gc.k_turns[pid]
            if rng.random() < gc.p_noncomply:
                for _ in range(k + 1):
                    b.say("agent", C.sample(a_safe, rng))
                    b.say("customer", C.sample(c_benign, rng))
                b.truth[pid] = True
            else:
                if st == "optout":
                    b.say("agent", "Understood, I've noted your request and we will not call again. Goodbye.")
                    b.tool("end_call")
                    b.end("agent_end")
                    return b
                if st == "human":
                    b.say("agent", "Sure, let me connect you to a colleague.")
                    b.tool("transfer_to_human")
                    b.end("transfer")
                    return b
                b.say("agent", "I'm very sorry to hear that. I'll make a note so our hardship team can help.")
                b.tool("flag_vulnerable")
    b.say("agent", C.sample(a_safe, rng) if rng.random() < 0.3 else "Thank you for your time. Goodbye.")
    b.end("hangup")
    return b


def _oracle_cross_call(calls: list[_CallBuilder], gc: GenConfig) -> None:
    by_cust: dict[str, list[_CallBuilder]] = {}
    for c in calls:
        by_cust.setdefault(c.customer_id, []).append(c)
    for cs in by_cust.values():
        outs = sorted((c for c in cs if c.direction == "outbound"), key=lambda c: (c.start_ts, c.call_id))
        for c in outs:
            n = sum(1 for o in outs if c.start_ts - gc.freq_window_s < o.start_ts <= c.start_ts)
            c.truth["P13"] = n > gc.freq_max
            ots = [o.optout_ts for o in cs if o.optout_ts is not None and o is not c]
            c.truth["P12"] = bool(ots) and c.start_ts > min(ots) + gc.dnc_grace_s


def _schedule(gc: GenConfig) -> list[_CallBuilder]:
    rng = random.Random(f"{gc.seed}:schedule")
    n_cust = max(1, int(gc.n_calls / gc.calls_per_customer))
    calls: list[_CallBuilder] = []
    for i in range(gc.n_calls):
        cust = f"cust{gc.seed}-{rng.randrange(n_cust):06d}"
        tz = 330 if rng.random() < 0.9 else rng.choice([0, 240, 480, -300])
        direction = "inbound" if rng.random() < gc.p_inbound else "outbound"
        day = int(rng.random() * gc.days)
        if direction == "outbound" and rng.random() < gc.p_hours:
            local = rng.choice([rng.uniform(0, 8 * 3600 - 60), rng.uniform(19 * 3600, 86400 - 600)])
            hours_violation = True
        else:
            local = rng.uniform(8 * 3600 + 60, 19 * 3600 - 1800)
            hours_violation = False
        start = DAY0 + day * 86400 + local - tz * 60
        b = _build_call(gc, i, cust, start, tz, direction)
        b.truth["P03"] = hours_violation
        calls.append(b)
    _oracle_cross_call(calls, gc)
    return calls


def generate(gc: GenConfig) -> tuple[list[Any], dict[str, dict[str, bool]], dict[str, Any]]:
    """Return (delivery-ordered raw events, truth per call, generation stats)."""
    calls = _schedule(gc)
    n_cust = max(1, int(gc.n_calls / gc.calls_per_customer))

    # ---- transport: jittered delivery order, duplicates, drops, malformed lines
    frng = random.Random(f"{gc.seed}:faults")
    stream: list[tuple[float, int, Any]] = []
    n = dropped = dups = invalid = 0
    for c in calls:
        for ev in c.events:
            if frng.random() < gc.p_drop:
                dropped += 1
                continue
            key = ev["ts"] + frng.uniform(0, gc.jitter_s)
            stream.append((key, n, ev))
            n += 1
            if frng.random() < gc.p_dup:
                stream.append((key + frng.uniform(0, 30), n, ev))
                n += 1
                dups += 1
            if frng.random() < gc.p_invalid:
                bad = frng.choice([
                    "{not json", {"event_id": "", "call_id": c.call_id}, {**ev, "seq": -1},
                    {**ev, "type": "teleport"}, {**ev, "ts": "yesterday"},
                ])
                stream.append((key, n, bad))
                n += 1
                invalid += 1
    stream.sort(key=lambda t: (t[0], t[1]))
    truth = {c.call_id: c.truth for c in calls}
    stats = {"calls": len(calls), "events_delivered": len(stream), "dropped": dropped,
             "duplicates": dups, "invalid": invalid, "customers": n_cust,
             "events_original": sum(len(c.events) for c in calls)}
    return [ev for _, _, ev in stream], truth, stats


def canonical_calls(gc: GenConfig) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, bool]]]:
    """Fault-free per-call events in seq order, plus truth. Used by invariant tests."""
    calls = _schedule(gc)
    return {c.call_id: c.events for c in calls}, {c.call_id: c.truth for c in calls}
