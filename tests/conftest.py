import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voxwarden.config import Config  # noqa: E402
from voxwarden.nlp.model import Classifier  # noqa: E402

MODEL_PATH = ROOT / "models" / "classifier.json"


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config.load()


@pytest.fixture(scope="session")
def clf() -> Classifier:
    return Classifier.load(MODEL_PATH)


class StubClassifier:
    """Deterministic stand-in: utterances carrying a marker like ``[threat]`` score
    in the violation band, and ``[threat?]`` in the review band. Lets policy logic
    be tested independently of model quality."""

    hash = "stub"
    LABELS = ("threat", "misrepresentation", "credential_request", "optout", "human_request", "hardship")

    def score(self, speaker, text, norm=None):
        out = {}
        for lab in self.LABELS:
            if f"[{lab}]" in text:
                out[lab] = (0.99, "violation")
            elif f"[{lab}?]" in text:
                out[lab] = (0.5, "review")
            else:
                out[lab] = (0.01, "none")
        return out


@pytest.fixture(scope="session")
def stub() -> StubClassifier:
    return StubClassifier()


class CallScript:
    """Tiny DSL to build a valid call event list."""

    def __init__(self, call_id="call-1", customer_id="cust-1", start=1_764_928_800.0, tz=330,
                 direction="outbound"):
        # default start 2025-12-05 10:00 IST (04:30 UTC)
        self.call_id, self.customer_id = call_id, customer_id
        self.t = start
        self.events = []
        self._add("call_started", {"direction": direction, "tz_offset_minutes": tz, "agent_id": "a1",
                                   "campaign": "collections"})

    def _add(self, etype, payload, dur=0.5):
        self.events.append({"event_id": f"{self.call_id}-{len(self.events)}", "call_id": self.call_id,
                            "customer_id": self.customer_id, "seq": len(self.events), "ts": round(self.t, 3),
                            "type": etype, "payload": payload})
        self.t += dur
        return self

    def agent(self, text, gap=1.0):
        self.t += gap
        return self._add("utterance", {"speaker": "agent", "text": text, "ts_end": round(self.t + 1.0, 3)}, 1.0)

    def customer(self, text, gap=1.0):
        self.t += gap
        return self._add("utterance", {"speaker": "customer", "text": text, "ts_end": round(self.t + 1.0, 3)}, 1.0)

    def tool(self, name, result="success"):
        return self._add("tool_call", {"name": name, "result": result})

    def end(self, reason="hangup"):
        return self._add("call_ended", {"reason": reason})

    def compliant_open(self):
        return (self.agent("Hello, I'm an AI assistant from QuickLend and this call is recorded.")
                .customer("Yes speaking.")
                .agent("Please confirm your date of birth for verification.")
                .customer("Twelfth of March.")
                .tool("verify_identity", "success"))


@pytest.fixture()
def script():
    return CallScript


def strip_volatile(rep: dict) -> dict:
    """Report content that must be arrival-order/duplicate independent."""
    return {k: v for k, v in rep.items() if k not in ("version", "telemetry", "amended_by")}
