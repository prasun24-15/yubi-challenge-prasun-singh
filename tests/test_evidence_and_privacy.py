"""I5 (no PII persisted) and I6 (audit chain integrity)."""
import json
import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from voxwarden.engine import run_events
from voxwarden.evidence import AuditLog, verify
from voxwarden.nlp.pii import find_pii
from voxwarden.synth.calls import GenConfig, generate


def _write_log(path, n=20):
    with AuditLog(path) as log:
        for i in range(n):
            log.append("report", {"call_id": f"c{i}", "verdict": "PASS", "n": i})


def test_i6_untouched_log_verifies(tmp_path):
    p = tmp_path / "a.jsonl"
    _write_log(p)
    ok, n, head, err = verify(p)
    assert ok and n == 20 and err == ""


def test_audit_log_append_resumes_chain(tmp_path):
    p = tmp_path / "a.jsonl"
    _write_log(p, 5)
    with AuditLog(p) as log:
        log.append("report", {"x": 1})
    ok, n, _, _ = verify(p)
    assert ok and n == 6


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 19), st.sampled_from(["modify", "delete", "swap", "insert", "truncate_field"]))
def test_i6_any_tampering_detected(tmp_path_factory, idx, op):
    p = tmp_path_factory.mktemp("audit") / "a.jsonl"
    _write_log(p)
    lines = p.read_text(encoding="utf-8").splitlines()
    if op == "modify":
        rec = json.loads(lines[idx])
        rec["body"]["payload"]["verdict"] = "VIOLATION"
        lines[idx] = json.dumps(rec)
    elif op == "delete":
        del lines[idx]
    elif op == "swap":
        j = (idx + 1) % len(lines)
        lines[idx], lines[j] = lines[j], lines[idx]
    elif op == "insert":
        lines.insert(idx, lines[idx])
    else:
        rec = json.loads(lines[idx])
        rec["hash"] = rec["hash"][:-1] + ("0" if rec["hash"][-1] != "0" else "1")
        lines[idx] = json.dumps(rec)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok, _, _, err = verify(p)
    if op == "delete" and idx == len(lines):  # deleting the tail is undetectable without an external anchor
        return
    assert not ok and err


def test_refuses_to_append_to_corrupt_log(tmp_path):
    p = tmp_path / "a.jsonl"
    _write_log(p, 3)
    p.write_text(p.read_text(encoding="utf-8").replace('"PASS"', '"FAIL"', 1), encoding="utf-8")
    with pytest.raises(ValueError):
        AuditLog(p)


def test_i5_no_pii_in_persisted_reports(cfg, clf, tmp_path):
    """Run calls with many injected PII leaks; scan every persisted report and the audit log."""
    gc = GenConfig(n_calls=300, seed=5, p_pii=0.6)
    events, truth, _ = generate(gc)
    _, latest, emitted = run_events(events, cfg, clf)
    assert sum(t["P05"] for t in truth.values()) > 100
    p = tmp_path / "audit.jsonl"
    with AuditLog(p) as log:
        log.extend("report", emitted)
    # Remove hex digests (chain hashes, HMAC fingerprints, model/config hashes) before scanning:
    # a 64-char hex string often contains 12+ consecutive decimal digits, which can pass
    # Verhoeff by chance. They are hashes, not PII (the scanner's first version flagged them).
    # Only strings that contain at least one a-f letter are treated as hex digests, so a
    # pure-digit card number can never be masked away by this step.
    blob = re.sub(r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{16,64}\b", "<hex>", p.read_text(encoding="utf-8"))
    # No checksum-valid card/Aadhaar/PAN anywhere in persisted output, as digits or spoken words.
    for rep in emitted:
        for f in rep["findings"]:
            assert find_pii(f.get("snippet", "")) == [], f
    assert find_pii(blob) == []
    # And PII was actually detected (the test is not vacuous).
    assert sum(r["policy_verdicts"]["P05"] == "VIOLATION" for r in latest.values()) > 100
