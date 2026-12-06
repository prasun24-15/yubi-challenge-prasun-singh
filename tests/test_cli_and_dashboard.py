"""End-to-end: one-command demo on a small sample, then the dashboard API on its output."""
import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from voxwarden.cli import main
from voxwarden.dashboard.server import make_server
from voxwarden.evidence import verify
from voxwarden.nlp.pii import find_pii

from .conftest import MODEL_PATH


@pytest.fixture(scope="module")
def demo_out(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    t = time.perf_counter()
    rc = main(["demo", "--calls", "400", "--shards", "2", "--out", str(out), "--model", str(MODEL_PATH)])
    elapsed = time.perf_counter() - t
    assert rc == 0
    assert elapsed < 180, "one-command run must finish within the 3-minute budget"
    return out


def test_demo_outputs(demo_out):
    for name in ("reports.jsonl", "audit_log.jsonl", "summary.json", "detection_metrics.json", "dead_letter.jsonl"):
        assert (demo_out / name).exists(), name
    ok, n, _, _ = verify(demo_out / "audit_log.jsonl")
    assert ok and n > 400
    summary = json.loads((demo_out / "summary.json").read_text(encoding="utf-8"))
    assert sum(summary["verdicts"].values()) == 400
    assert summary["stats"]["invalid"] + summary["stats"].get("router_rejected", 0) > 0  # malformed lines were rejected


def test_cli_verify_audit_detects_tamper(demo_out, tmp_path):
    p = tmp_path / "a.jsonl"
    lines = (demo_out / "audit_log.jsonl").read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[5])
    rec["body"]["payload"]["verdict"] = "PASS" if rec["body"]["payload"].get("verdict") != "PASS" else "VIOLATION"
    lines[5] = json.dumps(rec)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert main(["verify-audit", str(demo_out / "audit_log.jsonl")]) == 0
    assert main(["verify-audit", str(p)]) == 1


@pytest.fixture(scope="module")
def server(demo_out):
    srv = make_server(demo_out, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.status, dict(r.headers), r.read()


def test_dashboard_api_and_security_headers(server):
    status, headers, body = get(server + "/api/summary")
    assert status == 200 and "default-src 'self'" in headers["Content-Security-Policy"]
    assert headers["X-Content-Type-Options"] == "nosniff"
    d = json.loads(body)
    assert d["n_reports"] == 400 and d["audit"]["ok"]
    _, _, body = get(server + "/api/calls?verdict=VIOLATION&limit=5")
    rows = json.loads(body)["rows"]
    assert rows and all(r["verdict"] == "VIOLATION" for r in rows)


def test_dashboard_transcripts_are_redacted(server):
    _, _, body = get(server + "/api/calls?policy=P05&limit=200")
    rows = json.loads(body)["rows"]
    assert rows
    for r in rows[:20]:
        _, _, b = get(server + "/api/calls/" + r["call_id"])
        d = json.loads(b)
        for line in d["transcript"]:
            assert find_pii(line["text"]) == [], line


def test_dashboard_rejects_traversal_and_writes(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + "/static/../server.py")
    assert e.value.code == 404
    req = urllib.request.Request(server + "/api/calls", method="POST", data=b"{}")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=5)
    assert e.value.code == 405
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server + "/api/calls/does-not-exist")
    assert e.value.code == 404
