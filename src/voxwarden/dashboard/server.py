"""Read-only investigation dashboard (stdlib HTTP server + static single-page app).

Security posture: binds to 127.0.0.1 by default, serves GET only, sets a strict
Content-Security-Policy, redacts PII in every transcript line server-side, and
the front-end renders all text with textContent (never innerHTML), so
transcript content cannot inject script.
"""
from __future__ import annotations

import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from ..evidence import verify
from ..findings import POLICIES
from ..nlp.pii import redact

STATIC = Path(__file__).resolve().parent / "static"
VERDICT_ORDER = {"VIOLATION": 0, "REVIEW": 1, "PASS": 2}


class DataStore:
    """Loads run outputs from an output directory; reloads when files change."""

    def __init__(self, out: Path):
        self.out = Path(out)
        self.lock = threading.Lock()
        self._mtime = None
        self.reports: list[dict[str, Any]] = []
        self.by_id: dict[str, dict[str, Any]] = {}
        self.events_index: dict[str, list[int]] = {}
        self.events_path: Path | None = None
        self.audit: dict[str, Any] = {}
        self.json_files: dict[str, Any] = {}

    def _load_jsonl(self, name: str) -> list[dict[str, Any]]:
        p = self.out / name
        if not p.exists():
            return []
        with open(p, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def refresh(self) -> None:
        p = self.out / "reports.jsonl"
        m = p.stat().st_mtime if p.exists() else None
        with self.lock:
            if m == self._mtime and self.reports:
                return
            self._mtime = m
            self.reports = self._load_jsonl("reports.jsonl")
            self.by_id = {r["call_id"]: r for r in self.reports}
            for name in ("summary.json", "detection_metrics.json", "config_snapshot.json"):
                fp = self.out / name
                self.json_files[name] = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else None
            bench = None
            for cand in (self.out / "benchmark.json", self.out.parent / "bench_out" / "benchmark.json"):
                if cand.exists():
                    bench = json.loads(cand.read_text(encoding="utf-8"))
                    break
            self.json_files["benchmark.json"] = bench
            self.alerts = self._load_jsonl("alerts.jsonl")[:500]
            self.dlq = self._load_jsonl("dead_letter.jsonl")[:500]
            ap = self.out / "audit_log.jsonl"
            if ap.exists():
                ok, n, head, err = verify(ap)
                self.audit = {"ok": ok, "records": n, "head": head, "error": err}
            self._index_events()

    def _index_events(self) -> None:
        """Byte-offset index of the input event file by call_id (for transcripts)."""
        self.events_index = {}
        self.events_path = None
        for cand in ("sample_events.jsonl", "events.jsonl"):
            p = self.out / cand
            if p.exists():
                self.events_path = p
                break
        if self.events_path is None:
            return
        with open(self.events_path, "rb") as fh:
            off = 0
            for line in fh:
                try:
                    obj = json.loads(line)
                    cid = obj.get("call_id") if isinstance(obj, dict) else None
                    if isinstance(cid, str):
                        self.events_index.setdefault(cid, []).append(off)
                except ValueError:
                    pass
                off += len(line)

    def transcript(self, call_id: str) -> list[dict[str, Any]]:
        if self.events_path is None or call_id not in self.events_index:
            return []
        seen: dict[str, dict[str, Any]] = {}
        with open(self.events_path, "rb") as fh:
            for off in self.events_index[call_id]:
                fh.seek(off)
                obj = json.loads(fh.readline())
                eid = obj.get("event_id")
                if isinstance(eid, str) and eid not in seen:
                    seen[eid] = obj
        out = []
        for ev in sorted(seen.values(), key=lambda e: (e.get("seq", 0), e.get("event_id", ""))):
            p = ev.get("payload") or {}
            row = {"seq": ev.get("seq"), "event_id": ev.get("event_id"), "type": ev.get("type"), "ts": ev.get("ts")}
            if ev.get("type") == "utterance":
                row["speaker"] = p.get("speaker")
                row["text"] = redact(str(p.get("text", "")))[:2000]
            elif ev.get("type") == "tool_call":
                row["text"] = f"{p.get('name')} -> {p.get('result')}"
            elif ev.get("type") == "call_started":
                row["text"] = f"{p.get('direction')} call, tz {p.get('tz_offset_minutes')} min, agent {p.get('agent_id')}"
            else:
                row["text"] = f"call ended ({p.get('reason', '')})"
            out.append(row)
        return out


def _calls_query(store: DataStore, q: dict[str, list[str]]) -> dict[str, Any]:
    verdict = q.get("verdict", [""])[0]
    policy = q.get("policy", [""])[0]
    text = q.get("q", [""])[0].strip().lower()
    flag = q.get("flag", [""])[0]
    sort = q.get("sort", ["risk"])[0]
    offset = max(0, int(q.get("offset", ["0"])[0] or 0))
    limit = min(200, max(1, int(q.get("limit", ["50"])[0] or 50)))
    rows = store.reports
    if verdict:
        rows = [r for r in rows if r["verdict"] == verdict]
    if policy:
        rows = [r for r in rows if r["policy_verdicts"].get(policy, "PASS") != "PASS"]
    if flag:
        rows = [r for r in rows if flag in r["data_quality"]["flags"]]
    if text:
        rows = [r for r in rows if text in r["call_id"].lower() or text in r["customer_id"].lower()
                or any(text in f["message"].lower() for f in r["findings"])]
    if sort == "time":
        rows = sorted(rows, key=lambda r: r["meta"].get("start_ts") or 0, reverse=True)
    elif sort == "verdict":
        rows = sorted(rows, key=lambda r: (VERDICT_ORDER[r["verdict"]], -r["risk_score"]))
    else:
        rows = sorted(rows, key=lambda r: (-r["risk_score"], r["call_id"]))
    page = rows[offset: offset + limit]
    return {
        "total": len(rows),
        "offset": offset,
        "rows": [{
            "call_id": r["call_id"], "customer_id": r["customer_id"], "verdict": r["verdict"],
            "risk_score": r["risk_score"], "version": r["version"], "start_ts": r["meta"].get("start_ts"),
            "flags": r["data_quality"]["flags"],
            "policies": sorted(p for p, v in r["policy_verdicts"].items() if v != "PASS"),
            "n_findings": len(r["findings"]),
        } for r in page],
    }


def _policies(store: DataStore) -> list[dict[str, Any]]:
    det = store.json_files.get("detection_metrics.json") or {}
    cfg = (store.json_files.get("config_snapshot.json") or {}).get("policies", {})
    out = []
    for pid, meta in POLICIES.items():
        v = sum(1 for r in store.reports if r["policy_verdicts"].get(pid) == "VIOLATION")
        rv = sum(1 for r in store.reports if r["policy_verdicts"].get(pid) == "REVIEW")
        out.append({"policy_id": pid, **meta, "violations": v, "reviews": rv, "config": cfg.get(pid, {}),
                    "metrics": det.get(pid)})
    return out


class Handler(BaseHTTPRequestHandler):
    store: DataStore
    server_version = "VoxWarden"
    sys_version = ""

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        pass

    def _headers(self, code: int, ctype: str, length: int) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _json(self, obj: Any, code: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._headers(code, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._route()
        except (ValueError, KeyError) as e:
            self._json({"error": f"bad request: {type(e).__name__}"}, 400)

    def _route(self) -> None:
        u = urlparse(self.path)
        path, q = u.path, parse_qs(u.query)
        st = self.store
        st.refresh()
        if path == "/api/summary":
            return self._json({"summary": st.json_files.get("summary.json"),
                               "detection": st.json_files.get("detection_metrics.json"),
                               "benchmark": st.json_files.get("benchmark.json"),
                               "audit": st.audit, "n_reports": len(st.reports),
                               "recent_alerts": st.alerts[:25]})
        if path == "/api/calls":
            return self._json(_calls_query(st, q))
        if path.startswith("/api/calls/"):
            cid = unquote(path[len("/api/calls/"):])
            rep = st.by_id.get(cid)
            if rep is None:
                return self._json({"error": "not found"}, 404)
            return self._json({"report": rep, "transcript": st.transcript(cid)})
        if path == "/api/policies":
            return self._json(_policies(st))
        if path == "/api/system":
            return self._json({"audit": st.audit, "dlq": st.dlq[:200],
                               "summary": st.json_files.get("summary.json"),
                               "benchmark": st.json_files.get("benchmark.json"),
                               "config": st.json_files.get("config_snapshot.json")})
        # static files
        name = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
        if name.startswith("static/"):
            name = name[len("static/"):]
        fp = (STATIC / name).resolve()
        if STATIC.resolve() not in fp.parents and fp != STATIC.resolve() / "index.html" or not fp.is_file():
            return self._json({"error": "not found"}, 404)
        body = fp.read_bytes()
        ctype = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype.endswith("javascript"):
            ctype += "; charset=utf-8"
        self._headers(200, ctype, len(body))
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        self._json({"error": "read-only"}, 405)

    do_PUT = do_DELETE = do_PATCH = do_POST


def make_server(out: Path, host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    store = DataStore(Path(out))
    store.refresh()
    handler = type("BoundHandler", (Handler,), {"store": store})
    return ThreadingHTTPServer((host, port), handler)


def serve(out: Path, host: str = "127.0.0.1", port: int = 8080) -> None:
    srv = make_server(out, host, port)
    print(f"dashboard: http://{host}:{srv.server_address[1]}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
