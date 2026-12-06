"""Multi-process sharded runner (customer_id affinity) with latency/memory measurement."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import zlib
from array import array
from dataclasses import dataclass, field
from typing import Any

from .config import Config
from .engine import ShardEngine
from .nlp.model import Classifier


def shard_of(customer_id: str, n: int) -> int:
    return zlib.crc32(customer_id.encode("utf-8")) % n


def peak_rss_mb() -> float | None:
    """Peak resident set size of this process in MiB (best effort, stdlib only)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            h = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / 2**20
            return None
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024 if sys.platform != "darwin" else r / 2**20
    except Exception:  # pragma: no cover - platform specific
        return None


@dataclass
class RunResult:
    reports: list[dict[str, Any]]  # every emitted version, in emission order per shard
    latest: dict[str, dict[str, Any]]
    alerts: list[dict[str, Any]]
    dlq: list[dict[str, Any]]
    stats: dict[str, Any]
    latencies_us: array = field(default_factory=lambda: array("d"))
    shard_info: list[dict[str, Any]] = field(default_factory=list)
    wall_s: float = 0.0


def _worker(args: tuple) -> dict[str, Any]:
    """Run one shard. Events are *streamed* from the shard's input file and reports are
    streamed to an output file, so worker memory reflects engine state, not the batch.
    (The first version passed the whole input list and collected every report in memory:
    1.8 GB peak RSS for one 100k-call shard, which was a harness artifact.)"""
    in_path, out_dir, cfg_data, model_path, shard_id, tick_every = args
    cfg = Config(cfg_data)
    clf = Classifier.load(model_path) if model_path else None
    rep_path = os.path.join(out_dir, f"reports_{shard_id}.jsonl")
    alert_path = os.path.join(out_dir, f"alerts_{shard_id}.jsonl")
    rep_fh = open(rep_path, "w", encoding="utf-8", newline="\n")
    alert_fh = open(alert_path, "w", encoding="utf-8", newline="\n")
    n_alerts = [0]

    def sink(r: dict) -> None:
        rep_fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def alert_sink(a: dict) -> None:
        if n_alerts[0] < 20000:
            alert_fh.write(json.dumps(a, ensure_ascii=False) + "\n")
        n_alerts[0] += 1

    eng = ShardEngine(cfg, clf, sink=sink, alert_sink=alert_sink)
    lat = array("d")
    tick_lat = array("d")
    pc = time.perf_counter
    t0 = pc()
    max_open = 0
    n = 0
    with open(in_path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            s = pc()
            eng.ingest_raw(line)  # JSON decode + validation are inside the timed region
            lat.append((pc() - s) * 1e6)
            n += 1
            if i % tick_every == tick_every - 1:
                s = pc()
                eng.tick()
                tick_lat.append((pc() - s) * 1e6)
                max_open = max(max_open, eng.open_calls())
    s = pc()
    eng.flush()
    flush_s = pc() - s
    elapsed = pc() - t0
    rep_fh.close()
    alert_fh.close()
    return {
        "shard": shard_id,
        "reports_path": rep_path,
        "alerts_path": alert_path,
        "dlq": eng.dlq,
        "stats": eng.stats,
        "lat": lat.tobytes(),
        "tick_lat_max_us": max(tick_lat) if tick_lat else 0.0,
        "elapsed_s": elapsed,
        "flush_s": flush_s,
        "n_events": n,
        "max_open_calls_seen": max_open,
        "memory_state": eng.memory_state(),
        "peak_rss_mb": peak_rss_mb(),
        "pid": os.getpid(),
    }


def partition(raw_events: list[Any], n_shards: int) -> tuple[list[list[Any]], list[dict]]:
    shards: list[list[Any]] = [[] for _ in range(n_shards)]
    dlq: list[dict] = []
    for ev in raw_events:
        obj = ev
        if isinstance(ev, (str, bytes)):
            try:
                obj = json.loads(ev)
            except ValueError:
                dlq.append({"code": "BAD_JSON", "detail": "router"})
                continue
        cust = obj.get("customer_id") if isinstance(obj, dict) else None
        if not isinstance(cust, str) or not cust:
            dlq.append({"code": "BAD_FIELD", "detail": "router: customer_id missing"})
            continue
        shards[shard_of(cust, n_shards)].append(obj)
    return shards, dlq


def run(raw_events: list[Any], cfg: Config, model_path: str | None, n_shards: int = 1,
        tick_every: int = 2000, in_process: bool = False, work_dir: str | None = None) -> RunResult:
    """Route events to shard input files, run each shard in its own process (also for
    n_shards=1, so per-shard RSS is comparable), then merge the shard outputs.
    Wall time covers routing, file I/O, process start, evaluation and merge."""
    t0 = time.perf_counter()
    shards, router_dlq = partition(raw_events, n_shards)
    # Shard files can be large (100k calls is about 0.5 GB), so callers can put them next to
    # their output instead of the system temp directory. VOXWARDEN_WORK_DIR overrides both.
    base = os.environ.get("VOXWARDEN_WORK_DIR") or work_dir
    if base:
        os.makedirs(base, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="voxwarden-run-", dir=base)
    try:
        jobs = []
        for i, evs in enumerate(shards):
            path = os.path.join(tmp, f"in_{i}.jsonl")
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                for e in evs:
                    fh.write(json.dumps(e, ensure_ascii=False) + "\n")
            jobs.append((path, tmp, cfg.data, model_path, i, tick_every))
        del shards
        if in_process:
            outs = [_worker(j) for j in jobs]
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(n_shards) as pool:
                outs = pool.map(_worker, jobs)
        reports: list[dict] = []
        alerts: list[dict] = []
        dlq = list(router_dlq)
        lat = array("d")
        agg: dict[str, int] = {}
        info = []
        for o in sorted(outs, key=lambda o: o["shard"]):
            with open(o["reports_path"], encoding="utf-8") as fh:
                reports.extend(json.loads(line) for line in fh)
            with open(o["alerts_path"], encoding="utf-8") as fh:
                alerts.extend(json.loads(line) for line in fh)
            dlq.extend(o["dlq"])
            a = array("d")
            a.frombytes(o["lat"])
            lat.extend(a)
            for k, v in o["stats"].items():
                agg[k] = agg.get(k, 0) + v
            info.append({k: o[k] for k in ("shard", "elapsed_s", "flush_s", "n_events", "max_open_calls_seen",
                                           "memory_state", "peak_rss_mb", "tick_lat_max_us")})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    wall = time.perf_counter() - t0
    agg["router_rejected"] = len(router_dlq)
    latest: dict[str, dict] = {}
    for r in reports:
        prev = latest.get(r["call_id"])
        if prev is None or r["version"] > prev["version"]:
            latest[r["call_id"]] = r
    return RunResult(reports, latest, alerts, dlq, agg, lat, info, wall)


def percentile(sorted_vals: list[float] | array, q: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * q
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)
