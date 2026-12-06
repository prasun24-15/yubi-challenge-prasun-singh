"""Reproducible benchmark: throughput, latency percentiles, memory, determinism, detection quality.

All data is SYNTHETIC (``voxwarden.synth``). Results are written to
``<out>/benchmark.json`` together with the host environment.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from .config import Config
from .evidence import canonical_json
from .metrics import detection_metrics
from .runtime import percentile, run
from .synth.calls import GenConfig, generate


def content_digest(latest: dict[str, dict[str, Any]]) -> str:
    """Hash of verdict content across all calls, excluding version/telemetry (order-free)."""
    h = hashlib.sha256()
    for cid in sorted(latest):
        r = latest[cid]
        h.update(canonical_json({k: r[k] for k in ("call_id", "verdict", "risk_score", "policy_verdicts",
                                                   "findings")}).encode())
        h.update(canonical_json(r["data_quality"]).encode())
    return h.hexdigest()[:16]


def _perf(res, label: str) -> dict[str, Any]:
    lat = sorted(res.latencies_us)
    return {
        "label": label,
        "wall_s": round(res.wall_s, 2),
        "events": len(lat),
        "calls": len(res.latest),
        "events_per_s": round(len(lat) / res.wall_s, 1),
        "calls_per_s": round(len(res.latest) / res.wall_s, 1),
        "ingest_latency_us": {q: round(percentile(lat, v), 1) for q, v in
                              (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("p999", 0.999))},
        "ingest_latency_max_us": round(lat[-1], 1) if lat else 0.0,
        "peak_rss_mb_per_shard": [round(s["peak_rss_mb"], 1) if s["peak_rss_mb"] else None for s in res.shard_info],
        "max_open_calls_seen_per_shard": [s["max_open_calls_seen"] for s in res.shard_info],
        "stats": res.stats,
    }


def run_bench(a) -> dict[str, Any]:
    from .cli import env_info

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config.load(a.config)
    shard_list = [int(x) for x in str(a.shards).split(",") if x]
    result: dict[str, Any] = {"environment": env_info(), "config_hash": cfg.hash,
                              "data": "SYNTHETIC (voxwarden.synth), held-out phrase families",
                              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    t = time.perf_counter()
    gc = GenConfig(n_calls=a.calls, seed=a.seed, split="test", adversarial_rate=a.adversarial)
    events, truth, gstats = generate(gc)
    result["generation"] = {**gstats, "seconds": round(time.perf_counter() - t, 2),
                            "faults": {"p_dup": gc.p_dup, "jitter_s": gc.jitter_s, "p_drop": gc.p_drop,
                                       "p_invalid": gc.p_invalid}}
    print("generated", gstats, flush=True)

    runs = []
    digests = {}
    latest = None
    for n in shard_list:
        res = run(events, cfg, a.model, n_shards=n, work_dir=str(out))
        p = _perf(res, f"{n}_shards")
        digests[n] = content_digest(res.latest)
        p["content_digest"] = digests[n]
        runs.append(p)
        print(json.dumps({k: p[k] for k in ("label", "wall_s", "events_per_s", "calls_per_s", "ingest_latency_us",
                                            "peak_rss_mb_per_shard")}), flush=True)
        latest = res.latest
    result["runs"] = runs
    result["shard_determinism"] = {"digests": digests, "all_equal": len(set(digests.values())) == 1}
    assert latest is not None
    result["detection"] = detection_metrics(latest, truth)
    result["detection_complete_calls_only"] = {
        k: v for k, v in detection_metrics(latest, truth, exclude_incomplete=True).items() if k == "_call_level"}

    # Bounded-memory stress: a tiny open-call cap must be respected and load-shedding must be visible.
    small = cfg.with_overrides({"limits": {"max_open_calls": 50}})
    sub = events[: min(len(events), 60000)]
    res = run(sub, small, a.model, n_shards=1, work_dir=str(out))
    result["memory_stress"] = {
        "max_open_calls_cap": 50,
        "events": len(sub),
        "max_open_calls_seen": max(s["max_open_calls_seen"] for s in res.shard_info),
        "evicted_calls": res.stats.get("evicted", 0),
        "evicted_flagged_not_pass": all(
            r["verdict"] != "PASS" for r in res.latest.values() if "EVICTED" in r["data_quality"]["flags"]),
    }
    print("memory stress", result["memory_stress"], flush=True)

    # Adversarial obfuscation run (leetspeak/spacing/case/punctuation on 30% of utterances).
    adv_calls = max(2000, a.calls // 10)
    gc_adv = GenConfig(n_calls=adv_calls, seed=a.seed + 1, split="test", adversarial_rate=0.3)
    ev_adv, truth_adv, _ = generate(gc_adv)
    res = run(ev_adv, cfg, a.model, n_shards=max(shard_list), work_dir=str(out))
    result["adversarial"] = {"calls": adv_calls, "adversarial_rate": 0.3,
                             "detection": detection_metrics(res.latest, truth_adv)}
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out / 'benchmark.json'}")
    return result
