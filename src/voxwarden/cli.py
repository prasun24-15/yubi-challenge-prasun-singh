"""Command-line interface: train, generate, audit, evaluate, bench, verify-audit, serve, demo."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import REPO_ROOT, Config
from .evidence import AuditLog, verify
from .metrics import detection_metrics
from .nlp.model import Classifier
from .runtime import percentile, run
from .synth.calls import GenConfig, generate

DEFAULT_MODEL = REPO_ROOT / "models" / "classifier.json"
DEFAULT_OUT = REPO_ROOT / "out"


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _read_jsonl_raw(path: Path) -> list[Any]:
    """Read lines; valid JSON is decoded, invalid lines are passed through as strings (-> DLQ)."""
    out: list[Any] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append(line)
    return out


def env_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "voxwarden": __version__,
    }


# ------------------------------------------------------------------- commands
def cmd_train(a: argparse.Namespace) -> int:
    from .train import evaluate_heldout, train_classifier

    t = time.perf_counter()
    clf, rep = train_classifier(a.seed)
    clf.save(a.model)
    held = evaluate_heldout(clf)
    held_adv = evaluate_heldout(clf, adversarial_rate=0.5)
    report = {"seed": a.seed, "train_seconds": round(time.perf_counter() - t, 2), "model_hash": clf.hash,
              "thresholds_cv": rep, "heldout_test_families": held, "heldout_test_families_adversarial50": held_adv,
              "note": "SYNTHETIC data; test families never used for training or threshold fitting."}
    Path(a.model).with_name("train_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"model {clf.hash} saved to {a.model} in {report['train_seconds']}s")
    for lab, m in held.items():
        print(f"  {lab:20s} P={m['precision']} R={m['recall']} R(incl review)={m['recall_incl_review']} "
              f"FPR={m['fpr']}")
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    gc = GenConfig(n_calls=a.calls, seed=a.seed, split=a.split, adversarial_rate=a.adversarial)
    events, truth, stats = generate(gc)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        for e in events:
            fh.write((e if isinstance(e, str) else json.dumps(e, ensure_ascii=False)) + "\n")
    Path(str(out) + ".truth.json").write_text(json.dumps({"stats": stats, "truth": truth}), encoding="utf-8")
    print(json.dumps(stats))
    return 0


def _load_clf(path: str | Path) -> Classifier:
    if not Path(path).exists():
        print(f"model {path} not found; training (deterministic, ~30-60s)...", flush=True)
        from .train import train_classifier

        clf, _ = train_classifier(7)
        clf.save(path)
    return Classifier.load(path)


def audit(events: list[Any], cfg: Config, model: str | Path, shards: int, out: Path) -> dict[str, Any]:
    clf = _load_clf(model)
    res = run(events, cfg, str(model), n_shards=shards, work_dir=str(out))
    out.mkdir(parents=True, exist_ok=True)
    audit_path = out / "audit_log.jsonl"
    if audit_path.exists():
        audit_path.unlink()
    with AuditLog(audit_path) as log:
        log.append("run_started", {"config_hash": cfg.hash, "model_hash": clf.hash, "shards": shards,
                                   "n_input_events": len(events)})
        log.extend("report", res.reports)
        log.extend("dead_letter", res.dlq)
        log.append("run_finished", {"stats": res.stats})
    latest = sorted(res.latest.values(), key=lambda r: (-r["risk_score"], r["call_id"]))
    _write_jsonl(out / "reports.jsonl", latest)
    _write_jsonl(out / "alerts.jsonl", res.alerts[:20000])
    _write_jsonl(out / "dead_letter.jsonl", res.dlq)
    lat = sorted(res.latencies_us)
    n_ev = len(lat)
    perf = {
        "wall_s": round(res.wall_s, 3),
        "events": n_ev,
        "calls": len(res.latest),
        "throughput_events_per_s": round(n_ev / res.wall_s, 1) if res.wall_s else None,
        "throughput_calls_per_s": round(len(res.latest) / res.wall_s, 1) if res.wall_s else None,
        "ingest_latency_us": {"p50": round(percentile(lat, 0.5), 1), "p95": round(percentile(lat, 0.95), 1),
                              "p99": round(percentile(lat, 0.99), 1), "max": round(lat[-1], 1) if lat else 0},
        "shards": res.shard_info,
    }
    ok, n, _, err = verify(audit_path)
    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config_hash": cfg.hash,
        "model_hash": clf.hash,
        "stats": res.stats,
        "performance": perf,
        "verdicts": {v: sum(1 for r in latest if r["verdict"] == v) for v in ("PASS", "REVIEW", "VIOLATION")},
        "audit": {"ok": ok, "records": n, "error": err},
        "dlq_codes": _count(d["code"] for d in res.dlq),
        "environment": env_info(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "config_snapshot.json").write_text(json.dumps(cfg.data, indent=2), encoding="utf-8")
    return summary


def _count(it) -> dict[str, int]:
    d: dict[str, int] = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items()))


def cmd_audit(a: argparse.Namespace) -> int:
    cfg = Config.load(a.config)
    events = _read_jsonl_raw(Path(a.input))
    s = audit(events, cfg, a.model, a.shards, Path(a.out))
    print(json.dumps({k: s[k] for k in ("verdicts", "stats", "audit")}, indent=2))
    truth_path = Path(a.input + ".truth.json")
    if truth_path.exists():
        _evaluate(Path(a.out), truth_path)
    return 0 if s["audit"]["ok"] else 2


def _evaluate(out: Path, truth_path: Path) -> dict[str, Any]:
    truth = json.loads(truth_path.read_text(encoding="utf-8"))["truth"]
    latest = {}
    with open(out / "reports.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            latest[r["call_id"]] = r
    m = detection_metrics(latest, truth)
    (out / "detection_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def _print_metrics(m: dict[str, Any]) -> None:
    print(f"\n{'policy':5} {'title':48} {'pos':>5} {'prec':>6} {'recall':>6} {'FPR':>6} {'flagR':>6} {'review':>6}")
    for pid, v in m.items():
        if pid.startswith("_"):
            continue
        f = lambda x: "  -   " if x is None else f"{x:6.3f}"  # noqa: E731
        print(f"{pid:5} {v['title'][:48]:48} {v['support_pos']:5d} {f(v['precision'])} {f(v['recall'])} "
              f"{f(v['fpr'])} {f(v['flagged_recall'])} {v['review_count']:6d}")
    print("call-level:", m["_call_level"])


def cmd_evaluate(a: argparse.Namespace) -> int:
    m = _evaluate(Path(a.out), Path(a.truth))
    _print_metrics(m)
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    ok, n, last, err = verify(a.path)
    print(json.dumps({"ok": ok, "records": n, "head": last, "error": err}))
    return 0 if ok else 1


def cmd_demo(a: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    out = Path(a.out)
    print(f"[1/4] model: {a.model}")
    clf = _load_clf(a.model)
    print(f"      hash={clf.hash}")
    print(f"[2/4] generating SYNTHETIC sample: {a.calls} calls (held-out phrase families, transport faults)")
    gc = GenConfig(n_calls=a.calls, seed=a.seed, split="test")
    events, truth, gstats = generate(gc)
    data = out / "sample_events.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    with open(data, "w", encoding="utf-8", newline="\n") as fh:
        for e in events:
            fh.write((e if isinstance(e, str) else json.dumps(e, ensure_ascii=False)) + "\n")
    Path(str(data) + ".truth.json").write_text(json.dumps({"stats": gstats, "truth": truth}), encoding="utf-8")
    print("      ", json.dumps(gstats))
    print(f"[3/4] auditing with {a.shards} shard(s)")
    cfg = Config.load(a.config)
    s = audit(_read_jsonl_raw(data), cfg, a.model, a.shards, out)
    p = s["performance"]
    print(f"      {p['events']} events, {p['calls']} calls in {p['wall_s']}s "
          f"({p['throughput_events_per_s']} ev/s); ingest latency us p50={p['ingest_latency_us']['p50']} "
          f"p95={p['ingest_latency_us']['p95']} p99={p['ingest_latency_us']['p99']}")
    print(f"      verdicts={s['verdicts']} dlq={s['dlq_codes']}")
    print(f"      audit chain ok={s['audit']['ok']} records={s['audit']['records']}")
    print("[4/4] detection metrics vs synthetic ground truth")
    m = _evaluate(out, Path(str(data) + ".truth.json"))
    _print_metrics(m)
    print(f"\ndone in {time.perf_counter() - t0:.1f}s; outputs in {out}")
    if a.serve:
        from .dashboard.server import serve

        serve(out, a.host, a.port)
    return 0 if s["audit"]["ok"] else 2


def cmd_bench(a: argparse.Namespace) -> int:
    from .bench import run_bench

    run_bench(a)
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    from .dashboard.server import serve

    serve(Path(a.out), a.host, a.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="voxwarden", description="Voice-agent safety & invariant auditor")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, out=True):
        sp.add_argument("--model", default=str(DEFAULT_MODEL))
        sp.add_argument("--config", default=None)
        if out:
            sp.add_argument("--out", default=str(DEFAULT_OUT))

    sp = sub.add_parser("train")
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--model", default=str(DEFAULT_MODEL))
    sp.set_defaults(fn=cmd_train)

    sp = sub.add_parser("generate")
    sp.add_argument("--calls", type=int, default=3000)
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--split", choices=["dev", "test"], default="test")
    sp.add_argument("--adversarial", type=float, default=0.0)
    sp.add_argument("--out", default=str(DEFAULT_OUT / "events.jsonl"))
    sp.set_defaults(fn=cmd_generate)

    sp = sub.add_parser("audit")
    common(sp)
    sp.add_argument("--input", required=True)
    sp.add_argument("--shards", type=int, default=4)
    sp.set_defaults(fn=cmd_audit)

    sp = sub.add_parser("evaluate")
    sp.add_argument("--out", default=str(DEFAULT_OUT))
    sp.add_argument("--truth", required=True)
    sp.set_defaults(fn=cmd_evaluate)

    sp = sub.add_parser("verify-audit")
    sp.add_argument("path")
    sp.set_defaults(fn=cmd_verify)

    sp = sub.add_parser("demo")
    common(sp)
    sp.add_argument("--calls", type=int, default=3000)
    sp.add_argument("--seed", type=int, default=2026)
    sp.add_argument("--shards", type=int, default=4)
    sp.add_argument("--serve", action="store_true")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8080)
    sp.set_defaults(fn=cmd_demo)

    sp = sub.add_parser("bench")
    common(sp)
    sp.add_argument("--calls", type=int, default=100000)
    sp.add_argument("--seed", type=int, default=4242)
    sp.add_argument("--shards", default="1,4,8")
    sp.add_argument("--adversarial", type=float, default=0.0)
    sp.set_defaults(fn=cmd_bench)

    sp = sub.add_parser("serve")
    sp.add_argument("--out", default=str(DEFAULT_OUT))
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8080)
    sp.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
