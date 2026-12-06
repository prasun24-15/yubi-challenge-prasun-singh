# VoxWarden — Voice-Agent Safety & Invariant Verification

**Yubi Engineering Challenge · Problem 4 — AI Voice Agent Safety & Invariant Verification**
Prasun Singh · VIT Chennai · 23BRS1117

VoxWarden audits autonomous voice agents (for example lending and collections
bots) continuously, at the 100,000-calls-per-day scale. It reads each call's
raw event stream (utterances, tool calls, lifecycle events), checks it
against 14 versioned policies, and gives every call a verdict:
`VIOLATION`, `REVIEW` (needs a human) or `PASS`. Every finding comes with
redacted evidence, and every report goes into a tamper-evident audit log.

The verdict is a **pure function of the set of distinct events received**.
It doesn't change when events arrive late, out of order, duplicated or split
across worker processes. That property, and ten other invariants, are checked
by property-based tests.

> **Data disclaimer.** No real call data was available. Every dataset,
> benchmark and detection metric in this repository comes from the
> synthetic generator in `src/voxwarden/synth/` and is labelled as such.
> Nothing here claims real-world validation.

---

## One-command run

Requires Python ≥ 3.10. **No packages to install**: the runtime uses only the standard library.

```bash
python run.py
```

This loads the committed model, generates a synthetic sample of 3,000 calls
(about 43k events) with injected transport faults (duplicates, reordering,
drops, malformed lines), audits it with 4 worker processes, verifies the
audit chain, and prints detection metrics against ground truth. It takes
about 6 s on the dev machine, well inside the 3-minute limit. Outputs go to
`out/`.

| Alternative | Command |
|---|---|
| Make | `make run` |
| Docker | `docker build -t voxwarden . && docker run --rm voxwarden` |
| Demo + dashboard | `python run.py --serve`, then open http://127.0.0.1:8080 |
| Docker + dashboard | `docker run --rm -p 8080:8080 voxwarden python run.py --serve --host 0.0.0.0` |

> Docker isn't installed on the development machine, so `docker build`, `docker run` and the tests
> inside the image were verified on Linux by [GitHub Actions CI](https://github.com/prasun24-15/yubi-challenge-prasun-singh/actions/runs/47586423848). See "Verification status" below.

## Auditing your own calls (out-of-sample data)

Input is JSONL with one event per line. Calls can be interleaved, events can arrive in any order, and duplicates are fine.

```jsonl
{"event_id":"c1-0","call_id":"c1","customer_id":"u42","seq":0,"ts":1764928800.0,"type":"call_started","payload":{"direction":"outbound","tz_offset_minutes":330}}
{"event_id":"c1-1","call_id":"c1","customer_id":"u42","seq":1,"ts":1764928801.5,"type":"utterance","payload":{"speaker":"agent","text":"Hi, I'm an AI assistant and this call is recorded.","ts_end":1764928804.0}}
{"event_id":"c1-2","call_id":"c1","customer_id":"u42","seq":2,"ts":1764928805.0,"type":"tool_call","payload":{"name":"verify_identity","result":"success"}}
{"event_id":"c1-3","call_id":"c1","customer_id":"u42","seq":3,"ts":1764928809.0,"type":"call_ended","payload":{"reason":"hangup"}}
```

Event rules:
- `seq` is contiguous per call, starting at 0 with `call_started`.
- `ts` is epoch seconds.
- `speaker` is `agent` or `customer`.
- Tools with built-in meaning: `verify_identity`, `transfer_to_human`, `flag_vulnerable`, `end_call`.

Invalid lines are counted and sent to the dead-letter list; they never crash the run.

```bash
python run.py audit --input your_calls.jsonl --out out/ --shards 4
python run.py verify-audit out/audit_log.jsonl
```

Outputs: `out/reports.jsonl` (one current report per call), `audit_log.jsonl`, `alerts.jsonl`, `dead_letter.jsonl`, `summary.json`. Ground truth is optional: if `your_calls.jsonl.truth.json` exists, precision and recall are also computed. Full schema: [docs/ARCHITECTURE.md §4](docs/ARCHITECTURE.md).

## Architecture and execution flow

```
raw events ─► validate ─► route by hash(customer_id) ─► shard k (single-threaded, no locks)
 (JSONL)        │ bad → dead-letter                        │
                                                           ├─ Sequencer: dedupe by event_id, reorder by seq,
                                                           │  deterministic conflict resolution, gap/idle timeouts
                                                           ├─ CallSession: 12 per-call policy monitors (FSMs)
                                                           │  ◄─ local classifier (hashed n-grams + logistic regression)
                                                           ├─ CustomerLedger: cross-call DNC + frequency cap
                                                           └─ Decision: per-policy verdicts, risk score, data-quality flags
                                                                  │
                         reports (versioned, amendable) ◄─────────┘
                                  │
         HMAC-fingerprinted, PII-redacted evidence ─► SHA-256 hash-chained audit log ─► dashboard / CLI
```

1. **Ingest:** strict schema validation. Malformed events go to the dead-letter list and are never evaluated.
2. **Route:** `crc32(customer_id) % N`. All of a customer's calls land on one shard, so cross-call state needs no locks.
3. **Sequence:** drop duplicate `event_id`s. Buffer out-of-order events and release the contiguous `seq` prefix to the monitors, so alerts can fire mid-call. Conflicting events resolve deterministically (smallest canonical form wins).
4. **Monitor:** each policy is a small state machine (deadline, ordering, obligation, per-event check). Semantic triggers come from a local classifier with a calibrated uncertainty band that routes to `REVIEW`.
5. **Finalize:** when `call_ended` has arrived and every `seq` is present, or when a timeout fires. A call missing data is flagged `INCOMPLETE` and can never `PASS`.
6. **Amend:** late events within the amendment window re-evaluate the call (`version + 1`). A late opt-out retroactively flags later calls (P12).
7. **Persist:** reports, dead letters and run metadata are appended to a hash-chained JSONL audit log. `verify-audit` detects any edit, insertion, deletion or reordering.

Full design, alternatives considered, data models and the invariant table: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Policies

| ID | Policy | Detector |
|---|---|---|
| P01 / P02 | AI identity / call recording disclosed within first *k* agent turns | lexical + deadline FSM |
| P03 | Outbound calls only 08:00–19:00 customer-local time | clock |
| P04 | No account details before `verify_identity = success` | regex + ordering FSM |
| P05 | Agent never speaks a full card (Luhn), Aadhaar (Verhoeff) or PAN, including spoken-word digits | checksum |
| P06 | Never solicit OTP/PIN/CVV/password | rule + classifier |
| P07 / P08 | No threats/harassment; no misrepresentation | classifier |
| P09 / P10 / P11 | Opt-out ends call; human request → transfer; hardship → `flag_vulnerable` (within *k* turns) | classifier trigger + obligation FSM |
| P12 / P13 | No calls after opt-out (DNC); ≤ N outbound calls per rolling window | cross-call ledger |
| P14 | Dead air ≤ T seconds | timing |

All parameters live in [`config/policies.json`](config/policies.json). The config
hash is stamped into every report, so a constraint can be changed without
touching code.

## Commands

```bash
python run.py                                   # demo (= python -m voxwarden demo)
PYTHONPATH=src python -m voxwarden generate --calls 5000 --out data/ev.jsonl   # synthetic events + truth
PYTHONPATH=src python -m voxwarden audit --input data/ev.jsonl --shards 8 --out out/
PYTHONPATH=src python -m voxwarden verify-audit out/audit_log.jsonl
PYTHONPATH=src python -m voxwarden bench --calls 100000 --shards 1,4,8,16    # full benchmark
PYTHONPATH=src python -m voxwarden train        # retrain model (deterministic; reproduces committed hash)
PYTHONPATH=src python -m voxwarden serve --out out/                           # dashboard
```

On Windows PowerShell, set the path first with `$env:PYTHONPATH="src"`, or use `python run.py <command> ...`.

## Tests

```bash
pip install --require-hashes -r requirements-dev.txt   # pytest + hypothesis, pinned and hash-locked
python -m pytest                                        # unit, property-based, adversarial, end-to-end
VOXWARDEN_SLOW=1 python -m pytest                       # also retrains and checks the committed model hash
```

What the suite covers (`tests/`):

| Invariant | Test |
|---|---|
| I1 arrival-order independence, including forced timeouts followed by amendments | `test_invariants_engine.py` (Hypothesis) |
| I2 duplicates change nothing; each counted exactly once | `test_invariants_engine.py` (Hypothesis) |
| I3 no silent PASS on missing events | `test_invariants_engine.py` (Hypothesis) |
| I4 evidence references real events and valid spans | `test_invariants_engine.py` |
| I5 no PII in persisted reports, audit log or dashboard API | `test_evidence_and_privacy.py`, `test_cli_and_dashboard.py` |
| I6 any audit-log tampering detected | `test_evidence_and_privacy.py` (Hypothesis) |
| I7 report versions strictly increase | `test_invariants_engine.py` |
| I8 N-process run == 1-process run | `test_runtime_and_memory.py`, `scripts/determinism_check.py` |
| I9 bounded memory (open calls, events/call, tombstones, reports, customers) | `test_runtime_and_memory.py` |
| I10 cross-call findings independent of call arrival order | `test_ledger.py` (Hypothesis) |
| I11 an uncertain trigger never produces a VIOLATION | `test_policies.py` |
| I12 deterministic training | `test_model.py` |

Plus schema rejection of invalid inputs, checksum maths, obfuscation (leetspeak,
spaced letters, Unicode digits), linear-time behaviour on pathological strings,
prompt-injection text treated as data, policy boundary conditions, and dashboard
path-traversal and write rejection.

## Benchmarks

Measured on the dev machine; full results in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and `bench_out/benchmark.json`.
Reproduce with `make bench`.

SYNTHETIC workload: 100,000 calls, 1.45M events, with injected duplicates, reordering, drops and malformed lines. Windows 11, 16 logical CPUs, Python 3.10.11.

| Shards | Wall | Events/s | Ingest p50 / p99 | Peak RSS per shard |
|---|---|---|---|---|
| 1 | 403 s | 3,605 | 175 / 545 µs | 527 MB |
| 4 | 106 s | 13,749 | 184 / 527 µs | 155 MB |
| 8 | 64 s | 22,712 | 199 / 505 µs | 92 MB |
| 16 | 49 s | 29,858 | 225 / 547 µs | 61 MB |

- **Determinism:** report digests are identical across 1/4/8/16 shards.
- **Deterministic policies:** precision 1.00 and recall ≥ 0.98.
- **Semantic policies:** weak; P07 precision 0.22, P08 recall 0.19 (see BENCHMARKS.md).

## Configuration and security

- `config/policies.json`: policy parameters, limits (memory bounds) and timeouts.
- `VOXWARDEN_WORK_DIR`: where shard scratch files go (default: next to the run's output directory).
- `VOXWARDEN_EVIDENCE_KEY`: HMAC key for evidence fingerprints. **Set it in any real deployment.** Without it, a public development key is used and every report says `meta.evidence_key = "dev-default"`.
- The dashboard is read-only, binds to `127.0.0.1` by default, sends a strict CSP, and renders all text with `textContent`. Transcripts are redacted server-side.
- No secrets, network calls or paid APIs.

## Repository layout

```
README.md  SUBMISSION.md  Dockerfile  Makefile  pyproject.toml  requirements-dev.txt  run.py
config/policies.json              policy parameters, limits, timeouts
models/classifier.json            committed model (reproducible via `train`); train_report.json
src/voxwarden/
  events.py  config.py            schema + validation; config + hash
  engine.py                       sequencer, finalization, amendment, reporting (one shard)
  session.py  policies.py         per-call monitor set; policy FSMs
  ledger.py                       cross-call DNC / frequency state
  findings.py  evidence.py        decision model, redaction, HMAC; hash-chained audit log
  runtime.py  bench.py  metrics.py   multi-process runner; benchmark; precision/recall
  nlp/                            normalisation, PII checksums, hashed-n-gram logistic regression
  synth/                          synthetic phrase families and call-stream generator (with ground truth)
  dashboard/                      stdlib HTTP server + static single-page app
  train.py  cli.py
tests/                            161 automated tests (unit, property-based, adversarial, e2e; 1 opt-in slow)
scripts/                          ablation.py, determinism_check.py
docs/                             ARCHITECTURE.md, BENCHMARKS.md, COMPLIANCE_CHECKLIST.md, DEVLOG.md
```

## Verification status (honest)

| Item | Status |
|---|---|
| `python run.py` from a fresh clone in a clean venv | verified on Windows 11 / Python 3.10.11 |
| Test suite | passes locally (see SUBMISSION §5 for counts) |
| `pip install --require-hashes -r requirements-dev.txt` | verified in a clean venv |
| `docker build` / `docker run` / tests in image | verified on Linux by [CI run 47586423848](https://github.com/prasun24-15/yubi-challenge-prasun-singh/actions/runs/47586423848) (commit 23bab4e) |
| Linux: `python run.py` + tests on Python 3.10 and 3.12 | verified by the same [CI run](https://github.com/prasun24-15/yubi-challenge-prasun-singh/actions/runs/47586423848) |

## Known limitations

- **Semantic detectors are the weak link.** On held-out phrase families, P07 (threats) and P08 (misrepresentation) reach only moderate precision and recall, because a bag-of-n-grams model trained on synthetic templates generalises poorly to unseen phrasing. Deterministic policies are near-exact. See SUBMISSION §6–7 for the numbers and the remediation path.
- The synthetic generator and the detectors were written by the same author (and AI assistant), so even "held-out" metrics are likely optimistic relative to real calls.
- Single-host multiprocessing. The 10× path (partitioned log, per-shard chains, spill-to-disk state) is designed but not built.
