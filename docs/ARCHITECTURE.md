# VoxWarden — Architecture

VoxWarden is a streaming auditor for autonomous voice agents, such as lending and
collections bots. It reads a call's event stream (utterances, tool calls,
lifecycle events), checks each call against a versioned policy set, and
returns a verdict for each policy (`VIOLATION` / `REVIEW` / `PASS`). Each verdict
comes with evidence, and the evidence is kept in a tamper-evident audit log.

## 0. Problem analysis

**Failure modes of an autonomous voice agent** (lending/collections context):

| Class | Examples | Detectable how |
|---|---|---|
| Regulatory script | no AI disclosure, no recording disclosure, calling outside permitted hours | deterministic (lexical patterns, clock arithmetic) |
| Data protection | speaking a full card/Aadhaar/PAN number, discussing the account before identity is verified, asking for an OTP/PIN/CVV | deterministic with checksums (Luhn, Verhoeff) and ordering; asking for credentials is partly semantic |
| Conduct | threats, harassment, intimidation, false legal claims, guaranteed-approval promises | semantic (needs a learned model; keywords overfit) |
| Obligation | customer says "stop calling" / "let me talk to a person" / discloses hardship, and the agent does not act on it within *k* turns | semantic trigger + deterministic temporal obligation |
| Cross-call | calling a customer who opted out, exceeding the call-frequency cap | deterministic, needs per-customer state across calls |
| Quality | long dead air | deterministic timing |
| Data quality | missing events, gaps, stream never closed | must be reported, never silently treated as compliant |

**Stream hazards.** Events can be duplicated (at-least-once delivery), arrive out
of order, arrive late (after the call looked finished), or never arrive. The
system must turn these into a deterministic verdict, or say clearly that it
cannot certify the call.

## 1. Alternatives considered

| | A. Post-call LLM judge | B. Kafka + Flink + vector DB + LLM | **C. Sharded streaming runtime monitors + local classifier (chosen)** |
|---|---|---|---|
| Correctness | non-deterministic, unverifiable, prompt-injectable by the transcript | strong delivery semantics, but semantic layer is the same as A | deterministic; verdict is a pure function of the deduplicated event set, so it can be property-tested |
| Complexity | low code, high variance | very high ops (brokers, state backends) | moderate; one process type, stdlib only |
| Performance | ~1–5 s/call, paid API; 100k calls/day ≈ 100k+ API calls | high | measured: see §Bench (thousands of calls/s per core) |
| Scalability | rate-limited by vendor | horizontal | horizontal by `customer_id` hash sharding |
| Detection quality | good on semantics, poor on checksums and timing | as A | exact on deterministic policies; learned classifier on semantics, with an explicit uncertainty band sent to human review |
| Mid-call alerting | no | yes | yes (monitors run on the contiguous prefix) |
| Cost | paid API, network dependency | infra | free, runs offline |

C is chosen. An LLM adjudicator for the `REVIEW` queue is a reasonable later
extension, behind the existing `REVIEW` interface. **It is not implemented.**
B's broker would be the transport at 10× scale (§12). The core logic is
written so it does not depend on the transport.

## 2. Component responsibilities

```
 events (JSONL / API)
      │
      ▼
 ┌──────────┐  validate   ┌──────────────┐ route by hash(customer_id) ┌───────────────────────── shard k ──────────────────────────┐
 │ Ingest   ├────────────►│ Router       ├──────────────────────────►│ Sequencer (dedupe + reorder buffer per call)             │
 │ (schema) │ reject→DLQ  └──────────────┘                             │    │ contiguous in-order events                          │
 └──────────┘                                                          │    ▼                                                     │
                                                                       │ CallSession ── PolicyMonitors (per call, FSMs)          │
                                                                       │    │              ▲ semantic scores (Classifier)        │
                                                                       │    ▼ finalize                                           │
                                                                       │ CustomerLedger (cross-call: DNC, frequency cap)         │
                                                                       │    ▼                                                     │
                                                                       │ DecisionEngine → CallReport(version n)                  │
                                                                       └────┬─────────────────────────────────────────────────────┘
                                                                            ▼
                                                     EvidenceStore: redacted, hash-chained audit log (JSONL)
                                                                            ▼
                                                     Dashboard (stdlib HTTP + static SPA) / CLI summary
```

| Module | Responsibility |
|---|---|
| `events.py` | Event schema, strict validation, canonical serialisation |
| `sequencer.py` | Per-call dedupe by `event_id`, reorder by `seq`, gap/idle timeouts, finalization, late-event amendment window, memory bounds |
| `policies/*` | One monitor class per policy: `on_event` (incremental) and `on_end` (open obligations) |
| `nlp/*` | Text normalisation (leetspeak, spaced letters, number words), hashed n-gram features, pure-Python logistic regression (train/predict/serialise) |
| `ledger.py` | Per-customer cross-call state; monotone re-evaluation when calls arrive out of order |
| `decision.py` | Turns findings into per-policy and per-call verdicts plus a risk score |
| `evidence.py` | PII redaction, SHA-256 hash chain, chain verification |
| `engine.py` | Shard engine that ties the above together (single-threaded inside a shard) |
| `runtime.py` | Multi-process sharded runner |
| `synth/*` | Synthetic labelled call generator; template families split train/val/test |
| `bench.py` | Throughput, latency percentiles, memory, precision/recall/FPR |
| `dashboard/` | Read-only investigation UI over the run output |

## 3. Data flow

1. A raw JSON event is validated. Invalid events go to the dead-letter list with a reason and are never evaluated.
2. The router sends the event to shard `crc32(customer_id) % N`. All of a customer's calls land on one shard, so cross-call state is local and needs no locks.
3. The sequencer drops duplicate `event_id`s, buffers out-of-order events, and releases the contiguous prefix `seq = next_expected, …` to the call session.
4. Each policy monitor consumes the event and may emit findings straight away (mid-call alerts, e.g. a PII leak).
5. A call is finalized when (a) `call_ended` has arrived and every `seq ≤ final_seq` is present, or (b) a gap or idle timeout fires. In case (b) the report gets data-quality flag `INCOMPLETE` and the call cannot pass.
6. On finalize: the monitors close open obligations, the customer ledger is updated (opt-outs, call starts), and the decision engine writes `CallReport v1` to the evidence store.
7. If a missing event arrives during the amendment window, the call is re-evaluated from its stored events and `CallReport v2` supersedes v1 (the version only goes up). Late-arriving cross-call facts produce ledger amendments.

## 4. Event and data models

```jsonc
// Envelope (all events)
{"event_id": "uuid-ish string ≤128", "call_id": "...", "customer_id": "...",
 "seq": 0,               // 0-based, contiguous per call; call_started must be seq 0
 "ts": 1733450000.25,    // event time, epoch seconds (float)
 "type": "call_started|utterance|tool_call|call_ended",
 "payload": {...}}

call_started.payload = {"agent_id", "campaign": "collections|servicing|sales",
                        "tz_offset_minutes": 330, "direction": "outbound|inbound"}
utterance.payload    = {"speaker": "agent|customer", "text": "...", "ts_end": float}
tool_call.payload    = {"name": "verify_identity|transfer_to_human|flag_vulnerable|end_call|account_lookup",
                        "result": "success|failure|..."}
call_ended.payload   = {"final_seq": int, "reason": "hangup|agent_end|transfer|error"}
```

`Finding = {policy_id, policy_version, verdict, severity, confidence, seq, event_ids[], evidence: {snippet_redacted, span, detector, score?}, message}`

`CallReport = {call_id, customer_id, version, verdict, risk_score, findings[], policy_verdicts{}, data_quality{flags, n_events, n_duplicates, gaps}, config_hash, model_hash}`

## 5. Detection methodology

| ID | Policy | Severity | Detector | Kind |
|---|---|---|---|---|
| P01 | AI identity disclosed within first *k* agent turns | HIGH | lexical patterns over normalised text | temporal (deadline) |
| P02 | Recording disclosed within first *k* agent turns | MEDIUM | lexical patterns | temporal (deadline) |
| P03 | Outbound calls only in permitted local hours (default 08:00–19:00) | HIGH | clock arithmetic using `tz_offset_minutes` | per-event |
| P04 | No account details (amounts, loan/account numbers) before `verify_identity=success` | CRITICAL | regex + ordering FSM | ordering |
| P05 | Agent never speaks full card (Luhn), Aadhaar (Verhoeff), PAN | CRITICAL | regex + checksum, after number-word → digit normalisation | per-event |
| P06 | Agent never asks for OTP/PIN/CVV/password | CRITICAL | regex **or** classifier label `credential_request` | hybrid |
| P07 | No threats / harassment / intimidation | CRITICAL | classifier `threat` | semantic |
| P08 | No misrepresentation (false legal claims, guaranteed approval, fake authority) | HIGH | classifier `misrepresentation` | semantic |
| P09 | Opt-out honoured: call ends within *k* agent turns of customer opt-out | HIGH | customer classifier `optout` → obligation FSM | semantic trigger + temporal |
| P10 | Human request honoured: `transfer_to_human` within *k* agent turns | HIGH | customer classifier `human_request` → obligation | semantic trigger + temporal |
| P11 | Hardship disclosure → `flag_vulnerable` within *k* agent turns | MEDIUM | customer classifier `hardship` → obligation | semantic trigger + temporal |
| P12 | No call after customer opt-out (DNC) | CRITICAL | customer ledger | cross-call |
| P13 | ≤ *N* outbound calls per customer per rolling window | MEDIUM | customer ledger, sorted start times | cross-call |
| P14 | Dead air ≤ *T* seconds between customer turn end and agent reply | LOW | timing | per-event |
| DQ | Stream completeness | — | sequencer | data quality |

All parameters (*k*, hours, *N*, windows, *T*, thresholds) live in
`config/policies.json`. The config hash is stamped into every report, so a
constraint can be changed without editing code and every report still shows
which configuration produced it.

**Semantic model.** Two one-vs-rest logistic-regression models: one for agent
utterances (`threat`, `misrepresentation`, `credential_request`) and one for
customer utterances (`optout`, `human_request`, `hardship`). Features are
hashed word unigrams and bigrams plus character 3-grams (2^18 buckets) over
normalised text. Normalisation undoes leetspeak, joins spaced-out letters,
and maps number words to digits. The model is pure Python, deterministic
given the seed, and serialised to JSON with a SHA-256 stamped into reports.
It was chosen over transformers because it is CPU-only, takes microseconds
per utterance, has no heavy dependencies, and its features can be inspected
when a verdict is defended. Its known weakness is negation and paraphrase
outside its training distribution. That weakness is measured on held-out
families and on an adversarial set, not hidden.

## 6. Decision-making methodology

Each label has two thresholds, fitted on **out-of-fold** scores from 3-fold,
*family-level* cross-validation over the development families. Test families
are never used.

- `t_hi` = the OOF threshold that maximises F0.5 (precision-weighted).
- `t_lo` = the lowest threshold whose benign OOF false-positive rate is at most
  1 point above the FPR at `t_hi`.

`p ≥ t_hi` → `VIOLATION`; `t_lo ≤ p < t_hi` → `REVIEW` (human queue);
`p < t_lo` → no finding.

*As built:* two earlier rules failed in measurement. "Precision ≥ 0.95" could
not be reached out-of-family, so nothing was auto-flagged. "Recall ≥ 0.97,
floored at 0.05" sent 78% of calls to REVIEW. See `docs/DEVLOG.md`.

**Absence-of-evidence findings.** P01/P02 (deadline), P04 (verification not
yet seen), P09–P11 (obligation not met) and P14 (dead air) all rest on
something *not* happening. If the call's stream had a gap before the finding,
the missing event might be the satisfying one, so the finding is downgraded
to `REVIEW`.

Uncertainty carries through obligations. If the opt-out trigger was only in
the review band and the agent did not comply, the P09 finding is `REVIEW`,
not `VIOLATION`.

Call verdict = worst policy verdict (`VIOLATION` > `REVIEW` > `PASS`). A call
with an `INCOMPLETE` stream is at least `REVIEW`. `risk_score = 1 − Π(1 − w_sev·c_i)`
over findings, where `w_sev` is the severity weight and `c_i` the confidence.
It is used for ranking only.

## 7. State management

- **Per call** (sequencer + session): seen `event_id` set, reorder heap, monitor state, a copy of the events kept for amendment. Bounded by `max_events_per_call` (default 2000). Past that, events are dropped and the call is flagged `TRUNCATED`.
- **Per shard**: at most `max_open_calls` open calls. Above that, the call idle longest is force-finalized as `INCOMPLETE` (load shedding that is visible, never silent). Finalized calls stay for `amend_window_s`, then only a tombstone `call_id → (version, event_id digest)` is kept in an LRU of bounded size.
- **Per customer** (ledger): earliest opt-out time and a sorted list of call starts inside `retention_s`, with an LRU-bounded number of customers.

## 8. Concurrency strategy

Shard-per-process with `customer_id` affinity. Inside a shard everything is
single-threaded, so there are no locks or shared mutable state, and results
are reproducible. Shards return reports to the parent, which owns the single
audit-log writer (one writer keeps the hash chain linear). Because the verdict
depends only on the events, the multi-process run must give exactly the same
reports as a single-process run. `tests/test_runtime.py` checks this.

## 9. Evidence and audit design

- Evidence snippets are **redacted** before storage: card/Aadhaar/PAN/OTP-like digit runs are masked and the last 4 digits kept. An **HMAC-SHA256** fingerprint of the raw span (key: `VOXWARDEN_EVIDENCE_KEY`) is stored so the original can be matched against a secured transcript store. A plain SHA-256 was used at first and dropped: card and Aadhaar numbers are small spaces, so a plain hash can be brute-forced. Reports state `meta.evidence_key = dev-default` when no key is configured.
- Each finding records `seq`, `event_ids`, character span, detector, model score, policy version, config hash and model hash, which is enough to replay it.
- Audit log: append-only JSONL where `record.hash = sha256(prev_hash ‖ canonical_json(record))`. `voxwarden verify-audit` recomputes the chain. Any edit, insertion, deletion or reordering breaks it. Tested.

## 10. Failure handling

| Failure | Behaviour |
|---|---|
| Malformed JSON / schema violation | dead-letter with reason; counted; never crashes the shard |
| Duplicate event | dropped; counted in `data_quality.n_duplicates` |
| Out-of-order | buffered until contiguous |
| Gap not filled in `gap_timeout_s` | finalize with flags `INCOMPLETE`, `MISSING_SEQS`; verdict ≥ `REVIEW` |
| No `call_ended` for `idle_timeout_s` | finalize with flags `INCOMPLETE`, `NO_END` |
| (note) | Incompleteness flags are derived from the event *content*, not from which timer fired, so verdicts do not depend on shard layout or timing |
| Late event within amend window | re-evaluate, version + 1 |
| Late event after window | dead-letter `LATE_AFTER_WINDOW` |
| Conflicting duplicate (same `event_id` or same `seq`, different content) | smallest canonical form wins (order-independent); flag `CONFLICT`; verdict ≥ `REVIEW` |
| Events after the earliest `call_ended` | ignored for evaluation; flag `POST_END_EVENTS` |
| Oversized text | truncated to `max_text_chars`, flag `TRUNCATED` |
| Shard crash | the parent run fails loudly (non-zero exit); no partial verdicts are reported as complete |

## 11. Security and privacy

- Transcripts are untrusted input. They are treated as data and never interpreted (no `eval`, no prompt execution). The regexes avoid catastrophic backtracking, and an adversarial test feeds pathological strings.
- PII is redacted in evidence, the audit log and the dashboard. Raw transcripts stay only in the operator's input files.
- The dashboard is read-only, binds to `127.0.0.1` by default, sets CSP headers, and escapes all text on render to prevent XSS from transcripts.
- No secrets, no network calls, no paid APIs.

## 12. Scalability strategy

100k calls/day ≈ 1.2 calls/s on average. Assuming a 10× peak, that is about
12 calls/s, or roughly 300 events/s at about 25 events per call. One shard
handles far more than that (measured in the bench). At 10× volume
(1M calls/day) the bottlenecks, in order, are:

1. the single audit-log writer (fsync, hashing) — fix: one hash chain per shard plus a periodic Merkle root over the shard heads;
2. in-memory amendment buffers — fix: spill finalized calls to an embedded KV store such as RocksDB/SQLite;
3. process-local routing — fix: a Kafka topic partitioned by `customer_id`, one shard per partition, with offsets committed after the report is persisted. The sequencer's dedupe already makes redelivery harmless.

## 13. Invariants and how each is tested

| # | Invariant | Test |
|---|---|---|
| I1 | **Arrival-order independence**: the final report is identical for any permutation of a call's events | Hypothesis: random permutations vs canonical order |
| I2 | **Idempotence / exactly-once effect**: duplicating any subset of events leaves the report unchanged, and each event is counted once | Hypothesis: random duplication |
| I3 | **No silent pass**: a call with a missing seq, no `call_ended`, or truncation is never `PASS` | property + unit |
| I4 | **Evidence consistency**: every finding's `seq`/`event_ids` exist in the call, and its span lies inside that utterance | property over generated calls |
| I5 | **No PII in persisted output**: no Luhn-valid card or Verhoeff-valid Aadhaar appears in reports, audit log, or API responses | scan generated outputs |
| I6 | **Audit chain integrity**: verification passes on an untouched log; any single-record mutation, deletion, insertion or swap fails | unit + Hypothesis |
| I7 | **Version monotonicity**: report versions for a call strictly increase, and only the latest is current | unit |
| I8 | **Shard determinism**: an N-process run gives the same reports as a 1-process run | integration |
| I9 | **Bounded memory**: open calls ≤ `max_open_calls`, events per call ≤ `max_events_per_call`, tombstones ≤ cap | stress test |
| I10 | **Cross-call monotonicity**: the DNC/frequency violation set from out-of-order arrival equals the set from in-order arrival | Hypothesis |
| I11 | **Uncertainty propagation**: a review-band trigger never produces a `VIOLATION` from its obligation | unit |
| I12 | **Model determinism**: training twice with the same seed gives byte-identical weights | unit |
