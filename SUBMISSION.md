**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification (VoxWarden)
**Candidate Name:** Prasun Singh
**Institution & Roll Identifier:** VIT Chennai | 23BRS1117
**GitHub Repository Link:** https://github.com/prasun24-15/yubi-challenge-prasun-singh
**Target Commit Hash:** b070b2f203d7d33d1a5257629f396609867611f5

### 1. Problem Definition
Continuously audit voice agents making 100,000 calls/day against regulatory, privacy and conduct policies, from an unreliable event stream (duplicated, reordered, late, missing). Every call gets a defensible verdict with evidence, and a call that wasn't fully seen is never certified.

### 2. Solution Approach with usecase
1. The platform streams call events (utterances, tool calls, start/end) into VoxWarden.
2. Events are validated, deduplicated and sequenced. Monitors raise **mid-call alerts** (e.g. a card number read aloud).
3. At call end: per-policy `VIOLATION` / `REVIEW` / `PASS`, with redacted evidence tied to event ids.
4. Compliance staff triage the review queue, inspect transcripts, and verify the audit chain.

Trade-off: deterministic monitors + local classifier instead of an LLM judge. Reproducible, property-testable, free, microseconds per event. Cost: weaker semantic detection, partly routed to humans by the uncertainty band.

### 3. User Interface Design wherever applicable
Local read-only dashboard: KPIs, per-policy counts, alert feed, call search, call detail (finding → highlighted transcript line), review queue, system health. Strict CSP, server-side redaction.

### 4. System Architecture & Technical Approach
A call is an event sequence; each policy a runtime monitor (deadline, ordering, obligation, per-event). The report is a **pure function of the deduplicated event set**: conflicts resolve to the smallest canonical event, incompleteness flags derive from content. Sharding by `crc32(customer_id)` keeps cross-call state (DNC, frequency cap) local and lock-free; it is recomputed from per-call facts, so late calls amend earlier reports.

Structures: per-call seq dict + digest set; bounded LRU `OrderedDict`s; sorted lists + `bisect` for windows; SHA-256 hash-chained audit log; HMAC evidence fingerprints; Luhn/Verhoeff checksums. Semantics: stdlib logistic regression on hashed word/char n-grams, thresholds from family-level out-of-fold CV.

### 5. Invariants, Concurrency & Edge Conditions
Each guarded by property-based/unit tests (161 total: 160 pass by default, 1 opt-in slow retrain check):
- I1/I2 verdict independent of arrival order and duplicates (incl. forced timeouts + amendments)
- I3 missing/conflicting events never PASS; I11 uncertain trigger never VIOLATION
- I4 evidence references real events/spans; I5 no checksum-valid PII persisted or served
- I6 audit tampering detected; I7 monotonic versions; I8 N shards ≡ 1 shard
- I9 bounded memory, visible load-shedding; I10 cross-call order independence; I12 deterministic training

Edge cases: malformed/oversized/deeply-nested input, post-end events, customer mismatch, spoken and Unicode digits, leetspeak, prompt-injection text, regex-pathological strings, hour/window boundaries.

### 6. Empirical Benchmarks & Performance Metrics
SYNTHETIC data, held-out phrase families. Windows 11, Ryzen (16 logical CPUs), Python 3.10.11, stdlib only. 100,000 calls / 1.45M events with injected faults (5% duplicates, reordering, 0.2% drops, 0.1% malformed). Full tables: `docs/BENCHMARKS.md`.

| Shards | Wall | Events/s | p50 / p99 µs | RSS/shard |
|---|---|---|---|---|
| 1 | 403 s | 3,605 | 175 / 545 | 527 MB |
| 8 | 64 s | 22,712 | 199 / 505 | 92 MB |
| 16 | 49 s | 29,858 | 225 / 547 | 61 MB |

One core handles about 214× the average 100k/day rate. Report digests are identical for 1/4/8/16 shards (I8). With a 50-call cap, open calls never exceeded 50 and all 1,818 evicted calls were flagged.

Detection (call-level, per policy): deterministic P01–P05, P13, P14 have precision 1.00 and recall ≥ 0.98. Semantic policies are weak: P06 precision 0.61 / recall 0.69, P07 0.22 / 0.53, P08 0.35 / 0.19, P11 0.25 / 0.81. Overall call-level precision is 0.82, recall 0.87, FPR 0.10. With 30% of utterances obfuscated: precision 0.80, recall 0.86.

### 7. Trade-Off Analysis & Scalability Limits
In-memory amendment buffers trade RAM for exactness (bounded); n-gram model trades semantic quality for speed and auditability; one audit writer gives a linear chain but serialises output.

At 10× (1M calls/day ≈ 12 calls/s) compute is not the limit. Bottlenecks: (1) single audit writer → per-shard chains + periodic Merkle root; (2) in-memory amendment/ledger state → embedded KV spill; (3) process-local routing → Kafka partitioned by `customer_id`, offsets committed after persistence (dedupe makes redelivery safe). Quality bottleneck: the classifier → fine-tuned small transformer on real labelled transcripts, LLM adjudicator only for REVIEW.

### 8. AI Assistance Audit Log (Mandatory)
Tool: Claude Code (Claude Opus 5.5) generated most code, tests and docs from my specification. Genuine flaws, caught by measurement/tests (details: `docs/DEVLOG.md`):
- Thresholds fitted on a one-family validation split → held-out recall 0.00; fixed with family-level OOF CV, F0.5.
- Normaliser mapped `!`→`i` ("threat!!"→"threatii"); caught by unit test.
- `isdigit()` accepted `²`, crashing PII detection; found by Hypothesis.
- Plain SHA-256 of card numbers (brute-forceable) → HMAC.
- Unsorted ledger amendments and timing-dependent flags broke shard determinism (I8); fixed.
