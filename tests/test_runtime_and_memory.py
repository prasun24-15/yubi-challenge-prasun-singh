"""I8 (shard determinism) and I9 (bounded memory) + router behaviour."""
import copy

from voxwarden.bench import content_digest
from voxwarden.engine import ShardEngine, run_events
from voxwarden.runtime import partition, run, shard_of
from voxwarden.synth.calls import GenConfig, generate

from .conftest import MODEL_PATH, CallScript


def test_i8_multi_process_equals_single_process(cfg):
    events, _, _ = generate(GenConfig(n_calls=400, seed=21))
    r1 = run(copy.deepcopy(events), cfg, str(MODEL_PATH), n_shards=1)
    r3 = run(copy.deepcopy(events), cfg, str(MODEL_PATH), n_shards=3)
    assert len(r1.latest) == len(r3.latest) == 400
    assert content_digest(r1.latest) == content_digest(r3.latest)
    assert r1.stats["duplicates"] == r3.stats["duplicates"]


def test_router_affinity_and_rejects():
    evs = [{"customer_id": "a", "x": 1}, {"customer_id": "a", "x": 2}, "{bad json", {"no": "customer"}, 7]
    shards, dlq = partition(evs, 4)
    assert sum(len(s) for s in shards) == 2
    assert len(shards[shard_of("a", 4)]) == 2
    assert len(dlq) == 3


def test_i9_open_calls_bounded_and_eviction_visible(cfg, clf):
    small = cfg.with_overrides({"limits": {"max_open_calls": 25}})
    eng = ShardEngine(small, clf)
    seen_max = 0
    # 200 calls whose call_ended never arrives
    for i in range(200):
        s = CallScript(call_id=f"m{i}", customer_id=f"u{i}").compliant_open()
        for e in s.events:
            eng.ingest_raw(e)
            seen_max = max(seen_max, eng.open_calls())
    assert seen_max <= 25
    assert eng.stats["evicted"] >= 175
    eng.flush()
    for r in eng.reports.values():
        assert r["verdict"] != "PASS"
        assert "EVICTED" in r["data_quality"]["flags"] or "NO_END" in r["data_quality"]["flags"]


def test_i9_events_per_call_capped(cfg, clf):
    small = cfg.with_overrides({"limits": {"max_events_per_call": 20}})
    s = CallScript().compliant_open()
    for i in range(100):
        s.agent(f"line {i}")
    s.end()
    eng, latest, _ = run_events(s.events, small, clf)
    rep = next(iter(latest.values()))
    assert rep["data_quality"]["n_events"] <= 20
    assert "TRUNCATED" in rep["data_quality"]["flags"] and rep["verdict"] != "PASS"
    assert eng.memory_state()["max_events_any_call"] <= 2 * 20


def test_i9_tombstones_and_reports_bounded(cfg, clf):
    small = cfg.with_overrides({"limits": {"max_tombstones": 10, "max_reports_retained": 15},
                                "timeouts": {"amend_window_s": 1}})
    eng = ShardEngine(small, clf)
    t = 1_764_928_800.0
    for i in range(60):
        s = CallScript(call_id=f"t{i}", customer_id=f"u{i}", start=t + i * 100).compliant_open().end()
        for e in s.events:
            eng.ingest_raw(e)
        eng.tick()
    st = eng.memory_state()
    assert st["tombstones"] <= 10 and st["reports_retained"] <= 15
    assert st["calls_in_window"] <= 3


def test_ledger_customer_cap(cfg, clf):
    small = cfg.with_overrides({"limits": {"max_customers": 5}})
    eng = ShardEngine(small, clf)
    for i in range(30):
        for e in CallScript(call_id=f"k{i}", customer_id=f"cust{i}").compliant_open().end().events:
            eng.ingest_raw(e)
    assert len(eng.ledger.customers) <= 5
