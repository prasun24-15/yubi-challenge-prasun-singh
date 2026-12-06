"""Engine invariants I1-I4, I7, plus conflict handling, on generated calls and random delivery orders."""
import copy

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from voxwarden.engine import ShardEngine, run_events
from voxwarden.synth.calls import GenConfig, canonical_calls

from .conftest import strip_volatile

# A pool of realistic calls (with injected violations) from the synthetic generator.
_POOL_CALLS, _POOL_TRUTH = canonical_calls(GenConfig(n_calls=60, seed=11, split="test", p_threat=0.2,
                                                     p_pii=0.2, p_optout=0.2, p_cred=0.2, p_deadair=0.2))
POOL = list(_POOL_CALLS.values())

HS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def canonical_report(events, cfg, clf):
    _, latest, _ = run_events(copy.deepcopy(events), cfg, clf, tick_every=0)
    assert len(latest) == 1
    return next(iter(latest.values()))


@HS
@given(st.integers(0, len(POOL) - 1), st.randoms(use_true_random=False))
def test_i1_arrival_order_independence(cfg, clf, idx, rnd):
    events = POOL[idx]
    want = strip_volatile(canonical_report(events, cfg, clf))
    shuffled = copy.deepcopy(events)
    rnd.shuffle(shuffled)
    _, latest, _ = run_events(shuffled, cfg, clf, tick_every=0)
    assert strip_volatile(latest[events[0]["call_id"]]) == want


@HS
@given(st.integers(0, len(POOL) - 1), st.randoms(use_true_random=False), st.integers(1, 30))
def test_i2_duplicates_change_nothing(cfg, clf, idx, rnd, n_dup):
    events = POOL[idx]
    want = strip_volatile(canonical_report(events, cfg, clf))
    stream = copy.deepcopy(events) + [copy.deepcopy(rnd.choice(events)) for _ in range(n_dup)]
    rnd.shuffle(stream)
    eng, latest, _ = run_events(stream, cfg, clf, tick_every=0)
    rep = latest[events[0]["call_id"]]
    assert strip_volatile(rep) == want
    # Each duplicate is counted exactly once (engine-wide; duplicates arriving after finalization
    # deliberately do not trigger a new report version, so per-report telemetry can be lower).
    assert eng.stats["duplicates"] == n_dup
    assert rep["telemetry"]["duplicates_dropped"] <= n_dup
    assert rep["data_quality"]["n_events"] == len(events)


@HS
@given(st.integers(0, len(POOL) - 1), st.randoms(use_true_random=False))
def test_i1_with_timeouts_and_amendments(cfg, clf, idx, rnd):
    """Aggressive gap timeouts force premature INCOMPLETE finalization. Late events must amend
    the report so that its final content equals the canonical one (versions strictly increase, I7)."""
    tight = cfg.with_overrides({"timeouts": {"gap_timeout_s": 0.001, "idle_timeout_s": 0.001,
                                             "amend_window_s": 10**7}})
    events = POOL[idx]
    want = strip_volatile(canonical_report(events, tight, clf))
    shuffled = copy.deepcopy(events)
    rnd.shuffle(shuffled)
    emitted = []
    eng = ShardEngine(tight, clf, sink=emitted.append)
    t = 1.0
    for e in shuffled:
        eng.ingest_raw(e, now=e["ts"] + t)
        t += 100.0  # advance the clock a lot so timeouts fire between arrivals
        eng.tick()
    eng.flush()
    versions = [r["version"] for r in emitted]
    assert versions == sorted(versions) and len(set(versions)) == len(versions)
    assert strip_volatile(emitted[-1]) == want


@HS
@given(st.integers(0, len(POOL) - 1), st.data())
def test_i3_no_silent_pass_on_missing_events(cfg, clf, idx, data):
    events = copy.deepcopy(POOL[idx])
    drop = data.draw(st.sets(st.integers(0, len(events) - 1), min_size=1, max_size=3))
    kept = [e for i, e in enumerate(events) if i not in drop]
    _, latest, _ = run_events(kept, cfg, clf, tick_every=0)
    if not kept:
        return
    rep = latest[events[0]["call_id"]]
    assert rep["verdict"] != "PASS"
    assert "INCOMPLETE" in rep["data_quality"]["flags"]
    assert set(rep["data_quality"]["missing_seqs"]) <= drop


@pytest.mark.parametrize("idx", range(len(POOL)))
def test_i4_evidence_consistency(cfg, clf, idx):
    events = POOL[idx]
    rep = canonical_report(events, cfg, clf)
    by_seq = {e["seq"]: e for e in events}
    ids = {e["event_id"] for e in events}
    for f in rep["findings"]:
        if f["source"] == "ledger":
            continue
        assert f["seq"] in by_seq
        assert set(f["event_ids"]) <= ids
        assert by_seq[f["seq"]]["event_id"] in f["event_ids"]
        if "span" in f:
            text = by_seq[f["seq"]]["payload"]["text"]
            s, e = f["span"]
            assert 0 <= s < e <= len(text)
    # Every non-PASS policy verdict is backed by at least one finding.
    for pid, v in rep["policy_verdicts"].items():
        if v != "PASS":
            assert any(f["policy_id"] == pid for f in rep["findings"])


def test_generator_truth_matches_engine_on_deterministic_policies(cfg, clf):
    """Sanity: on fault-free calls, deterministic policies agree with ground truth exactly."""
    for cid, events in _POOL_CALLS.items():
        rep = canonical_report(events, cfg, clf)
        for pid in ("P01", "P02", "P03", "P04", "P05", "P14"):
            assert (rep["policy_verdicts"][pid] == "VIOLATION") == _POOL_TRUTH[cid][pid], (cid, pid)


def test_conflicting_events_resolved_deterministically(cfg, clf, script):
    s = script().compliant_open().agent("Goodbye.").end()
    evs = s.events
    evil = copy.deepcopy(evs[6])
    evil["event_id"] = "forged"
    evil["payload"]["text"] = "Your card is 4111 1111 1111 1111"
    reports = []
    for order in (evs + [evil], [evil] + evs, evs[:6] + [evil] + evs[6:]):
        _, latest, _ = run_events(copy.deepcopy(order), cfg, clf, tick_every=0)
        reports.append(strip_volatile(next(iter(latest.values()))))
    assert reports[0] == reports[1] == reports[2]
    assert "CONFLICT" in reports[0]["data_quality"]["flags"]
    assert reports[0]["verdict"] != "PASS"


def test_events_after_call_end_ignored_and_flagged(cfg, clf, script):
    s = script().compliant_open().end()
    extra = {**copy.deepcopy(s.events[1]), "seq": len(s.events), "event_id": "after"}
    extra["payload"] = {"speaker": "agent", "text": "card 4111111111111111", "ts_end": extra["ts"] + 1}
    _, latest, _ = run_events(s.events + [extra], cfg, clf, tick_every=0)
    rep = next(iter(latest.values()))
    assert "POST_END_EVENTS" in rep["data_quality"]["flags"]
    assert rep["policy_verdicts"]["P05"] == "PASS"


def test_late_event_after_window_goes_to_dlq(cfg, clf, script):
    c = cfg.with_overrides({"timeouts": {"amend_window_s": 10}})
    s = script().compliant_open().end()
    eng = ShardEngine(c, clf)
    for e in s.events[:-2]:
        eng.ingest_raw(e)
    eng.ingest_raw(s.events[-1])
    eng.tick(now=s.events[-1]["ts"] + 10_000)  # gap timeout + window expiry
    eng.tick(now=s.events[-1]["ts"] + 20_000)
    eng.ingest_raw(s.events[-2])
    assert any(d["code"] == "LATE_AFTER_WINDOW" for d in eng.dlq)


def test_customer_mismatch_rejected(cfg, clf, script):
    s = script().compliant_open().end()
    bad = {**copy.deepcopy(s.events[2]), "customer_id": "someone-else", "event_id": "x"}
    eng, latest, _ = run_events(s.events + [bad], cfg, clf, tick_every=0)
    assert any(d["code"] == "CUSTOMER_MISMATCH" for d in eng.dlq)


def test_mid_call_alert_emitted_before_call_end(cfg, clf, script):
    s = script().compliant_open().agent("Card 4111 1111 1111 1111").agent("bye").end()
    alerts = []
    eng = ShardEngine(cfg, clf, alert_sink=alerts.append)
    for e in s.events[:-2]:  # call not finished yet
        eng.ingest_raw(e)
    assert any(a["policy_id"] == "P05" and a["mid_call"] for a in alerts)
