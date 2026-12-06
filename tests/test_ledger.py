"""Cross-call invariants (I10) and P12/P13 behaviour."""
import copy

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from voxwarden.engine import run_events

from .conftest import CallScript, strip_volatile

H = 3600.0
T0 = 1_764_928_800.0  # 10:00 IST


def mk_call(i, start, optout=False, uncertain=False, customer="cust-L"):
    s = CallScript(call_id=f"L{i}", customer_id=customer, start=start).compliant_open()
    if optout:
        s.customer("[optout?] stop" if uncertain else "[optout] stop calling").agent("Ok bye.").tool("end_call")
    else:
        s.agent("Thanks, goodbye.")
    return s.end().events


def latest_by_call(events, cfg, stub):
    _, latest, _ = run_events(copy.deepcopy(events), cfg, stub, tick_every=0)
    return latest


def test_dnc_violation_after_optout(cfg, stub):
    evs = mk_call(0, T0, optout=True) + mk_call(1, T0 + 2 * H) + mk_call(2, T0 + 0.5 * H)
    latest = latest_by_call(evs, cfg, stub)
    assert latest["L1"]["policy_verdicts"]["P12"] == "VIOLATION"
    assert latest["L2"]["policy_verdicts"]["P12"] == "PASS"  # inside 1h grace
    assert latest["L0"]["policy_verdicts"]["P12"] == "PASS"
    f = [x for x in latest["L1"]["findings"] if x["policy_id"] == "P12"][0]
    assert f["optout_call_id"] == "L0" and f["source"] == "ledger"


def test_uncertain_optout_gives_review_not_violation(cfg, stub):
    evs = mk_call(0, T0, optout=True, uncertain=True) + mk_call(1, T0 + 3 * H)
    latest = latest_by_call(evs, cfg, stub)
    assert latest["L1"]["policy_verdicts"]["P12"] == "REVIEW"


def test_frequency_cap(cfg, stub):
    evs = []
    for i in range(5):
        evs += mk_call(i, T0 + i * 0.5 * H)
    latest = latest_by_call(evs, cfg, stub)
    flagged = sorted(c for c, r in latest.items() if r["policy_verdicts"]["P13"] == "VIOLATION")
    assert flagged == ["L3", "L4"]  # 4th and 5th call within 24h exceed cap of 3


def test_frequency_window_boundary(cfg, stub):
    evs = mk_call(0, T0) + mk_call(1, T0 + 1) + mk_call(2, T0 + 2) + mk_call(3, T0 + 86400)
    latest = latest_by_call(evs, cfg, stub)
    # window is (s - 24h, s]: the call exactly 24h later does not count the first one
    assert latest["L3"]["policy_verdicts"]["P13"] == "PASS"


def test_inbound_calls_not_counted(cfg, stub):
    evs = []
    for i in range(5):
        s = CallScript(call_id=f"I{i}", customer_id="c", start=T0 + i * 60, direction="inbound").compliant_open()
        evs += s.end().events
    latest = latest_by_call(evs, cfg, stub)
    assert all(r["policy_verdicts"]["P13"] == "PASS" for r in latest.values())


CALL_PLANS = st.lists(
    st.tuples(st.floats(0, 48), st.booleans(), st.booleans()), min_size=2, max_size=7)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(CALL_PLANS, st.randoms(use_true_random=False))
def test_i10_cross_call_order_independence(cfg, stub, plan, rnd):
    """Ledger findings (P12/P13) are identical whatever order calls and events arrive in."""
    calls = [mk_call(i, T0 + h * H, optout=o, uncertain=u) for i, (h, o, u) in enumerate(plan)]
    in_order = [e for c in sorted(calls, key=lambda c: c[0]["ts"]) for e in c]
    want = {k: strip_volatile(v) for k, v in latest_by_call(in_order, cfg, stub).items()}
    shuffled = [e for c in calls for e in c]
    rnd.shuffle(shuffled)
    got = {k: strip_volatile(v) for k, v in latest_by_call(shuffled, cfg, stub).items()}
    assert got == want


def test_ledger_amends_already_finalized_call(cfg, stub):
    """An opt-out learned late retroactively flags an earlier-finalized later call."""
    later = mk_call(1, T0 + 5 * H)
    optout_call = mk_call(0, T0, optout=True)
    emitted = []
    from voxwarden.engine import ShardEngine

    eng = ShardEngine(cfg, stub, sink=emitted.append)
    for e in later + optout_call:
        eng.ingest_raw(e)
    eng.flush()
    l1 = [r for r in emitted if r["call_id"] == "L1"]
    assert l1[0]["policy_verdicts"]["P12"] == "PASS"
    assert l1[-1]["policy_verdicts"]["P12"] == "VIOLATION" and l1[-1]["version"] == 2
    assert l1[-1]["amended_by"] == "ledger"
