import math

import pytest

from voxwarden.events import ValidationError, parse_event, parse_line

BASE = {"event_id": "e1", "call_id": "c1", "customer_id": "u1", "seq": 1, "ts": 1_764_928_800.0,
        "type": "utterance", "payload": {"speaker": "agent", "text": "hello", "ts_end": 1_764_928_801.0}}


def mk(**kw):
    d = {**BASE, **kw}
    return d


def test_valid_utterance():
    ev = parse_event(mk())
    assert ev.text == "hello" and ev.speaker == "agent" and not ev.truncated


@pytest.mark.parametrize("field", ["event_id", "call_id", "customer_id", "seq", "ts", "type"])
def test_missing_required_field(field):
    d = mk()
    del d[field]
    with pytest.raises(ValidationError):
        parse_event(d)


@pytest.mark.parametrize("bad", [
    {"seq": True}, {"seq": -1}, {"seq": 1.5}, {"seq": 10**9}, {"ts": float("nan")}, {"ts": float("inf")},
    {"ts": "now"}, {"ts": 5.0}, {"type": "teleport"}, {"event_id": ""}, {"event_id": "x" * 129},
    {"call_id": "a\nb"}, {"payload": []}, {"payload": {"speaker": "robot", "text": "x"}},
    {"payload": {"speaker": "agent", "text": 5}},
    {"payload": {"speaker": "agent", "text": "x", "ts_end": 1.0}},
])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(ValidationError):
        parse_event(mk(**bad))


def test_call_started_must_be_seq0():
    with pytest.raises(ValidationError) as e:
        parse_event(mk(type="call_started", seq=3, payload={"direction": "outbound"}))
    assert e.value.code == "BAD_SEQ"


def test_bad_tz_and_direction():
    for p in ({"direction": "sideways"}, {"tz_offset_minutes": 2000}, {"tz_offset_minutes": True}):
        with pytest.raises(ValidationError):
            parse_event(mk(type="call_started", seq=0, payload=p))


def test_oversized_text_truncated_and_flagged():
    ev = parse_event(mk(payload={"speaker": "agent", "text": "a" * 5000, "ts_end": BASE["ts"]}), max_text_chars=100)
    assert len(ev.text) == 100 and ev.truncated


def test_unknown_payload_fields_dropped():
    ev = parse_event(mk(payload={"speaker": "agent", "text": "hi", "evil": "<script>"}))
    assert "evil" not in ev.payload


def test_parse_line_bad_json():
    with pytest.raises(ValidationError) as e:
        parse_line("{not json")
    assert e.value.code == "BAD_JSON"


def test_deeply_nested_json_does_not_crash():
    line = "[" * 100000 + "]" * 100000
    with pytest.raises(ValidationError):
        parse_line(line)


def test_canonical_is_deterministic():
    a = parse_event(mk())
    b = parse_event(dict(reversed(list(mk().items()))))
    assert a.canonical() == b.canonical() and a.digest() == b.digest()
    assert not math.isnan(a.ts)
