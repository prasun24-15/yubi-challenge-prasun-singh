import re
import time

from hypothesis import given, settings
from hypothesis import strategies as st

from voxwarden.nlp.normalize import digit_runs, normalize_for_model
from voxwarden.nlp.pii import (find_pii, luhn_check_digit, luhn_valid, redact, verhoeff_check_digit,
                               verhoeff_valid)

DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def test_luhn_known_values():
    assert luhn_valid("4111111111111111")
    assert luhn_valid("5500005555555559")
    assert not luhn_valid("4111111111111112")


def test_verhoeff_known_values():
    assert verhoeff_valid("2363")  # classic example: 236 + check digit 3
    assert verhoeff_check_digit("236") == "3"
    assert not verhoeff_valid("2364")


@given(st.text(alphabet="0123456789", min_size=5, max_size=18))
def test_check_digit_generators_roundtrip(body):
    assert luhn_valid(body + luhn_check_digit(body))
    assert verhoeff_valid(body + verhoeff_check_digit(body))


def test_detects_card_in_groups_and_words():
    card = "4111111111111111"
    assert [h.kind for h in find_pii(f"your card {card} ok")] == ["card"]
    assert [h.kind for h in find_pii("card 4111 1111 1111 1111")] == ["card"]
    spoken = " ".join(DIGIT_WORDS[int(c)] for c in card)
    hits = find_pii(f"the number is {spoken} right")
    assert [h.kind for h in hits] == ["card"]


def test_detects_aadhaar_and_pan():
    body = "23456789012"
    a = body + verhoeff_check_digit(body)
    assert [h.kind for h in find_pii(f"aadhaar {a[:4]} {a[4:8]} {a[8:]}")] == ["aadhaar"]
    assert [h.kind for h in find_pii("PAN is ABCPE1234F")] == ["pan"]


def test_masked_and_invalid_numbers_not_flagged():
    assert find_pii("card ending in 1111") == []
    assert find_pii("XXXX XXXX XXXX 1111") == []
    assert find_pii("4111111111111112") == []  # fails Luhn
    assert find_pii("amount 12,000 due on 05 12 2025") == []


def test_double_triple_words():
    runs = digit_runs("double five triple nine one")
    assert runs and runs[0].digits == "559991"


@settings(max_examples=200)
@given(st.text(alphabet="0123456789", min_size=12, max_size=18), st.sampled_from(["", " ", "-"]),
       st.text(max_size=30))
def test_redaction_removes_all_checksum_valid_numbers(body, sep, noise):
    """I5 (unit level): after redaction no Luhn-valid card / Verhoeff-valid 12-digit number survives."""
    card = body[:15] + luhn_check_digit(body[:15])
    aad = "2" + body[:10] + verhoeff_check_digit("2" + body[:10])
    text = f"{noise} card {sep.join(card[i:i+4] for i in range(0, 16, 4))} and {aad} {noise}"
    red = redact(text)
    assert card not in re.sub(r"\D", "", red)
    assert aad not in re.sub(r"\D", "", red)
    assert find_pii(red) == []


def test_normalize_undoes_obfuscation():
    assert normalize_for_model("Th1s 1s a thr34t!!") == "this is a threat"
    assert "otp" in normalize_for_model("tell me the O T P now").split()
    assert "pin" in normalize_for_model("say your p.i.n").split()
    assert normalize_for_model("pay 5000 now") == "pay 5000 now"  # real numbers untouched


def test_pathological_inputs_are_linear_time():
    for s in ["a " * 50000, "1 " * 50000, "o t p " * 20000, "-" * 100000, "1-" * 50000, "\u0000￿" * 10000]:
        t = time.perf_counter()
        normalize_for_model(s)
        find_pii(s)
        redact(s)
        assert time.perf_counter() - t < 3.0, s[:10]


def test_unicode_digits_detected_and_superscripts_ignored():
    dev = "".join(chr(0x0966 + int(c)) for c in "4111111111111111")  # Devanagari digits
    assert [h.kind for h in find_pii(f"card {dev}")] == ["card"]
    assert "REDACTED" in redact(f"card {dev}")
    assert find_pii("x² + 4111²") == []  # must not crash
