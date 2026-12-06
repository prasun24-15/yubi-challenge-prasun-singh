"""Deterministic PII detectors (checksum-validated) and redaction."""
from __future__ import annotations

import re
from typing import NamedTuple

from .normalize import ascii_digits, digit_runs

# Verhoeff tables (used by Aadhaar check digits).
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _D[c][_P[(i + 1) % 8][int(ch)]]
    return str(_INV[c])


def luhn_valid(num: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(num)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(num: str) -> str:
    for d in "0123456789":
        if luhn_valid(num + d):
            return d
    raise AssertionError("unreachable")


class PiiHit(NamedTuple):
    kind: str  # card | aadhaar | pan
    start: int
    end: int
    value: str  # raw digits / PAN (never persisted; only hashed)


_PAN_RE = re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")


def find_pii(text: str) -> list[PiiHit]:
    hits: list[PiiHit] = []
    for run in digit_runs(text, min_len=12):
        d = run.digits
        if 13 <= len(d) <= 19 and luhn_valid(d) and d[0] in "3456":
            hits.append(PiiHit("card", run.start, run.end, d))
        elif len(d) == 12 and d[0] not in "01" and verhoeff_valid(d):
            hits.append(PiiHit("aadhaar", run.start, run.end, d))
    for m in _PAN_RE.finditer(ascii_digits(text)):
        s = m.group(0).upper()
        # 4th char of a PAN encodes holder type; P (person) / C / H / F / A / T / B / L / J / G
        if s[3] in "PCHFATBLJG":
            hits.append(PiiHit("pan", m.start(), m.end(), s))
    return hits


_LONG_DIGITS = re.compile(r"[0-9](?:[\s\-.]?[0-9]){5,}")


def redact(text: str) -> str:
    """Mask PII and any long digit sequence, keeping the last 4 digits.

    Applied to every snippet that is persisted or served. Masking every run
    of 6 or more digits, not only checksum-valid ones, is deliberately
    conservative: OTPs and account numbers are masked too.
    """
    spans = [(h.start, h.end) for h in find_pii(text)]
    for run in digit_runs(text, min_len=6):
        spans.append((run.start, run.end))
    for m in _LONG_DIGITS.finditer(ascii_digits(text)):
        spans.append((m.start(), m.end()))
    if not spans:
        return text
    spans.sort()
    merged: list[list[int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out, pos = [], 0
    for s, e in merged:
        out.append(text[pos:s])
        seg = text[s:e]
        digits = [c for c in ascii_digits(seg) if "0" <= c <= "9"]
        tail = "".join(digits[-4:]) if len(digits) >= 8 else ""
        out.append(f"[REDACTED{'…' + tail if tail else ''}]")
        pos = e
    out.append(text[pos:])
    return "".join(out)
