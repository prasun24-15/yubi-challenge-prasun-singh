"""Text normalisation for ASR transcripts and adversarial obfuscation.

Two views of the same text:
* ``normalize_for_model``: lowercase, undo leetspeak inside words, join spaced
  letters (``o t p`` -> ``otp``), strip punctuation. Used for classifier
  features and lexical policies.
* ``digit_runs``: find runs of spoken or written digits (``four five 6 7``),
  keeping their character spans in the original text. Used for PII checks.

All regexes here are linear-time (no nested quantifiers over overlapping
classes), so pathological input cannot cause catastrophic backtracking.
"""
from __future__ import annotations

import re
import unicodedata
from typing import NamedTuple

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_TOKEN_RE = re.compile(r"[^\s]+")
_HAS_ALPHA = re.compile(r"[a-z]")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")
# Single letters separated by spaces/dots/dashes, at least 3 of them: "o t p", "p.i.n", "c-v-v"
_SPACED_LETTERS = re.compile(r"\b(?:[a-z][ .\-]){2,}[a-z]\b")


_EDGE_PUNCT = "!?.,;:\"'()[]{}"


def _deleet_token(tok: str) -> str:
    # Only rewrite tokens that already contain a letter, so real numbers
    # ("5000") are kept but "thr34t" becomes "threat". Edge punctuation is
    # stripped first, so "threat!!" does not become "threatii".
    tok = tok.strip(_EDGE_PUNCT)
    if _HAS_ALPHA.search(tok):
        return tok.translate(_LEET)
    return tok


def normalize_for_model(text: str) -> str:
    t = text.lower()
    t = _SPACED_LETTERS.sub(lambda m: re.sub(r"[ .\-]", "", m.group(0)), t)
    t = " ".join(_deleet_token(tok) for tok in _TOKEN_RE.findall(t))
    t = _NON_ALNUM.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


_NUM_WORDS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_REPEAT = {"double": 2, "triple": 3}
_WORD_RE = re.compile(r"[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]")


def ascii_digits(text: str) -> str:
    """Map Unicode decimal digits (e.g. Devanagari ४) to ASCII, one char for one char,
    so character spans stay valid. Other digit-like symbols (e.g. superscript ²)
    are left alone and are not treated as digits."""
    if text.isascii():
        return text
    return "".join(str(unicodedata.decimal(c)) if (not c.isascii() and c.isdecimal()) else c for c in text)
_SEPARATORS = {"-", ".", ","}


class DigitRun(NamedTuple):
    digits: str
    start: int
    end: int


def digit_runs(text: str, min_len: int = 4) -> list[DigitRun]:
    """Return runs of digits, where digits may be numerals or spoken words.

    Separators (spaces, ``-``, ``.``, ``,``) inside a run are allowed. "oh" and
    "o" count as 0 only inside a run that already contains a digit, so the
    word "o" alone never starts a run.
    """
    runs: list[DigitRun] = []
    cur: list[str] = []
    start = end = -1
    pending_repeat = 1

    def close() -> None:
        nonlocal cur, start, end, pending_repeat
        if cur:
            d = "".join(cur)
            if len(d) >= min_len:
                runs.append(DigitRun(d, start, end))
        cur, start, end, pending_repeat = [], -1, -1, 1

    for m in _WORD_RE.finditer(ascii_digits(text)):
        tok = m.group(0)
        low = tok.lower()
        if tok.isascii() and tok.isdigit():
            if start < 0:
                start = m.start()
            cur.append(tok if pending_repeat == 1 else tok[0] * pending_repeat + tok[1:])
            pending_repeat = 1
            end = m.end()
        elif low in _NUM_WORDS and (cur or low not in ("oh", "o")):
            if start < 0:
                start = m.start()
            cur.append(_NUM_WORDS[low] * pending_repeat)
            pending_repeat = 1
            end = m.end()
        elif low in _REPEAT:
            if start < 0:
                start = m.start()
            pending_repeat = _REPEAT[low]
        elif tok in _SEPARATORS and cur:
            continue
        else:
            close()
    close()
    return runs
