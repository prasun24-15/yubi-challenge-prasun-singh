"""Hashed n-gram features + one-vs-rest logistic regression in pure Python.

Why this model: it runs on CPU in microseconds per utterance, needs no
third-party packages, trains deterministically from a seed, and every weight
can be traced back to an n-gram when a verdict is challenged.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from .normalize import normalize_for_model

N_BUCKETS = 1 << 18
_MASK = N_BUCKETS - 1


DEFAULT_FEATURES = "ubc"


def features(text: str, mode: str = DEFAULT_FEATURES) -> list[int]:
    """Sorted, de-duplicated hashed feature ids for an utterance.

    mode letters: u = word unigrams, b = word bigrams, c = char 3-grams, q = char 4-grams.
    """
    return features_norm(normalize_for_model(text), mode)


@lru_cache(maxsize=131072)
def _token_feats(tok: str, mode: str) -> tuple[int, ...]:
    """Hashed unigram + char n-gram ids for one token (bounded LRU cache)."""
    out: list[int] = []
    crc = zlib.crc32
    if "u" in mode:
        out.append(crc(b"u:" + tok.encode()) & _MASK)
    w = f"<{tok}>"
    if "c" in mode:
        out.extend(crc(("c:" + w[j : j + 3]).encode()) & _MASK for j in range(len(w) - 2))
    if "q" in mode:
        out.extend(crc(("q:" + w[j : j + 4]).encode()) & _MASK for j in range(len(w) - 3))
    return tuple(out)


@lru_cache(maxsize=131072)
def _bigram_feat(a: str, b: str) -> int:
    return zlib.crc32(("b:" + a + " " + b).encode()) & _MASK


def features_norm(norm: str, mode: str = DEFAULT_FEATURES) -> list[int]:
    """Same as :func:`features` but takes already-normalised text."""
    toks = norm.split()
    feats: set[int] = {0}  # 0 = bias bucket
    bi = "b" in mode
    prev = None
    for t in toks:
        feats.update(_token_feats(t, mode))
        if bi and prev is not None:
            feats.add(_bigram_feat(prev, t))
        prev = t
    return sorted(feats)


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class OvRLogReg:
    """One-vs-rest logistic regression over sparse binary features."""

    def __init__(self, labels: Sequence[str], feature_mode: str = DEFAULT_FEATURES):
        self.labels = list(labels)
        self.mode = feature_mode
        self.w: dict[int, list[float]] = {}
        self.thresholds: dict[str, tuple[float, float]] = {lab: (0.5, 0.5) for lab in self.labels}
        self.meta: dict = {}

    # ----------------------------------------------------------------- train
    def fit(
        self,
        texts: Sequence[str],
        targets: Sequence[str | None],
        epochs: int = 6,
        lr: float = 0.3,
        l2: float = 1e-5,
        seed: int = 7,
    ) -> "OvRLogReg":
        """SGD on log-loss. ``targets[i]`` is a label or None (negative for all)."""
        rng = random.Random(seed)
        X = [features(t, self.mode) for t in texts]
        L = len(self.labels)
        idx = {lab: i for i, lab in enumerate(self.labels)}
        Y = [idx.get(t, -1) if t is not None else -1 for t in targets]
        # Class weights: balance positives vs negatives per label.
        pos = [0] * L
        for y in Y:
            if y >= 0:
                pos[y] += 1
        n = len(Y)
        cw_pos = [(n - p) / p if p else 1.0 for p in pos]
        cw_pos = [min(c, 10.0) for c in cw_pos]
        order = list(range(n))
        w = self.w
        for ep in range(epochs):
            rng.shuffle(order)
            eta = lr / (1.0 + ep)
            for i in order:
                x, y = X[i], Y[i]
                z = [0.0] * L
                for f in x:
                    wf = w.get(f)
                    if wf is not None:
                        for k in range(L):
                            z[k] += wf[k]
                grads = []
                for k in range(L):
                    target = 1.0 if y == k else 0.0
                    p = _sigmoid(z[k])
                    g = (p - target) * (cw_pos[k] if target else 1.0)
                    grads.append(g)
                for f in x:
                    wf = w.get(f)
                    if wf is None:
                        wf = w[f] = [0.0] * L
                    for k in range(L):
                        wf[k] -= eta * (grads[k] + l2 * wf[k])
        self.meta = {"epochs": epochs, "lr": lr, "l2": l2, "seed": seed, "n_train": n}
        return self

    # --------------------------------------------------------------- predict
    def predict_proba(self, text: str) -> dict[str, float]:
        return self.predict_proba_feats(features(text, self.mode))

    def predict_proba_feats(self, feats: Iterable[int]) -> dict[str, float]:
        L = len(self.labels)
        z = [0.0] * L
        w = self.w
        for f in feats:
            wf = w.get(f)
            if wf is not None:
                for k in range(L):
                    z[k] += wf[k]
        return {lab: _sigmoid(z[k]) for k, lab in enumerate(self.labels)}

    def band(self, label: str, p: float) -> str:
        """Map a probability to 'violation' | 'review' | 'none' using fitted thresholds."""
        lo, hi = self.thresholds[label]
        if p >= hi:
            return "violation"
        if p >= lo:
            return "review"
        return "none"

    # ----------------------------------------------------------- calibration
    def fit_thresholds(
        self,
        texts: Sequence[str],
        targets: Sequence[str | None],
        precision_target: float = 0.95,
        recall_target: float = 0.97,
    ) -> dict[str, dict]:
        """Choose (t_lo, t_hi) per label on a *validation* set.

        t_hi = lowest threshold whose precision >= precision_target.
        t_lo = highest threshold whose recall >= recall_target (capped at t_hi).
        """
        probs = [self.predict_proba(t) for t in texts]
        report = {}
        for lab in self.labels:
            scored = sorted(((p[lab], 1 if y == lab else 0) for p, y in zip(probs, targets)), reverse=True)
            total_pos = sum(y for _, y in scored)
            if total_pos == 0:
                self.thresholds[lab] = (0.5, 0.5)
                continue
            tp = fp = 0
            t_hi = None
            t_lo = None
            # Walk thresholds from high to low; at each distinct score s, predicted positive = score >= s.
            i = 0
            best_hi = None
            while i < len(scored):
                s = scored[i][0]
                while i < len(scored) and scored[i][0] == s:
                    if scored[i][1]:
                        tp += 1
                    else:
                        fp += 1
                    i += 1
                prec = tp / (tp + fp)
                rec = tp / total_pos
                if prec >= precision_target:
                    best_hi = s  # keeps decreasing while precision holds
                if t_lo is None and rec >= recall_target:
                    t_lo = s
            t_hi = best_hi if best_hi is not None else 1.0
            t_lo = t_lo if t_lo is not None else 0.0
            t_lo = min(t_lo, t_hi)
            self.thresholds[lab] = (t_lo, t_hi)
            report[lab] = {"t_lo": t_lo, "t_hi": t_hi, "val_pos": total_pos}
        return report

    # ------------------------------------------------------------- persist
    def to_dict(self) -> dict:
        return {
            "format": "voxwarden-ovr-logreg-v1",
            "labels": self.labels,
            "feature_mode": self.mode,
            "n_buckets": N_BUCKETS,
            "thresholds": {k: list(v) for k, v in self.thresholds.items()},
            "meta": self.meta,
            "weights": {str(k): [round(x, 8) for x in v] for k, v in sorted(self.w.items())},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OvRLogReg":
        if d.get("format") != "voxwarden-ovr-logreg-v1" or d.get("n_buckets") != N_BUCKETS:
            raise ValueError("unsupported model format")
        m = cls(d["labels"], d.get("feature_mode", DEFAULT_FEATURES))
        m.w = {int(k): list(v) for k, v in d["weights"].items()}
        m.thresholds = {k: (float(v[0]), float(v[1])) for k, v in d["thresholds"].items()}
        m.meta = d.get("meta", {})
        return m


class Classifier:
    """The pair of models used by the auditor (agent-side and customer-side)."""

    AGENT_LABELS = ("threat", "misrepresentation", "credential_request")
    CUSTOMER_LABELS = ("optout", "human_request", "hardship")

    def __init__(self, agent: OvRLogReg, customer: OvRLogReg):
        self.agent = agent
        self.customer = customer
        self.hash = hashlib.sha256(self.dumps().encode()).hexdigest()[:16]

    def dumps(self) -> str:
        return json.dumps(
            {"agent": self.agent.to_dict(), "customer": self.customer.to_dict()},
            sort_keys=True,
            separators=(",", ":"),
        )

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.dumps(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Classifier":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(OvRLogReg.from_dict(d["agent"]), OvRLogReg.from_dict(d["customer"]))

    def score(self, speaker: str, text: str, norm: str | None = None) -> dict[str, tuple[float, str]]:
        """label -> (probability, band). Pass ``norm`` to skip re-normalising."""
        m = self.agent if speaker == "agent" else self.customer
        if norm is None:
            norm = normalize_for_model(text)
        probs = m.predict_proba_feats(features_norm(norm, m.mode))
        return {lab: (p, m.band(lab, p)) for lab, p in probs.items()}
