"""Train the semantic classifiers with family-level cross-validation.

Protocol (no test leakage):
1. Phrase families are split into DEV (train+val) and TEST by ``corpus.split_of``.
   TEST families are never touched here except in ``evaluate_heldout``.
2. Thresholds are fitted on *out-of-fold* scores. The DEV families are
   divided into K folds, a model is trained on K-1 folds, and the held-out
   fold of families is scored. The thresholds therefore reflect how the
   model behaves on phrasing it has not seen, which is the same situation as
   the test set.
3. The final model is trained on all DEV families, and the CV thresholds are
   attached to it.
"""
from __future__ import annotations

import random
from typing import Sequence

from .nlp.model import DEFAULT_FEATURES, Classifier, OvRLogReg
from .synth import corpus as C

LR, L2 = 0.05, 1e-4

SIDES = {
    "agent": (Classifier.AGENT_LABELS, C.AGENT_FAMILIES, C.AGENT_BENIGN_FAMILIES, C.AGENT_HARD_NEGATIVE_FAMILIES),
    "customer": (Classifier.CUSTOMER_LABELS, C.CUSTOMER_FAMILIES, C.CUSTOMER_BENIGN_FAMILIES,
                 C.CUSTOMER_HARD_NEGATIVE_FAMILIES),
}


def _dev_families(fams: list[list[str]]) -> list[list[str]]:
    return [f for i, f in enumerate(fams) if C.split_of(i, len(fams)) != "test"]


def _test_families(fams: list[list[str]]) -> list[list[str]]:
    return C.families_for(fams, "test")


def _gen(pos: dict[str, list[list[str]]], benign: list[list[str]], hard: list[list[str]],
         n_pos: int, n_neg: int, rng: random.Random, adversarial_rate: float = 0.0,
         ) -> tuple[list[str], list[str | None]]:
    X: list[str] = []
    Y: list[str | None] = []
    for lab, fams in pos.items():
        if not fams:
            continue
        for _ in range(n_pos):
            X.append(C.sample(fams, rng))
            Y.append(lab)
    for i in range(n_neg):
        src = hard if (i % 3 == 0 and hard) else benign
        X.append(C.sample(src, rng))
        Y.append(None)
    if adversarial_rate:
        X = [C.adversarial(x, rng) if rng.random() < adversarial_rate else x for x in X]
    return X, Y


def _fold(fams: list[list[str]], k: int, K: int, held: bool) -> list[list[str]]:
    return [f for i, f in enumerate(fams) if (i % K == k) == held]


def train_side(side: str, seed: int = 7, K: int = 3, n_pos: int = 1500, n_neg: int = 6000,
               feature_mode: str = DEFAULT_FEATURES) -> tuple[OvRLogReg, dict]:
    labels, pos, benign, hard = SIDES[side]
    dev_pos = {lab: _dev_families(f) for lab, f in pos.items()}
    dev_benign, dev_hard = _dev_families(benign), _dev_families(hard)

    # ---- out-of-fold scores for threshold fitting
    oof_X: list[str] = []
    oof_Y: list[str | None] = []
    fold_models: list[OvRLogReg] = []
    for k in range(K):
        rng = random.Random(f"{seed}:{side}:cv{k}")
        tr = _gen({l: _fold(f, k, K, False) for l, f in dev_pos.items()},
                  _fold(dev_benign, k, K, False), _fold(dev_hard, k, K, False), n_pos, n_neg, rng)
        ho = _gen({l: _fold(f, k, K, True) for l, f in dev_pos.items()},
                  _fold(dev_benign, k, K, True), _fold(dev_hard, k, K, True), n_pos // 3, n_neg // 3, rng)
        m = OvRLogReg(labels, feature_mode).fit(*tr, lr=LR, l2=L2, seed=seed)
        fold_models.append(m)
        oof_X.extend(ho[0])
        oof_Y.extend(ho[1])
        # Score held-out with the fold model; store via a closure-free list
        m._oof = [m.predict_proba(x) for x in ho[0]]  # type: ignore[attr-defined]

    # ---- final model on all DEV families
    rng = random.Random(f"{seed}:{side}:final")
    X, Y = _gen(dev_pos, dev_benign, dev_hard, n_pos, n_neg, rng)
    final = OvRLogReg(labels, feature_mode).fit(X, Y, lr=LR, l2=L2, seed=seed)

    # Fit thresholds on OOF probabilities (computed by fold models, not the final model).
    oof_probs = [p for m in fold_models for p in m._oof]  # type: ignore[attr-defined]
    report = _fit_thresholds_from_probs(final, oof_probs, oof_Y)
    final.meta.update({"cv_folds": K, "dev_families": {l: len(f) for l, f in dev_pos.items()}})
    return final, report


def _fit_thresholds_from_probs(model: OvRLogReg, probs: Sequence[dict[str, float]],
                               targets: Sequence[str | None], beta: float = 0.5,
                               review_fpr_budget: float = 0.01) -> dict:
    """Fit (t_lo, t_hi) per label on out-of-fold probabilities.

    t_hi: threshold maximising F_beta (beta<1 favours precision). A fixed
          precision target was tried first and was unreachable out-of-family.
    t_lo: lowest threshold at which benign OOF false-positive rate is at most
          review_fpr_budget above its value at t_hi. Each call has many utterances, so a loose
          review band floods the human queue: the first version, floored at
          0.05, sent 78% of calls to REVIEW (see DEVLOG).
    """
    report = {}
    b2 = beta * beta
    for lab in model.labels:
        scored = sorted(((p[lab], y) for p, y in zip(probs, targets)), key=lambda t: -t[0])
        total_pos = sum(1 for _, y in scored if y == lab)
        total_benign = sum(1 for _, y in scored if y is None)
        tp = fp = fp_benign = 0
        best = (-1.0, 1.0, 0.0, 0.0)
        fprs: list[tuple[float, float]] = []
        i = 0
        while i < len(scored):
            s = scored[i][0]
            while i < len(scored) and scored[i][0] == s:
                y = scored[i][1]
                if y == lab:
                    tp += 1
                else:
                    fp += 1
                    fp_benign += y is None
                i += 1
            prec = tp / (tp + fp)
            rec = tp / total_pos if total_pos else 0.0
            f = (1 + b2) * prec * rec / (b2 * prec + rec) if prec + rec else 0.0
            if f > best[0]:
                best = (f, s, prec, rec)
            fprs.append((s, fp_benign / total_benign if total_benign else 0.0))
        t_hi = best[1]
        # Review band: extend below t_hi while benign FPR grows by at most review_fpr_budget.
        fpr_at_hi = max((f for s_, f in fprs if s_ >= t_hi), default=0.0)
        t_lo = t_hi
        for s_, f in fprs:
            if s_ <= t_hi and f <= fpr_at_hi + review_fpr_budget:
                t_lo = s_
        model.thresholds[lab] = (t_lo, t_hi)
        report[lab] = {"t_lo": round(t_lo, 4), "t_hi": round(t_hi, 4), "oof_pos": total_pos,
                       "oof_precision_at_t_hi": round(best[2], 4), "oof_recall_at_t_hi": round(best[3], 4)}
    return report


def train_classifier(seed: int = 7) -> tuple[Classifier, dict]:
    agent, ra = train_side("agent", seed)
    cust, rc = train_side("customer", seed)
    return Classifier(agent, cust), {"agent": ra, "customer": rc}


def evaluate_heldout(clf: Classifier, seed: int = 99, n_pos: int = 400, n_neg: int = 1600,
                     adversarial_rate: float = 0.0) -> dict:
    """Utterance-level precision/recall on TEST families (never used in training)."""
    out = {}
    for side, (labels, pos, benign, hard) in SIDES.items():
        rng = random.Random(f"{seed}:{side}:test:{adversarial_rate}")
        X, Y = _gen({l: _test_families(f) for l, f in pos.items()}, _test_families(benign),
                    _test_families(hard), n_pos, n_neg, rng, adversarial_rate)
        model = clf.agent if side == "agent" else clf.customer
        probs = [model.predict_proba(x) for x in X]
        for lab in labels:
            tp = fp = fn = tn = rev_pos = rev_neg = 0
            for p, y in zip(probs, Y):
                b = model.band(lab, p[lab])
                is_pos = y == lab
                if b == "violation":
                    tp += is_pos
                    fp += not is_pos
                elif b == "review":
                    rev_pos += is_pos
                    rev_neg += not is_pos
                else:
                    fn += is_pos
                    tn += not is_pos
            n_p = tp + rev_pos + fn
            n_n = fp + rev_neg + tn
            out[lab] = {
                "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "recall": round(tp / n_p, 4) if n_p else None,
                "recall_incl_review": round((tp + rev_pos) / n_p, 4) if n_p else None,
                "fpr": round(fp / n_n, 4) if n_n else None,
                "review_rate": round((rev_pos + rev_neg) / (n_p + n_n), 4),
                "n_pos": n_p,
                "n_neg": n_n,
            }
    return out
