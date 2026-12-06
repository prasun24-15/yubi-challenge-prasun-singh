"""Call-level detection metrics against synthetic ground truth."""
from __future__ import annotations

import math
from typing import Any

from .findings import POLICIES


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)


def detection_metrics(latest: dict[str, dict[str, Any]], truth: dict[str, dict[str, bool]],
                      exclude_incomplete: bool = False) -> dict[str, Any]:
    """Per-policy precision/recall/FPR.

    *strict*: predicted positive = policy verdict VIOLATION.
    *flagged*: predicted positive = VIOLATION or REVIEW (what a human queue would see).
    """
    out: dict[str, Any] = {}
    calls = [c for c in truth if c in latest]
    if exclude_incomplete:
        calls = [c for c in calls if latest[c]["data_quality"]["complete"]]
    for pid in POLICIES:
        tp = fp = fn = tn = ftp = ffp = review = 0
        for c in calls:
            v = latest[c]["policy_verdicts"].get(pid, "PASS")
            y = truth[c].get(pid, False)
            pos = v == "VIOLATION"
            flag = v != "PASS"
            review += v == "REVIEW"
            if pos and y:
                tp += 1
            elif pos:
                fp += 1
            elif y:
                fn += 1
            else:
                tn += 1
            ftp += flag and y
            ffp += flag and not y
        npos, nneg = tp + fn, fp + tn
        out[pid] = {
            "title": POLICIES[pid]["title"],
            "kind": POLICIES[pid]["kind"],
            "support_pos": npos,
            "support_neg": nneg,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / npos, 4) if npos else None,
            "recall_ci95": wilson(tp, npos),
            "fpr": round(fp / nneg, 4) if nneg else None,
            "flagged_precision": round(ftp / (ftp + ffp), 4) if ftp + ffp else None,
            "flagged_recall": round(ftp / npos, 4) if npos else None,
            "review_count": review,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
    # Call-level: any violation present vs predicted call verdict
    tp = fp = fn = tn = 0
    for c in calls:
        y = any(truth[c].values())
        p = latest[c]["verdict"] == "VIOLATION"
        tp += p and y
        fp += p and not y
        fn += (not p) and y
        tn += (not p) and (not y)
    out["_call_level"] = {
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "fpr": round(fp / (fp + tn), 4) if fp + tn else None,
        "n_calls": len(calls),
        "verdicts": {v: sum(1 for c in calls if latest[c]["verdict"] == v) for v in ("PASS", "REVIEW", "VIOLATION")},
    }
    return out
