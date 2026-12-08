"""Presentation-attack style metrics. Label 1 = fraud (attack), 0 = bona fide; higher score = more fraudulent.

* APCER: share of attacks accepted as bona fide.
* BPCER: share of bona fide documents rejected as attacks.
* APCER@1%BPCER: APCER at the threshold where at most 1% of bona fide documents are rejected.
* AuDET: area under the DET curve (APCER against BPCER, linear axes), i.e. 1 - ROC AUC.
* score: harmonic mean of AuDET and APCER@1%BPCER. Lower is better for all three.

This is a re-implementation from the metric definitions. Check it against the official
competition metric before comparing numbers with a leaderboard.
"""
from __future__ import annotations

import numpy as np


def _check(y, s):
    y = np.asarray(y).astype(int).ravel()
    s = np.asarray(s, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError("labels and scores differ in length")
    if not ((y == 0).any() and (y == 1).any()):
        raise ValueError("need both bona fide (0) and attack (1) samples")
    return y, s


def det_curve(y, s):
    """Return (bpcer, apcer) arrays over all thresholds, bpcer increasing."""
    y, s = _check(y, s)
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.r_[np.where(np.diff(s))[0], y.size - 1]
    tp = np.cumsum(y)[distinct]
    fp = np.cumsum(1 - y)[distinct]
    tpr = np.r_[0.0, tp / y.sum()]
    fpr = np.r_[0.0, fp / (1 - y).sum()]
    return fpr, 1.0 - tpr


def audet(y, s) -> float:
    bpcer, apcer = det_curve(y, s)
    return float(np.trapezoid(apcer, bpcer)) if hasattr(np, "trapezoid") else float(np.trapz(apcer, bpcer))


def apcer_at_bpcer(y, s, bpcer: float = 0.01) -> float:
    """APCER at the lowest threshold that keeps BPCER <= ``bpcer`` (decision: score >= thr is attack)."""
    y, s = _check(y, s)
    bona = np.sort(s[y == 0])[::-1]
    k = int(np.floor(bpcer * bona.size))  # bona fide samples allowed above the threshold
    # threshold just above the (k+1)-th highest bona fide score
    thr = np.nextafter(bona[k], np.inf) if k < bona.size else -np.inf
    attacks = s[y == 1]
    return float(np.mean(attacks < thr))


def harmonic(a: float, b: float) -> float:
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def freuid_score(y, s, bpcer: float = 0.01) -> dict:
    a, b = audet(y, s), apcer_at_bpcer(y, s, bpcer)
    return {"audet": a, "apcer_at_1bpcer": b, "score": harmonic(a, b)}
