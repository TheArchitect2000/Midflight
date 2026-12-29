"""Conformal risk control for the escalation threshold.

A request with score m is escalated when m >= tau. The loss of a calibration request is
    L_i(tau) = wrong_i * 1{m_i < tau}
which can only grow with tau. We pick the largest tau with
    (1 + sum_i L_i(tau)) / (n + 1) <= alpha
Under exchangeability of calibration and test requests this gives E[L_test] <= alpha
(marginal, over both the test request and the calibration draw). It says nothing about
subgroups, distribution shift, or a single calibration draw.
"""
import numpy as np


def choose_tau(scores, wrong, alpha):
    """Return the threshold. -inf means escalate everything (used when nothing else fits)."""
    scores = np.asarray(scores, dtype=float)
    wrong = np.asarray(wrong, dtype=bool)
    n = len(scores)
    budget = alpha * (n + 1) - 1          # largest allowed sum of losses
    if budget < 0:
        return -np.inf                     # calibration set too small for this alpha
    wrong_scores = np.sort(scores[wrong])
    # candidates: every observed score (escalate if m >= candidate) and +inf (never escalate)
    cands = np.append(np.unique(scores), np.inf)
    losses = np.searchsorted(wrong_scores, cands, side="left")   # wrong with m < tau
    ok = cands[losses <= budget]
    return ok.max() if len(ok) else -np.inf


def unrescued_rate(scores, wrong, tau):
    scores = np.asarray(scores, dtype=float)
    wrong = np.asarray(wrong, dtype=bool)
    return float(np.mean(wrong & (scores < tau)))


def first_escalation(probs, tau):
    """probs: (n, K) predicted error at each checkpoint, NaN where the checkpoint was not reached.

    Returns the index of the first checkpoint with p >= tau, or -1 if the request is never escalated.
    """
    hit = np.nan_to_num(probs, nan=-np.inf) >= tau
    first = hit.argmax(1)
    first[~hit.any(1)] = -1
    return first


def request_score(probs):
    """Score used for calibration: the largest predicted error over checkpoints reached."""
    return np.nanmax(np.nan_to_num(probs, nan=-np.inf), axis=1)
