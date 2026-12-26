"""R7131/R7140. Independent posterior and one-call policy replay."""

import numpy as np
import rtm_repair_noisyaudit_check as old
from rtm_repair_orientfit_check import features
from rtm_repair_reliant_audit import _read, _routes, _vote

_EPS = 1e-12


def _posterior(q, reply):
    """Return the correctness probabilities in checked, unchecked order."""
    # Sum the four hypothesis weights analytically. Conditional on a positive
    # checked sign their prior multipliers are 7q and 1-q, otherwise q and 1-q.
    pos, neg = (4, 1) if reply == 1 else (1, 4)
    tested = pos * (1 + 6 * q)
    total = tested + neg
    remaining = pos * 7 * q + neg * (1 - q)
    return tested / total, remaining / total


def _extend(q, state, live, slot):
    updated = np.empty((4, 2, 2, 11, 16), dtype=np.int8)
    chosen = np.zeros((4, 2, 2, 11, 128), bool)
    updated[:, :, :, :8] = state
    chosen[:, :, :, :8] = live
    ids = {item: i for i, item in enumerate(old._STATES)}
    for w, v, side, k in np.ndindex(4, 2, 2, 16):
        initial = old._STATES[w]
        # The old tested-only policy multiplied the tested mark by r. Recover
        # that observed match without making any additional function call.
        tested = old._STATES[state[w, v, side, 2, k]]
        reply = tested[v] * initial[v]
        probability = q[w, k]
        posterior = _posterior(probability, reply)
        hard = tuple(1 if p >= 0.5 - _EPS else -1 for p in posterior)
        selective = tuple(
            1 if p >= 0.75 - _EPS else (-1 if p <= 0.25 + _EPS else 0)
            for p in posterior
        )
        if probability > 0.5 + _EPS:
            adaptive = (1, 1)
        elif probability < 0.5 - _EPS:
            adaptive = (reply, -reply)
        else:
            adaptive = (reply, 0)
        for policy, changes in enumerate((hard, selective, adaptive), 8):
            key = tuple(initial[i] * changes[i ^ v] for i in (0, 1))
            updated[w, v, side, policy, k] = ids[key]
    chosen[:, :, :, 10] = live[:, :, :, 1] & (q[:, slot] > 0.5 + _EPS)[:, None, None, :]
    return updated, chosen


def _bank(fixed, readers, fresh):
    base = old._bank(fixed, readers)
    if not fresh:
        return base
    signal = _read(fixed, "signal", (8, 128))
    margin = np.asarray(fixed["values"])[:, 0].astype(float)
    extra = np.empty((2, 9, 5, 128), np.int8)
    extra[:, :8, 0] = _vote(signal)
    for j, gain in enumerate((1, 4, 16, 64), 1):
        extra[:, :8, j] = _vote(margin[:, None] + gain * signal[None])
    extra[:, 8] = base[:, 8, 13, None, :]
    return np.concatenate([base, extra], axis=2)


def rebuild(data, fixed, alpha, fresh=False):
    """Return sign-agreement probabilities, corrected states, live masks and votes."""
    slot, labels = _routes(data)
    gram = _read(data, "gram", (16, 4, 4, 4))
    readers = _read(fixed, "readers", (6, 12, 128))
    alpha = np.asarray(alpha, dtype=float)
    if alpha.shape != (12,) or not np.isfinite(alpha).all():
        raise ValueError("Expected twelve finite orientation coefficients")
    products = np.prod(old._STATES[:4], axis=1)
    logits = products[:, None] * (features(gram) @ alpha)
    if not np.isfinite(logits).all():
        raise ValueError("Invalid orientation logit")
    q = np.exp(-np.logaddexp(0.0, -logits))
    conflict = old.previous._conflicts(gram, labels)
    previous, chosen, action = old._plan(data, slot, labels, conflict, readers[:4, -1])
    state, live = _extend(q, previous, chosen, slot)
    bank = _bank(fixed, readers, fresh)
    gathered = bank.transpose(1, 3, 0, 2)[state[..., slot], np.arange(128)]
    decision = np.where(
        live[None, ..., None, :],
        action[None, :, None, :, None, None, :],
        gathered.transpose(5, 0, 1, 2, 3, 6, 4),
    )
    return q, state, live, decision
