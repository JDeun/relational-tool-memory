"""R7293. Independently tally action choices, usefulness errors and signed votes."""

import numpy as np
from rtm_repair_queryfit_counts import _weights


def _read(f, key, shape, low, high, kinds):
    x = np.asarray(f[key])
    if (
        x.shape != shape
        or x.dtype.kind not in kinds
        or not (low <= x.min() and x.max() <= high)
    ):
        raise ValueError(f"Invalid {key} in frozen policy")
    return x


def reduce_votes(index, f, mass):
    """Score each operation, preserving the two displays as paired observations."""
    index = np.asarray(index)
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or answer")
    op, language, side = index.astype(np.int64).T
    slot = 2 * op + language
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Expected eight questions for each operation and language")
    w = _weights(mass)
    votes = _read(f, "votes", (2, 544, 128, 245), -1, 1, "i")
    small = _read(f, "small", (2, 544, 128), -1, 1, "i")
    old = _read(f, "old", (2, 21, 128, 245), -1, 1, "i")
    stages = _read(f, "stages", (17, 4, 2, 2, 2, 16, 8), 0, 20, "iu")
    actions = _read(f, "actions", (2, 2, 544, 128, 2), 0, 3, "iu")
    part = _read(f, "part", (2, 128, 2, 2), -1, 1, "fiu")
    u = _read(f, "u", (2, 2, 128, 2, 2), 0, 1, "fiu")

    # Sum centered credit over 16 questions, with one half for an exact tie.
    by_op = (op == np.arange(8)[:, None]) / 16
    signed = by_op * (0.5 - side)
    group = np.full((8, 2, 498), 0.5)
    mean = np.einsum("p,mptc->mtc", w, votes)
    new = np.einsum("gt,mtc->gmc", signed, mean)
    group[..., 0] += new[..., 0]
    group[..., 254:] += new[..., 1:]
    group[..., 1] += np.einsum("gt,mt->gm", signed, np.einsum("p,mpt->mt", w, small))

    # R7288 uses one stage per slot. Sum ticket credit before looking up the
    # selected stages, including the matched direct controls in columns 10:254.
    for s in range(16):
        take = slot == s
        steps = stages[..., s, :].reshape(-1, 8)
        total = np.einsum("t,mstc->msc", signed[s // 2, take], old[:, :, take])
        group[s // 2, :, 2:10] += np.einsum("p,mpj->mj", w, total[:, steps, 0])
        group[s // 2, :, 10:254] += np.einsum("p,mpj->mj", w, total[:, steps[:, 0], 1:])

    frequency = np.empty((2, 2, 4))
    for code in range(4):
        by_path = (actions == code).mean(axis=(-2, -1))
        frequency[..., code] = by_path @ w

    # The correct side reverses on the second display. Average the four
    # residuals per ticket before assigning it to an operation.
    target = np.full(part.shape, 0.5)
    for display, correct in enumerate((side, 1 - side)):
        x = part[:, :, display]
        target[:, :, display] = np.where(
            x > 1e-12, 1 - correct[:, None], np.where(x < -1e-12, correct[:, None], 0.5)
        )
    error = np.square(u - target[:, None]).mean(axis=(-2, -1))
    brier = np.einsum("gt,mst->gms", by_op, error)
    return {"group": group, "frequency": frequency, "brier": brier}
