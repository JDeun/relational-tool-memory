"""Direct replay of fixed policies and their opposing best responses."""

import numpy as np


def _frequencies(state, mass):
    """Integrate each unrounded calibration and error law across final states."""
    # Pair probabilities in hundredths at repetition rates 0, 1/4, ..., 1.
    pairs = np.array(
        [[[64 + 4 * i, 16 - 4 * i], [16 - 4 * i, 4 + 4 * i]] for i in range(5)]
    )
    frequency = np.zeros((4, 16))
    for final in range(4):
        # Initial orientations have odds 7:1:1:1. Sum both possible first
        # probes and then divide by two, with five equally likely regimes.
        frequency[final] = np.einsum(
            "rk,rbt,w,kwvbts->s", mass[0], pairs, [7, 1, 1, 1], state == final
        ) / (5 * 100 * 10 * 2)
    return frequency


def certificate(index, state, raw, mass, counts, mix, pooled):
    """Return frozen policy gaps, individual ceilings and weighted dual terms.

    A pooled decision must use a single action across the eight tickets in a
    slot. Only the final accumulation uses probabilities. Ties in the response
    to the direct mixture use the first action in the prescribed order.
    """
    index, state, raw, mass, counts, mix = map(
        np.asarray, (index, state, raw, mass, counts, mix)
    )
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or state.shape != (17, 4, 2, 2, 2, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
        or raw.shape != (13, 128, 83)
        or raw.dtype.kind not in "iuf"
        or not np.isin(raw, (-1, 0, 1)).all()
        or mass.shape != (5, 5, 17)
        or mass.dtype.kind not in "iuf"
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or not np.allclose(mass.sum(-1, dtype=float), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError(
            "Invalid routes, final states, signed votes or calibration law"
        )
    if (
        not isinstance(pooled, (bool, np.bool_))
        or counts.shape != (4, 16 if pooled else 128, 5)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or (counts > 4096).any()
        or (counts.sum(-1, dtype=np.int64) != 4096).any()
        or mix.shape != (82,)
        or mix.dtype.kind not in "iu"
        or (mix < 1).any()
        or (mix > 4097).any()
        or mix.sum(dtype=np.int64) != 4178
    ):
        raise ValueError("Invalid fixed policy or direct setting frequencies")

    operation, language, side = index.astype(np.int64).T
    slots = 2 * operation + language
    if (np.bincount(slots, minlength=16) != 8).any():
        raise ValueError("Expected eight tickets in each slot")
    probability = _frequencies(state, mass.astype(float))
    signs = 1 - 2 * side
    scores = raw.astype(np.int64) * signs[None, :, None]
    difference = scores[:, :, :1] - scores[:, :, 1:]
    weights = mix.astype(np.int64)
    actions = ([0, 1, 5, 9, 11], [0, 2, 6, 10, 12], [0, 3, 7, 10, 11], [0, 4, 8, 9, 12])
    output = np.zeros((82, 3))
    for j in range(counts.shape[1]):
        members = np.flatnonzero(slots == j) if pooled else [j]
        total = difference[:, members, :].sum(1)
        for final, choices in enumerate(actions):
            block = total[choices]
            # Scores are in half points, so accumulate over 2 * 128 units.
            scale = probability[final, slots[members[0]]] / 256
            chosen = (block @ weights).argmax()
            output[:, 0] += scale * (counts[final, j].astype(np.int64) @ block) / 4096
            output[:, 1] += scale * block.max(0)
            output[:, 2] += scale * block[chosen] * weights / 4178
    return output
