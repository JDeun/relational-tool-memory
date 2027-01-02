"""R7293. Independent replay of both displays without request labels."""

import numpy as np
from rtm_repair_queryfit_check import read
from rtm_repair_reliant_audit import _read, _vote


def _table(data, raw):
    """Evaluate all 4 orientations × 4 first actions × 4 second actions."""
    markers = read(data, raw["hidden"], raw["bank"], raw["axis"])
    logits = _read(raw, "logits", (23, 128, 2, 2))
    margin = logits[..., 0] - logits[..., 1]
    neutral = margin[0, :, 0] - margin[0, :, 1]

    state, first, second = np.ix_(range(4), range(4), range(4))
    left = 5 + state + 4 * first
    right = 5 + state + 4 * second

    def aligned(name):
        signed = markers[name][..., 0]
        return (signed[left, :, 0] - signed[right, :, 1]) / 2

    # The two displays always share an orientation, but may use different
    # writes. Only the marker differences are averaged. Logits are summed
    # after reversing the sign of the second display.
    d = markers["drop"][5:9, None, None, :]
    e = aligned("case") * (1 - abs(d))
    fused = d + e
    table = np.empty((4, 4, 4, 128, 245), dtype=np.int8)
    table[..., 0] = _vote(margin[left, :, 0] - margin[right, :, 1])
    table[..., 244] = _vote(fused)
    gains = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)
    for start, a, b in (
        (1, d, e),
        (82, fused, aligned("evidence")),
        (163, fused, aligned("midDot") / 0.08),
    ):
        for i, g in enumerate(gains):
            base = neutral + g * a
            for j, h in enumerate(gains):
                table[..., start + 9 * i + j] = _vote(base + h * b)
    return table


def verify(data, raw, state, actions, small, votes):
    """Compare every path and request to the raw replay for one backbone."""
    for values, shape in (
        (state, (17, 4, 2, 2, 2, 16)),
        (actions, (2, 544, 128, 2)),
    ):
        if (
            values.shape != shape
            or values.dtype.kind not in "iu"
            or not np.isin(values, range(4)).all()
        ):
            raise ValueError("Invalid inspection state or display action")
    if (
        small.shape != (544, 128)
        or votes.shape != (544, 128, 245)
        or small.dtype != np.int8
        or votes.dtype != np.int8
    ):
        raise ValueError("Expected signed int8 ballots for every path and request")

    table = _table(data, raw)
    op, language = data["index"][:, :2].T.astype(int)
    slot = 2 * op + language
    if not (np.bincount(slot, minlength=16) == 8).all():
        raise ValueError("Unbalanced operation and language slots")
    orientation = state.reshape(544, 16)[:, slot]
    query = np.arange(128)
    for pair, actual, column in (
        (actions[0], small, 0),
        (actions[1], votes, slice(None)),
    ):
        expected = table[orientation, pair[..., 0], pair[..., 1], query, column]
        if not np.array_equal(actual, expected):
            raise ValueError("Ballot disagrees with the two physical displays")
