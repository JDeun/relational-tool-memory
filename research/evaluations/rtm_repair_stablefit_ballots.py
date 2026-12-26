"""R7308. Independent display-local replay and a separate answer-aware bound."""

import numpy as np
from rtm_repair_grounded_check import read
from rtm_repair_reliant_audit import _read, _vote


def _margins(raw):
    logits = _read(raw, "logits", (23, 128, 2, 2))
    return logits[..., 0] - logits[..., 1]


def _table(data, raw):
    """Rebuild all four action pairs at each orientation without request labels."""
    markers = read(data, raw["hidden"], raw["reader"])
    margins = _margins(raw)
    neutral = margins[0, :, 0] - margins[0, :, 1]
    state, first, second = np.ix_(range(4), range(2), range(2))
    left = 5 + state + 4 * first
    right = 5 + state + 4 * second
    d = markers["drop"][5:9, None, None, :]
    case = markers["case"][..., 0]
    e = (case[left, :, 0] - case[right, :, 1]) / 2 * (1 - abs(d))
    fused = d + e

    def gated(x):
        # Only the selected display contributes its extra evidence.
        return (
            first[..., None] * x[left, :, 0] - second[..., None] * x[right, :, 1]
        ) / 2

    m = gated(markers["learned"].mean(-1))
    extra = gated(markers["extra"][..., 0])
    table = np.empty((4, 2, 2, 128, 245), dtype=np.int8)
    table[..., 0] = _vote(margins[left, :, 0] - margins[right, :, 1])
    table[..., 244] = _vote(fused)
    gains = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)
    for start, a, b in ((1, d, e), (82, fused, m), (163, fused, extra)):
        for i, g in enumerate(gains):
            base = neutral + g * a
            for j, h in enumerate(gains):
                table[..., start + 9 * i + j] = _vote(base + h * b)
    return table


def verify(data, raw, state, actions, small, votes):
    """Check the complementary internal vote and all 245 primary ballots."""
    if (
        state.shape != (17, 4, 2, 2, 2, 16)
        or state.dtype.kind not in "iu"
        or not np.isin(state, range(4)).all()
        or actions.shape != (2, 544, 128, 2)
        or actions.dtype.kind not in "biu"
        or not np.isin(actions, (0, 1)).all()
    ):
        raise ValueError("Invalid inspection state or binary action")
    if (
        small.shape != (544, 128)
        or votes.shape != (544, 128, 245)
        or small.dtype != np.int8
        or votes.dtype != np.int8
    ):
        raise ValueError("Expected signed int8 ballots for each path and request")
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
        left, right = pair.astype(np.intp).transpose(2, 0, 1)
        if not np.array_equal(actual, table[orientation, left, right, query, column]):
            raise ValueError("Ballot disagrees with physical display replay")


def upper(raw, index):
    """Answer-aware maximum credit at each orientation, for diagnostics only."""
    index = np.asarray(index)
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 2], (0, 1)).all()
    ):
        raise ValueError("Expected one binary answer per ticket")
    direction = 1 - 2 * index[:, 2].astype(int)
    margins = _margins(raw)[5:13].reshape(2, 4, 128, 2)
    # The two display actions can be chosen independently. Maximize the
    # correct-side margin on each before assigning half-credit for a tie.
    left = (direction * margins[..., 0]).max(0)
    right = (direction * margins[..., 1]).min(0)
    return 0.5 + 0.5 * _vote(left - right)
