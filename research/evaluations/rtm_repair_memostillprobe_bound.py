"""R8362. Distinguish a history reversal or split both remaining rule pairs."""

import numpy as np


def _table():
    q, a, b = np.indices((2, 2, 2)).reshape(3, 8)
    axes = np.stack((q, a, b, a == b))
    return np.stack((1 - axes, axes), axis=1).reshape(8, 8)


def analyze(episode):
    """Enumerate all second questions before either answer is observed."""
    episode = np.asarray(episode)
    if (
        episode.ndim != 2
        or episode.shape[1] != 8
        or episode.dtype.kind not in "iu"
        or not np.isin(episode, (0, 1)).all()
    ):
        raise ValueError("Expected a matrix of eight binary historical outcomes")
    rules = _table()
    distance = np.count_nonzero(episode[:, None] != rules, axis=2)
    support = (distance == 1) | (distance == 3)
    if not ((distance == 1).sum(1) == 1).all() or not (support.sum(1) == 4).all():
        raise ValueError("Expected a one-cell change of one of the eight rules")

    # Each state has four positive rules overall. A balanced question on the
    # supported rules is therefore balanced on the complementary rules too.
    balanced = support @ rules == 2
    if not balanced.any(axis=1).all():
        raise AssertionError("Missing a balanced first question")
    choice = balanced.argmax(axis=1)
    agree = rules.T[choice, None, :] == np.arange(2)[None, :, None]
    inside = agree & support[:, None]
    outside = agree & ~support[:, None]
    if not ((inside.sum(-1) == 2) & (outside.sum(-1) == 2)).all():
        raise AssertionError("The first reply must leave two pairs")

    # Count yes votes in each pair for each potential follow-up. Opposite
    # unanimous pairs identify history validity. Two split votes identify the
    # rule within either pair, given its side of the history.
    left, right = inside @ rules, outside @ rules
    audit = np.abs(left - right) == 2
    split = (left == 1) & (right == 1)
    if not ((audit.sum(-1) == 1) & (split.sum(-1) == 2)).all():
        raise AssertionError("Expected one audit and two shared splits per reply")
    # nonzero enumerates the state IDs in increasing canonical order.
    cuts = np.nonzero(split)[-1].reshape(len(episode), 2, 2)
    probes = np.concatenate((audit.argmax(-1)[..., None], cuts), axis=2)
    return {"choice": choice, "agree": agree, "support": support, "probes": probes}
