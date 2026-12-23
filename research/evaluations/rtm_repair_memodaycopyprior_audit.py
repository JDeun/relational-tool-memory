"""Replay the eight reads and marginalize ordered replies with integer masses."""

from functools import cache
from math import prod

import numpy as np
from rtm_repair_memodaytwincache_audit import _choose


def _masses(words, copies):
    """Joint mass of the observations, then joint masses with each site flipped.

    copies is the numerator of rho over eight. Each repeated read has a common
    denominator 8*32, even if its two observed signs differ. The ninth entry
    represents any unobserved site. All arithmetic here uses Python integers.
    """
    result = [0] * 10
    for change, error in ((1, 12), (12, 1)):
        pairs = []
        for word in (*words, ""):
            keep, flip = 32 - change, change
            if word:
                keep *= error if word[0] == "1" else 32 - error
                flip *= error if word[0] == "0" else 32 - error
            if len(word) == 2:
                copied = 32 * copies if word[0] == word[1] else 0
                keep *= copied + (8 - copies) * (
                    error if word[1] == "1" else 32 - error
                )
                flip *= copied + (8 - copies) * (
                    error if word[1] == "0" else 32 - error
                )
            pairs.append((keep + flip, flip))
        # All sites share the current regime, so multiply before averaging it.
        joint = prod(total for total, _ in pairs)
        result[0] += joint
        for i, (total, flip) in enumerate(pairs, 1):
            result[i] += (joint // total) * flip
    return tuple(result)


def _readers(words, disagreements):
    def history(copies):
        # Each historical pair independently draws its own regime. The mean
        # disagreement numerator before copying is 12*20 + 1*31 over 32**2.
        different = (8 - copies) * (12 * 20 + 1 * 31)
        return different**disagreements * (8 * 32**2 - different) ** (
            32 - disagreements
        )

    low, high = history(1), history(7)
    a, b = _masses(words, 1), _masses(words, 7)

    def mix(x, y):
        return [x * left + y * right for left, right in zip(a, b, strict=True)]

    rows = (
        _masses(words, 0),
        _masses(tuple(word[:1] for word in words), 0),
        mix(1, 1),
        mix(low, high),
        # Mix the historical prior with uniform before seeing the new replies.
        mix(3 * low + high, low + 3 * high),
    )
    return np.array([[num / row[0] for num in row[1:]] for row in rows])


def audit(bank, raw):
    """Verify restoration, DP choices, returned values and five posteriors."""
    eq = np.testing.assert_array_equal
    shape = (512, 5, 2, 4)
    for key in ("site", "copy", "reply", "prob"):
        a = raw[key]
        eq(a.shape, shape + ((5, 32) if key == "prob" else (8,)))
        eq(a[:, :, :, :2], a[:, :, :, 2:])
    for key in ("ns", "decodeNs"):
        eq(raw[key].shape, shape + (2,))
        if not (raw[key] > 0).all():
            raise AssertionError("Invalid measured time")
    eq(raw["prob"].dtype, np.float64)
    if not ((raw["prob"] >= 0) & (raw["prob"] <= 1)).all():
        raise AssertionError("Invalid posterior probability")

    keys, route, actions = (bank[k] for k in ("keys", "route", "actions"))
    eq(keys.shape, (512, 32, 32, 2))
    eq(np.sort(keys), np.broadcast_to(np.sort(route), keys.shape))
    eq(np.sort(actions), np.broadcast_to([0, 1], keys.shape))
    positive = actions[keys == route[:, 1, None]].reshape(512, 32, 32)
    old = np.where(positive.sum(1) >= 16, 1, -1)
    eq(bank["old"], old)
    eq(np.sort(bank["order"]), np.broadcast_to(np.arange(32), (512, 32)))
    history, replicas = bank["history"], bank["cache"]
    eq(history.shape, (512, 32, 2))
    eq(replicas.shape, (512, 5, 2, 2, 32))
    eq(bank["truth"].shape, (512, 2, 32))
    for a in (history, replicas, bank["truth"]):
        if not np.isin(a, (-1, 1)).all():
            raise AssertionError("Expected signed replies")
    first = replicas[:, :, :, 0]
    eq(first, np.broadcast_to(first[:, :1, :1], first.shape))
    eq(replicas[:, 3, :, 0], replicas[:, 3, :, 1])
    disagreements = np.count_nonzero(history[..., 0] != history[..., 1], axis=1)

    # Repair and rollback were checked for exact equality above. Reconstruct
    # the other two phases using only responses actually available at each step.
    choose, readers = cache(_choose), cache(_readers)
    expected = np.empty_like(raw["prob"][:, :, :, :2])
    for idx in np.ndindex(512, 5, 2, 2):
        i, world, twin, stale = idx
        order = bank["order"][i, :8]
        words = [""] * 8
        sites, copies, replies = (raw[key][idx] for key in ("site", "copy", "reply"))
        for step in range(8):
            rank = choose(4, tuple(words))
            site, replica = order[rank], len(words[rank])
            if replica > 1 or site != sites[step] or replica != copies[step]:
                raise AssertionError(("Incorrect DP action", idx, step))
            reply = (
                replicas[i, world, twin, replica, site]
                if stale
                else bank["truth"][i, twin, site]
            )
            if reply != replies[step]:
                raise AssertionError(("Incorrect signed response", idx, step))
            words[rank] += "0" if reply == old[i, site] else "1"
        table = readers(tuple(words), int(disagreements[i]))
        expected[idx] = table[:, -1:]
        expected[idx][:, order] = table[:, :8]
    actual = raw["prob"][:, :, :, :2]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    eq(actual > 0.5, expected > 0.5)
