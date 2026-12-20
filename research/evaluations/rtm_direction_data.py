"""R5903. Only historical pairs identify correct answer directions."""

import numpy as np
import rtm_retrieval_plan as previous

REG = "a99cbd4201b40536fbac2a2a4e2af43687658000"
io = previous.io
DEST = previous.data.prior.file(5903, "direction-text")


def report():
    x = io.load(previous.data.TEXT, previous.SOURCE)
    perm = previous.data.prior.old.orders()[1]
    pairs = np.argsort(perm).reshape(112, 2)[:64].copy()
    y = previous.primary.pred.Y
    pairs[~y] = pairs[~y, ::-1]
    fold = np.minimum(perm // 8, 16)
    np.testing.assert_array_equal(np.sort(pairs.ravel()), np.flatnonzero(fold < 16))
    np.testing.assert_array_equal(
        fold[pairs], np.repeat(np.arange(16), 8).reshape(64, 2)
    )
    np.testing.assert_array_equal(perm[pairs[:, 0]] % 2, ~y)
    return {
        "run": 5903,
        "registration": REG,
        "source": previous.SOURCE,
        "axes": "trainPairs index direct by historical request, correct A then correct B. fold is the omitted development tool or 16 for every evaluation display.",
    }, {**x, "trainPairs": pairs, "fold": fold}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
