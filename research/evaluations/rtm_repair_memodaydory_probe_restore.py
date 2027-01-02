"""Audit history edits by replaying the proposal at the clean layer 27 endpoint."""

import numpy as np
from rtm_repair_memodaydory_probe_signal import propose


def _changed(left, right):
    """Compare FP32 row representations, including the sign bit of zero."""
    if (
        left.dtype != np.float32
        or right.dtype != left.dtype
        or left.shape != right.shape
    ):
        raise ValueError("Need matching FP32 endpoints")
    return int(
        np.count_nonzero((left.view(np.uint32) != right.view(np.uint32)).any(axis=1))
    )


def verify(early, source, history, params):
    """Count changed post-write rows and check seven independent restorations.

    Each edit acts on the same slot in all four pairs. No downstream layer
    runs here, and no rounded displacement is subtracted from a written state.
    """
    if not isinstance(history, np.ndarray) or history.shape != (4, 2, 2):
        raise ValueError("Expected two past inputs for each of four physical pairs")

    def replay(observations):
        delta = propose(early, source, observations, params)["delta"]
        post = source.copy()
        with np.errstate(over="raise", invalid="raise"):
            np.add(source, delta, out=post, where=delta != 0)
        return delta, post

    original, written = replay(history)

    def restored(observations):
        if observations.tobytes() != history.tobytes():
            raise ArithmeticError("History edit was not undone")
        delta, post = replay(observations)
        if _changed(original, delta) or _changed(written, post):
            raise ArithmeticError("Restored displacement or endpoint differs")
        return len(post)

    removed = flipped = recovered = 0
    for t in range(2):
        saved = history[:, t : t + 1].copy()
        short = np.delete(history, t, axis=1)
        removed += _changed(written, replay(short)[1])
        recovered += restored(
            np.concatenate((short[:, :t], saved, short[:, t:]), axis=1)
        )
        for option in range(2):
            edited = history.copy()
            edited[:, t, option] *= -1
            flipped += _changed(written, replay(edited)[1])
            edited[:, t, option] *= -1
            recovered += restored(edited)

    empty_delta, clean = replay(history[:, :0])
    if _changed(empty_delta, np.zeros_like(original)) or _changed(source, clean):
        raise ArithmeticError("Withdrawal did not restore the clean endpoint")
    recovered += restored(history.copy())
    return {
        "removedChangedRows": removed,
        "flippedChangedRows": flipped,
        "nonzeroRows": int(np.count_nonzero((original != 0).any(axis=1))),
        "restoredRows": recovered,
    }
