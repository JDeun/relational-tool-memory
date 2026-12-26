"""Post-score ceiling for any trust rule that only rescales the source gap."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

DIGEST = "9ae16485e0637f2604d5c62ddceacd9557e81ae6d4164fcabed71c5aad952764"


def locked(u, v, yes, lo, hi):
    """True if every margin (u+v)/2 + g*(u-v)/2 in [lo, hi] gives a wrong answer."""
    if not (np.isfinite(lo) and np.isfinite(hi) and lo <= hi):
        raise ValueError("Invalid gain interval")
    u, v = (np.asarray(x, dtype=np.float64) for x in (u, v))
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("Need finite margins")
    center, shift = (u + v) / 2, (u - v) / 2
    left, right = center + lo * shift, center + hi * shift
    # The affine image is closed and has its extrema at the two endpoints.
    return np.where(yes, np.maximum(left, right) <= 0, np.minimum(left, right) > 0)


def report(folder):
    from rtm_repair_memodaydory_pair import ARMS, design

    raw = io.load(folder / "pair.json", DIGEST)
    counts = json.loads((folder / "scores.json").read_text())["byType"]
    fixed, flip, layout = design()
    order = layout.ravel().argsort()
    scores = (
        raw["scores"].reshape(len(ARMS), 32, 2)[:, order].reshape(len(ARMS), 8, 2, 2, 2)
    )
    labels = np.stack(
        (np.arange(2) == flip[:, :1], np.repeat(fixed[:, None] == 0, 2, axis=1)), axis=1
    )
    labels = labels[None, :, :, None, :]
    hit = (scores > 0) == labels
    axes = (1, 3, 4)
    np.testing.assert_array_equal(hit.sum(axes), counts)
    bounds = {}
    for lo, hi in [(1, 1), (-1, 1), (0, 2), (-2, 2)]:
        errors = locked(scores, scores[..., ::-1], labels, lo, hi)
        assert not (errors & hit).any()
        if lo == hi:
            np.testing.assert_array_equal(errors, ~hit)
        if lo == -1:
            np.testing.assert_array_equal(
                errors, ~hit & ((scores[..., ::-1] > 0) != labels)
            )
        bounds[f"[{lo},{hi}]"] = errors.sum(axes).tolist()
    return {
        "input": DIGEST,
        "arms": ARMS,
        "description": "Post-score diagnostic. Errors per 32 conflict and 32 invariant items even with independent label-aware gain per prompt, d oriented to designated source. No new inference or deployable policy.",
        "unavoidable": bounds,
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True))
