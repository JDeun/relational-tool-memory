"""R7353. Check single-use controls from neutral markers and no-probe rule scores."""

import numpy as np
from rtm_repair_reliant_audit import _vote
from rtm_repair_reweigh_check import read

_GAINS = (0, 0.5, 1, 2, 4, 8, 16, 32, 64)


def verify(d, x, raw):
    """Rebuild all 251 choices, keeping the two probe references separate."""
    raw = np.asarray(raw)
    logits = np.asarray(x["logits"], dtype=float)
    history = np.asarray(d["score"][0], dtype=float)
    if (
        raw.shape != (4, 2, 128, 251)
        or raw.dtype != np.int8
        or not np.isin(raw, (-1, 0, 1)).all()
        or logits.shape != (31, 128, 2, 2)
        or not np.isfinite(logits).all()
        or history.shape != (4, 128)
        or not (abs(history) <= 1 + 1e-12).all()
    ):
        raise ValueError("Invalid votes, model margins or no-probe rule evidence")

    difference = logits[..., 0] - logits[..., 1]
    margin = difference[..., 0] - difference[..., 1]
    relation, _, case, _ = read(d, x["hidden"])
    for w in range(4):
        for swapped, (random, active) in enumerate(((13, 17), (25, 21))):
            rows = [0, 1 + w, 5 + w, 9 + w, random + w, active + w]
            np.testing.assert_array_equal(raw[w, swapped, :, :6], _vote(margin[rows].T))

        # The history orientation can already have been corrected. Neither
        # the direct scores nor their margins read the probe answer again.
        r = relation[1 + w]
        left, right = case[5 + w].T
        extra = (left - right) * 0.5 * (1 - abs(r))
        fused = r + extra
        rule = history[w]
        rest = (1 - abs(rule)) * fused
        for start, (a, b) in (
            (6, (r, extra)),
            (87, (rule, rest)),
            (168, (rule, fused)),
        ):
            grid = np.stack(
                [margin[0] + g * a + h * b for g in _GAINS for h in _GAINS], axis=1
            )
            expected = _vote(grid)
            for swapped in (0, 1):
                np.testing.assert_array_equal(
                    raw[w, swapped, :, start : start + 81], expected
                )
        pure = _vote(np.column_stack((rule, rule + rest)))
        for swapped in (0, 1):
            np.testing.assert_array_equal(raw[w, swapped, :, 249:], pure)
