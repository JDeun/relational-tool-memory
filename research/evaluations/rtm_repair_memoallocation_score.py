"""R7747. Score a single audit by integrating the left-change event."""

import numpy as np
import rtm_repair_memoallocation_policy as p
from rtm_repair_memobind_score import holm
from rtm_repair_memodisplay_score import target

io, PINS = p.io, p.PINS
LOCK = "2c02696ba7ec586262ba166fb8c0bed14cd4b0a4dcb2e4a9bb67d1d80db6c941"
COMMIT = "724f492114a9c87061dfc1793b14d81f96a3d8bc"
DEST = p.file(7747, "score")


def adjusted(diff):
    # Multiply by the common exact denominator before family sign flips.
    counts = np.rint(diff * 24576 * 2).astype(np.int64)
    np.testing.assert_allclose(counts / (24576 * 2), diff, atol=1e-13, rtol=0)
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    return holm((abs(signs @ counts) >= abs(counts.sum(1))[:, None]).mean(1))


def evaluate(z, vote):
    if vote.shape != (2, 4, 1024, 36) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid predictions")
    i, w = p.pairs()
    np.testing.assert_array_equal(z["old"], w)
    np.testing.assert_array_equal(z["index"], i)
    np.testing.assert_array_equal(z["readers"], p.READERS)
    order = z["order"]
    if order.shape != (24576, 2, 4) or not np.isin(order, (-1, 0, 1)).all():
        raise ValueError("Bad audit")
    table = vote[..., p.READERS].transpose(1, 2, 0, 3).astype(float)
    old = table[w, i]
    repaired = table[w ^ 2, i]
    past = target()[w, i][..., None, None]
    np.testing.assert_array_equal(-past, target()[w ^ 2, i][..., None, None])
    # Given the old version, the expected target is half the original sign.
    unverified = (0.5 + 0.25 * old * past).mean(1)
    improvement = 0.125 * past * (old - repaired)
    mean = improvement.mean(1)
    delta = order * (improvement[:, 0] - improvement[:, 1]) * 0.25
    one = unverified + 0.5 * mean
    points = np.stack(
        [unverified, one, one + delta, one - delta, unverified + mean], -1
    )
    groups = points.reshape(16, -1, 2, 4, 5).mean(1).transpose(1, 0, 2, 3)
    overall = groups.mean(1)
    np.testing.assert_allclose(
        overall[..., 3] + overall[..., 2], 2 * overall[..., 1], rtol=0, atol=1e-14
    )
    vs = groups[..., 2] - groups[..., 1]
    other = groups[:, :, :1, 2] - groups[:, :, 1:, 2]
    a, b = adjusted(vs), adjusted(other)
    keep = (a[:, 0] <= 0.05) & (vs[:, :, 0].mean(1) >= 0.005)
    superior = (b <= 0.05).all(1) & (other.mean(1) >= 0.01).all(1)
    return {
        "overall": overall,
        "groups": groups,
        "adjusted": a,
        "againstOther": b,
        "keep": keep,
        "superior": superior,
        "tie": (order == 0).mean(0),
    }


def report():
    if LOCK != PINS[7746]:
        raise ValueError("Order drift")
    return {
        "run": 7747,
        "registration": p.REG,
        "sources": [PINS[7740], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Two backbones, four readouts and five audit policies (neither, random, larger margin, smaller margin, both). Exact expectations for independent left changes at 25%. Holm over eight allocation and separately six method comparisons.",
    }, evaluate(io.load(p.DEST, LOCK), io.load(p.prev.DEST, PINS[7740])["vote"])


if __name__ == "__main__":
    io.save(DEST, *report())
