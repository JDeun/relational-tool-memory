"""R7880. How many answers become indistinguishable after encoding?"""

import numpy as np
import rtm_repair_memorevisealias_policy as p

io, PINS = p.io, p.PINS
LOCK = "d46d55471d8dda3026cbeca7bfa91cfd4c2eb09dfe6b9e2615ceaa73066411b1"
COMMIT = "ee25ebaf09144b0bb56e99fda61f55183e9f2ffe"
DEST = p.file(7880, "score")


def evaluate(x):
    idx, overlap, v = x["index"], x["overlap"], x["vote"]
    if (
        idx.shape != (512,)
        or v.shape != (2, 512, 15)
        or not np.isin(v, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid display panel")
    np.testing.assert_array_equal(v[:, ::2], -v[:, 1::2])
    np.testing.assert_array_equal(overlap[::2], overlap[1::2])
    n = len(np.unique(idx))
    np.testing.assert_array_equal(np.unique(idx), np.arange(n))
    t = np.tile([0, 1, 1, 0], 128)
    counts = np.zeros((n, 2), int)
    np.add.at(counts, (idx, t), 1)
    conflict = counts.min(1)[idx] > 0
    masks = np.stack([np.ones_like(overlap), overlap, ~overlap, conflict, ~conflict])
    totals = masks.sum(1)
    np.testing.assert_array_equal(masks[:, ::2], masks[:, 1::2])
    scores = (1 + (1 - 2 * t)[None, :, None] * v) / 2
    points = np.einsum("mn,bnk->bmk", masks, scores)
    ceiling = np.array([counts[np.unique(idx[m])].max(1).sum() for m in masks])
    split = np.stack(
        [np.ptp(v[:, idx == k].astype(float), axis=1) > 0 for k in range(n)], 1
    )
    if (
        split[..., [3, 6, 12]].any()
        or (points[..., [3, 6, 12]] > ceiling[:, None]).any()
    ):
        raise ValueError("Feature-only prediction changed")
    keep = (totals[3] >= 64) & (
        (points[:, 3][:, [0, 5]] - ceiling[3]) >= 0.02 * totals[3]
    ).all(0)
    return {
        "counts": counts,
        "masks": masks,
        "totals": totals,
        "points": points,
        "ceiling": ceiling,
        "split": split,
        "keep": keep,
    }


def report():
    if LOCK != PINS[7879]:
        raise ValueError("Changed groups")
    return {
        "run": 7880,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "All, seen, unseen, both labels within one key, single label. Count displayed targets, sum per-key majority and compare paired answers. Keep per architecture across models.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
