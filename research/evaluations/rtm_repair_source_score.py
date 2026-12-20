"""R6103. Test update scope and internal-reader gains on held operations."""

import numpy as np
import rtm_repair_source_actions as actions
import rtm_repair_source_baseline as baseline
import rtm_repair_source_check as independent

plan = actions.plan
fresh = plan.fresh
io = plan.io
PINS = plan.PINS
DEST = fresh.file(6103, "source-score")
BLOCKS = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 28))


def by_pair(x):
    if x.shape[-3:] != (28, 12, 4):
        raise ValueError("Expected 28 patterns, 12 pairs and four cases")
    return np.stack([x[..., a:b, :, :].mean((-3, -1)) for a, b in BLOCKS], -2)


def summary(x):
    return x.mean(-1), x.std(-1, ddof=1) / np.sqrt(x.shape[-1])


def score(exact):
    acc = by_pair(exact)
    main = acc[:, 0, 3]
    item, item_se = summary(main - acc[:, 0, 0])
    all_gain, all_se = summary(main - acc[:, 0, 1])
    candidate = (
        (all_gain[:, 2] >= 0.1)
        & (all_gain[:, 2] > 2 * all_se[:, 2])
        & (item[:, 1] >= 0.2)
        & (item[:, 1] > 2 * item_se[:, 1])
        & (item[:, [0, 4]] >= -0.03).all(-1)
    )
    delta = main[:, None] - acc[:, 1:, 3]
    gain, se = summary(delta.mean(-2))
    unique = ((gain >= 0.03) & (gain > 2 * se) & (delta.mean(-1) >= -0.03).all(-1)).all(
        -1
    )
    result = {
        "accuracy": acc,
        "itemGain": item,
        "itemSE": item_se,
        "allGain": all_gain,
        "allSE": all_se,
        "readerDelta": delta,
        "gain": gain,
        "se": se,
        "candidate": candidate,
        "unique": unique,
    }
    for key, value in independent.verify(exact).items():
        np.testing.assert_array_equal(result[key], value)
    return result


def report():
    raw = io.load(actions.DEST, PINS[6102])
    off = io.load(baseline.DEST, PINS[6100])["exact"][:, 3].mean(-1)
    result = score(raw["exact"])
    return {
        "run": 6103,
        "registration": fresh.REG,
        "sources": [PINS[6100], PINS[6102]],
        "readers": plan.READERS,
        "policies": plan.POLICIES,
        "worlds": plan.WORLDS,
        "layout": "Accuracy per model, reader, update, world, independent pair. Every world receives equal weight. Positive differences favor the joint reader with separate-source fallback.",
        "candidate": bool(result["candidate"].all()),
        "unique": bool(result["unique"].all()),
    }, {**result, "off": off, "free": by_pair(raw["free_exact"])}


if __name__ == "__main__":
    io.save(DEST, *report())
