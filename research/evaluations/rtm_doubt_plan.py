"""R6015. Reuse all scales, changing only the disclosed reference reliability."""

import numpy as np
import rtm_doubt_feed as feed
import rtm_patch_plan as old

d = feed.d
DEST = d.file(6015, "doubt-plan")


def report():
    x = d.io.load(feed.DEST, d.PINS[6012])
    before = d.io.load(old.DEST, d.PINS[6008])
    raw = d.io.load(d.DEST, d.PINS[5981])["scale"]
    factor = d.io.load(old.feed.source.base.old.source.DEST, d.PINS[5987])["scale"][
        :, 0
    ]
    outputs = []
    for i, name in enumerate(d.feed.MODELS):
        a = old.one(
            i,
            x,
            raw[i],
            factor[i],
            start=6013,
            label="doubt",
            registration=feed.REG,
            strength=feed.STRENGTH,
        )
        for key in ("sender", "decisions", "planned"):
            np.testing.assert_array_equal(a[key][[1, 4, 8]], before[key][i, [1, 4, 8]])
        outputs.append(a)
    return {
        "run": 6015,
        "registration": feed.REG,
        "models": d.feed.MODELS,
        "arms": old.ARMS,
        "sources": [
            d.PINS[n] for n in (5979, 5980, 5981, 5987, 6008, 6012, 6013, 6014)
        ],
        "layout": "As R6008, 25 percent reference error.",
    }, {k: np.stack([v[k] for v in outputs]) for k in outputs[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
