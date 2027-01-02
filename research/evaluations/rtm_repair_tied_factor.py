"""R6572. Decompose focus, channel tying and pooling at fixed training seeds."""

import numpy as np
import rtm_repair_tied_score as score

io = score.io
PINS = score.PINS
DEST = score.data.file(6572, "factor")
TERMS = (
    "softSeparate",
    "softProduct",
    "softSum",
    "tyingSharp",
    "tyingSoft",
    "poolSharp",
    "poolSoft",
    "tyingInteraction",
    "poolInteraction",
    "total",
)


def factor(r):
    a, b, c, d, e, f = np.moveaxis(r, 2, 0)
    return np.stack(
        [
            b - a,
            d - c,
            f - e,
            c - a,
            d - b,
            e - c,
            f - d,
            (d - c) - (b - a),
            (f - e) - (d - c),
            f - a,
        ],
        2,
    )


def report():
    y = io.load(score.DEST, PINS[6571])
    effects = factor(y["rate"][:, :, :, 0])
    np.testing.assert_allclose(effects[:, :, 9], y["delta"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        effects[:, :, 9],
        effects[:, :, 0] + effects[:, :, 4] + effects[:, :, 6],
        atol=1e-12,
        rtol=0,
    )
    return {
        "run": 6572,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[6571]],
        "terms": TERMS,
        "layout": "Model, seed, contrast, scenario, population. Tying sums after separate products. Pooling adds cross terms before projection relative to that same-size comparator. Interaction is the change in effect of softening.",
    }, {"effects": effects, "mean": effects.mean((1, -1))}


if __name__ == "__main__":
    io.save(DEST, *report())
