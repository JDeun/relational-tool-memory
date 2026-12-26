"""R7048. Compare rounding the remembered state and the planned future cost."""

import numpy as np
import rtm_repair_aliasdrift_policy as prior

io, PINS = prior.io, prior.PINS
REG = "a31f739f6bb0c4b24f960f679ae2311dc389d3e5"
SIZES = (100, 200, 400, 800, 1600, 3200)
VARIANTS = ("nearest", "linearPlan")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-aliasgrid-{label}.json"


DEST = file(7048, "policy")


def rules(grid):
    to, fractional = prior.projection(grid)
    pairs = [
        prior.plan(to, grid=grid, interpolation=points) for points in (None, fractional)
    ]
    value, buy = [np.stack(x) for x in zip(*pairs, strict=True)]
    return {"next": to, "buy": buy, "value": value}


def report():
    original = io.load(prior.DEST, PINS[7045])
    out = {}
    for grid in SIZES:
        policy = rules(grid)
        if grid == 400:
            for key, array in policy.items():
                np.testing.assert_array_equal(
                    original[key], array if key == "next" else array[0]
                )
        out.update({k + str(grid): v for k, v in policy.items()})
    return {
        "run": 7048,
        "registration": REG,
        "sources": [PINS[7045], PINS[7046]],
        "grids": SIZES,
        "variants": VARIANTS,
        "layout": "R7045 arrays by grid denominator. Both policies actually use the same rounded next state. Value and buy have leading axis nearest continuation vs linear interpolation of future cost during planning.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
