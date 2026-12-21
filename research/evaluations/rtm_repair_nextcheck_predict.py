"""R6704. Lock all adaptive purchases and actions before evaluating the held panel."""

import numpy as np
import rtm_repair_nextcheck_online as online

src = online.source
io = src.io
PINS = src.PINS
DEST = src.file(6704, "predict")


def report():
    data = io.load(src.DEST, PINS[6701])
    world = io.load(src.file(6703, "stream"), PINS[6703])
    out = online.decide(data, world)
    if (
        out["action"].shape != (2, 8, 4, 2, 32, 720)
        or out["belief"].shape != (8, 4, 2, 32, 720, 2)
        or not np.isfinite(out["belief"]).all()
    ):
        raise ValueError("Invalid responses")
    np.testing.assert_array_equal(
        (out["selected"] >= 0).reshape(8, 4, 2, 32, 360, 2).sum(-1), 1
    )
    np.testing.assert_array_equal(
        out["selected"][0], np.broadcast_to(world["random"], (4, 2, 32, 720))
    )
    return {
        "run": 6704,
        "registration": src.REG,
        "selection": PINS[6702],
        "sources": [PINS[n] for n in (6701, 6702, 6703)],
        "rules": src.RULES,
        "layout": "Checks and replies by evaluator, world, population, path, step. Belief adds a source dimension and is measured before the step's paid check. Signed actions prepend a model dimension. All acquisition heuristics evaluated per rule. Same 360 verification slots.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
