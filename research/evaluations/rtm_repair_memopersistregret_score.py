"""R7937. Compare envelope regret with actual fixed-reader performance."""

import numpy as np
import rtm_repair_memoparallelvalue_score as value
import rtm_repair_memopersistregret_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "eb16de484b2ef805c17dd5442859a576d3e14bd23e9ba33a2ae3667819d1b04f"
COMMIT = "155dc882d57b283cb8139414a7a20016d014aa0b"
DEST = p.file(7937, "score")


def evaluate(z, x):
    if x["action"].shape != (5, 25, 4, 3, 2):
        raise ValueError("Expected four policies")
    # R7928 scores five columns at a time. Use the last one as a
    # duplicate control then discard it, preserving the same computation.
    five = np.concatenate([x["action"], x["action"][:, :, -1:]], axis=2)
    y = value.evaluate(z, {**x, "action": five})
    result = {}
    for k in ("groups", "summary", "loss", "excess", "calls"):
        np.testing.assert_allclose(y[k][..., -1], y[k][..., -2], atol=1e-13, rtol=0)
        result[k] = y[k][..., :4]
    result["worst"] = result["excess"][[0, 2]].max(0)
    return result


def report():
    if LOCK != PINS[7936]:
        raise ValueError("Unexpected freeze")
    return {
        "run": 7937,
        "registration": p.REG,
        "sources": [PINS[7903], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7928 schema. Three fixed assumptions then minimax. Worst regret from endpoints only. Same prior tool responses.",
    }, evaluate(io.load(src.file(7903, "policy"), PINS[7903]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
