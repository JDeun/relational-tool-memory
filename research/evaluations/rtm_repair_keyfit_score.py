"""R6825. Open reused development rewards only after the cross-tool fit."""

import numpy as np
import rtm_repair_keyfit_policy as src
import rtm_repair_replica_data as past

io, PINS, REG = src.io, src.PINS, src.REG
LOCK = "5486ba5c71b0cc7479728bb19ffe01c16f450490833e340db421a10a86b51d65"
COMMIT = "f2074a0783f7f5173fdfc79f33dea83eb09895c9"
DEST = src.file(6825, "score")


def matches(weights, index, pairs, topic):
    first = np.zeros(48, bool)
    first[pairs[..., 0]] = True
    same = (topic[index] == 0) == first[:, None]
    np.testing.assert_array_equal(same.sum(1), np.full(48, 2))
    return (weights * same).sum(-1)


def report():
    if PINS[6824] != LOCK:
        raise ValueError("Unexpected prediction lock")
    x = io.load(src.DEST, LOCK)
    obs = io.load(src.old.DEST, PINS[6817])
    g = io.load(src.old.file(6820, "score"), PINS[6820])
    previous = io.load(past.file(6596, "score"), PINS[6596])
    path = 0.61375 + 0.21375 * x["choice"] * g["edge"][None, None, :, None]
    np.testing.assert_array_equal(x["choice"][:, [3, 5]], g["choice"][:, [8, 9]])
    mass = matches(x["weight"], obs["index"], g["pairs"], previous["topic"])
    return {
        "run": 6825,
        "registration": REG,
        "sources": [PINS[n] for n in (6596, 6817, 6820, 6824)],
        "commit": COMMIT,
        "freeze": LOCK,
        "readers": src.READERS,
        "layout": "Priorities only used to measure weight on matching records. Paired development rewards by model, reader, ticket, damage, population and path.",
    }, {"path": path, "mass": mass, "pairs": g["pairs"]}


if __name__ == "__main__":
    io.save(DEST, *report())
