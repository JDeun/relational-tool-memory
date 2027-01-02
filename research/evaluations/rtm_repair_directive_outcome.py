"""R6499. Route canonical actions or answer the current question directly."""

import numpy as np
import rtm_repair_directive_score as score
import rtm_repair_intent_outcome as old

io = old.io
PINS = old.PINS
DEST = score.data.file(6499, "outcome")
GATES = (*score.GATES, "oracle", "reversed", "matchedRandom")


def inputs():
    k = io.load(score.DEST, PINS[6498])
    u = io.load(old.old.DEST, PINS[6470])
    a, _, sign, c = old.old.inputs()
    np.testing.assert_array_equal(old.old.keys(a)[0], u["topic"])
    return k, u, sign, c


def report():
    k, u, sign, _ = inputs()
    result = old.summarize(sign, k["off"], u["topic"])
    values = old.evaluate(k["gate"], u["tickets"], result, k["off"], u["topic"])
    np.testing.assert_allclose(
        values[:, GATES.index("always"), ..., 0], u["rate"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        values[:, GATES.index("never"), ..., 0], 0.61375, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        values[:, GATES.index("oracle"), ..., 0], u["rate"], rtol=0, atol=1e-12
    )
    return {
        "run": 6499,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[k] for k in (6441, 6462, 6466, 6469, 6470, 6498)],
        "gates": GATES,
        "readers": old.old.policy.HEADS,
        "metrics": old.METRICS,
        "layout": "Model, gate, seed, reader, population, metric. Report changes and positive credit losses use fresh full questions as reference. Diagnostics use either true intent, swapped intent decisions or a random gate of equal expected activation.",
    }, {"values": values, **old.verdict(values)}


if __name__ == "__main__":
    io.save(DEST, *report())
