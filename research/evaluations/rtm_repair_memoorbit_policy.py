"""R7668. Average paired option orders within the same task, language and world."""

import numpy as np
import rtm_repair_memonumeric_policy as prior

io, PINS = prior.io, prior.PINS
REG = "810291f618ff4516d874ede2e2e61aae2dcde29e"
PAIRINGS = ((0,), (0, 3), (0, 2), (0, 1), (0, 1, 2, 3))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoorbit-{label}.json"


DEST = file(7668, "policy")


def policy(x):
    m = x["margins"]
    if m.shape != (2, 64, 8, 4, 18) or not np.isfinite(m).all():
        raise ValueError("Missing readings")
    np.testing.assert_array_equal(prior.choose(m), x["vote"])
    order = np.arange(8)
    margins = np.stack(
        [
            sum(m[:, :, order ^ j] * (1 if j in (0, 3) else -1) for j in indices)
            / len(indices)
            for indices in PAIRINGS
        ]
    )
    return {
        "vote": prior.choose(margins),
        "margins": margins,
        "displays": np.array([2 * len(s) for s in PAIRINGS]),
    }


def report():
    return {
        "run": 7668,
        "registration": REG,
        "sources": [PINS[7659]],
        "pairings": PAIRINGS,
        "layout": "XOR offsets over the two display flips. Paired signs only within the same world and language, before voting.",
    }, policy(io.load(prior.DEST, PINS[7659]))


if __name__ == "__main__":
    io.save(DEST, *report())
