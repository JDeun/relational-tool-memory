"""R7237. Fix signed receipts for a six-pass online replay without model results."""

import numpy as np
import rtm_repair_valuelate_data as source

io, PINS, MODELS = source.io, source.PINS, source.MODELS
REG = "51585b15b19311ac3fc5761e7f9e95007a638eab"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-livevalue-{label}.json"


DEST = file(7237, "data")


def scenarios():
    j, i = np.indices((3, 16))
    return (
        3 * j,
        (i + j) % 4,
        (i // 4 + j) % 2,
        (i // 8 + j) % 2,
        (i + i // 4 + j) % 2,
        i,
    )


def histories(labels, state, C):
    if (
        labels.shape != (4, 64)
        or state.shape != (17, 4, 2, 2, 2, 16)
        or C.shape != state.shape
    ):
        raise ValueError("Incomplete inspection inputs")
    path = scenarios()
    selected = np.zeros((6, 16), np.int8)
    selected[1, 4:6] = 1
    selected[3:] = state[path]
    confidence = np.ones((6, 16))
    confidence[3:] = C[path]
    signs = labels[selected.repeat(4, axis=1), np.arange(64)].astype(np.int64)
    return signs, confidence


def report():
    from rtm_repair_writevalue_policy import HASH, coefficients, dev, g

    data = io.load(source.DEST, PINS[7225])
    alpha = io.load(g.old.orientation.fit.DEST, PINS[7126])["alpha"]
    estimate = io.load(dev.cal.DEST, PINS[7159])["estimate"]
    labels, _ = dev.gain.relation(data)
    _, matches = dev.cal.responses(data, g.execute)
    q = g.old.orientation.infer(data["historyExample"], data["gram"], labels, alpha)
    act = g.choose(q, estimate[1], matches, g.old.states(q, matches, estimate))
    state = act["state"][..., 1, :]
    C = dev.use.decide(q, estimate[1], matches, act["calls"][..., 1, :], state)[
        "confidence"
    ]
    signs, confidence = histories(labels, state, C)
    return {
        "run": 7237,
        "registration": REG,
        "sources": [PINS[n] for n in (7126, 7159, 7225)],
        "weights": HASH,
        "layout": "Three receipts at confidence one (intact, group two reversed, restored), then three sets of mixed inspection paths. No stored backbone answers. Benefit is the full two-head regression per model.",
    }, dict(data, signs=signs, confidence=confidence, benefit=coefficients()[:, 0])


if __name__ == "__main__":
    io.save(DEST, *report())
