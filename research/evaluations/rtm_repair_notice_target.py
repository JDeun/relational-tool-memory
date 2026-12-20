"""R6259. Evaluate exact pairs of real, disjoint target outputs after prediction."""

import numpy as np
import rtm_repair_notice_probe as probe

policy = probe.policy
data = probe.data
io = probe.io
PINS = probe.PINS
LOCK = "49bc6fd7dcb5f4ae0efe952d9d402a6e89b69628"
DEST = data.file(6259, "target")


def topics(a):
    table = {
        str(data.prompts(f, line)[0]): (j, k)
        for f, pair in enumerate(data.language.NOTICES)
        for j, phrases in enumerate(pair)
        for k, line in enumerate(phrases)
        if k >= 2
    }
    if len(table) != 48:
        raise ArithmeticError("Duplicate notice")
    result = np.array([table[str(row[0])] for row in a["current"]])
    np.testing.assert_array_equal(result[a["family"] < 3, 0], a["train"])
    return result.T


def weights(topic, cases):
    # Joint probability of each initial and subsequent setting pair. Both
    # changes and no change are possible under either source of high risk.
    old = cases[:, None, :]
    new = cases[None, :, :]
    change = old != new
    w = np.zeros((len(topic), 4, 4, 4))
    for k, share in enumerate((0.65, 0.35)):
        risk = topic[:, None] ^ cases[:, k]
        p = np.where(risk[:, :, None] == np.arange(2), 0.5, 0.125)
        w += (
            share
            / 4
            * np.where(change, p[:, :, None, None], 1 - p[:, :, None, None]).prod(-1)
        )
    np.testing.assert_allclose(w.sum((2, 3)), 1, rtol=0, atol=1e-14)
    return w


def report():
    a = io.load(data.DEST, PINS[6254])
    z = io.load(probe.DEST, PINS[6258])
    topic, phrase = topics(a)
    raw = np.array(
        [data.tools.call(f, j, k, "target") for f, j, k in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (raw[:, :, 0, 1] == raw[:, :, 1, 1]).any() or (
        raw[:, :, 0, 0] != raw[:, :, 1, 0]
    ).any():
        raise ValueError("Non-diagnostic target")
    for prior in [z["book"][:, :, 0, 0], a["history"][:, 0, 0, 0, :, 0]]:
        if (raw[:, :, 0, 0] == prior).any():
            raise ValueError("Input reused")
    # Compare the actual returned values, not only the chosen mode.
    predicted = z["prediction"]
    n = len(a["family"])
    correct = np.ones(predicted.shape[:-1], bool)
    for axis in range(2):
        decoded = raw[:, axis, :, 1]
        expected = decoded[a["family"][:, None], a["cases"][None, :, axis]]
        observed = decoded[a["family"].reshape(n, 1, 1, 1), predicted[..., axis]]
        correct &= observed == expected[:, None, None, :]
    weight = weights(topic, a["cases"])
    success = (weight * correct).sum((-1, -2))
    return {
        "run": 6259,
        "registration": data.REG,
        "lock": LOCK,
        "sources": [PINS[6254], PINS[6258]],
        "targetCalls": 24,
        "layout": "24 target values evaluated after prediction. Correctness ends with initial and current state pairs. Success averages their exact probabilities given the announced topic and prior links.",
    }, {
        "topic": topic,
        "phrase": phrase,
        "target": raw,
        "weight": weight,
        "correct": correct,
        "success": success,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
