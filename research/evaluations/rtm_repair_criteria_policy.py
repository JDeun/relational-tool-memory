"""R6614. Predict applicability directly or as a product of two trained directions."""

import numpy as np
import rtm_repair_criteria_data as data
import rtm_repair_ordinal_policy as old

io = data.io
PINS = data.PINS
gate = old.gate
MODELS = old.MODELS
NAMES = ("middle", "mlpInput", "position")
RULES = (
    "old",
    "middleSingle",
    "middleProduct",
    "lastSingle",
    "lastProduct",
    "textSingle",
    "textProduct",
)
DEST = data.file(6614, "policy")


def position(strings, width):
    # Signed position-weighted character trigrams from the question only.
    # Same input width as each hidden state, no fitting on test vocabulary.
    out = np.zeros((len(strings), width))
    for idx, text in enumerate(strings):
        s = text.strip().splitlines()[-1].casefold()
        for j in range(len(s) - 2):
            a, b, c = map(ord, s[j : j + 3])
            bucket = (a * 65537 + b * 257 + c) % width
            out[idx, bucket] += 2 * (j + 1) / (len(s) - 1) - 1
    return out


def targets(restore):
    y = np.zeros((restore.size, 3))
    for j, k in np.ndindex((2, 2)):
        y[restore[:, j, k]] = [1 if j == k else -1, 1 - 2 * j, 1 - 2 * k]
    if not np.all(abs(y) == 1):
        raise ValueError("Incomplete train key")
    return y


def fit(x, held, y):
    center = x.mean(0, dtype=np.float64)
    a, b = (gate.probe.unit(t - center) for t in (x, held))
    coef = np.stack([gate.probe.fit(a, target) for target in y.T])
    pred = b @ coef[:, :-1].T + coef[:, -1]
    return pred, coef, center


def report():
    train = io.load(data.old.DEST, PINS[6605])
    test = io.load(data.DEST, PINS[6611])
    orig = io.load(gate.DEST, PINS[6594])
    y = targets(train["restore"])
    answers = []
    components = []
    params = {}
    for j, name in enumerate(MODELS):
        a = io.load(data.old.file(6606 + j, name), PINS[6606 + j])
        b = io.load(data.file(6612 + j, name), PINS[6612 + j])
        width = a["prefix_middle"].shape[1]
        before = gate.probe.unit(b["prefix_middle"] - orig[name + "_middle_mean"])
        scores = [gate.probe.predict(before, orig[name + "_middle_coef"])]
        rows = []
        for key in NAMES:
            if key == "position":
                x, h = (position(t["prefix"], width) for t in (train, test))
            else:
                x, h = a["prefix_" + key], b["prefix_" + key]
            pred, coef, center = fit(x, h, y)
            rows.append(pred)
            params[name + "_" + key + "_coef"] = coef
            params[name + "_" + key + "_center"] = center
            scores.extend([pred[:, 0], pred[:, 1] * pred[:, 2]])
        answers.append(np.stack(scores))
        components.append(np.stack(rows))
    scores = np.stack(answers)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scores")
    return {
        "run": 6614,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6594, 6605, 6606, 6607, 6611, 6612, 6613)],
        "models": MODELS,
        "rules": RULES,
        "features": NAMES,
        "layout": "Model, method and shuffled test input. Component predictions by model, feature, row and target (single decision, priority listed first, cue refers to first). Learned on R6605 only, except the frozen original. The test restore array is not used.",
    }, {
        "active": scores >= 0,
        "scores": scores,
        "components": np.stack(components),
        **params,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
