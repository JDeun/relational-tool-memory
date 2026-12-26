"""R6610. Parse the shuffled strings, check gates and replay ridge independently."""

import re

import numpy as np
import rtm_repair_ordinal_score as score

policy = score.policy
gate = policy.gate
data = score.data
io = score.io
PINS = score.PINS
DEST = data.file(6610, "verify")


def parse(prompt):
    prompt = prompt.strip().splitlines()[-1]
    rules = re.findall(r"\(([^()]+)\)", prompt)
    first = "first criterion" in prompt or "첫 번째 기준" in prompt
    second = "second criterion" in prompt or "두 번째 기준" in prompt
    if first == second or len(rules) != 2:
        raise ValueError("Ambiguous criterion")
    labels = [r in ("inspection priority", "점검 우선순위") for r in rules]
    if sum(labels) != 1:
        raise ValueError("Unknown rules")
    return labels[int(second)]


def predict(train, test):
    center = np.mean(train, axis=0, dtype=np.float64)
    x = gate.probe.unit(train - center)
    z = gate.probe.unit(test - center)
    # Augment the dual equations by the unpenalized intercept constraint.
    n = len(train)
    kernel = np.empty((n + 1, n + 1))
    kernel[:-1, :-1] = x @ x.T + 0.1 * np.eye(n)
    kernel[-1, :] = kernel[:, -1] = 1
    kernel[-1, -1] = 0
    y = np.r_[np.ones(48), -np.ones(72), 0]
    solution = np.linalg.solve(kernel, y)
    return z @ (x.T @ solution[:-1]) + solution[-1]


def report():
    old = io.load(data.prev.DEST, PINS[6587])
    z = io.load(data.DEST, PINS[6605])
    p = io.load(policy.DEST, PINS[6608])
    s = io.load(score.DEST, PINS[6609])
    text = np.concatenate([old["prefix"][:120], z["prefix"]])
    key = np.array([parse(x) for x in z["prefix"]])
    np.testing.assert_array_equal(
        (p["active"] == key)[:, :, z["restore"]], s["correct"]
    )
    np.testing.assert_array_equal(
        key[z["restore"]], np.tile(np.eye(2, dtype=bool), (24, 1, 1))
    )
    rows = []
    for j, name in enumerate(policy.MODELS):
        a = io.load(data.prev.file(6588 + j, name), PINS[6588 + j])
        b = io.load(data.file(6606 + j, name), PINS[6606 + j])
        matrices = [
            np.concatenate([a[k][:120], b[k]])
            for k in ("prefix_middle", "prefix_mlpInput")
        ]
        matrices.extend([gate.ngrams(text), gate.size(text)])
        answer = np.stack([predict(x[:120], x[120:]) for x in matrices])
        np.testing.assert_array_equal(answer >= 0, p["active"][j, :4])
        rows.append(abs(answer - p["score"][j, :4]))
    error = np.stack(rows)
    np.testing.assert_allclose(error, 0, atol=1e-10, rtol=0)
    return {
        "run": 6610,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6587, 6588, 6589, 6605, 6606, 6607, 6608, 6609)],
        "layout": "Literal grammar-specific key parser for this test only. Independent augmented kernel solve includes unpenalized intercept. Errors by model, learned gate, shuffled prompt.",
    }, {"key": key, "error": error}


if __name__ == "__main__":
    io.save(DEST, *report())
