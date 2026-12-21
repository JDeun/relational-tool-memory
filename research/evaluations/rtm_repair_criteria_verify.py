"""R6617. Parse the questions directly and audit the three simultaneous fits."""

import re

import numpy as np
import rtm_repair_criteria_score as score

io = score.io
PINS = score.PINS
data = score.data
policy = score.policy
DEST = data.file(6617, "verify")


def parse(x):
    question = x.strip().splitlines()[-1]
    rules = re.findall(r"\(([^()]+)\)", question)
    if len(rules) != 2 or set(rules) not in (
        {"inspection priority", "order of mention"},
        {"점검 우선순위", "본문에 나온 순서"},
    ):
        raise ValueError("Rule set")
    a = rules[0] in ("inspection priority", "점검 우선순위")
    pos = ["first criterion", "첫 번째 기준", "former method", "앞의 항목"]
    neg = ["second criterion", "두 번째 기준", "latter method", "뒤의 항목"]
    if sum(k in question for k in pos + neg) != 1:
        raise ValueError("Cue")
    b = any(k in question for k in pos)
    return [a == b, a, b]


def solve(x, v, y):
    center = x.mean(0, dtype=np.float64)
    norm = policy.gate.probe.unit
    k = norm(x - center)
    a = np.ones((len(x) + 1, len(x) + 1))
    a[:-1, :-1] = k @ k.T + np.eye(len(x)) * 0.1
    a[-1, -1] = 0.0
    q = np.linalg.solve(a, np.vstack([y, np.zeros((1, 3))]))
    return norm(v - center) @ (k.T @ q[:-1]) + q[-1]


def report():
    a = io.load(data.old.DEST, PINS[6605])
    b = io.load(data.DEST, PINS[6611])
    u = io.load(policy.DEST, PINS[6614])
    y = io.load(score.DEST, PINS[6615])
    train = 2 * np.array([parse(x) for x in a["prefix"]], int) - 1
    np.testing.assert_array_equal(train, policy.targets(a["restore"]))
    gold = np.array([parse(x) for x in b["prefix"]])
    observed = (u["active"] == gold[:, 0])[:, :, b["restore"]].swapaxes(2, 3)
    np.testing.assert_array_equal(observed, y["correct"])
    errors = []
    for j, name in enumerate(policy.MODELS):
        left = io.load(data.old.file(6606 + j, name), PINS[6606 + j])
        right = io.load(data.file(6612 + j, name), PINS[6612 + j])
        width = left["prefix_middle"].shape[1]
        replays = []
        for key in policy.NAMES:
            if key == "position":
                x, t = (policy.position(p["prefix"], width) for p in (a, b))
            else:
                x, t = left["prefix_" + key], right["prefix_" + key]
            replays.append(solve(x, t, train))
        errors.append(abs(np.stack(replays) - u["components"][j]))
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-10)
    return {
        "run": 6617,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6605, 6606, 6607, 6611, 6612, 6613, 6614, 6615)],
        "layout": "Grammar-specific parser for the key only. Independent unpenalized dual intercept solve for all learned views and targets.",
    }, {"gold": gold, "error": np.stack(errors)}


if __name__ == "__main__":
    io.save(DEST, *report())
