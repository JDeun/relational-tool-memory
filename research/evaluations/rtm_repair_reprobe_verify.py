"""R7152. Check chosen probes, counterfactual state assignments and counts."""

import numpy as np
import rtm_repair_reprobe_score as score
from rtm_repair_reprobe_check import reconstruct
from rtm_repair_reprobe_counts import totals

p = score.p
io, PINS = score.io, score.PINS
DEST = p.file(7152, "verify")


def validate(policy, rebuilt, prior):
    for name, values in zip(("second", "state", "decision"), rebuilt, strict=True):
        if not np.array_equal(policy[name], values):
            raise ValueError(f"Changed {name}")
    second, state, decision = rebuilt
    if not (
        (second[:, :, :, :2] == -1).all() and np.isin(second[:, :, :, 2:], (0, 1)).all()
    ):
        raise ValueError("Invalid diagnostic count")
    for j in (0, 1):
        if not np.array_equal(
            state[:, :, :, j, :2], prior["state"][:, :, :, [0, 8]]
        ) or not np.array_equal(
            decision[:, :, :, :, j, :2], prior["decision"][:, :, :, :, [0, 8]]
        ):
            raise ValueError("Previously observed controls differ")
    return np.array([second.size, state.size, decision.size])


def realized(second, mix):
    # Weight conditional errors by first-reply frequency, in units of 1/50.
    out = []
    for same, other in ((0, 0), (1, 0), (2, 0), (1, 1), (2, 2)):
        count = np.zeros((4, 9), int)
        for w, v, b, k in np.ndindex(4, 2, 2, 16):
            choice = second[w, v, b, :, k]
            shared = np.where(choice == 0, same, other)
            count[w] += (
                (choice >= 0) * (4 if b == 0 else 1) * ((2 - shared) + 5 * b * shared)
            )
        out.append(mix @ count)
    return np.stack(out, axis=1) / (100 * 2 * 16 * 50)


def report():
    past = io.load(p.prev.first.DEST, PINS[7138])
    data = io.load(p.prev.future.src.DEST, PINS[7141])
    fixed = io.load(p.prev.future.DEST, PINS[7144])
    passed = io.load(p.prev.future.src.file(7146, "verify"), PINS[7146])["passed"]
    prior = io.load(p.prev.DEST, PINS[7147])
    policy = io.load(p.DEST, PINS[7150])
    result = io.load(score.DEST, PINS[7151])
    rebuilt = reconstruct(past, fixed, data["index"])
    counts = validate(policy, rebuilt, prior)
    second, state, decision = rebuilt
    expected = totals(decision, state, second, data["index"], policy["mix"], passed)
    expected["secondError"] = realized(second, policy["mix"])
    if result.keys() != expected.keys() or not all(
        np.array_equal(result[k], x) for k, x in expected.items()
    ):
        raise ValueError("Different weighted counts")
    return {
        "run": 7152,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7138, 7141, 7144, 7146, 7147, 7150, 7151)],
        "layout": "Number of checked selectors, states and votes. Both no-check and one-check responses must match the same histories from R7147.",
    }, {"matched": counts, "both": expected["both"], "passed": passed}


if __name__ == "__main__":
    io.save(DEST, *report())
