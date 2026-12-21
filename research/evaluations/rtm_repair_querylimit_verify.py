"""R7182. Independently check gate choices, inactive displays and optimality bounds."""

import numpy as np
import rtm_repair_querylimit_score as score
from rtm_repair_querylimit_counts import totals

p = score.p
io, PINS = score.io, score.PINS
DEST = p.file(7182, "verify")


def verify_gate(policy, choice, u):
    cuts = np.arange(9)[:, None] >= 8 * abs(u)
    if not np.array_equal(cuts, policy["selected"]):
        raise ValueError("Changed confidence threshold")
    for j, keep in enumerate(cuts):
        value = choice[:, 8].copy()
        value[:, keep] = choice[:, 7, keep]
        if not np.array_equal(value, policy["decision"][:, j]):
            raise ValueError("Incorrect branch")


def report():
    d = io.load(p.panel.src.DEST, PINS[7168])
    f = io.load(p.panel.DEST, PINS[7171])
    passed = io.load(p.panel.src.file(7173, "verify"), PINS[7173])["passed"]
    policy = io.load(p.DEST, PINS[7180])
    result = io.load(score.DEST, PINS[7181])
    u = f["readers"][0, -1]
    verify_gate(policy, f["choice"], u)
    inactive = []
    for j, name in enumerate(p.panel.src.MODELS):
        raw = io.load(p.panel.src.file(7169 + j, name), PINS[7169 + j])
        zero = (raw["episode"][7] == 0).all((1, 2))
        logits = raw["logits"].astype(float)
        drift = abs(logits[11] - logits[7]).reshape(128, 4).max(1)
        if (
            not np.array_equal(drift, policy["drift"][j])
            or not np.array_equal(~zero, policy["active"][j])
            or (drift[zero] != 0).any()
        ):
            raise ValueError("Inactive query mismatch")
        inactive.append(zero.sum())
    expected = totals(f["choice"], u, policy["active"], d["index"], passed)
    if result.keys() != expected.keys() or not all(
        np.array_equal(result[k], x) for k, x in expected.items()
    ):
        raise ValueError("Changed feasible or privileged scores")
    return {
        "run": 7182,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7168, 7169, 7170, 7171, 7173, 7180, 7181)],
        "layout": "Count inactive tickets with identical logits, match gate predictions, and independently count each oracle ceiling.",
    }, {"inactive": np.array(inactive), "both": expected["both"], "passed": passed}


if __name__ == "__main__":
    io.save(DEST, *report())
