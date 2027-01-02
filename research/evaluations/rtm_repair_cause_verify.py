"""R6374. Check direct posteriors, all option comparisons and marginal accuracy."""

import numpy as np
import rtm_repair_cause_score as score
from test_repair_cause_reference import reference

policy = score.policy
plan = score.plan
data = score.data
io = score.io
PINS = score.PINS
DEST = data.file(6374, "verify")


def report():
    a = io.load(data.DEST, PINS[6364])
    p = io.load(plan.DEST, PINS[6367])
    z = io.load(policy.observe.DEST, PINS[6368])
    r = io.load(policy.DEST, PINS[6371])
    s = io.load(score.DEST, PINS[6373])
    args = [p[k] for k in ("past", "recorded", "target", "episode", "count")]
    values = []
    for i, row in enumerate(zip(*args, strict=True)):
        action = int(z["actions"][2, i])
        pre, gain = reference(*row)
        post, _ = reference(*row, action, int(z["reply"][2, i]))
        fixed, _ = reference(*row, 0, int(z["reply"][3, i]))
        values.append([pre, fixed, post, *gain])
    all_values = np.array(values, float)
    deviation = abs(all_values[:, :3].T - s["prob"][2].reshape(3, -1))
    utility = plan.variance(p["probs"][2], plan.evidence(p)[0])
    np.testing.assert_allclose(all_values[:, 3:], utility, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(
        (all_values[:, 3:] >= all_values[:, 3:].max(-1, keepdims=True) - 1e-12).argmax(
            -1
        ),
        p["choice"][2],
    )
    if deviation.max() > 1e-12:
        raise ArithmeticError("Direct posterior disagreement")
    q = io.load(score.probe.DEST, PINS[6372])
    for f, j, i, k in np.ndindex(6, 2, 4, 4):
        previous = a["cases"][i].copy()
        previous[j] = a["cases"][k, j]
        np.testing.assert_equal(previous, q["prediction"][f, j, i, k])
    selected = r["choice"] == (s["topic"][:, None, None] ^ s["truth"][a["family"]])
    predicted = 0.4 + 0.4275 * selected
    np.testing.assert_allclose(s["value"], predicted, rtol=0, atol=1e-12)
    return {
        "run": 6374,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6364, 6367, 6368, 6371, 6372, 6373)],
        "layout": "Independent enumeration over 20 causes and two possible source qualities for all 1536 histories. Deviation by history and direct policy. The marginal error covers every final action.",
    }, {
        "reference": all_values,
        "deviation": deviation,
        "maximum": np.array(
            [
                deviation.max(),
                abs(utility - all_values[:, 3:]).max(),
                abs(s["value"] - predicted).max(),
            ]
        ),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
