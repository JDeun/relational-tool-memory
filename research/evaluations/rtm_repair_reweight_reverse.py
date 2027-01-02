"""R6421. Allow each paired control the same two last-layer reads."""

import numpy as np
import rtm_repair_reweight_score as score

io = score.io
PINS = score.PINS
DEST = score.data.file(6421, "reverse")
policy = score.policy


def compare(rate):
    avg = rate[..., 1, 1].mean(-1)
    odd = avg[:, :, policy.ODD]
    difference = np.stack(
        [
            odd - avg[:, :, 0],
            odd - avg[:, :, policy.EXT].max(2),
            odd - avg[:, :, policy.TWO].max(2),
        ],
        -1,
    )
    return {
        "pairedMargin": difference,
        "pairedChecks": difference >= np.array([0.005, 0.01, 0.01]) - 1e-12,
    }


def report():
    a = io.load(score.DEST, PINS[6419])
    p = io.load(policy.DEST, PINS[6418])
    v = io.load(score.channel.DEST, PINS[6412])
    match = p["choice"][:, :, policy.ODD]
    np.testing.assert_array_equal(match, -match[..., v["reverse"]])
    for j in (12, 13):
        control = p["choice"][:, :, j]
        np.testing.assert_array_equal(control, -control[..., v["reverse"]])
    return {
        "run": 6421,
        "registration": score.data.REG,
        "sources": [PINS[n] for n in (6412, 6418, 6419)],
        "layout": "Paired score minus single read, best external and matched paired pure control. Last axes are history size and requirement.",
    }, compare(a["rate"])


if __name__ == "__main__":
    io.save(DEST, *report())
