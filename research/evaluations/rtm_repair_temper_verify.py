"""R6479. Attribute changes by relevance errors after freezing all actions."""

import numpy as np
import rtm_repair_temper_score as score
from test_repair_ordered_reference import reference

io = score.io
PINS = score.PINS
core = score.core
DEST = score.policy.scale.file(6479, "verify")


def attribution(correct, per_ticket):
    # Groups are a diagnostic, never supplied to any reader.
    counts = []
    conditional = []
    weighted = []
    for part in (correct > 0, correct < 0, correct == 0):
        n = part.sum(-1)
        total = (per_ticket * part[:, None, :, None]).sum(-2)
        counts.append(n)
        conditional.append(total / np.maximum(n[:, None, None], 1))
        weighted.append(total / part.shape[1])
    return np.stack(counts, -1), np.stack(conditional, -1), np.stack(weighted, -1)


def report():
    y, p, x, c, same = score.inputs()
    verdict = io.load(score.DEST, PINS[6478])
    t = y["topic"]
    a = io.load(core.data.DEST, PINS[6462])
    base = io.load(core.sample.source.previous.score.prior.DEST, PINS[6402])
    estimate = reference(x, t, a["family"], base["point"], c)
    err = abs(estimate - verdict["rate"])
    np.testing.assert_allclose(err, 0, atol=1e-12, rtol=0)
    if np.any((x[:, :, 0] != p[:, :, 0]) & same):
        raise AssertionError("Agreement changed")
    sign = io.load(core.policy.DEST, PINS[6469])["gate"] * (1.0 - 2 * t)
    conflict = c * (~same)[..., None] * 2
    change = core.scores(x[:, :, 0] - p[:, :, 0], t, conflict)[1] - 0.61375
    count, avg, contrib = attribution(sign, change)
    np.testing.assert_allclose(
        0.5 * contrib.sum(-1), verdict["delta"], atol=1e-12, rtol=0
    )
    return {
        "run": 6479,
        "registration": score.policy.scale.REG,
        "sources": [
            PINS[k] for k in (6402, 6412, 6441, 6462, 6466, 6469, 6470, 6477, 6478)
        ],
        "layout": "Conflict-only gains for correct, wrong or tied topic. Means for empty strata encoded as zero with count zero. Half of the sum of weighted gains must equal the total change.",
    }, {"error": err, "count": count, "average": avg, "contribution": contrib}


if __name__ == "__main__":
    io.save(DEST, *report())
