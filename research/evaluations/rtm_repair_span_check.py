"""R6638. Check oracle bounds against both sets of masks and cell scores."""

import numpy as np
import rtm_repair_span_bound as oracle
import rtm_repair_span_contrast as paired

score = oracle.score
PINS = score.PINS
data = score.data
io = score.io
DEST = data.file(6638, "check")


def report():
    b = io.load(oracle.DEST, PINS[6637])
    original = io.load(score.DEST, PINS[6628])
    alternate = io.load(paired.DEST, PINS[6635])
    first = io.load(score.gate.DEST, PINS[6622])["active"]
    second = paired.intent.stack()
    mask = np.concatenate((first, second), 1)[:, :, :48]
    pred = np.einsum("mshcgt,mat->msahcg", b["byText"], mask.astype(float))
    observed = np.concatenate((original["rate"], alternate["rate"]), axis=2)
    realized = observed[:, :, :, :1] - observed
    np.testing.assert_allclose(pred, realized, atol=1e-12, rtol=0)
    gap = np.stack(
        [realized[:, :, :, k].min(3) for k in (oracle.policy.EXT, oracle.policy.MATCH)],
        -1,
    )
    slack = b["bound"][:, :, None, ..., 0] - gap
    if slack.min() < -1e-12:
        raise ArithmeticError("Gain exceeds upper bound")
    excluded = b["below"][:, :, :2].sum((0, 1, 2, 3))
    return {
        "run": 6638,
        "registration": oracle.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6622, 6628, 6633, 6635, 6637)],
        "layout": "Check all masks and realized headwise differences against signed contributions. Excluded is the number of mandatory cells out of 16 falling below one percentage point by comparator and oracle. Exclusion of one required cell suffices under the registered joint criterion.",
    }, {
        "gap": gap,
        "slack": slack,
        "error": np.abs(pred - realized),
        "excluded": excluded,
        "impossible": (excluded > 0).any(axis=0),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
