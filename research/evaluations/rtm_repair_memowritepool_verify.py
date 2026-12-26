"""R8313. Decode the logits again and check paired comparisons independently."""

import numpy as np
import rtm_repair_memowritepool_policy as p
from rtm_repair_memoreadfirst_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8313, "verify")
eq = np.testing.assert_array_equal


def reconstruct(x, earlier, a, truth, j, ix):
    target = np.empty(128, int)
    actions = np.empty((128, 2, 4), bool)
    direct = np.empty((128, 11), bool)
    for i in range(128):
        pos = np.flatnonzero(truth["keep"][j, i])[1]
        eq(pos, a["position"][j, i])
        eq(x["row"][ix[i]], pos)
        target[i] = truth["target"][i, pos]
        bit = int(truth["reply"][j, i])
        candidates = earlier["actions"][j, i, :, pos, 10:21]
        eq(candidates, a["direct"][j, i])
        direct[i] = candidates[bit]
        for order, mode in np.ndindex(2, 2):
            r = ix[i, order, mode]
            y = x["logits"][r]
            unmodified = x["base"][r]
            choices = y[..., 1] > y[..., 0]
            decoded = np.column_stack(
                (choices[:, [3, 0, 4]], np.repeat(unmodified[1] > unmodified[0], 2))
            )
            eq(decoded, a["actions"][j, r])
            if mode:
                actions[i, order] = decoded[bit]
    return x["access"][ix, 0, 0] >= 0, actions, direct, target


def report():
    earlier = io.load(p.p.p.file(8275, "policy"), PINS[8275])
    truth = io.load(p.p.p.file(8276, "score"), PINS[8276])
    a = io.load(p.DEST, PINS[8311])
    z = io.load(p.p.file(8309, "score"), PINS[8309])
    verified = io.load(p.p.file(8310, "verify"), PINS[8310])
    score = io.load(p.file(8312, "score"), PINS[8312])
    rows = []
    for j, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8306 + j, name), PINS[8306 + j])
        args = reconstruct(x, earlier, a, truth, j, z["ix"])
        rows.append(
            check(
                *args,
                verified["top"][j],
                verified["kl"][j],
                z["template"],
                {k: y[j] for k, y in score.items()},
            )
        )
    return {
        "run": 8313,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8275, 8276, 8306, 8307, 8309, 8310, 8311, 8312)],
        "layout": "Replay every alternative and both response branches, then recompute template-resampled contrasts.",
    }, p.h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
