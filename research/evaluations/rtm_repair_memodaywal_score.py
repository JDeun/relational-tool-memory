"""R9126. Replay signed model responses on the live and stale lookup decisions."""

import numpy as np
import rtm_repair_memodaywal_data as data
from rtm_repair_memodayreflect_fit import labels


def grade(obs, policy, previous, truth):
    correct = (previous["direction"][0, :, :, None] > 0) == truth
    branches = previous["pred"][0, [0, 7, 1]]
    original = (branches == correct).reshape(3, 2, 32, 8).sum((1, 3))
    opposite = (branches[:, ::-1] == correct).reshape(3, 2, 32, 8).sum((1, 3))
    decision = policy["decision"]
    mismatch = obs["change"][..., None, :] != decision
    hits = np.where(mismatch[..., None, :], opposite, original).sum(-1)
    errors = mismatch.sum(-1)
    # Count sites, not predictions. The correct version of a reverted site
    # is exactly its old direction, with no substitution of ground truth.
    old = obs["change"][..., None, :] == 0
    restored = (old & (decision == 0)).sum(-1)
    revisited = (~old & (decision == 1)).sum(-1)
    mean = hits.mean((0, 2))
    valid = np.array_equal(errors.mean((0, 2))[0, [0, 1, 3]], [0, 0.375, 16])
    return {
        "hits": hits,
        "errors": errors,
        "restored": restored,
        "current": revisited,
        "structural": np.array(valid),
        "useful": np.array(valid and (mean[0, 0, 0] - mean[0, [2, 3], 0] >= 8).all()),
    }


def report():
    return {
        "run": 9126,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9121, 9124, 9125)],
        "arms": data.ARMS,
        "regimes": data.REGIMES,
        "layout": "Per layout, regime, map and policy. Hits out of 512 by earlier internal reflection, depth-17 direct and erasure. Errors among 32 sites. Restored counts reverted sites that use original evidence, current counts truly changed sites retaining the update.",
    }, grade(data.read(9124), data.read(9125), data.previous.read(9121), labels())


if __name__ == "__main__":
    data.io.save(data.file(9126, "score"), *report())
