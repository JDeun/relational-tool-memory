"""R7266. Check evidence, counterfactual choices and operation-weighted scores."""

import numpy as np
import rtm_repair_softread_score as score
from rtm_repair_reproduce import compare
from rtm_repair_softread_check import reconstruct
from rtm_repair_softread_counts import counts
from rtm_repair_softread_review import review

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7266, "verify")


def summary(group):
    rows = []
    means = []
    for omit in [-1, *range(24)]:
        x = group[np.arange(24) != omit].mean(0)
        means.append(x)
        controls = [x[:, i] for i in (168, 167, 4, 3, 1)]
        for i, j in ((169, 310), (5, 86), (86, 167)):
            controls.append(np.maximum.reduce(x[:, i:j].T))
        rows.append(x[:, 0, None] - np.stack(controls, 1))
    delta = np.stack(rows)
    ok = (delta[0] >= 0.01 - 1e-12) & np.all(delta[1:] > 1e-12, axis=0)
    ok[:, 0] &= delta[0, :, 0] >= 0.03 - 1e-12
    return {
        "group": group,
        "mean": means[0],
        "delta": delta,
        "accepted": ok,
        "both": np.array(ok.all()),
    }


def verify(n, prob, vote):
    slot, args, models = p.inputs(n)
    posterior = reconstruct(*args)
    np.testing.assert_allclose(prob, posterior, rtol=0, atol=1e-12)
    chosen = args[-1]
    for j, (signals, bank) in enumerate(models):
        counter = review(slot, posterior, chosen, *signals)
        if not np.array_equal(counter, vote[j, ..., :167]):
            raise ValueError("Counterfactual choice mismatch")
        for i, k in enumerate([45, 13, *p.base.DIRECT], 167):
            target = bank[:, k][chosen[..., slot], np.arange(128)]
            if not np.array_equal(target, vote[j, ..., i]):
                raise ValueError("Hard decision mismatch")


def report():
    indices, f, mass = score.inputs()
    groups = []
    for n, index, prob, vote in zip(
        p.PANELS, indices, f["prob"], f["votes"], strict=True
    ):
        verify(n, prob, vote)
        groups.append(counts(index, vote, mass))
    expected = summary(np.concatenate(groups))
    compare(io.load(score.DEST, PINS[7265]), expected)
    return {
        "run": 7266,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, *p.SOURCES, 7264, 7265)],
        "layout": "Independent likelihoods, state-weighted branch predictions, path scores, and every deletion. Hard columns use the same frozen bank.",
    }, {
        "checked": np.array([f["prob"].size, f["votes"].size]),
        "both": expected["both"],
        "accepted": expected["accepted"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
