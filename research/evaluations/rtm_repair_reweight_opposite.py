"""R6425. Attribute the gap to equal actions and wrong opposed actions."""

import numpy as np
import rtm_repair_reweight_cluster as cluster
from rtm_repair_focus_audit import hit, resolved

io = cluster.io
PINS = cluster.PINS
score = cluster.score
REG = "bcd785fefea57ceb8d9df2938bbf83c91b1ba299"
DEST = score.data.file(6425, "opposite")


def compress(cell, pick, indices, size):
    # Take the absolute signed mass *before* combining contexts, without
    # revealing the sampled population, mechanism, or direction to a reader.
    result = np.zeros((3, size))
    for j, prob in enumerate(pick):
        chosen = prob > 0
        ix = indices[j][chosen].ravel()
        branch = cell[j][chosen] * prob[chosen, None, None]
        delta = branch[..., 0] - branch[..., 1]
        if (ix < 0).any():
            raise ValueError("Not an observed branch")
        for i, mass in enumerate((branch.sum(-1), delta, abs(delta))):
            result[i] += np.bincount(ix, mass.ravel(), minlength=size)
    np.testing.assert_allclose(result[0].sum(), 1, rtol=0, atol=1e-12)
    return result


def group(z, d, v, q):
    weights = np.stack([resolved(hit(r), 32) for r in score.GRID])
    a = score.branch_mass(z, q["reply"][0], z["weight"] / z["weight"].sum())
    b = a[d["switch"]]
    x = weights.mean(0)
    y = (weights * score.GRID[:, None]).mean(0)
    cells = (x - y)[:, None, None, None, None] * a + y[:, None, None, None, None] * b
    return compress(cells, v["pick32"][:, 1], v["map32"][:, 1], len(v["part"]))


def decompose(choices, pairs, mass):
    a = choices[..., pairs[:, 0], :].astype(float)
    b = choices[..., pairs[:, 1], :].astype(float)
    same = (1 + a * b) / 2
    agreement = (a - b) / 2
    frequency = same @ mass[0]
    opportunity = 0.21375 * mass[2].sum()
    total = 0.61375 + opportunity
    value = 0.61375 + 0.21375 * (agreement @ mass[1])
    lost = 0.21375 * (same @ mass[2])
    other = total - value - lost
    if other.min() < -1e-12:
        raise ArithmeticError("Negative regret")
    return total, frequency, value, lost, other


def report():
    _, z, q, _, d, v, _, p = score.inputs()
    raw = io.load(score.DEST, PINS[6419])
    mass = group(z, d, v, q)
    upper, same, accuracy, lost, wrong = decompose(p["choice"], raw["pairs"], mass)
    score_ref = raw["rate"][:, :, :, 1, :, 1, 1].mean(-1)
    np.testing.assert_allclose(accuracy.mean(-1), score_ref, rtol=0, atol=1e-12)
    share = lost.mean(-1) / (upper - score_ref)
    return {
        "run": 6425,
        "registration": REG,
        "sources": [PINS[n] for n in (6378, 6401, 6407, 6412, 6418, 6419)],
        "layout": "Pooled nine-environment upper limit for perfect text given one observable inspection and its outcome. Cause and drift hidden. Pair outcomes by model, seed, reader, ticket pair. Opportunity loss from identical selections vs incorrect alignment.",
    }, {
        "mass": mass,
        "upper": np.array(upper),
        "same": same,
        "rate": accuracy,
        "lost": lost,
        "wrong": wrong,
        "share": share,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
