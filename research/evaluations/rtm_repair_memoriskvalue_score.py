"""R7751. Score the precommitted choices under correct and inverted risk reports."""

import numpy as np
import rtm_repair_memoriskvalue_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
LOCK = "7a59d2c6972aa3852d024d037ce6ddc7f43a341dac76f1dae501b0d63a46043b"
COMMIT = "9eb572a511b9155102edb88f8c56c160b9400ad8"
DEST = p.file(7751, "score")
UNIT = 1600 * 1536


def family(sign, other, risk, orders):
    r = np.asarray(risk)[None, :, None, None]
    base = 100 + (100 - 2 * r) * sign
    gain = r * (sign + other)
    reward = 2 * base.sum(1) + gain.sum(1)
    shift = gain[:, 0] - gain[:, 1]
    return (
        (reward[..., None] + orders * shift[..., None])
        .reshape(16, 1536, 2, 3, 5)
        .sum(1)
        .transpose(1, 0, 2, 3)
    )


def adjusted(diff):
    flips = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    return holm((abs(flips @ diff) >= abs(diff.sum(1))[:, None]).mean(1))


def evaluate(z, test):
    orders = z["orders"]
    if orders.shape != (5, 2, 24576, 2, 3, 5) or not np.isin(orders, [-1, 0, 1]).all():
        raise ValueError("Malformed audit schedule")
    np.testing.assert_array_equal(z["risk"], p.RISK)
    rows, worlds = p.pairs()
    signed = (p.votes(test) * p.target()[None, :, :, None]).transpose(1, 2, 0, 3)
    sign, other = signed[worlds, rows], signed[worlds ^ 2, rows]
    sums = np.stack(
        [
            [
                sum(
                    family(sign, other, risk, orders[k, i ^ wrong])
                    for i, risk in enumerate((row, row[::-1]))
                )
                for k, row in enumerate(p.RISK)
            ]
            for wrong in range(2)
        ]
    )
    groups = sums / UNIT
    overall = groups.mean(3)
    np.testing.assert_allclose(groups[0, 0], groups[1, 0])
    np.testing.assert_allclose(
        overall[..., [0, 1, 3]],
        np.broadcast_to(overall[:1, :1, ..., [0, 1, 3]], overall[..., [0, 1, 3]].shape),
        atol=1e-12,
    )
    avg = sums[0, 1:].sum(0)
    diff = avg[:, :, 0, 4:5] - avg[:, :, 0, 1:3]
    rivals = avg[:, :, :1, 4] - avg[:, :, 1:, 4]
    prob = adjusted(diff)
    vs = adjusted(rivals)
    gain = diff.mean(1) / (UNIT * 4)
    gap = rivals.mean(1) / (UNIT * 4)
    losses = overall[0, 1:, :, 0, 4] - overall[0, 1:, :, 0, 2]
    keep = (prob <= 0.05).all(1) & (gain >= 0.005).all(1) & (losses.min(0) >= -0.005)
    superior = (vs <= 0.05).all(1) & (gap >= 0.01).all(1)
    return {
        "groups": groups,
        "overall": overall,
        "adjusted": prob,
        "againstDirect": vs,
        "gain": gain,
        "gap": gap,
        "keep": keep,
        "superior": superior,
    }


def report():
    if LOCK != PINS[7750]:
        raise ValueError("Altered choices")
    test = io.load(p.src.file(7740, "policy"), PINS[7740])
    return {
        "run": 7751,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[7740], LOCK],
        "layout": "Correct or inverted risk inputs, five risk spreads, two backbones, sixteen families, three readers, five allocation policies. Average over both risk placements. Two separate four-way Holm corrections for comparisons averaged across unequal spreads.",
    }, evaluate(io.load(p.DEST, LOCK), test)


if __name__ == "__main__":
    io.save(DEST, *report())
