"""R5972. Exact minimax certificate for mirrored release shifts with one probe."""

import numpy as np
import rtm_dispatch_hidden_score as old

d = old.d
p = old.task.p.p
REG = "c1687daee0c104abadc2818c53c3b43405b000ac"
DEST = d.file(5972, "mirror-bound")


def solve():
    bits, status = p.assumptions()
    probe, no, yes = p.STEPS.T
    action = np.where(bits[probe], yes[:, None], no[:, None])
    cost = p.COST[status[:, np.arange(4), action]] + 6 * (probe[:, None] != 0)
    # In hundredths of loss and hundredths of probability.
    uniform = cost @ np.array([17, 35, 35, 13])
    lower = uniform.min(-1)
    symmetric = cost[:, :, 1] == cost[:, :, 2]
    optimal = symmetric & (uniform == lower[:, None])
    if not optimal.any(-1).all():
        raise AssertionError("Lower bound need not be attainable")
    best = optimal.argmax(-1)
    attained = cost[np.arange(4), best]
    np.testing.assert_array_equal(attained[:, 1], attained[:, 2])
    return {
        "cost100": cost,
        "risk10000": uniform,
        "bound10000": lower,
        "winner": p.STEPS[best],
        "attained": attained,
    }


def report():
    cert = solve()
    datasets = [
        d.io.load(module.DEST, d.PINS[n])
        for n, module in ((5967, old.task), (5970, old))
    ]
    pair = np.stack([v["pair"] for v in datasets])
    avg = pair[:, :, :, :2].mean(3)
    np.testing.assert_allclose(avg, pair[:, :, :, 2], rtol=0, atol=1e-12)
    floor = cert["bound10000"].mean() / 10000
    if avg.min() < floor - 1e-12:
        raise AssertionError("Violated pointwise certificate")
    np.testing.assert_allclose(pair[:, :, 8], floor, rtol=0, atol=1e-12)
    return {
        "run": 5972,
        "registration": REG,
        "sources": [d.PINS[5967], d.PINS[5970]],
        "axes": "cost100=family,strategy,state in hundredths. risk10000 is symmetric mixture. winner=one minimax triple per family. slack=study,model,arm,pair.",
    }, {**cert, "floor": np.asarray(floor), "slack": avg - floor}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
