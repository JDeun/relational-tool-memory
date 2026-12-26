"""R6141. Precompute decisions on every possible visible history, without outcomes."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product

import numpy as np
import rtm_repair_fork_plan as fork

data = fork.data
PINS = data.PINS
io = data.io
file = data.data.file
REG = "1a451418e0deca27d1f43a37157a261214617826"
DEST = file(6141, "vote-plan")
ARMS = ("none", "first", "majority", "source", "adaptive")
SOURCES = ((0, 1, 2), (0, 0, 1))
RATES = (F(0), F(1, 10), F(1, 4), F(1, 2))
FEE = F(1, 25)


def posterior(rate, yes, no):
    # Zero-likelihood disagreements use the right-hand limit at zero noise.
    if rate == 0:
        return F(1, 2) if yes == no else F(int(yes > no))
    a = (1 - rate) ** yes * rate**no
    b = (1 - rate) ** no * rate**yes
    return a / (a + b)


@lru_cache(None)
def policy(rate, remaining, yes, no, fee=FEE):
    p = posterior(rate, yes, no)
    stop = min(p, 1 - p)
    if not remaining:
        return stop, False
    predict = p * (1 - rate) + (1 - p) * rate
    pay = (
        fee
        + predict * policy(rate, remaining - 1, yes + 1, no, fee)[0]
        + (1 - predict) * policy(rate, remaining - 1, yes, no + 1, fee)[0]
    )
    return min(pay, stop), pay < stop


def decide(arm, sources, rate, read):
    # read(index) is the sole channel by which the policy sees a new report.
    if arm == "none":
        return F(1, 2)
    if arm == "first":
        return F(int(read(0)))
    if arm == "majority":
        return F(int(sum(int(read(j)) for j in range(3)) >= 2))
    if arm not in ("source", "adaptive"):
        raise ValueError("Unknown policy")
    n = pos = 0
    ids = [sources.index(group) for group in dict.fromkeys(sources)]
    for j in ids:
        if arm == "adaptive" and not policy(rate, len(ids) - n, pos, n - pos)[1]:
            break
        pos += int(read(j))
        n += 1
    return posterior(rate, pos, n - pos)


def table(sources):
    bits = np.array(list(product((False, True), repeat=len(set(sources)))))[:, sources]
    trace = np.full((len(RATES), len(ARMS), len(bits), 3), -1, dtype=np.int8)
    prob = np.empty(trace.shape[:-1])
    for r, j, i in np.ndindex(prob.shape):
        seen = []

        def read(k, seen=seen, row=bits[i]):
            if k in seen:
                raise ValueError("Report purchased twice")
            seen.append(k)
            return bool(row[k])

        prob[r, j, i] = float(decide(ARMS[j], sources, RATES[r], read))
        trace[r, j, i, : len(seen)] = seen
    return bits, trace, prob


def report():
    a = io.load(data.DEST, PINS[6136])
    v = io.load(fork.DEST, PINS[6137])
    if not (v["keep"].sum(-1) == 2).all():
        raise ValueError("Expected two rival explanations")
    ids = np.nonzero(v["keep"])[1].reshape(-1, 2)
    x = a["query"]
    if not np.array_equal(np.lexsort(x.T[::-1]), np.arange(8)):
        raise ValueError("Lexicographic ordering")
    expected = fork.predictions(x)[ids]
    if not np.all(expected[:, 0] != expected[:, 1]):
        raise ValueError("No separating experiment")
    v = {"query": x, "ids": ids, "expected": expected}
    for i, src in enumerate(SOURCES):
        for k, value in zip(("bits", "trace", "prob"), table(src), strict=True):
            v[k + str(i)] = value
    return {
        "run": 6141,
        "registration": REG,
        "sources": [PINS[6136], PINS[6137]],
        "layouts": SOURCES,
        "arms": ARMS,
        "rates": list(map(float, RATES)),
        "fee": float(FEE),
        "layout": "Index 0..2 are inspections, 3..7 common held calls. Bits support the first surviving hypothesis, not necessarily field one. For each source layout, complete counterfactual history tables by assumed rate, arm, support pattern. Only purchased positions are accessible.",
    }, v


if __name__ == "__main__":
    io.save(DEST, *report())
