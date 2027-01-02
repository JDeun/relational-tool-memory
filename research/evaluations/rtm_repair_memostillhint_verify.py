"""R8376. Recompute the selected row, token gaps and fixed-budget effects."""

import numpy as np
import rtm_repair_memostillhint_policy as p
from rtm_repair_memostillhint_check import check

io, PINS, eq = p.io, p.PINS, p.h.eq
DEST = p.file(8376, "verify")


def verify(gate, a, truth, prior, stats, x, j):
    gap = np.empty((256, 2, 6))
    rules = p.table()
    for i, b in np.ndindex(256, 2):
        left, right = np.flatnonzero(gate["one"][i, b])
        row = next(
            r
            for r, state in enumerate(gate["states"][i])
            if rules[left, state] != rules[right, state]
        )
        eq(row, a["row"][j, i, b])
        eq(truth["keep"][i, row], True)
        for k, name in enumerate((f"soft{b}", "testBase", f"best{b}")):
            lo, hi = map(float, x[name][i, row])
            gap[i, b, k] = abs(hi - lo)
        scores = gate["scores"][j, i]
        gap[i, b, 3:] = np.abs(scores[:, left] - scores[:, right])
    eq(gap, a["gap"][j])
    i = np.arange(256)
    realized = gap[i, truth["reply"]]
    chosen = np.zeros((256, 6), bool)
    for col in range(6):
        chosen[np.lexsort((i, realized[:, col]))[:64], col] = True
    eq(chosen, stats["selected"][j])
    result = check(
        realized,
        prior["one"][j],
        prior["two"][j],
        truth["group"],
        {k: v[j] for k, v in stats.items()},
    )
    return {"selected": chosen, **result}


def report():
    gate = io.load(p.h.DEST, PINS[8353])
    a = io.load(p.DEST, PINS[8374])
    truth = io.load(p.h.p.file(8354, "score"), PINS[8354])
    prior = io.load(p.b.file(8360, "score"), PINS[8360])
    stats = io.load(p.file(8375, "score"), PINS[8375])
    return {
        "run": 8376,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (8240, 8241, 8351, 8352, 8353, 8354, 8360, 8374, 8375)
        ],
        "layout": "Use both possible first replies and independently locate each discriminating state. Recheck the selected cohorts and both direct comparisons.",
    }, p.h.stack(
        [verify(gate, a, truth, prior, stats, p.h.raw(j)[0], j) for j in range(2)]
    )


if __name__ == "__main__":
    io.save(DEST, *report())
