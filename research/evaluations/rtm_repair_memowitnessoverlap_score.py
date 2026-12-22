"""R8021. Score the same frozen recheck policies for each tool before exclusion."""

import numpy as np
import rtm_repair_memowitnessoverlap_policy as p
from rtm_repair_memowitnessbudget_score import RATES, events, probabilities

io, PINS = p.io, p.PINS
LOCK = "1fd11933280e8b92c812e55e55c791e5d0febad299077eeea702bf6075d8c0f6"
COMMIT = "7470eb529f993c7bdf5a285a77b1e629ecbcbe48"
DEST = p.file(8021, "score")


def by_tool(x, a):
    action = x["action"][..., 0]
    tickets = a["tickets"]
    prior, update, calls = probabilities(tickets, action)
    before, after = np.moveaxis(x["endpoints"].astype(float), -2, 0)

    def avg(v):
        return v.mean(3)

    np.testing.assert_array_equal(before[..., 0, :], before[..., 1, :])
    start = events(0)
    start = (start[..., 0] - start[..., 1]).sum(-1)
    total = np.einsum(
        "pa,aqhb,mpfhbr->mfqr", prior, start, avg(before[..., 0, :]), optimize=True
    )
    g = np.repeat(total[..., None], 6, -1)
    for s in range(2):
        mass = events(s)[..., 1, :]
        signed = mass[..., 0] - mass[..., 1]
        delta = after[..., s, :] - before[..., s, :]
        for c in range(3):
            mask = (x["witness"][..., s] == c - 1)[..., None]
            g += np.einsum(
                "paqv,aqhb,mpfhbr->mfqrv",
                update[:, :, :, s, c],
                signed,
                avg(delta * mask),
                optimize=True,
            )
    groups = 0.5 + g / (2 * len(RATES))

    return groups.mean(2), calls


def aggregate(tools, keep):
    weights = keep / keep.sum(1, keepdims=True)
    summary = np.einsum("kt,mtrv->mkrv", weights, tools)
    selected = summary[:, :, 0, 0]
    diff = np.stack(
        [
            selected - summary[:, :, 0, 2],
            selected - summary[:, :, 0, 1],
            selected - summary[:, :, 1:7, 0].max(2),
        ],
        -1,
    )
    return {
        "tools": tools,
        "summary": summary,
        "diff": diff,
        "meets": diff + 1e-12 >= np.array([-0.002, 0.005, 0.02]),
    }


def report():
    if PINS[8020] != LOCK:
        raise ValueError("Formula exclusions changed")
    x = io.load(p.budget.cal.DEST, PINS[8008])
    a = io.load(p.budget.DEST, PINS[8014])
    m = io.load(p.DEST, LOCK)
    old = io.load(p.budget.file(8015, "score"), PINS[8015])
    tools, calls = by_tool(x, a)
    z = aggregate(tools, m["keep"])
    np.testing.assert_allclose(z["summary"][:, 0], old["summary"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(calls, old["calls"], rtol=0, atol=1e-12)
    return {
        "run": 8021,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8008, 8014, 8015, 8020)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Model, tool or subset, reader, allocation. Differences versus always target, random on the same calls, strongest of six other readers with identical allocation. Point thresholds only.",
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
