"""R7363. Infer common probe faults, exchanging two inspections for two reference pairs."""

import numpy as np
import rtm_repair_ruletiming_policy as timing

io, PINS, trust = timing.io, timing.PINS, timing.trust.p
REG = "64aa0a5777b0cf026350b0e5fe5311f748194aa1"
SOURCES = (7339, 7348, 7351, 7354)
REMOVED = (0, 11)
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-rulebatch-{label}.json"


DEST = file(7363, "policy")


def reference(x):
    # The reference responses are independently known for two fixed inputs.
    rows = np.array([list(map(int, row.split())) for row in x.split("|")])
    return tuple(" ".join(f"{v:03d}" for v in row) for row in (rows[0], rows.sum(1)))


def controls():
    inputs = np.array(["11 23 32|67 55 48|90 82 74", "96 58 14|49 85 60|25 71 39"])
    known = np.array([["011 023 032", "066 170 246"], ["096 058 014", "168 194 135"]])
    observed = np.array([reference(x) for x in inputs])
    np.testing.assert_array_equal(known, observed)
    pairs = np.array(
        [
            [observed[j, :: (-1 if bit else 1)] for j, bit in enumerate(bits)]
            for bits in np.ndindex(2, 2)
        ]
    )
    k = (pairs != known[None]).any(2).sum(1)
    return {"inputs": inputs, "known": known, "reference": pairs, "flips": k}


def evidence(n, k):
    # k=-1 means that the full budget was used for inspections.
    a, e = trust.ENV.T
    p = np.tile(a, 3)
    w = (1 - p) / 3
    r = np.concatenate([e, np.zeros_like(e), np.ones_like(e)])
    prior = np.concatenate([np.ones_like(e), 1 - e, e])
    if k != -1:
        prior *= r**k * (1 - r) ** (2 - k)
    ok = p * (1 - r) + w * r
    both = w * (1 - r) + p * r
    split = 2 * w
    counts = np.column_stack([n - trust.BINS.sum(1), trust.BINS])
    counts[counts[:, 0] < 0] = [n, 0, 0]
    likelihood = np.prod(np.array([ok, both, split]) ** counts[:, :, None], 1)
    mass = likelihood * prior
    post = mass / mass.sum(1, keepdims=True)
    advantage = np.stack((p * (1 - r) - w * r, w * (1 - r) - p * r, w * (1 - 2 * r)), 1)
    return post @ advantage


def actions(old):
    code = old["category"]
    before = np.arange(4)[:, None, None]
    table = np.broadcast_to(before, (4, 16, 4, 2, 136)).copy().astype(np.int8)
    for k in range(-1, 3):
        available = code[:, 0, 0] != 3
        if k >= 0:
            available[list(REMOVED)] = False
        if not available.any():
            continue
        gap = evidence(available.sum() - 1, k).T
        for s in np.flatnonzero(available):
            current = gap[code[s]]
            target = old["aligned"][s, ..., None]
            table[k + 1, s] = np.where(
                current > EPS, target, np.where(current < -EPS, target ^ 1, before)
            )
    return table


def report():
    refs = controls()
    states = np.stack([actions(f) for f in timing.inputs()])
    return {
        "run": 7363,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Panel, no control or 0/1/2 reversed control returns, slot, initial state, probe swap, remaining counts. Control responses in order 00,01,10,11. Slots 0 and 11 give up inspections only with controls.",
    }, {**refs, "state": states}


if __name__ == "__main__":
    io.save(DEST, *report())
