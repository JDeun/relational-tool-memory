"""R7278. Enumerate all five action advantages independently of the score path."""

import numpy as np
import rtm_repair_recommit_score as s
from rtm_repair_reproduce import compare
from rtm_repair_reweigh_counts import reduce_votes

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7278, "verify")


def envelope(index, raw, state, mass):
    slots = index[:, :2] @ [2, 1]
    # Joint weight of every calibrated inspection event in 10,000ths.
    weights = np.zeros((17, 4, 2, 2, 2))
    for k, law in enumerate(mass[0]):
        off = 16 - 4 * k
        weights += (
            np.einsum(
                "k,w,v,bt->kwvbt",
                law,
                [7, 1, 1, 1],
                [1, 1],
                [[80 - off, off], [off, 20 - off]],
            )
            / 10000
        )
    paths = state[..., slots].reshape(-1, 128)
    freq = weights.reshape(-1)
    best = np.empty((2, 4, 128, 82))
    for code in range(4):
        actions = [
            0,
            1 + code,
            5 + code,
            10 if code in (1, 2) else 9,
            12 if code in (1, 3) else 11,
        ]
        for j in range(2):
            rows = []
            for act in actions:
                y = 0.5 + (0.5 - index[:, 2, None]) * raw[j, act]
                rows.append(y[:, :1] - y[:, 1:])
            best[j, code] = np.maximum.reduce(rows)
    out = np.zeros((2, 82))
    for t in range(128):
        local = np.bincount(paths[:, t], weights=freq, minlength=4)
        out += np.einsum("k,mkb->mb", local, best[:, :, t]) / 128
    return out, freq


def report():
    index, f, mass, plan, orig = s.inputs()
    stage = f["stages"].copy()
    state = f["state"]
    amended = (
        np.broadcast_to(np.arange(4)[None, :, None, None, None, None], state.shape)
        != state
    )
    stage[..., 5] = stage[..., 0]
    stage[..., 4] = np.where(amended, stage[..., 0], stage[..., 3])
    stage[..., 0][amended] = stage[..., 3][amended]
    np.testing.assert_array_equal(plan["changed"], amended)
    np.testing.assert_array_equal(plan["stages"], stage)
    np.testing.assert_array_equal(
        plan["options"],
        [[0, 1, 5, 9, 11], [0, 2, 6, 10, 12], [0, 3, 7, 10, 11], [0, 4, 8, 9, 12]],
    )
    groups, _ = reduce_votes(index, stage, f["raw"], mass)
    np.testing.assert_allclose(groups[:, :, 5], orig[:, :, 0], atol=1e-12, rtol=0)
    gaps = []
    for i in range(-1, 8):
        take = np.arange(8) != i
        g = groups[take].mean(0)
        ref = orig[take].mean(0)
        alternatives = [
            *g[:, 1:6].T,
            ref[:, 6:88].max(1),
            ref[:, 88:].max(1),
            g[:, 88:].max(1),
        ]
        gaps.append(g[:, 0, None] - np.stack(alternatives, 1))
    d = np.stack(gaps)
    ok = (d[0] >= 0.01 - 1e-12) & (d[1:] > 1e-12).all(0) & f["passed"][:, None]
    ok[:, 0] &= d[0, :, 0] >= 0.03 - 1e-12
    b, w = envelope(index, f["raw"], state, mass)
    rates = np.array(
        [
            np.sum(w[:, None] * v.reshape(-1, 16)) / 16
            for v in (amended, stage[..., 0] != stage[..., 5])
        ]
    )
    compare(
        io.load(s.DEST, PINS[7277]),
        {
            "group": groups,
            "delta": d,
            "accepted": ok,
            "both": np.array(ok.all()),
            "bounds": b,
            "upper": b.min(1),
            "rate": rates,
        },
    )
    return {
        "run": 7278,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7270, 7273, 7274, 7276, 7277)],
        "layout": "Weighted finite support, full branch replay, signed differences, each operation omitted separately.",
    }, {"both": np.array(ok.all()), "upper": b.min(1), "rate": rates}


if __name__ == "__main__":
    io.save(DEST, *report())
