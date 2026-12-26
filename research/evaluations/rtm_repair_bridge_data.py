"""R6148. Verified experience, disjoint addresses and no test targets."""

from itertools import product

import numpy as np
import rtm_repair_bridge_tools as held
import rtm_repair_select_data as old

REG = "0aa5fea3834b2df1719eb20b5d0928cb578c1be5"
io = old.io
PINS = old.PINS
file = old.file
DEST = file(6148, "bridge-data")
EDGES = np.array([[0, 1], [1, 1], [1, 0], [0, 2], [2, 2], [2, 0]])
N = 1536


def call(k, left, fix):
    if k >= 3:
        return held.run(k - 3, bool(left), fix)[1]
    return old.base.observe(
        old.identical.pairs()[k],
        int(not left),
        1,
        None if fix is None else int(not fix),
    )


def questions():
    prompts = []
    names = [[a[0] for a in p] for p in old.identical.pairs()] + [
        x.split(" / ") for x in held.NAMES
    ]
    for k, p in enumerate(names):
        msg = call(k, False, None)
        if not msg or msg != call(k, True, None):
            raise ValueError("Unbalanced diagnostic")
        prompts.append(old.base.question(msg, p))
    return np.array(prompts)


def histories(rng, n):
    latent = rng.choice([-1, 1], (n, 2, 3))
    hist = latent[:, 0, EDGES[:, 0]] * latent[:, 1, EDGES[:, 1]]
    now = latent[:, 0, 0] * latent[:, 1, 0]
    noise = np.where(rng.random((n, 7)) < 0.05, -1, 1)
    return hist * noise[:, :6], now * noise[:, 6]


def addresses(rng, h):
    s, c, q, idx = [], [], [], []
    for i in range(len(h)):
        a, b = (i * 10 + rng.permutation(3) for _ in range(2))
        order = rng.permutation(6)
        s.append(a[EDGES[order, 0]])
        c.append(b[EDGES[order, 1]])
        q.append([a[0], b[0]])
        idx.append(order)
    return np.array(s), np.array(c), np.array(q), np.array(idx)


def report():
    io.load(old.DEST, PINS[6110])
    rng = np.random.default_rng(614801)
    h, r = histories(rng, N)
    test = np.array(list(product(range(3), (-1, 1), *([(-1, 1)] * 6))))
    rng.shuffle(test)
    canonical = np.concatenate([h, test[:, 2:]])
    k = np.concatenate([rng.integers(3, size=N), test[:, 0] + 3])
    truth = rng.choice([-1, 1], N)
    verified = np.array(
        [
            1 if not call(j, left == 1, True) else -1
            for j, left in zip(k[:N], truth, strict=True)
        ]
    )
    np.testing.assert_array_equal(verified, truth)
    raw = np.concatenate([verified * r, test[:, 1]])
    s, c, q, idx = addresses(rng, canonical)
    expected = rng.choice([-1, 1], canonical.shape)
    receipt = np.array(
        [
            [call(j, left == 1, True) for left in row]
            for j, row in zip(k, expected, strict=True)
        ]
    )
    actual = np.where(receipt == "", 1, -1)
    np.testing.assert_array_equal(actual, expected)
    report = actual * np.take_along_axis(canonical, idx, axis=1)
    return {
        "run": 6148,
        "source": PINS[6110],
        "registration": REG,
        "seed": 614801,
        "layout": "1536 development followed by 384 held visible cases. Pair indexes 0..2 development, 3..5 held. First-field success +1. Receipt verifies six historical reports. Order is audit-only. No held labels, masses or additional reports.",
    }, {
        "source": s,
        "context": c,
        "query": q,
        "order": idx,
        "pair": k,
        "raw": raw,
        "receipt": receipt,
        "report": report,
        "train": verified,
        "prompts": questions(),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
