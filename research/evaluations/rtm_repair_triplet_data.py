"""R6170. Independent development operations and two unseen candidate set sizes."""

from itertools import product

import numpy as np
import rtm_repair_bridge_data as old
import rtm_repair_triplet_tools as held

REG = "e5b838a1d804370b058ac624370b8322254beef6"
file = old.file
io = old.io
PINS = old.PINS
N = 8192
DEST = file(6170, "triplet-data")
SEED = 617001


def make(rng, paths, training, offset):
    width = 3 * paths
    if training:
        if paths != 2:
            raise ValueError("No training labels at nine edges")
        sign, reliable = old.histories(rng, N)
        pair = rng.integers(3, size=N)
        truth = rng.choice([-1, 1], N)
        actual = np.array(
            [
                1 if old.call(j, y == 1, True) == "" else -1
                for j, y in zip(pair, truth, strict=True)
            ]
        )
        np.testing.assert_array_equal(actual, truth)
        raw = actual * reliable
    else:
        rows = np.array(list(product(range(3), (-1, 1), *([(-1, 1)] * width))))
        rng.shuffle(rows)
        pair, raw, sign = rows[:, 0] + 3, rows[:, 1], rows[:, 2:]
    n = len(pair)
    order = rng.random((n, width)).argsort(1)

    def addresses():
        return (np.arange(n)[:, None] + offset) * 16 + rng.random(
            (n, paths + 1)
        ).argsort(1)

    a, b = addresses(), addresses()
    query = np.column_stack([a[:, 0], b[:, 0]])
    edges = np.array(
        [(s, c) for j in range(1, paths + 1) for s, c in ((0, j), (j, j), (j, 0))]
    )
    src, ctx = (
        np.take_along_axis(x[:, edges[:, j]], order, axis=1)
        for j, x in enumerate((a, b))
    )
    past = rng.choice([False, True], (n, width))
    if training:
        operations = old.old.identical.pairs()

        def check(k, v):
            return old.old.base.observe(operations[k], int(not v), 1, 0)
    else:

        def check(k, v):
            return held.run(int(k - 3), bool(v), True)[1]

    receipt = np.array(
        [[check(k, v) for v in row] for k, row in zip(pair, past, strict=True)]
    )
    np.testing.assert_array_equal(receipt == "", past)
    report = np.where(past, 1, -1) * np.take_along_axis(sign, order, axis=1)
    out = {
        "source": src,
        "context": ctx,
        "query": query,
        "report": report,
        "receipt": receipt,
        "raw": raw,
        "pair": pair,
        "order": order,
    }
    if training:
        out["target"] = actual
    return out


def report():
    io.load(old.DEST, PINS[6148])
    rng = np.random.default_rng(SEED)
    prompts = list(old.questions()[:3])
    for j, names in enumerate(held.NAMES):
        msg = held.run(j, False, None)[1]
        if not msg or msg != held.run(j, True, None)[1]:
            raise ValueError("Side visible")
        prompts.append(old.old.base.question(msg, names.split(" / ")))
    out = {"prompts": np.array(prompts)}
    for prefix, paths, offset in (
        ("train", 2, 0),
        ("two", 2, 10000),
        ("three", 3, 20000),
    ):
        a = make(rng, paths, prefix == "train", offset)
        out.update({prefix + "_" + k: v for k, v in a.items()})
    return {
        "run": 6170,
        "source": PINS[6148],
        "registration": REG,
        "seed": SEED,
        "layout": "Prefix train, two or three. Shuffled encounters with random source and context IDs, verified historical first-field fixes, current report direction. Only training has first-field labels. Order is reserved for auditing.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
