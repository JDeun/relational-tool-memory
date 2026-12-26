"""R6223. New ambiguous native calls; independent addresses and histories."""

from itertools import product

import numpy as np
import rtm_repair_fresh_tools as held
import rtm_repair_triplet_data as old

REG = "2d2994c2f8235b30d8fddca1aa04db3c974cd70a"
file = old.file
io = old.io
PINS = old.PINS
DEST = file(6223, "fresh-data")
SEED = 622301
COHORTS = ("two", "three")


def make(rng, paths):
    width = paths * 3
    rows = np.array(list(product(range(3), (-1, 1), *([(-1, 1)] * width))))
    rng.shuffle(rows)
    pair, raw, sign = rows[:, 0], rows[:, 1], rows[:, 2:]
    n = len(pair)
    order = rng.random((n, width)).argsort(1)

    def address():
        return (np.arange(n)[:, None] + 100000 * paths) * 16 + rng.random(
            (n, paths + 1)
        ).argsort(1)

    a, b = address(), address()
    links = np.array(
        [(s, c) for j in range(1, paths + 1) for s, c in ((0, j), (j, j), (j, 0))]
    )
    src, ctx = (
        np.take_along_axis(v[:, links[:, axis]], order, axis=1)
        for axis, v in enumerate((a, b))
    )
    past = rng.choice([False, True], (n, width))
    receipt = np.array(
        [
            [held.run(int(k), bool(value), True)[1] for value in row]
            for k, row in zip(pair, past, strict=True)
        ]
    )
    np.testing.assert_array_equal(receipt == "", past)
    report = np.where(past, 1, -1) * np.take_along_axis(sign, order, axis=1)
    return {
        "source": src,
        "context": ctx,
        "query": np.column_stack([a[:, 0], b[:, 0]]),
        "report": report,
        "receipt": receipt,
        "pair": pair + 3,
        "order": order,
        "raw": raw,
    }


def designs():
    world = []
    inspect = []
    params = []
    for group, first, offset in product((-1, 0, 1, 2), range(2), range(4)):
        d = np.full((64, 3), first, np.int8)
        if group >= 0:
            d[16:48, group] = 1 - first
        world.append(d)
        inspect.append(np.arange(64)[:, None] % 4 == (offset + np.arange(3)) % 4)
        params.append((group, first, offset))
    return {
        "world": np.stack(world),
        "inspect": np.stack(inspect),
        "params": np.array(params),
    }


def report():
    rng = np.random.default_rng(SEED)
    prompts = list(old.old.questions()[:3])
    for j, name in enumerate(held.NAMES):
        msg = held.run(j, True, None)[1]
        if not msg or msg != held.run(j, False, None)[1]:
            raise ValueError("Fault visible")
        prompts.append(old.old.old.base.question(msg, name.split(" / ")))
    x = {"prompts": np.stack(prompts)}
    for paths, pre in enumerate(COHORTS, 2):
        x.update({pre + "_" + k: v for k, v in make(rng, paths).items()})
    # Scoring schedules are built by designs() in the evaluator only.
    return {
        "run": 6223,
        "seed": SEED,
        "registration": REG,
        "operations": held.NAMES,
        "layout": "Fresh visible cases. The model receives the first three old prompts for indexing, then three new pairs. Order is reserved for computing the law, which is never passed to any reader.",
    }, x


if __name__ == "__main__":
    io.save(DEST, *report())
