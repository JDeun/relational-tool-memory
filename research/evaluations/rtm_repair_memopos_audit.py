"""Post-hoc R7492 breakdown. Show where intervening helped or harmed the answer."""

import numpy as np
import rtm_repair_memopos_data as s


def split(v):
    if v.shape != (2, 32, 2, 2, 2, 2, 2, 16) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Invalid votes")
    counted = np.zeros((2, 2, 16), np.int64)
    for alias, asked, slip, world in np.ndindex(2, 2, 2, 2):
        receipt = int(alias != asked)
        target = slip if receipt else world
        signed = v[:, :, :, alias, asked, slip, world]
        counted[:, receipt] += (1 + (1 - 2 * target) * signed).sum((1, 2))
    return counted / 2


def report():
    d = s.io.load(s.DEST, s.PINS[7488])
    z = s.io.load(s.file(7491, "policy"), s.PINS[7491])
    a = s.io.load(s.file(7492, "score"), s.PINS[7492])
    counts = split(z["votes"])
    np.testing.assert_array_equal(counts.sum(1), 1024 * a["accuracy"])
    print("Model, function or receipt, delta, off, position cosine, full")
    for j, m in enumerate(s.MODELS):
        for k, name in enumerate(("function", "receipt")):
            print(m, name, *counts[j, k, [0, 1, 4, 7]])
    for i, pair in enumerate(d["operators"]):
        by = a["byTask"][:, i] / 32
        if a["collisions"][1, i] or (by[:, 0] != by[:, 2]).any():
            print(i, *pair, "old and new per model", by[:, [2, 0]].tolist())
        if a["collisions"][1, i]:
            print("indistinguishable", d["runs"][i, 2])


if __name__ == "__main__":
    report()
