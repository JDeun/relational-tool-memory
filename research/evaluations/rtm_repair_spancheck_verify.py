"""R7299. Independent least-squares fits, vote targets, and blocked reduction."""

import numpy as np
import rtm_repair_spancheck_score as s
from rtm_repair_reproduce import compare
from rtm_repair_spancheck_audit import rebuild

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7299, "verify")


def reduce_errors(key, f):
    side = key[:, :, None, None] ^ np.arange(2)[:, None]
    part = f["part"]
    y = np.where(abs(part) <= 1e-12, 0.5, (part < 0) == side)
    errors = np.mean((y[..., None] - f["u"]) ** 2, axis=3)
    same = f["equal"][0]

    def mean(use):
        mask = same & use[:, None, None]
        masks = (
            np.ones_like(same) & use[:, None, None],
            mask,
            ~same & use[:, None, None],
        )
        count = np.array([m.sum() for m in masks])
        avg = np.stack(
            [errors[:, m].mean(1) if m.any() else np.zeros((2, 9)) for m in masks], 1
        )
        return count, avg

    counts, mse = zip(*(mean(np.arange(5) == i) for i in range(5)), strict=True)
    pooled = np.stack([mean(np.arange(5) != i)[1] for i in range(-1, 5)])
    gap = pooled[:, :, 1, 2] - pooled[:, :, 1, 7]
    valid = (gap[0] >= 0.005 - 1e-12) & np.all(gap[1:] > 1e-12, 0)
    return {
        "count": np.stack(counts),
        "mse": np.stack(mse, 1),
        "pooled": pooled,
        "gap": gap,
        "passed": valid,
    }


def report():
    key, f = s.inputs()
    differences = []
    for j in (0, 1):
        out = rebuild(p.panels(j))
        ref = {name: values[j] for name, values in f.items()}
        compare(ref, out)
        differences.append(
            [np.max(abs(ref[k] - out[k])) for k in ("u", "part", "beta")]
        )
    z = reduce_errors(key, f)
    compare(io.load(s.DEST, PINS[7298]), z)
    return {
        "run": 7299,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7297, 7298)],
        "layout": "Independent fitted values, projection and coefficients max absolute differences.",
    }, {"errors": np.array(differences), "passed": z["passed"]}


if __name__ == "__main__":
    io.save(DEST, *report())
