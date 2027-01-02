"""R7320. Rebuild the scores per starting point and check every decision boundary."""

import numpy as np
import rtm_repair_breakpoint_score as s
from rtm_repair_breakpoint_counts import reduce_votes
from rtm_repair_fiveway_verify import check
from rtm_repair_reproduce import compare

io, p, PINS = s.io, s.p, s.PINS
DEST = p.file(7320, "verify")


def independent(a):
    scores = np.zeros((2, 7, 2, 2, 6))
    chosen = np.zeros((2, 7, 2, 2), int)
    for row, q in enumerate((0.7, 0.95)):
        full = q * a[:, 0] + (1 - q) * a[:, 1:].mean(1)
        scores[row, ..., :5] = full[..., [0, 1, 2, 33, 3]]
        for i, u, m in np.ndindex(7, 2, 2):
            est = full[np.arange(7) != i, u, m, 4:].mean(0)
            j = np.flatnonzero(est.max() - est <= 1e-12)[0]
            chosen[row, i, u, m] = j
            scores[row, i, u, m, 5] = full[i, u, m, 4 + j]
    gaps = np.stack([scores[..., 2] - scores[..., v] for v in (0, 1, 3, 4, 5)], -1)
    robust = gaps.mean(1) >= 0.01 - 1e-12
    robust[..., 0] &= gaps[..., 0].mean(1) >= 0.03 - 1e-12
    bad = np.empty((8, 4, 2))
    good = np.empty_like(bad)
    for k in range(-1, 7):
        keep = np.arange(7) != k
        robust &= gaps[:, keep].mean(1) > 1e-12
        joint = a[keep, :, :, :, 2].mean(0)
        g = joint[:, 1] - joint[:, 0]
        good[k + 1] = g[0]
        bad[k + 1, 1:] = g[1:]
        bad[k + 1, 0] = g[1:].mean(0)
    root = np.full_like(bad, -1.0)
    for i in np.ndindex(bad.shape):
        l, r = bad[i], good[i]
        if min(l, r) < -1e-12 and max(l, r) > 1e-12:
            lo, hi = 0.0, 1.0
            for _ in range(54):
                z = (lo + hi) / 2
                if ((1 - z) * l + z * r > 0) == (l > 0):
                    lo = z
                else:
                    hi = z
            root[i] = (lo + hi) / 2
    return {
        "scores": scores,
        "chosen": chosen,
        "robust": robust,
        "atZero": bad,
        "atOne": good,
        "root": root,
    }


def report():
    idx, f, mass = s.inputs()
    for i, ((n, src), data) in enumerate(zip(p.PANELS, p.load_data(), strict=True)):
        for j in range(2):
            check(data, p.prior.get_raw(n, src, j), f["raw"][i, j])
    out = reduce_votes(idx, f, mass)
    out.update(independent(out["accuracy"]))
    compare(io.load(s.DEST, PINS[7319]), out)
    # At the original 70% reliability, the first five panels should recover R7295.
    ref = io.load(p.prior.file(7295, "score"), PINS[7295])
    old = ref["group"][1:].mean(2).transpose(1, 0, 2, 3)[..., :5]
    np.testing.assert_allclose(out["scores"][0, :5, :, :, :5], old, rtol=0, atol=1e-12)
    return {
        "run": 7320,
        "registration": p.REG,
        "sources": [
            PINS[n]
            for n in sorted({*p.SOURCES, *p.prior.SOURCES, 7160, 7295, 7318, 7319})
        ],
        "layout": "Per-stage vote check, independently weighted branches and midpoint search. R7295 replay excludes gain selection because its training set has grown.",
    }, {"root": out["root"], "robust": out["robust"], "cost": out["cost"]}


if __name__ == "__main__":
    io.save(DEST, *report())
