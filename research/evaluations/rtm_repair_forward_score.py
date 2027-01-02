"""R7373. Integrate paired observations and balanced prior worlds."""

import numpy as np
import rtm_repair_forward_policy as p
from rtm_repair_ruletrust_policy import ENV

io, PINS, src = p.io, p.PINS, p.src
LOCK = "6619fac83f0215e944ac343f3ea31a82d9e233cb8f8f067c87379b78bc97052c"
COMMIT = "484d7fca3f0380f219d20760fd8b89af9c3121a4"
DEST = src.file(7373, "score")
EPS = 1e-12


def law(env):
    quality, error = env.T
    past = np.repeat(((1 - quality) / 3)[:, None], 4, axis=1)
    past[:, 0] = quality
    inspected = np.stack((1 - error, error), 1)
    forward = past[:, :, None] * inspected[:, None, :]
    return np.stack((forward, forward[:, [1, 0, 3, 2], ::-1]), 1) / 2


def summary(g, passed):
    a = g.mean(1)
    mean = a.mean(1, keepdims=True)
    reduced = np.concatenate((mean, (8 * mean - a) / 7), 1)
    ref = np.concatenate(
        (reduced[..., [3, 4, 0, 1, 2]], reduced[..., 6:].max(-1, keepdims=True)), -1
    )
    gaps = reduced[..., 5:6] - ref
    threshold = np.array([0.01, 0.01, 0.03, 0.01, 0.01, 0.01])
    valid = (
        passed[:, None] & (gaps[:, 0] >= threshold - EPS) & (gaps[:, 1:].min(1) > EPS)
    )
    return {"gaps": gaps, "trust": valid[:, :2], "internal": valid[:, 2:]}


def integrate(index, truth, f):
    raw = f["raw"]
    if raw.shape != (2, 4, 2, 128, 252) or not np.array_equal(truth[0], -truth[1]):
        raise ValueError("Not paired")
    collect = np.eye(8)[index[:, 0]]
    if (collect.sum(0) != 16).any():
        raise ValueError("Unbalanced operations")
    split = law(np.vstack((ENV, np.column_stack((ENV[::3, 0], np.zeros(4))))))
    np.testing.assert_allclose(split.sum((1, 2, 3)), 1, atol=EPS, rtol=0)
    by_state = np.einsum(
        "mhrtj,wt,tg->mwhrgj", raw.astype(float), truth, collect / 16, optimize=True
    )
    groups = 0.5 + 0.5 * np.einsum("ewhr,mwhrgj->megj", split, by_state, optimize=True)
    return {
        "groups": groups[:, :12],
        "clean": groups[:, 12:],
        **summary(groups[:, :12], f["passed"]),
    }


def inputs():
    if LOCK != PINS[7372]:
        raise ValueError("Changed predictions")
    d = io.load(src.DEST, PINS[7369])
    return d["index"], d["truth"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7373,
        "registration": p.REG,
        "sources": [PINS[7369], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups [model, environment, operation, method]. Clean e=0 by four archive qualities. Gaps active less uninspected, random, off, relation, fusion, best of 246 direct controls. Re-select per omitted operation. Trust is the first two gates, internal the remaining four.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
