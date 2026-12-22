"""R8160. Replay transfers and independently count the joint correct answers."""

import numpy as np
import rtm_repair_memolinkuse_policy as p
from rtm_repair_memolinkexpand_verify import target
from rtm_repair_memolinkuse_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8160, "verify")


def groups(code, flag):
    old = np.isin(code, [0, 3, 5])
    return np.stack((old, ~old, ~old & flag, ~old & ~flag))


def report():
    h = io.load(p.DEST, PINS[8158])
    z = io.load(p.file(8159, "score"), PINS[8159])
    d = io.load(p.source.DEST, PINS[8143])
    c = io.load(p.previous.DEST, PINS[8155])
    w = io.load(p.previous.file(8156, "score"), PINS[8156])
    eq = np.testing.assert_array_equal
    eq(h["amount"], io.load(p.source.file(8146, "policy"), PINS[8146])["amount"])
    eq(c["novel"], h["novel"])
    eq(w["nextState"], h["nextState"])
    eq(c["current"], h["state"][..., 0])
    idx = np.arange(8192)
    eq(c["future"][idx, :, w["nextState"] - 1], h["state"][..., 1])
    truth = np.stack([target(w[k], w["code"]) for k in ("state", "nextState")], -1)
    eq(z["truth"], truth)
    g = groups(w["code"], c["novel"][:, 0])
    n = g.sum(1)
    eq(z["groupN"], n)
    eq(z["novelCounts"], [n[2], (g[0] & c["novel"][:, 0]).sum(), n[3]])
    pair = idx // 256
    hits = np.zeros((2, 2, 4, 2), np.int64)
    for t in range(2):
        a = h["amount"][..., 0]
        response = a[:, :, pair, h["state"][:, 0, t]]
        correct = (response == d["target"][pair, truth[:, t], None, :]).all(-1).sum(-1)
        hits[..., t] = correct @ g.T.astype(np.int64)
    eq(z["groupHits"], hits)
    eq(z["groupRate"], hits.sum(-1) / (4 * np.maximum(1, n)))
    return {
        "run": 8160,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8143, 8146, 8155, 8156, 8158, 8159)],
        "layout": "Direct array lookups and explicit truth tables. Check both time points, diagnostic subsets and decision criteria.",
    }, check(truth, d["target"], h, z)


if __name__ == "__main__":
    io.save(DEST, *report())
