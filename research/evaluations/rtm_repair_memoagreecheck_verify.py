"""R8208. Validate selected record identity and exact action-level differences."""

import numpy as np
import rtm_repair_memoagreecheck_data as p
import rtm_repair_memoagreecheck_en as en
import rtm_repair_memoagreecheck_ko as ko
from rtm_repair_memoagreecheck_check import check
from rtm_repair_memodispute_verify import audit, panel, select
from rtm_repair_memofollow_verify import signed

io, PINS = p.io, p.PINS
DEST = p.file(8208, "verify")


def identity(d, x, h, j):
    audit(d, x, h, j)
    emb = x["emb"].astype(float)
    for i in range(2):
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = np.divide(emb, norm, out=np.zeros_like(emb), where=norm > 1e-12)
        if i == 0:
            emb -= emb[:128].mean(0)
    sim = emb[128:] @ emb[:128].T
    b = signed(d["bits"])
    c = ((2 * d["train"].astype(float) - 1)[..., None] * b[:128]).mean(1)
    eq = np.testing.assert_array_equal
    for i in range(128):
        request = b[i + 128, h["states"][j, i] == h["choice"][j, i]][0]
        for bit in (0, 1):
            eligible = np.flatnonzero((c @ request > 0) == bit)
            nearest = eligible[sim[i, eligible] >= sim[i, eligible].max() - 1e-12][0]
            eq(nearest, x["index"][i, bit])
            eq(c[nearest], x["chosen"][i, bit])
            eq(b[128 + i] @ c[nearest], h["margins"][j, i, bit, :, 10])


def report():
    d = io.load(p.DEST, PINS[8203])
    h = io.load(p.file(8206, "policy"), PINS[8206])
    z = io.load(p.file(8207, "score"), PINS[8207])
    for j, name in enumerate(p.MODELS):
        identity(d, io.load(p.file(8204 + j, name), PINS[8204 + j]), h, j)
    group, kind, t = panel(d, en, ko)
    keep, reply, actions = select(h, t)
    for k, v in {
        "group": group,
        "kind": kind,
        "target": t,
        "keep": keep,
        "reply": reply,
    }.items():
        np.testing.assert_equal(v, z[k])
    return {
        "run": 8208,
        "registration": p.REG,
        "sources": [PINS[n] for n in range(8203, 8208)],
        "layout": "Recomputed the winning training record per response and checked actions independently of the slot outputs.",
    }, check(actions, t, keep, group, h["restored"], h["general"], z)


if __name__ == "__main__":
    io.save(DEST, *report())
