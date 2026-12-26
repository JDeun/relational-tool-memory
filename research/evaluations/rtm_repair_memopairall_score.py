"""R8282. Aggregate over damage first, retaining paired expression families."""

import numpy as np
import rtm_repair_memopairall_policy as p
from rtm_repair_memopair_observe import draws, historical, interval, present

io, PINS = p.io, p.PINS
LOCK = "6cf3f016057a7b4088764e233b56daeabbb71e3bbfcbe62a54d127c0606046dc"
COMMIT = "a6c2dae95a3fa2fec73c6a412b07372ef112b096"
DEST = p.file(8282, "score")


def advantages(x):
    now, hist, simple, value = x[..., 0, 0], x[..., 1, 0], x[..., 2, 0], x[..., 3, 0]
    return np.stack(
        [
            value - now,
            value - hist,
            value - simple,
            now - x[..., 0, 1],
            now - x[..., 0, 2],
        ],
        -1,
    ) / (128 * 28)


def results(h, reply, observed, keep, base):
    if h["actions"].shape != (2, 28, 128, 2, 8, 2, 11) or not (keep.sum(-1) == 7).all():
        raise ValueError("Malformed experiment")
    m, i, j = np.ogrid[:2, :28, :128]
    cur = h["actions"][m, i, j, reply, :, 0]
    past = h["actions"][m, i, j, observed, :, 1]

    def wins(a):
        return ((a == base["target"][None, None, :, :, None]) | ~keep[..., None]).all(
            -2
        )

    c, b = wins(cur), wins(past)

    def judge(flag):
        return np.where(h[flag][..., None], b, c)

    a = np.stack((c, b, judge("audit"), judge("pastBetter")), axis=-2)
    total = a.sum((1, 2))
    delta = advantages(total)
    x = draws(base["group"], 828104) @ a.sum(1).reshape(2, 128, -1)
    ci = interval(advantages(x.reshape(2, 4096, 4, 11)))
    good = (delta >= 0.01) & (ci[..., 0] > 0)
    return {
        "counts": total,
        "delta": delta,
        "interval": ci,
        "improved": good[:, :3].all(-1),
        "discount": good[:, 3:].all(-1),
        "byMask": a.sum(2),
        "byWording": a.sum(1),
    }


def report():
    if PINS.get(8281) != LOCK:
        raise ValueError("Missing freeze")
    h = io.load(p.DEST, LOCK)
    base = io.load(p.p.file(8276, "score"), PINS[8276])
    s = io.load(p.p.old.old.DEST, PINS[8167])
    d = io.load(p.p.DEST, PINS[8272])
    ref = io.load(p.p.file(8275, "policy"), PINS[8275])
    reply, keep = present(s, d, h["choice"])
    observed = historical(s, ref["index"][:, None, :], h["pastChoice"])
    z = results(h, reply, observed, keep, base)
    z.update(reply=reply, observed=observed)
    return {
        "run": 8282,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8167, 8254, 8272, 8275, 8276, 8281)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Current, historical, margin route, expected success route. Counts over 128 wordings times 28 masks, paired by bilingual family.",
    }, z


if __name__ == "__main__":
    io.save(DEST, *report())
