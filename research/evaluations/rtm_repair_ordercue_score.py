"""R7337. Measure parity cues and fit direct gains without conditioning on the environment."""

import numpy as np
import rtm_repair_monitorfit_score as base
import rtm_repair_ordercue_policy as p
import rtm_repair_twinprobe_score as pairs

io, PINS = p.io, p.PINS
DEST = p.file(7337, "score")
SOURCES = (*p.SOURCES, 7318, 7331, 7334, 7336)
LOCK = "86e9213a03636898af992e2c5ade51d5c63903a954a5eb4527899840dc161f78"
COMMIT = "ba8d2109eea545db799859ab4b81ffca94e1b7fd"


def blind(a):
    # Fit on 12 environments and seven other panels. Use a single pair per model.
    g = a[:, :, 0, :, 4:]
    avg = g[:12].mean(0)
    train = (avg.sum(0) - avg) / 7
    j = (train >= train.max(-1, keepdims=True) - 1e-12).argmax(-1)
    selected = np.take_along_axis(g, j[None, ..., None], -1)[..., 0]
    gap = a[:, :, 0, :, 2] - selected
    main = gap[:12].mean(0)
    ok = (main.mean(0) >= 0.01 - 1e-12) & (((main.sum(0) - main) / 7).min(0) > 1e-12)
    return j, gap, ok


def inputs():
    if PINS[7336] != LOCK:
        raise ValueError("Changed choices")
    return io.load(p.DEST, LOCK), [
        io.load(x.DEST, PINS[n])["accuracy"] for x, n in ((base, 7331), (pairs, 7334))
    ]


def report():
    f, results = inputs()
    env = np.column_stack([p.peer.LEVELS, np.full(4, 0.2)])
    w = base.weights(env).sum(1)
    out = base.votes(*base.panels(), f["state"], w)
    truth = (p.H.prod(1) == 1)[None, None, :, None]
    # A neutral .5 receives half credit.
    q = f["q"]
    parity = np.where(abs(q - 0.5) <= 1e-12, 0.5, (q > 0.5) == truth).mean((2, 3))
    j, gap, ok = map(np.stack, zip(*(blind(a) for a in results), strict=True))
    return {
        "run": 7337,
        "registration": p.REG,
        "sources": [PINS[n] for n in SOURCES],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Expected votes as R7331 at known .2. Parity credit by panel and cue with half ties. Environment-blind gains per target and model, gaps on each environment. Split budget first, all targets second.",
    }, {**out, "parity": parity, "chosen": j, "gap": gap, "passed": ok}


if __name__ == "__main__":
    io.save(DEST, *report())
