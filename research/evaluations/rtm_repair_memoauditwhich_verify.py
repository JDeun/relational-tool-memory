"""R8268. Compare the two possible local interventions without mixing their replies."""

import numpy as np
import rtm_repair_memoauditwhich_policy as p
from rtm_repair_memoauditwhich_check import check
from rtm_repair_memoauditwhich_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8268, "verify")


def report():
    d = io.load(p.p.DEST, PINS[8254])
    clean = io.load(p.p.file(8257, "policy"), PINS[8257])
    base = io.load(p.p.file(8258, "score"), PINS[8258])
    stale = io.load(p.stale.DEST, PINS[8260])
    h = io.load(p.DEST, PINS[8266])
    z = io.load(p.file(8267, "score"), PINS[8267])
    eq = np.testing.assert_array_equal
    a = np.empty((2, 2, 128, 8, 3, 26), bool)
    for m, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8255 + m, name), PINS[8255 + m])
        r = replay(x["emb"], d["bits"], d["train"], clean["choice"][m])
        eq(h["choice"][m], clean["choice"][m])
        eq(h["index"][m], r["index"])
        np.testing.assert_allclose(h["gap"][m], r["gap"], rtol=0, atol=1e-11)
        eq(h["audit"][m], r["gap"] >= 1)
        eq(h["stored"][:, m], r["stored"])
        eq(z["observed"][m], r["stored"][0])
        eq(h["past"][:, m, :, :, 2:], r["past"])
        eq(h["past"][0, m, ..., 0], clean["actions"][m, :, 0, :, 7])
        eq(h["past"][1, m, ..., 0], stale["actions"][m, :, 0, :, 1])
        off = clean["actions"][m, :, 0, :, 8]
        eq(h["past"][:, m, ..., 1], np.stack((off, off)))
        # When a historical check is performed, the allowed single polarity
        # error is always located and repaired. No current bit is needed.
        for i, y in enumerate(base["reply"][m]):
            past = h["past"][0, m, i]
            for j in (0, 1):
                raw = stale["actions"][m, i, y] if j else clean["actions"][m, i, y]
                current = np.column_stack((raw[:, 0], off[i], raw[:, 6 if j else 9 :]))
                eq(h["current"][j, m, i, y], current)
                a[j, m, i, :, 0] = past if r["gap"][i] >= 1 else current
                a[j, m, i, :, 1] = current
                a[j, m, i, :, 2] = past
    eq(h["audit"].sum(1), z["audited"])
    return {
        "run": 8268,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8254, 8255, 8256, 8257, 8258, 8260, 8266, 8267)],
        "layout": "Audit training versus current outcomes, signed history correction, the no-current-reply path, 72 direct alternatives and paired intervals.",
    }, check(a, base["target"], base["keep"], base["group"], z)


if __name__ == "__main__":
    io.save(DEST, *report())
