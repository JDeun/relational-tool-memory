"""R8328. Compare all deterministic questions with the 128-action enumeration."""

import numpy as np
import rtm_repair_memotimehedge_policy as p
import rtm_repair_memotimeomit_policy as old
from rtm_repair_memotimehedge_audit import audit
from rtm_repair_memotimehedge_check import check

io, PINS = p.io, p.PINS
DEST = p.file(8328, "verify")
eq = np.testing.assert_array_equal


def validate(h, base, j, state, z):
    bits = np.arange(8)
    u, v, w = [(bits & mask) > 0 for mask in (4, 2, 1)]
    rules = np.array([r for x in (u, v, w, v == w) for r in (~x, x)])
    canonical = np.zeros((128, 8), bool)
    np.put_along_axis(canonical, state, base["target"].astype(bool), axis=-1)
    truth = (rules[None] == canonical[:, None]).all(axis=2)
    eq(truth.sum(1), 1)
    choices = h["choice"][j]
    pair = h["pick"][j]
    eq(rules[pair[..., 0], choices], 0)
    eq(rules[pair[..., 1], choices], 1)
    response = canonical[np.arange(128)[None, :, None], choices]
    eq(response, z["reply"][j])
    # Success is equivalent to having chosen the true rule as one of the pair.
    return (pair == truth.argmax(1)[None, :, None, None]).any(axis=-1)


def report():
    d = io.load(p.p.DEST, PINS[8272])
    base = io.load(p.p.file(8276, "score"), PINS[8276])
    oldh = io.load(old.DEST, PINS[8323])
    oldz = io.load(old.file(8324, "score"), PINS[8324])
    h = io.load(p.DEST, PINS[8326])
    z = io.load(p.file(8327, "score"), PINS[8327])
    rows = []
    for j, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8273 + j, name), PINS[8273 + j])
        for m, (s, obs) in enumerate(p.source(x, d)):
            for key, y in audit(s, obs).items():
                if y.dtype.kind == "f":
                    np.testing.assert_allclose(y, h[key][j, m], rtol=0, atol=1e-12)
                else:
                    eq(y, h[key][j, m])
        correct = validate(h, base, j, x["states"], z)
        bits = oldz["reply"][j]
        first = np.arange(256)[:, None]
        chosen = oldh["actions"][j, first, np.arange(128), bits, :, 1:3]
        success = np.concatenate(
            [correct, (chosen == base["target"][None, :, :, None]).all(2)], axis=-1
        )
        eq(success, z["success"][j])
        rows.append(check(success, base["group"], {k: y[j] for k, y in z.items()}))
    return {
        "run": 8328,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274, 8276, 8323, 8324, 8326, 8327)],
        "layout": "Check all 8 states times 16 assignments. Compare complete truth tables and resample the worst degree of damage.",
    }, p.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
