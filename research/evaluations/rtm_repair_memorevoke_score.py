"""R8291. Measure permission discrimination, enabled task loss and revoked drift."""

import numpy as np
import rtm_repair_memorevoke_policy as h
from rtm_repair_memorevoke_metrics import METHODS, metrics
from rtm_repair_memorevoke_text import TEST

d, io, PINS = h.d, h.io, h.PINS
DEST = d.file(8291, "score")
LOCK = "150cafb321e2cbe3d349f98c82bbc28ae0133458b719faf615aba8a0eb5ada42"
COMMIT = "a6c2dae95a3fa2fec73c6a412b07372ef112b096"


def evaluate(x, old, allow, ix, z, j, template):
    reply = z["reply"][j, :, None]
    selected = x["active"][ix, reply]
    active = selected[..., 1] > selected[..., 0]
    frozen = x["base"][ix]
    base = frozen[..., 1] > frozen[..., 0]
    row = x["testRow"][ix[:, 0]]
    np.testing.assert_array_equal(row, x["testRow"][ix[:, 1]])
    if not z["keep"][j, np.arange(128), row].all():
        raise ValueError("Probed row")
    target = z["target"][np.arange(128), row]
    equal = np.diff(x["testLength"][ix], axis=1).ravel() == 0
    rev = ix[:, 0]
    top = np.column_stack((x["first"][rev], x["after"][rev, reply[:, 0]]))
    kl = x["kl"][rev, reply[:, 0]]
    return metrics(
        allow[ix],
        allow[256:],
        base,
        active,
        np.vstack((top, old["top"])),
        np.r_[kl, old["kl"]],
        target,
        z["group"],
        template,
        equal,
    )


def report():
    if PINS.get(8290) != LOCK:
        raise ValueError("Gate not fixed")
    d0 = io.load(d.p.DEST, PINS[8272])
    v = io.load(d.DEST, PINS[8287])
    gate = io.load(h.DEST, LOCK)
    z = io.load(d.p.file(8276, "score"), PINS[8276])
    order, flag, template, text = d.plan(d0["language"][128:], np.array(TEST), 828702)
    np.testing.assert_array_equal(order, v["testIndex"])
    np.testing.assert_array_equal(text, v["testText"])
    ix = np.argsort(2 * order + flag).reshape(128, 2)
    results = [
        evaluate(*h.load(j), gate["allow"][j], ix, z, j, template) for j in range(2)
    ]
    return {
        "run": 8291,
        "registration": d.REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274, 8276, 8287, 8288, 8289, 8290)],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": METHODS,
        "layout": "Permission, revocation, both. Control drift is relative to disabled logits, separately for revocations then ordinary queries.",
    }, {k: np.stack([r[k] for r in results]) for k in results[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
