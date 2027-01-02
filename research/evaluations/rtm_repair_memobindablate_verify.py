"""R8304. Refit by decomposition, regroup the crossed outcomes and replay the contrasts."""

import numpy as np
import rtm_repair_memobindablate_policy as p
from rtm_repair_memobindablate_replay import check

io, PINS = p.io, p.PINS
DEST = p.file(8304, "verify")


def summary(flags, role, info):
    ix = info["ix"]
    pair = (~flags[ix[:, :, 0]]) & flags[ix[:, :, 1]]
    y = pair.sum(1)
    counts = y.sum(0)
    block = np.stack([y[info["template"] == k].sum(0) for k in range(12)])
    samples = np.random.default_rng(830204).integers(12, size=(4096, 12))
    w = (samples[..., None] == np.arange(12)).sum(1)
    v = w @ block
    gap = (v[:, :1] - v[:, 1:4]) / (2 * w @ np.bincount(info["template"]))[:, None]
    ci = np.percentile(gap, [2.5, 97.5], axis=0).T
    delta = (counts[0] - counts[1:4]) / 256
    errors = np.zeros(4, int)
    for order, enabled in np.ndindex(2, 2):
        a, b = (role[ix[:, order, enabled]] > 0).T
        errors += np.bincount(
            (a != (not order)).astype(int) + 2 * (b != bool(enabled ^ order)),
            minlength=4,
        )
    return {
        "pairs": counts,
        "bothOrders": (y == 2).sum(0),
        "delta": delta,
        "interval": ci,
        "improved": np.all((delta >= 0.02) & (ci[:, 0] > 0)),
        "byLanguage": np.array([y[info["language"] == k].sum(0) for k in range(2)]),
        "errors": errors,
    }


def report():
    v = io.load(p.p.DEST, PINS[8293])
    base = io.load(p.p.p.DEST, PINS[8272])
    gate = io.load(p.h.DEST, PINS[8296])
    info = io.load(p.p.file(8297, "score"), PINS[8297])
    a = io.load(p.DEST, PINS[8302])
    z = io.load(p.file(8303, "score"), PINS[8303])
    rows = []
    for j, name in enumerate(p.p.MODELS):
        x = io.load(p.p.file(8294 + j, name), PINS[8294 + j])
        b = check(
            p.h.features(x, "train"),
            v["labels"],
            p.h.features(x, "test"),
            *p.languages(v, base),
            {k: s[j] for k, s in a.items() if k != "allow"},
            gate["suffix"][j],
            gate["end"][j],
        )
        role = gate["roles"][j]
        flags = (
            np.column_stack(
                [
                    role.prod(1),
                    b["end"].prod(1),
                    b["linear"],
                    b["quadratic"],
                    b["separate"].prod(1),
                ]
            )
            > 0
        )
        flags &= gate["scope"][j, :512, None]
        np.testing.assert_array_equal(flags, a["allow"][j])
        values = summary(flags, role, info)
        for k, s in values.items():
            np.testing.assert_allclose(s, z[k][j], rtol=0, atol=1e-12)
        rows.append(values)
    return {
        "run": 8304,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8272, 8293, 8294, 8295, 8296, 8297, 8302, 8303)],
        "layout": "Rebuild signed and single-target ridge with SVD, squared kernel by eigendecomposition, then resample by family counts.",
    }, p.h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
