"""R8032. Check the isolated example token edit and freeze the new continuations."""

import numpy as np
import rtm_repair_memolaneexample_data as p
from rtm_repair_memolane_policy import validate

io, PINS = p.io, p.PINS
DEST = p.file(8032, "policy")


def check_edit(old, new):
    for k in ("position", "symbols", "block"):
        np.testing.assert_array_equal(old[k], new[k])
    a, b = old["tokens"], new["tokens"]
    if a.shape != b.shape:
        raise ValueError("Changed lengths")
    np.testing.assert_array_equal(a >= 0, b >= 0)
    np.testing.assert_array_equal((a != b).sum(-1), 1)
    positions = (a != b).argmax(-1)
    np.testing.assert_array_equal(positions[..., 0], positions[..., 1])
    if (positions[..., 0] <= old["position"]).any():
        raise ValueError("Change precedes demo")
    if not np.all(a[a != b] == old["symbols"][1]) or len(np.unique(b[a != b])) != 1:
        raise ValueError("Expected a consistent single digit edit")
    return positions[..., 0]


def report():
    d = io.load(p.DEST, PINS[8029])
    rows = []
    for j, name in enumerate(p.MODELS):
        old = io.load(p.source.file(8024 + j, name), PINS[8024 + j])
        new = io.load(p.file(8030 + j, name), PINS[8030 + j])
        where = check_edit(old, new)
        rows.append({**validate(new, d["fresh"]), "demoIndex": where})
    return {
        "run": 8032,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8024, 8025, 8029, 8030, 8031)],
        "layout": "R8026 outputs, and one changed token position per row and task. Same before and through the receipt, same length, same intervention block.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
