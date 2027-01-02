"""R8033. Compare generated quantities after replacing the example's 1 with 2."""

import numpy as np
import rtm_repair_memolane_env as env
import rtm_repair_memolane_score as original
import rtm_repair_memolaneexample_data as p

io, PINS = p.io, p.PINS
LOCK = "e3c5aae63952a62895d70bdd038308bdc800b589bdce5b600260ead157fec763"
COMMIT = "3ab1a993fcf03e511fa99281bdfbd878068baf9a"
DEST = p.file(8033, "score")


def amounts(d, y):
    """Keep valid quantities even for refused requests. Invalid JSON gets -1."""
    suffix = y["suffix"]
    if suffix.shape != (2, 32, 2, 3) or suffix.dtype.kind != "U":
        raise ValueError("Expected model, case, task and arm continuations")
    values = np.full(suffix.shape, -1, dtype=np.int64)
    for i in range(32):
        transport, site, now, preferred = (
            d[k][i].item() for k in ("transport", "site", "now", "preferred")
        )
        start = env.prefix(transport, site)
        forced = p.source.forced(transport, preferred)
        for model, task, arm in np.ndindex(2, 2, 3):
            key = (model, i, task, arm)
            text = (forced if task else "") + suffix[key].item()
            valid, _, _, quantity = env.execute(transport, site, now, start, text)
            if valid:
                values[key] = quantity
    return values


def score(d, y, old_y, old_z):
    z = original.score(d, y)
    old, new = amounts(d, old_y), amounts(d, y)
    np.testing.assert_array_equal(old >= 0, old_z["checks"][..., 0])
    np.testing.assert_array_equal(new >= 0, z["checks"][..., 0])
    copied = (old == 1) & (new == 2)
    return {
        **z,
        "amounts": np.stack((old, new), axis=-1),
        "copied": copied,
        "delta": z["checks"][..., 2].sum(1) - old_z["checks"][..., 2].sum(1),
        "copyGate": copied[..., 2].sum(1) >= 8,
    }


def report():
    if PINS[8032] != LOCK:
        raise ValueError("Generated continuations changed")
    old_y = io.load(p.source.file(8026, "policy"), PINS[8026])
    old_z = io.load(p.source.file(8027, "score"), PINS[8027])
    d = io.load(p.DEST, PINS[8029])
    y = io.load(p.file(8032, "policy"), LOCK)
    return {
        "run": 8033,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8026, 8027, 8029, 8032)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "R8027 metrics for example 2. Amounts by model, case, task, arm and example (1 then 2), invalid -1. Copied requires the exact change 1 to 2. Delta counts new minus old exact successes. Copy gate requires at least eight slot transitions per model and task.",
    }, score(d, y, old_y, old_z)


if __name__ == "__main__":
    io.save(DEST, *report())
