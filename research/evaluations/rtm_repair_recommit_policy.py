"""R7276. Restore both signed inputs following an observable amendment."""

import numpy as np
import rtm_repair_reweigh_policy as p

io, PINS = p.io, p.PINS
REG = "e98fdae3011b39fdee9fa791e98f7c6e5b5cf6ad"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-recommit-{label}.json"


DEST = file(7276, "policy")


def plan(state, stages):
    if (
        state.shape != p.prev.PATH
        or stages.shape != (*state.shape, 6)
        or not np.isin(state, range(4)).all()
        or not np.array_equal(stages[..., 3], state + 5)
        or not np.isin(stages, range(13)).all()
    ):
        raise ValueError("Missing physical alternatives")
    initial = np.arange(4)[None, :, None, None, None, None]
    edited = initial != state
    base = stages[..., 0]
    both = stages[..., 3]
    out = stages.copy()
    out[..., 0] = np.where(edited, both, base)
    out[..., 4] = np.where(edited, base, both)
    out[..., 5] = base
    v = np.arange(4)
    actions = np.stack(
        [v * 0, 1 + v, 5 + v, 9 + (p.H[:, 0] < 0), 11 + (p.H[:, 1] < 0)], 1
    )
    return {"stages": out, "changed": edited, "options": actions.astype(np.int8)}


def report():
    f = io.load(p.DEST, PINS[7273])
    return {
        "run": 7276,
        "registration": REG,
        "sources": [PINS[7273]],
        "layout": "Recommit after changes, off, relation, both, opposite gate and previous stage. Five oracle options for each final receipt.",
    }, plan(f["state"], f["stages"])


if __name__ == "__main__":
    io.save(DEST, *report())
