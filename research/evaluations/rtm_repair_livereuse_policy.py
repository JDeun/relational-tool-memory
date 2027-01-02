"""R7093. Use the first two live replies to decide how to act thereafter."""

import numpy as np
import rtm_repair_streamcheck_policy as stream
import rtm_repair_unique_data as prev

REG = "87db11121f062fa4c1e5c703fdd377042b300a60"
io, PINS = prev.io, prev.PINS
STRATEGIES = ("bothAgainst", "moreAgainst", "bypassTie")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-livereuse-{label}.json"


DEST = file(7093, "policy")


def rules():
    x, y = np.indices((3, 3)) - 1
    return np.stack(
        [
            np.where((x == -1) & (y == -1), -1, 1),
            np.where(x + y < 0, -1, 1),
            np.sign(x + y),
        ],
        axis=-1,
    ).astype(np.int8)


def decide(prior, initial, live, table):
    if initial.shape[-1] != 2 or live.shape[-1] != 2 or table.shape != (3, 3, 3):
        raise ValueError("Expected only two online observations")
    if (
        not np.isin(initial, (-1, 0, 1)).all()
        or not np.isin(live, (-1, 1)).all()
        or not np.isin(prior, (-1, 1)).all()
    ):
        raise ValueError("Invalid evidence")
    v = (prior[..., None] * initial * live).astype(int) + 1
    return table[v[..., 0], v[..., 1]]


def report():
    checks = io.load(stream.DEST, PINS[7087])
    raw = io.load(prev.DEST, PINS[7081])
    rows = np.stack([np.flatnonzero(raw["index"][:, 0] == g) for g in range(8)])
    if not (checks["position"][rows] == np.arange(32)).all():
        raise ValueError("Unknown arrival order")
    look = checks["liveChoice"][:, rows[:, :2]]
    return {
        "run": 7093,
        "registration": REG,
        "sources": [PINS[n] for n in (7081, 7084, 7087, 7088)],
        "strategies": STRATEGIES,
        "layout": "Rule indexed by first and second agreement plus one and strategy. A negative sign reverses the prior, positive retains, zero substitutes the disabled reader with original orientation. Observations consist only of the first two potential responses per group.",
    }, {"rule": rules(), "rows": rows, "live": look, "calls": np.full(3, 2)}


if __name__ == "__main__":
    io.save(DEST, *report())
