"""R6640. Necessary changes of signed answers, with per-event clairvoyance."""

import numpy as np
import rtm_repair_span_room as room

io = room.io
PINS = room.PINS
data = room.data
DEST = data.file(6640, "minimum")


def minimum(delta, need):
    if np.any(delta < 0) or not np.isfinite(delta).all() or not np.isfinite(need):
        raise ValueError("Invalid reward")
    if need <= 1e-12:
        return 0
    x = np.sort(delta.ravel())[::-1]
    total = np.cumsum(x, dtype=np.float64)
    i = np.searchsorted(total, need - 1e-12)
    if i == len(x):
        return -1
    return int(i + 1)


def report():
    z = io.load(room.DEST, PINS[6639])
    v, ticket, mask, edge = room.panel()
    target = z["targets"].max(-1)
    key = io.load(room.paired.protect.previous.DEST, PINS[6598])["literalGold"][:, 0]
    n = ticket[0, 0].size
    count, loss, excess, on = (np.empty(target.shape, dtype=int) for _ in range(4))
    for m, s, a, c, g in np.ndindex(target.shape):
        cell = m, s, a, c, g
        ids = ticket[c, g]
        u = mask[m, a, ids]
        on[cell] = u.sum()
        e = edge[c, g]
        choice = v[m, s, 0, 0, c, g]
        gain = 0.21375 * u * (np.abs(e) - e * choice) / n
        before = z["actual"][cell]
        count[cell] = minimum(gain, target[cell] - before)
        if abs(before + gain.sum() - z["ceiling"][cell]) > 1e-12:
            raise ArithmeticError("Insufficient support")
        gold = 1 - 2 * key[ids]
        action, base = v[m, s, 1, :2, c, g]
        loss[cell] = np.sum(mask[m, a, ids + 48] & (base == gold) & (action != gold))
        excess[cell] = max(0, loss[cell] - n // 100)
    return {
        "run": 6640,
        "registration": room.REG,
        "sources": [PINS[n] for n in (6591, 6596, 6598, 6622, 6627, 6633, 6639)],
        "events": n,
        "layout": "Necessary number of improved decisions per cell under the unrestricted oracle. A negative count marks an unreachable target. Literal preservation counts lost formerly correct decisions in a separate role. At most floor(N/100) losses are allowed.",
    }, {"count": count, "lost": loss, "excess": excess, "active": on}


if __name__ == "__main__":
    io.save(DEST, *report())
