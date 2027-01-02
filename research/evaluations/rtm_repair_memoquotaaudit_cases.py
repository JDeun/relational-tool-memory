"""Southern R436 request streams with one fresh audit between blocks."""

import numpy as np
from rtm_repair_memoquotaact_cases import LANES, accepts

TRANSPORTS = ("openapi", "mcp")


def _catalogue():
    """Cache the two public observations for all 16 policy configurations."""
    table = np.empty((2, 2, 4, 2), dtype=np.int8)
    for t, p, m in np.ndindex(2, 2, 4):
        args = TRANSPORTS[t], "south", LANES[p], m
        table[t, p, m] = (
            accepts(*args, LANES[1 - p], 8),
            accepts(*args, LANES[p], 6),
        )
    return table


def _ambiguous(past, flag, normal, draw):
    """A uniform draw in 0..7 reverses the current direction one time in eight."""
    return 2 + (past ^ flag ^ (1 - normal) ^ (draw == 0))


def build(seed, n=128, ticks=16):
    """Generate independent streams. Only public and prior audits reach readers."""
    if any(type(v) is not int or v < 1 for v in (n, ticks)):
        raise ValueError("Expected positive integer sequence and block counts")
    rng = np.random.default_rng(seed)
    table = _catalogue()
    kind = rng.integers(2, size=n, dtype=np.int8)
    state = np.empty((n, ticks, 2), dtype=np.int8)
    mode = np.empty((n, ticks, 8), dtype=np.int8)
    public = np.empty((n, ticks, 8, 6), dtype=np.int8)
    audit = np.empty((n, ticks - 1, 5), dtype=np.int8)
    audit_mode = np.empty((n, ticks - 1), dtype=np.int8)
    transports = np.repeat([0, 1], 4)
    categories = np.tile([0, 1, 2, 2], 2)
    for i in range(n):
        direction = rng.integers(2, size=2)
        for j in range(ticks):
            if j:
                direction ^= rng.integers(8, size=2) == 0
            if kind[i] == 0:
                direction[1] = direction[0]
            state[i, j] = direction

            order = rng.permutation(8)
            t, category = transports[order], categories[order]
            pref, flag, past = rng.integers(2, size=(3, 8))
            hidden = _ambiguous(past, flag, direction[t], rng.integers(8, size=8))
            m = np.where(category < 2, category, hidden)
            mode[i, j] = m
            public[i, j, :, :4] = np.stack((t, pref, flag, past), axis=1)
            public[i, j, :, 4:] = table[t, pref, m]

            if j == ticks - 1:
                continue
            # A new, unscored request shares only the current reliability state.
            # Never substitute a catalogue row or the hidden mode for a receipt.
            transport = j % 2
            preferred, marker, old = rng.integers(2, size=3)
            audit_m = _ambiguous(old, marker, direction[transport], rng.integers(8))
            audit_mode[i, j] = audit_m
            lane = LANES[preferred]
            receipt = accepts(
                TRANSPORTS[transport], "south", lane, int(audit_m), lane, 7
            )
            audit[i, j] = transport, preferred, marker, old, receipt
    return {
        "public": public,
        "audit": audit,
        "kind": kind,
        "state": state,
        "mode": mode,
        "auditMode": audit_mode,
    }
