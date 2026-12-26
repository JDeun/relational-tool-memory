"""R7420. Lock the two possible corrected model reads before scoring a downstream call."""

import numpy as np
import rtm_repair_apibind_policy as api
import rtm_repair_conflictaudit_policy as checks
import rtm_repair_forwardsource_policy as old

io, PINS = old.io, old.PINS
REG = "07db115ceb6313a142b0ded7e59160bb7dac42a3"
SOURCES = (7369, 7378, 7411, 7414, 7417)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-auditroute-{label}.json"


DEST = file(7420, "policy")


def history(d):
    ix = d["states"][:, 0] == 3
    h = np.einsum(
        "ip,icw,ic->pcw",
        d["allocation"][ix],
        d["likelihood"][ix],
        d["actions"][ix, :, 0],
    )
    return np.vstack((h[:, 0], np.zeros(2), np.ones(2), h[0, -1]))


def connect(tickets, index, first, last):
    if tickets.shape != (128,) or not np.array_equal(np.sort(tickets), np.arange(128)):
        raise ValueError("Each target needs a unique upstream event")
    group = index[tickets, 0]
    if not np.array_equal(np.bincount(group), [16] * 8):
        raise ValueError("Unbalanced operation groups")
    inside = first["inside"][:, tickets, :2]
    off = np.broadcast_to(first["off"][:, tickets, None, None, None], inside.shape)
    direct = np.broadcast_to(first["direct"][tickets, :2], inside.shape)
    path = np.stack((inside, off, direct), -1)
    if path.shape != (2, 128, 2, 2, 2, 3) or not np.isin(path, [-1, 1]).all():
        raise ValueError("Incomplete binary predictions")
    votes = last["votes"].mean(2)
    m, j = np.ogrid[:2, :128]
    linked = votes[
        m[..., None, None, None, None],
        j[..., None, None, None, None],
        (path < 0).astype(int),
    ]
    return {
        "group": group,
        "keys": path,
        "answers": linked,
        "passed": first["passed"] & last["passed"],
    }


def inputs():
    return (
        io.load(old.src.DEST, PINS[7369]),
        io.load(old.DEST, PINS[7378]),
        io.load(api.src.DEST, PINS[7411]),
        io.load(api.DEST, PINS[7414]),
        io.load(checks.DEST, PINS[7417]),
    )


def report():
    d, f, t, z, b = inputs()
    tickets = t["route"][64::2, 4]
    np.testing.assert_array_equal(d["index"][tickets, 1], t["language"][64::2])
    return {
        "run": 7420,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Linked key and conditional final vote indexed by backbone, event, history, probe, keep/follow, internal/off/direct, then six R7414 API rules. Probability of keeping H by policy (conflict/random/agreement/probe only/history only/copied) and world of reliability.",
    }, {**connect(tickets, d["index"], f, z), "history": history(b)}


if __name__ == "__main__":
    io.save(DEST, *report())
