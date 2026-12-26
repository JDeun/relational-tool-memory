"""R8348. Replay a clean second validator after both possible deliveries."""

import numpy as np
import rtm_repair_memotwinaudit_policy as p
from rtm_repair_memopair_observe import ask
from rtm_repair_memotwinaudit_metrics import metrics

h, io, PINS = p.h, p.io, p.PINS
DEST = p.file(8348, "score")
LOCK = "65a17397f28bbec7b4ab75072fb714d9bd7b19383073b8928d26ebebfe6c98cd"
COMMIT = "ff887c3b455bb630ef79dc37077ef2268d9ca0a8"


def observe(a, v, z):
    source = io.load(h.p.p.old.old.DEST, PINS[8167])
    rows = h.p.order()
    bits = v["bits"][128:]
    i = np.arange(len(rows))
    repeat, _ = ask(source, rows, bits, a["treechoice"])
    h.eq(repeat, z["reply"])
    outcomes = []
    for error in (0, 1):
        probe = a["treefollow"][i, z["reply"] ^ error]
        reply, _ = ask(source, rows, bits, probe)
        outcomes.append(reply)
    h.eq(outcomes[0], z["second"])
    return {"repeat": repeat, "new": np.column_stack(outcomes)}


def evaluate(cond, z, observed, j):
    first = z["reply"][:, None] ^ np.arange(2)
    i = np.arange(len(first))[:, None]
    audit = cond["audit"][j, i, first]
    reply = np.where(
        audit, observed["repeat"][:, None, None], observed["new"][:, :, None]
    )
    branches = cond["actions"][j, i, first]
    predictions = np.where(reply[:, :, None, :], branches[:, :, 1], branches[:, :, 0])
    success = (predictions == z["target"][:, None, :, None]).all(axis=2)
    return {
        "success": success,
        "audited": audit.sum(axis=0),
        **metrics(success, z["group"]),
    }


def report():
    if PINS[8347] != LOCK:
        raise ValueError("Unfrozen audit rules")
    cond = io.load(p.DEST, LOCK)
    gate = io.load(h.DEST, PINS[8335])
    v = io.load(h.p.DEST, PINS[8332])
    z = io.load(h.p.file(8336, "score"), PINS[8336])
    obs = observe(gate, v, z)
    return {
        "run": 8348,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8167, 8332, 8335, 8336, 8347)],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.NAMES,
        "layout": "All eight states. The first receipt is clean or inverted with weights .75 and .25. Each method receives just its selected second answer, always clean.",
    }, {**obs, **h.stack([evaluate(cond, z, obs, j) for j in range(2)])}


if __name__ == "__main__":
    io.save(DEST, *report())
