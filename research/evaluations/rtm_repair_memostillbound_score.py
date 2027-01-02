"""R8372. Upper bounds permitting even selectors that know the answers."""

import numpy as np
import rtm_repair_memostillbound_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(8372, "score")
LOCK = "bf2882c1565731e15db2d8f4e57d1e1565f9c57113f98599ccca4939092b117c"
COMMIT = "7f403814b393f9edf8051a8d92de3a4b5d976b1c"


def bounds(internal, direct, target, keep):
    diff = internal != direct
    observed = keep[:, None, :]
    i_ok = internal == target[:, None, :]
    d_ok = direct == target[:, None, :]
    wins = (i_ok | ~observed).all(-1)
    losses = (~d_ok & observed).any(-1)
    fixed = (wins & losses).any(-1)
    # Independent choices by state can win iff all rows are achievable and
    # some correct internal action can be paired with an incorrect direct one.
    covered = (i_ok.any(1) | ~keep).all(-1)
    free = covered & (i_ok & ~d_ok & observed).any((1, 2))
    if np.any(fixed & ~free):
        raise ValueError("A fixed choice is also an allowed row-wise choice")
    counts = np.array([diff.sum(), diff.any((1, 2)).sum(), fixed.sum(), free.sum()])
    return {
        "diff": diff,
        "fixed": fixed,
        "free": free,
        "counts": counts,
        "excluded": counts[2:] < 6,
    }


def report():
    if PINS[8371] != LOCK:
        raise ValueError("Unfrozen actions")
    a = io.load(p.DEST, LOCK)
    z = io.load(p.h.p.file(8354, "score"), PINS[8354])
    rows = [bounds(x, a["direct"], z["target"], z["keep"]) for x in a["internal"]]
    return {
        "run": 8372,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8354, 8371)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Disagreements, requests with any disagreement, maximum possible gains for a single rule per request and for one rule per displayed state. Only first-check rows excluded from success.",
    }, p.h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
