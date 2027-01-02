"""R8129. Compare the same review budget on stable and switching flag meanings."""

import rtm_repair_memotimed_policy as p
from rtm_repair_memotimed_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "1a2352ef31df26bb220719ea3ef891831bee21cb17363266e0a505aecf4c8db8"
COMMIT = "274edccdcf10743294e22d45d4d9b84d602d8ddd"
DEST = p.file(8129, "score")


def report():
    if PINS[8128] != LOCK:
        raise ValueError("Expected locked trajectories")
    h = io.load(p.DEST, LOCK)
    _, truth, reverse, _, fault = p.old.generate(p.SEED)
    return {
        "run": 8129,
        "registration": p.REG,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [LOCK],
        "policies": p.POLICIES,
        "layout": "Main panel switches interpretation after twelve decisions. State correct means both bits. Paired provider bootstrap reselects the best same-budget schedule. Effects compare each selected review with hiding just that answer, immediately and two steps later under fixed subsequent choices.",
    }, dict(truth=truth, reverse=reverse, fault=fault, **metrics(truth, h))


if __name__ == "__main__":
    io.save(DEST, *report())
