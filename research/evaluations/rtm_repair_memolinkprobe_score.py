"""R8150. Score choices of receipt versus controlled intervention."""

import numpy as np
import rtm_repair_memolinkprobe_policy as p
from rtm_repair_memolinkprobe_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "d837c72c04f38c8a72af593e1e76a18377203553fdcddefe1e642864619ab6c7"
COMMIT = "033ea0773fd0da873947a656c19fa789fd22a3db"
DEST = p.file(8150, "score")


def report():
    if PINS[8149] != LOCK:
        raise ValueError("Expected frozen policy")
    h = io.load(p.DEST, LOCK)
    _, _, bits, cause = p.env()
    truth = p.transfer(bits, cause)
    state = bits @ np.array([2, 1])
    return {
        "run": 8150,
        "registration": p.REG,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [LOCK],
        "policies": p.POLICIES,
        "layout": "Both effective service changes must be correct. Fixed comparator reselected per bootstrap. Last two controls are naive use of both originals and no checks.",
    }, dict(state=state, truth=truth, cause=cause, **metrics(truth, state, cause, h))


if __name__ == "__main__":
    io.save(DEST, *report())
