"""R8153. Evaluate retained transfer after freezing both time points."""

import numpy as np
import rtm_repair_memolinkexpand_policy as p
from rtm_repair_memolinkexpand_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "a4f3f0851bc0a1932715409f5122d6467b9b8fac6468fa79d8af79474f0c7ec5"
COMMIT = "ce0e14223682e6bd979a3f18335a573173d84340"
DEST = p.file(8153, "score")


def report():
    if PINS[8152] != LOCK:
        raise ValueError("Expected locked contingencies")
    h = io.load(p.DEST, LOCK)
    _, _, bits, code = p.world()
    state = bits @ np.array([2, 1])
    next_state = p.future()
    return {
        "run": 8153,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [LOCK],
        "policies": p.POLICIES,
        "layout": "Both output bits must be correct. Equal weight for the original and the later situation, aggregated by service. Novelty requires excluding every original rule with observed evidence. Zero precision with no positive calls denotes undefined.",
    }, dict(
        state=state,
        code=code,
        nextState=next_state,
        **metrics(state, code, next_state, h),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
