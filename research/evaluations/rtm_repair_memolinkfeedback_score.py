"""R8177. Measure the value of rechecking one source under correlated noise."""

import rtm_repair_memolinkfeedback_policy as p
from rtm_repair_memolinkfeedback_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "71b621a72cf92c479645956d1a54ef0c70fbda1e92feb3a27a7962ebdb23e129"
COMMIT = "850360a611acc3a282a08f5ab6e9d0fa8d12f9b5"
DEST = p.file(8177, "score")


def report():
    if PINS[8176] != LOCK:
        raise ValueError("Expected frozen responses")
    h = io.load(p.DEST, LOCK)
    (_, _, bits, code), _, _, _ = p.previous.world(True, p.SEED)
    direction, bounds, past, common, _, flips = p.noise()
    state = bits[:, 0] * 2 + bits[:, 1]
    nxt = p.old.future(p.SEED)
    return {
        "run": 8177,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [LOCK],
        "policies": p.POLICIES,
        "layout": "Paired differences against no verified feedback, the best fixed dependence shift, and suppressed relationship history.",
    }, dict(
        state=state,
        code=code,
        nextState=nxt,
        direction=direction,
        bounds=bounds,
        past=past,
        common=common,
        flips=flips,
        **metrics(state, code, nxt, direction, bounds, h),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
