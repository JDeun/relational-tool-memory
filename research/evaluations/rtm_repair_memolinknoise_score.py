"""R8174. Measure the value of rechecking one source under correlated noise."""

import rtm_repair_memolinknoise_policy as p
from rtm_repair_memolinknoise_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "LOCK8173"
COMMIT = "COMMIT8173"
DEST = p.file(8174, "score")


def report():
    if PINS[8173] != LOCK:
        raise ValueError("Expected frozen responses")
    h = io.load(p.DEST, LOCK)
    (_, _, bits, code), _, _, _ = p.previous.world(True, p.SEED)
    common, _, flips = p.noise()
    state = bits[:, 0] * 2 + bits[:, 1]
    nxt = p.old.future(p.SEED)
    return {
        "run": 8174,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [LOCK],
        "policies": p.POLICIES,
        "layout": "Report both individual situation counts, paired rates, contrasts with each control, recheck wins and losses, and independent and shared fault strata.",
    }, dict(
        state=state,
        code=code,
        nextState=nxt,
        common=common,
        flips=flips,
        **metrics(state, code, nxt, common, h),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
