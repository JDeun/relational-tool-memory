"""R8165. Compare prequential forecasts and decisions under hidden shifts."""

import numpy as np
import rtm_repair_memolinkirregular_policy as p
from rtm_repair_memolinkirregular_slices import late
from rtm_repair_memolinkstream_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "2aca8be213ef139a35ed88fc9abbef61495403db972972e381c432f4cdc5e19d"
COMMIT = "59e38a9444b1feb14c451417adb1199bc6f37411"
DEST = p.file(8165, "score")


def report():
    if PINS[8164] != LOCK:
        raise ValueError("Expected frozen choices")
    h = io.load(p.DEST, LOCK)
    w = [p.world(s) for s in (True, False)]
    state = np.stack([env[2] @ np.array([2, 1]) for env, _, _, _ in w])
    code = np.stack([env[-1] for env, _, _, _ in w])
    nxt = np.tile(p.old.future(p.SEED), (2, 1))
    direction, bounds, _ = p.schedule()
    by_shift = late(h["risk"][0], direction, bounds)
    return {
        "run": 8165,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "lateMean uses second halves of true regimes by direction. phaseRate and lateRisk are fixed time windows. Accuracy equally weights current and next. Log loss predicts two isolated probes before either is known. Differences favor online when positive. Resample streams and reselect best fixed independently per metric.",
    }, dict(
        direction=direction,
        bounds=bounds,
        **by_shift,
        state=state,
        code=code,
        nextState=nxt,
        **metrics(state, code, nxt, h),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
