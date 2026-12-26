"""R8162. Compare prequential forecasts and decisions under hidden shifts."""

import numpy as np
import rtm_repair_memolinkstream_policy as p
from rtm_repair_memolinkstream_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "c7e147b8c70121440c4c464610dc0686680533e198c24acde75882ce6a4f9ca7"
COMMIT = "b641a90ff7bcf288d5d9129e8a91b238f118fb6b"
DEST = p.file(8162, "score")


def report():
    if PINS[8161] != LOCK:
        raise ValueError("Expected frozen choices")
    h = io.load(p.DEST, LOCK)
    w = [p.world(s) for s in (True, False)]
    state = np.stack([env[2] @ np.array([2, 1]) for env, _, _, _ in w])
    code = np.stack([env[-1] for env, _, _, _ in w])
    nxt = np.tile(p.old.future(p.SEED), (2, 1))
    return {
        "run": 8162,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Accuracy equally weights current and next. Log loss predicts two isolated probes before either is known. Differences favor online when positive. Resample streams and reselect best fixed independently per metric.",
    }, dict(state=state, code=code, nextState=nxt, **metrics(state, code, nxt, h))


if __name__ == "__main__":
    io.save(DEST, *report())
