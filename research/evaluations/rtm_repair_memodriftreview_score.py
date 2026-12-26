"""R8114. Correct precisely one chosen observation per decision history."""

import numpy as np
import rtm_repair_memodriftreview_policy as p
from rtm_repair_memodriftreview_filter import revise
from rtm_repair_memodriftreview_metrics import evaluate

io, PINS = p.io, p.PINS
LOCK = "9d6b3787d4b350102ec3b6473dcf071b1eefcb4edda13d82402905b2a85aec24"
COMMIT = "c209826effc9cf591c234d8353edbd08e63c38a8"
DEST = p.file(8114, "score")


def repair(h):
    row = np.arange(len(h["pick"]))[:, None]
    ix = (row, h["pick"])
    exact = h["archive"][ix] ^ h["old"][ix]
    states = revise(h["initial"], h["obs"], h["error"], h["pick"], exact)
    return exact, states


def report():
    if PINS[8113] != LOCK:
        raise ValueError("Frozen audit locations required")
    h = io.load(p.DEST, LOCK)
    exact, states = repair(h)
    d = io.load(p.source.DEST, PINS[8104])
    y = io.load(p.source.file(8107, "policy"), PINS[8107])
    _, trajectory, _, noise = p.generate()
    result = evaluate(d["target"], y["amount"], trajectory[:, -1], states)
    meta = {
        "run": 8114,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[8104], PINS[8107], LOCK],
        "layout": "Last-state and paired action success. Orders are no review, expected terminal accuracy, latest, highest error and random. Each review sees only one selected archive bit.",
    }
    return meta, dict(
        exact=exact, states=states, trajectory=trajectory, noise=noise, **result
    )


if __name__ == "__main__":
    io.save(DEST, *report())
