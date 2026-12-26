"""R8189. Compare check strategies with downstream conditional decisions."""

import numpy as np
import rtm_repair_memofollowprobe_policy as p
from rtm_repair_memofollowprobe_metrics import metrics
from rtm_repair_memolinkexpand_metrics import _targets

io, PINS = p.io, p.PINS
LOCK = "eb5d33774328e8ba4018ecc80cf85a22cf242ae75315d7594ab53940e14d0113"
COMMIT = "33a0426f34579deaea00c1b7e5727759ba9b005b"
DEST = p.file(8189, "score")


def report():
    if PINS[8188] != LOCK:
        raise ValueError("Expected frozen conditional actions")
    y = io.load(p.DEST, LOCK)
    d = io.load(p.source.DEST, PINS[8182])
    (_, _, bits, code), _, _, _ = p.stream.previous.world(True, p.SEED)
    nxt = p.stream.old.future(p.SEED)
    state = 2 * bits[:, 0] + bits[:, 1]
    states = np.column_stack([_targets(s, code) for s in (state, nxt)])
    table = np.take_along_axis(d["target"], p.ordering(d["bits"][128:]), axis=1)
    truth = table[
        y["index"][:, None, None], states[:, :, None] + np.array([0, 4])
    ].astype(bool)
    kind = d["kind"][128:][y["index"]]
    chosen = np.stack(
        [y["prediction"][:, np.arange(8192), t] for t in (np.zeros_like(nxt), nxt)],
        axis=2,
    )
    return {
        "run": 8189,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[8182], LOCK],
        "layout": "32768 decisions per reader. Recompute the strongest direct check-reader combination on every paired draw.",
    }, dict(
        states=states,
        kind=kind,
        truth=truth,
        nextState=nxt,
        **metrics(chosen, truth, kind, y["choice"]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
