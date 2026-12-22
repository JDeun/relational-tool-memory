"""R8096. One native preview for the first request at each selected provider."""

import numpy as np
import rtm_repair_memotopic_data as source
import rtm_repair_memotopiccheck_policy as p
from rtm_repair_memotopiccheck_metrics import evaluate

io, PINS = p.io, p.PINS
LOCK = "LOCK8095"
COMMIT = "COMMIT8095"
DEST = p.file(8096, "score")


def probe(d, selected, call):
    if (
        selected.shape != (2, 32, 7)
        or selected.dtype != bool
        or not (selected.sum(1) == 8).all()
    ):
        raise ValueError("Expected eight probes per policy")
    receipt = np.full(selected.shape, -1, np.int64)
    for m, g, j in zip(*np.nonzero(selected), strict=True):
        # Only the tool environment receives the actual policy configuration.
        i = 256 + 8 * g + 4
        preferred = str(d["preferred"][i])
        receipt[m, g, j] = call(
            str(d["transport"][i]),
            str(d["site"][i]),
            preferred,
            int(d["mode"][i]),
            preferred,
            7,
        )
    return receipt


def report():
    from rtm_repair_memoquotaact_cases import accepts

    if PINS[8095] != LOCK:
        raise ValueError("The recheck allocations must be frozen")
    d = io.load(source.DEST, PINS[8086])
    x = io.load(p.DEST, LOCK)
    receipt = probe(d, x["selected"], accepts)
    return {
        "run": 8096,
        "registration": p.REG,
        "sources": [PINS[8086], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "One preview per selected pair and allocation, shared over all fifteen decision rules. Full and partial correction, and exact random-allocation reference.",
    }, dict(receipt=receipt, **evaluate(d, x, receipt))


if __name__ == "__main__":
    io.save(DEST, *report())
