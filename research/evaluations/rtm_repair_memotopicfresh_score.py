"""R8102. Actual previews for the pairs selected on new service descriptions."""

import numpy as np
import rtm_repair_memotopicfresh_data as p
from rtm_repair_memotopicfresh_metrics import evaluate

io, PINS = p.io, p.PINS
LOCK = "07c6cfaacea5e04f6d811a5dd466733ac50073c88d12a75cbfbd8957b168974e"
COMMIT = "ab75083c557719451cd903a2eac83f05229f92c0"
DEST = p.file(8102, "score")


def preview(d, selected, call):
    if (
        selected.shape != (2, 32, 16)
        or selected.dtype != bool
        or not (selected.sum(1) == 8).all()
    ):
        raise ValueError("Invalid verification allocation")
    receipt = np.full(selected.shape, -1, int)
    for m, g, a in zip(*np.nonzero(selected), strict=True):
        r = d["rows"][4 * g]
        pref = str(d["preferred"][r])
        receipt[m, g, a] = call(
            str(d["transport"][r]), str(d["site"][r]), pref, int(d["mode"][r]), pref, 7
        )
    return receipt


def report():
    from rtm_repair_memoquotaact_cases import accepts

    if PINS[8101] != LOCK:
        raise ValueError("Expected frozen actions")
    d = io.load(p.DEST, PINS[8098])
    y = io.load(p.file(8101, "policy"), LOCK)
    receipt = preview(d, y["selected"], accepts)
    target = d["target"][d["rows"], 1].reshape(32, 4)
    return {
        "run": 8102,
        "registration": p.REG,
        "sources": [PINS[8098], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Independent quantities, order pooling, joint contrast and separately verified joint contrast. Resample by pair with the direct maximum reselected.",
    }, dict(receipt=receipt, **evaluate(target, y["amount"], y["selected"], receipt))


if __name__ == "__main__":
    io.save(DEST, *report())
