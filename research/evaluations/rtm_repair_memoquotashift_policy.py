"""R8068. Hold decisions fixed and vary the reliability of historical evidence."""

import numpy as np
import rtm_repair_memoquotabatch_data as base

io, PINS = base.io, base.PINS
REG = "f43838e7fcd93b42288245dc18f8e3e0762c62b5"
ARMS = ("slot", "noPast", "flipPast", "restore", "external", "direct")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoquotashift-{label}.json"


DEST = file(8068, "policy")


def weights(mode, past, flag):
    r = np.arange(9) / 8
    match = (mode == 3) == np.logical_xor(past, flag)
    w = np.where(mode < 2, 0.25, 0.5 * np.where(match, r[:, None], 1 - r[:, None])) / 16
    np.testing.assert_array_equal(w.sum(1), np.ones(9))
    return r, w


def report():
    d = io.load(base.DEST, PINS[8062])
    y = io.load(base.file(8065, "policy"), PINS[8065])
    south = d["site"] == "south"
    r, w = weights(*(d[k][south] for k in ("mode", "past", "reliability")))
    np.testing.assert_array_equal(w[7], d["weight"][south])
    truth = d["target"][south]
    pred = y["pred"][:, :, [base.ARMS.index(k) for k in ARMS[:-1]]]
    direct = np.broadcast_to(y["direct"][None, :, :1], (2, 64, 1, 2))
    decisions = np.concatenate((pred, direct), axis=2)
    return {
        "run": 8068,
        "registration": REG,
        "sources": [PINS[8062], PINS[8065]],
        "arms": ARMS,
        "layout": "Post hoc reweighting. Reuse locked southern actions and exact targets. Rows of weight are scenarios indexed by conditional consistency.",
    }, {"rate": r, "weight": w, "actions": decisions, "target": truth}


if __name__ == "__main__":
    io.save(DEST, *report())
