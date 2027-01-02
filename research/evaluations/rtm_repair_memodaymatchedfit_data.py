"""R9703. Historical predictions of whether the question uses the changed fact."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycausewrite_data as old
import rtm_repair_memodayhinge_data as prev
import rtm_repair_memodaymixgain_fit as mix
from rtm_prefix_locks import PINS
from rtm_repair_memodaycausewrite_legacy import _probability
from rtm_repair_memodaycausewrite_pack import unpack
from rtm_repair_memodaymixfit_fit import heads

REG = "e87ecffdde4f06fc7cdb0ba50f2a7c4c31e2859e"
NAMES = (
    "data",
    "qtrain",
    "gtrain",
    "qwen",
    "gemma",
    "seal",
    "score",
    "verify",
    "cost",
    "check",
)
ARMS = prev.ARMS[:12] + ("transferPair", *prev.ARMS[13:])
TIMED = prev.TIMED


def file(n, label):
    if n not in range(9703, 9713) or label != NAMES[n - 9703]:
        raise ValueError("Invalid matched training stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymatchedfit-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9703]), PINS[n])


def meta(n, sources, layout, **extra):
    return dict(
        run=n,
        registration=REG,
        sources=[PINS[k] for k in sources],
        layout=layout,
        **extra,
    )


def report():
    bank = unpack(old.read(9619))
    prob = np.empty((2, 96, 16))
    for i in range(2):
        x = bank["qg"[i] + "_x"]
        head = heads(old.previous.pair.read(9486), i)
        detector = heads(old.previous.read(9590), i)
        params = mix.read(9598)
        for j, (mod, n, _) in enumerate(old.TRAIN):
            row = slice(16 * j, 16 * (j + 1))
            prob[i, row] = _probability(
                x[:, row].reshape(2, 64, 4, -1), mod.read(n), head, detector, params, i
            ).reshape(16, 16)
    if not ((prob >= 0) & (prob <= 1)).all():
        raise ValueError("Invalid relevance")
    return meta(
        9703,
        [9486, 9590, 9598, 9619, *(n for _, n, _ in old.TRAIN)],
        "Six frozen historical panels, one predicted relevance per pair. No new evaluation text.",
    ), {"prob": prob, "mask": prob >= 0.5}


if __name__ == "__main__":
    io.save(file(9703, "data"), *report())
