"""R9326. Cross the fitted and measured representations with frozen heads."""

import numpy as np
import rtm_repair_memodaytransferpair_data as m
from rtm_repair_memodayfreshpair_policy import apply
from rtm_repair_memodayreflect_linear import predict


def crossed(bank, raw, heads):
    y = apply(bank, raw, heads)
    a, b = [predict(h, heads, "post") for h in raw["h"]]
    zh = np.where(raw["direction"][..., None] > 0, a, b)
    return np.concatenate([y, zh[:, None]], axis=1)


def report():
    bank = m.read(9323)
    scores = []
    signs = None
    for idx, model in enumerate(m.fresh.MODELS):
        raw = m.read(9324 + idx)
        if signs is None:
            signs = raw["direction"].astype(np.int64)
        elif not np.array_equal(signs, raw["direction"]):
            raise ValueError("Inconsistent evidence across models")
        scores.append(crossed(bank, raw, m.fresh.old(model)))
    y = np.asarray(scores)
    return {
        "run": 9326,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9269, 9311, 9323, 9324, 9325)],
        "arms": m.ARMS,
        "layout": "By backbone, phase, reader, institution, slot and edge. The last two readers use opposite training and evaluation representations.",
    }, {"direction": signs, "scores": y, "pred": (y > 0).astype(np.int8)}


if __name__ == "__main__":
    m.io.save(m.file(9326, "policy"), *report())
