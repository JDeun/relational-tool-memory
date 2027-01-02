"""R9320. Apply both frozen ridge systems, plus the same-head self-gate control."""

import numpy as np
import rtm_repair_memodayfreshpair_data as m
from rtm_repair_memodayfocuspair_policy import combine
from rtm_repair_memodayreflect_linear import predict


def apply(bank, raw, heads):
    inputs = combine(bank, heads, raw)
    signs = inputs["direction"]
    a, b = [predict(z, heads, "shared") for z in raw["z"]]
    self_gate = np.where(signs[..., None] > 0, a, b)
    return np.concatenate([inputs["scores"], self_gate[:, None]], axis=1)


def report():
    bank = m.read(9316)
    fitted = m.read(9317)
    scores = []
    signs = None
    for name, n in zip(m.MODELS, (9318, 9319), strict=True):
        raw = m.read(n)
        if signs is None:
            signs = raw["direction"].astype(np.int64)
        elif not np.array_equal(signs, raw["direction"]):
            raise ValueError("Inconsistent evidence")
        scores.append(
            [apply(bank, raw, heads) for heads in (m.old(name), m.unpack(fitted, name))]
        )
    y = np.asarray(scores)
    return {
        "run": 9320,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9269, 9311, 9316, 9317, 9318, 9319)],
        "arms": m.ARMS,
        "layout": "Qwen and Gemma, original and contrast-weighted fit, evidence phase, reader, institution, slot and report edge.",
    }, {"direction": signs, "scores": y, "pred": (y > 0).astype(np.int8)}


if __name__ == "__main__":
    m.io.save(m.file(9320, "policy"), *report())
