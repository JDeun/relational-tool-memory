"""R9460. Decode all confidence values before consulting the cache or test labels."""

import numpy as np
import rtm_repair_memodaymixfit_data as prior
import rtm_repair_memodaytwinnative_data as m
from rtm_repair_memodaymixfit_fit import blend, heads
from rtm_repair_memodayreflect_linear import predict


def decode(raw, params):
    # Input axes are context, level, route, side, item, token.
    logits = raw["logits"].astype(float)
    margin = (logits[..., 0] - logits[..., 1]).transpose(2, 1, 0, 4, 3)
    if not np.all(margin[2] == margin[2, 0]):
        raise ValueError("Unchanged model varies with level")
    p = np.arange(9)[:, None, None] / 8
    left, right = np.moveaxis(margin[2, 0], -1, 0)
    off = (left + right) / 2
    inside, post = margin[:2].mean(-1)
    out = np.empty((10, 9, 16, 16))
    out[0] = inside
    out[1] = post
    out[2] = off
    out[3] = p * left + (1 - p) * right
    out[4] = p * np.tanh(left / 2) + (1 - p) * np.tanh(right / 2)
    out[5] = np.where(p == 0.5, off, np.where(p > 0.5, left, right))
    for arm, key, name in ((6, "x", "avgX"), (7, "z", "avgZ")):
        out[arm] = np.stack(
            [predict(h, params, name) for h in blend(raw[key])]
        ).reshape(9, 16, 16)
    out[8] = inside[::-1]
    # Only zero or eight is consulted for the always-trust-history control.
    out[9] = inside
    return out


def report():
    fitted = prior.read(9389)
    return {
        "run": 9460,
        "registration": m.REG,
        "sources": [m.PINS[i] for i in (9389, 9458, 9459)],
        "arms": m.ARMS,
        "layout": "Model, arm, tick, context, item. Positive signed Yes vs No. Arm old is selected using endpoint ticks from prior direction only. No history or evaluation labels.",
    }, {
        "scores": np.stack([decode(m.read(9458 + i), heads(fitted, i)) for i in (0, 1)])
    }


if __name__ == "__main__":
    m.io.save(m.file(9460, "policy"), *report())
