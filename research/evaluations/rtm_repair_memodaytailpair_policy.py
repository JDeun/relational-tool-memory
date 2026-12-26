"""R9489. Read shifted and original representations without test labels or history."""

import numpy as np
import rtm_repair_memodaytailpair_data as m
from rtm_repair_memodaymixfit_fit import blend, heads
from rtm_repair_memodayreflect_linear import predict


def decode(raw, params):
    if raw["unchanged"] != 0 or raw["neutral"] != 0:
        raise ValueError("Repeated off or neutral endpoint states changed")
    if raw["shifted"].shape != (2, 9, 64, 4, raw["h"].shape[-1]):
        raise ValueError("Expected pre and post hidden means for nine trust levels")

    def read(states, name):
        return np.stack([predict(x, params, name) for x in states])

    # The affine tail reader commutes with averaging the two terminal states.
    left, right = read(raw["h"], "tail")
    p = np.arange(9)[:, None, None] / 8
    off = (left + right) / 2
    out = np.empty((10, 9, 64, 4))
    for arm in (0, 1):
        out[arm] = read(raw["shifted"][arm], "tail")
    out[2] = off
    out[3] = p * left + (1 - p) * right
    out[4] = p * np.tanh(left / 2) + (1 - p) * np.tanh(right / 2)
    out[5] = np.where(p == 0.5, off, np.where(p > 0.5, left, right))
    out[6] = read(blend(raw["x"]), "avgX")
    out[7] = read(blend(raw["z"]), "avgZ")
    out[8] = out[0, ::-1]
    # The old-only policy will use only tick zero or eight according to prior sign.
    out[9] = out[0]
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite reader scores")
    return out.reshape(10, 9, 16, 16)


def report():
    fitted = m.read(9486)
    return {
        "run": 9489,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9486, 9487, 9488)],
        "arms": m.ARMS,
        "layout": (
            "Model, arm, left trust tick, context, item. FP64 positive scores mean "
            "Yes. The probability control mixes sigmoid transforms of ridge scores "
            "without calibration. Old uses only the prior sign at evaluation."
        ),
    }, {
        "scores": np.stack([decode(m.read(9487 + i), heads(fitted, i)) for i in (0, 1)])
    }


if __name__ == "__main__":
    m.io.save(m.file(9489, "policy"), *report())
