"""R9486. Fit matched readers on unmodified R9267 training endpoints only."""

import numpy as np
import rtm_repair_memodaytailpair_data as m
from rtm_repair_memodaymixfit_fit import blend, fit


def train(raw, target):
    result = {}
    for key, name in (("x", "avgX"), ("z", "avgZ"), ("h", "tail")):
        pair = raw[key]
        if (
            pair.ndim != 4
            or pair.shape[:3] != (2, 64, 4)
            or not np.isfinite(pair).all()
        ):
            raise ValueError("Invalid paired training states")
        result.update(fit(name, blend(pair), target))
    return result


def report():
    index = m.focus.read(9267)["train_index"]
    labels = np.moveaxis(m.focus.labels(index), -1, 0)
    target = blend(2.0 * labels - 1.0)
    out = {}
    for i, prefix in enumerate("qg"):
        fitted = train(m.read(9484 + i), target)
        out.update({prefix + "_" + key: x for key, x in fitted.items()})
    return {
        "run": 9486,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9484, 9485)],
        "layout": (
            "FP64 standardized ridge readers per backbone and language for layer 17 "
            "input, output and final hidden states. Nine interpolated endpoints and "
            "signed fractional targets per pair. Ridge penalty 0.1 times width times "
            "nine. The same final reader scores pre, post, off and terminal controls."
        ),
    }, out


if __name__ == "__main__":
    m.io.save(m.file(9486, "fit"), *report())
