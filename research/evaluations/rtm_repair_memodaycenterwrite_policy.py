"""R9253. Contrast writes and readout-only alternatives under the same evidence."""

import numpy as np
import rtm_repair_memodaycenterwrite_data as d
from rtm_repair_memodayreflect_linear import predict
from rtm_repair_memodaytenantflip_policy import direction


def combine(bank, heads, raw):
    signs = direction(bank).astype(int)
    np.testing.assert_array_equal(raw["direction"], signs)

    def choose(states, key="alone"):
        a, b = (predict(t, heads, key) for t in states)
        return np.where(signs[..., None] > 0, a, b)

    def direct(amp, key):
        reports = np.stack((raw["a"], raw["b"])).astype(float)
        if amp:
            reports = 2 * reports - reports[::-1]
        base = raw["x" if key == "concat" else "z17"]
        return choose([np.concatenate([base, r], axis=-1) for r in reports], key)

    contrast = choose(raw["contrast"])
    alone = choose(raw["h"])
    off = np.broadcast_to(predict(raw["z17"], heads, "alone"), contrast.shape)
    center = np.broadcast_to(predict(raw["center"], heads, "alone"), contrast.shape)
    scores = np.stack(
        (
            contrast,
            off,
            contrast[:, ::-1],
            direct(False, "concat"),
            direct(False, "post"),
            alone,
            direct(True, "concat"),
            direct(True, "post"),
            center,
            2 * alone - alone[:, ::-1],
        ),
        axis=1,
    )
    return {"direction": signs, "scores": scores, "pred": (scores > 0).astype(np.int8)}


def report():
    return {
        "run": 9253,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9225, 9251, 9252)],
        "arms": d.ARMS,
        "layout": "Signed readers using only the R9225 coefficients. Amplified direct controls use 2r-o; external uses two unmodified gate scores.",
    }, combine(d.read(9251), d.prev.gate.read(9225), d.read(9252))


if __name__ == "__main__":
    d.io.save(d.file(9253, "policy"), *report())
