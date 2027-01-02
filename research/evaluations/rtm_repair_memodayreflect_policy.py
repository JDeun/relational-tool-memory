"""R9121. Same observations, two signed outputs, one decision per tenant and report."""

import numpy as np
import rtm_repair_memodayreflect_data as data
import rtm_repair_memodayreflect_linear as linear
from rtm_repair_memodaytenantflip_policy import direction


def combine(heads, raw):
    signs = direction(heads).astype(int)
    eq = np.testing.assert_array_equal
    eq(signs, raw["direction"])
    eq(signs[:, 0], -signs[:, 1])
    eq(signs[0], signs[2])
    if (
        raw["error"][..., :2].max() > 1e-3
        or raw["error"][..., 2].any()
        or raw["check"].any()
    ):
        raise ValueError("Reflection or full-sequence control mismatch")
    x, y = raw["x16"], raw["y17"]
    d = linear.shift(x, heads)

    def read(v, name):
        return linear.predict(v, heads, name)

    ref = np.stack([read(v, "internal") for v in raw["signed"]])
    internal = ref[
        (signs != signs[0]).astype(int) ^ np.arange(2)[None, :, None], np.arange(64)
    ]
    base = read(y, "internal")
    s = signs[..., None]

    def signed(name):
        return np.where(s == 1, read(y, name), read(y + d, name))

    scores = np.stack(
        [
            internal,
            np.broadcast_to(base, internal.shape),
            signed("bypass"),
            signed("internal"),
            s * base,
            s * read(x, "axis"),
            s * read(x, "f16"),
            s * read(y, "f17"),
            s * read(np.concatenate([x, y], axis=-1), "joint"),
        ],
        axis=1,
    )
    return {"scores": scores, "pred": (scores > 0).astype(int), "direction": signs}


def report():
    return {
        "run": 9121,
        "registration": data.REG,
        "sources": [data.PINS[9119], data.PINS[9120]],
        "arms": data.ARMS,
        "layout": "Scores and actions by phase, arm, tenant, bilingual policy and report. Bypass adds exactly the intended displacement after 17 in float64. Restored signs use the original measured branch, damaged signs may use the opposite branch on the same tokens.",
    }, combine(data.read(9119), data.read(9120))


if __name__ == "__main__":
    data.io.save(data.file(9121, "policy"), *report())
