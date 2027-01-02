"""R9159. Decide from the two actual responses to the memory direction."""

import numpy as np
import rtm_repair_memodayquerysign_data as data
from rtm_repair_memodayquerysign_fit import check_raw
from rtm_repair_memodayreflect_linear import predict
from rtm_repair_memodaytenantflip_policy import direction


def combine(bank, heads, raw):
    check_raw(raw, False)
    signs = direction(bank).astype(int)
    np.testing.assert_array_equal(signs, raw["direction"])
    np.testing.assert_array_equal(signs[0], signs[2])
    np.testing.assert_array_equal(signs[:, 0], -signs[:, 1])
    s = signs[..., None]
    x, a, y, m = [raw[k] for k in ("x", "a", "y", "minus")]
    late = y.astype(float) - 2 * a.astype(float)

    def read(v, key="internal"):
        return predict(v, heads, key)

    positive = read(y)
    negative = read(m)
    signed = np.where(s > 0, positive, negative)
    scores = np.stack(
        [
            signed,
            np.broadcast_to(positive, signed.shape),
            np.where(s > 0, read(y, "bypass"), read(late, "bypass")),
            np.where(s > 0, positive, read(late)),
            s * read(x, "x"),
            s * read(a, "a"),
            s * read(y, "y"),
            s * read(np.concatenate([x, y], axis=-1), "joint"),
            s * (positive - negative) / 2,
        ],
        axis=1,
    )
    return {"scores": scores, "pred": (scores > 0).astype(int), "direction": signs}


def report():
    return {
        "run": 9159,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9155, 9157, 9158)],
        "arms": data.ARMS,
        "layout": "Predictions by evidence phase, method, institution, policy-language, report. Odd arm uses both physical branches.",
    }, combine(data.read(9155), data.read(9157), data.read(9158))


if __name__ == "__main__":
    data.io.save(data.file(9159, "policy"), *report())
