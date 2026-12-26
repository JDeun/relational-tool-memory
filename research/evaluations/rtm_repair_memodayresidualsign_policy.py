"""R9182. Compare the measured residual states with two algebraic controls."""

import numpy as np
import rtm_repair_memodayresidualsign_data as data
from rtm_repair_memodayreflect_linear import predict
from rtm_repair_memodayresidualsign_fit import reflected_late
from rtm_repair_memodaytenantflip_policy import direction


def opposite(positive, projected, heads):
    """F(-v) = D(t*u) - F(v); the standardized reader's offset occurs twice."""
    loc, sd, w, b = [heads["zero_" + k] for k in ("loc", "sd", "w", "bias")]
    offset = b - (loc * (w / sd)).sum(-1)
    return projected - positive + 2 * offset[np.arange(len(positive)) % 2, None]


def combine(bank, heads, raw):
    sign = direction(bank).astype(int)
    np.testing.assert_array_equal(sign, raw["direction"])
    np.testing.assert_array_equal(sign[0], sign[2])
    np.testing.assert_array_equal(sign[:, 0], -sign[:, 1])
    s = sign[..., None]
    x, y = raw["x"], raw["y"]

    def read(value, key):
        return predict(value, heads, key)

    def branch(pos, neg):
        return np.where(s > 0, pos, neg)

    plus = read(y, "center")
    minus = read(raw["center"], "center")
    zero = read(y, "zero")
    scores = np.stack(
        [
            branch(plus, minus),
            np.broadcast_to(plus, (*sign.shape, 4)),
            branch(zero, read(raw["zero"], "zero")),
            branch(read(y, "internal"), read(raw["minus"], "internal")),
            branch(read(y, "late"), read(reflected_late(raw), "late")),
            s * read(x, "x"),
            s * read(x + raw["a"], "v"),
            s * read(y, "y"),
            s * read(np.concatenate([x, y], axis=-1), "joint"),
            s * (plus - minus) / 2,
            branch(*raw["fold"]),
            branch(zero, opposite(zero, raw["sum"], heads)),
        ],
        axis=1,
    )
    if scores.shape != (3, 12, 2, 64, 4) or not np.isfinite(scores).all():
        raise ValueError("Invalid paired decisions")
    return {"direction": sign, "scores": scores, "pred": (scores > 0).astype(np.int8)}


def report():
    return {
        "run": 9182,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (9178, 9180, 9181)],
        "arms": data.ARMS,
        "layout": "Evidence phase, reader, tenant, language slot, report. Query uses the original kernel. Odd requires both centered branches. Last two are external scalar reproductions of center and zero.",
    }, combine(data.read(9178), data.read(9180), data.read(9181))


if __name__ == "__main__":
    data.io.save(data.file(9182, "policy"), *report())
