"""R9078. Resolve identical observations through the two recorded edges."""

import numpy as np
import rtm_repair_memodaytenantflip_data as data


def direction(ep):
    code = ep["left"][None, :, :, 1, None]
    rhs = ep["right"]
    match = rhs[..., 0] == code
    if not (match.sum(-1) == 1).all() or not np.isin(rhs[..., 1], [0, 1]).all():
        raise ValueError("Ambiguous second edge")
    return 2 * np.sum(match * rhs[..., 1], axis=-1) - 1


def combine(ep, raw):
    sign = direction(ep)
    eq = np.testing.assert_array_equal
    eq(raw["direction"], sign)
    eq(sign[:, 0], -sign[:, 1])
    eq(sign[0], sign[2])
    if (
        np.any(raw["checks"])
        or raw["checks"].shape != (4,)
        or not (raw["latency"] > 0).all()
    ):
        raise ValueError("Model or timing reproduction failed")
    a = raw["base"].astype(float)
    f, b = raw["fb"].astype(float).transpose(2, 0, 1)
    s = sign[..., None]
    learned, simple = raw["scores"].astype(float).transpose(2, 0, 1, 3, 4)
    scores = np.stack(
        [
            np.broadcast_to(a, learned.shape),
            learned,
            simple,
            a + s * f - b,
            s * f,
            s * a,
            s * (a + f) / 2,
        ],
        axis=1,
    )
    eq(scores[0], scores[2])
    eq(simple[s[..., 0] > 0], scores[:, 0][s[..., 0] > 0])
    return {
        "scores": scores,
        "pred": (scores > 0).astype(np.int64),
        "damage": sign[1, 0] != sign[0, 0],
        "direction": sign,
    }


def report():
    return {
        "run": 9078,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9076, 9077)],
        "arms": data.ARMS,
        "layout": "Phase by method by tenant by policy-language by report. Same two-edge observations and one report per prediction.",
    }, combine(data.read(9076), data.read(9077))


if __name__ == "__main__":
    data.io.save(data.file(9078, "policy"), *report())
