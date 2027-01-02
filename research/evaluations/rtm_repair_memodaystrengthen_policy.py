"""R9100. Recombine the two measured amplitudes with fixed four-row histories."""

import numpy as np
import rtm_repair_memodaystrengthen_data as data
from rtm_repair_memodaytenantflip_policy import direction


def replay(obs, ep, raw):
    gain = np.zeros((2, 2, 1025))
    gain[:, 0, :-1] = obs["slopes"][:, :, 0]
    gain[:, 0, -1] = obs["bias"][:, 0] / 10
    eq = np.testing.assert_array_equal
    eq(gain, raw["step"])
    code = direction(ep)
    eq(code, raw["direction"])
    eq(code[:, 0], -code[:, 1])
    eq(code[0], code[2])
    eq(raw["checks"], np.zeros(4))
    if not (raw["latency"] > 0).all():
        raise ValueError("Missing block measurements")

    def pick(x):
        return x[(code + 1) // 2, np.arange(64)]

    a = raw["base"].astype(float)
    f, b = raw["fb"].astype(float).transpose(2, 0, 1)
    s = code[..., None]
    scores = np.stack(
        [
            np.broadcast_to(a, (*code.shape, 4)),
            pick(raw["adapted"]),
            pick(raw["initial"]),
            a + 2 * s * f - b,
            a + s * f - b,
            s * f,
            s * a,
            s * (a + f) / 2,
        ],
        axis=1,
    )
    eq(scores[0], scores[2])
    return {"scores": scores, "pred": (scores > 0).astype(int), "direction": code}


def report():
    return {
        "run": 9100,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9097, 9098, 9099)],
        "arms": data.ARMS,
        "layout": "Phase, arm, tenant, policy-language, report. Early-only direct is s f.",
    }, replay(*(data.read(n) for n in (9097, 9098, 9099)))


if __name__ == "__main__":
    data.io.save(data.file(9100, "policy"), *report())
