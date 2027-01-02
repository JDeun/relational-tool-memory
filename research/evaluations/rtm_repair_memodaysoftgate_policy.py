"""R9231. Factor the potential responses and the choice distribution."""

import numpy as np
import rtm_repair_memodaysoftgate_data as d


def choose(p, scores):
    if (
        p.shape != (64, 4, 64, 2, 32)
        or not np.isfinite(p).all()
        or not np.all((0 <= p) & (p <= 1))
    ):
        raise ValueError("Invalid posterior map")
    base = scores[0, [0, 1, 4, 5]].reshape(4, 2, 32, 8)
    out = np.zeros((64, 4, 64, 5, 32))
    out[..., 1::2, :] = np.round(p, 12) > 0.5
    out[..., 2::2, :] = p
    return {"base": base, "p": out}


def report():
    return {
        "run": 9231,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9227, 9230)],
        "arms": d.ARMS,
        "modes": d.MODES,
        "layout": "Potential scores under the previous source for each reader, tenant, site and example. Probability of switching to the other source for each policy.",
    }, choose(d.read(9230)["posterior"], d.gate.read(9227)["scores"])


if __name__ == "__main__":
    d.io.save(d.file(9231, "policy"), *report())
