"""R9574. Seal posterior actions and the two measured response grids."""

import numpy as np
import rtm_repair_memodayboost_data as m
from rtm_repair_memodayresolve_policy import choose


def report():
    bank = m.read(9571)
    ticks = choose(
        bank["old"], *(bank[k][..., 4, :] for k in ("site", "reply", "prob"))
    )["ticks"]
    raw = [m.read(i) for i in (9572, 9573)]
    return {
        "run": 9574,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9571, 9572, 9573)],
        "arms": m.ARMS,
        "paths": m.PATHS,
        "layout": "Locked hard, rounded, prior, neutral and last-observed ticks. Measured outputs at nine nominal and three doubled levels. No target lookup.",
    }, {
        "ticks": ticks,
        **{key: np.stack([r[key] for r in raw]) for key in ("pred", "boost")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9574, "policy"), *report())
