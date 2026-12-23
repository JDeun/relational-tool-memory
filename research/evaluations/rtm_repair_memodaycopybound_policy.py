"""R9471. Deterministic inference from the frozen coefficient and observed replies."""

import numpy as np
import rtm_repair_memodaycopybound_theory as m
from rtm_repair_memodaycopybound_kernel import candidate


def report():
    step = int(m.read(9468)["step"])
    bank = m.read(9469)
    raw = m.read(9470)
    selected = np.empty_like(raw["candidateProb"])
    for idx in np.ndindex(selected.shape[:-1]):
        selected[idx] = candidate(
            bank["history"][idx[0]],
            bank["old"][idx[0]],
            raw["site"][idx],
            raw["copy"][idx],
            raw["reply"][idx],
            step,
        )
    np.testing.assert_allclose(selected, raw["candidateProb"], atol=1e-13, rtol=0)
    np.testing.assert_array_equal(selected > 0.5, raw["candidateProb"] > 0.5)
    return {
        "run": 9471,
        "registration": m.REG,
        "sources": [m.PINS[i] for i in (9468, 9469, 9470)],
        "step": step,
        "layout": "Flip decisions after replay of the held-out probe sequences.",
    }, {"decision": np.packbits(selected > 0.5, axis=-1)}


if __name__ == "__main__":
    m.io.save(m.file(9471, "policy"), *report())
