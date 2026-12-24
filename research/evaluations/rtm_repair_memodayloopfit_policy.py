"""R9739. Freeze observation routes before varying model compute."""

import numpy as np
import rtm_repair_memodayloopfit_data as m
from rtm_repair_memodayhinge_policy import policy


def report():
    data = m.read(9738)
    out = policy(
        data["old"], *(data[k][..., 0, :] for k in ("site", "reply", "prob")), 974701
    )
    rng = np.random.default_rng(974701)
    out["order"] = (
        np.stack([rng.permutation(10) for _ in range(640)])
        .reshape(5, 4, 32, 10)
        .astype(np.uint8)
    )
    return m.meta(
        9739,
        [9738],
        "Identical source routing regardless of loop count. Interleaved steps from the first partial history.",
        seed=974701,
        arms=m.TIMED,
    ), out


if __name__ == "__main__":
    m.io.save(m.file(9739, "policy"), *report())
