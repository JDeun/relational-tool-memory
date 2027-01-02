"""R9751. Freeze A or B by evidence, ties use the original direction."""

import numpy as np
import rtm_repair_memodaydory_data as m
from rtm_repair_memodayhinge_policy import policy


def report():
    data = m.read(9750)
    out = policy(
        data["old"], *(data[k][..., 0, :] for k in ("site", "reply", "prob")), 975101
    )
    ix, prior = out["indices"], out["prior"]
    side = np.where(ix % 3 == 1, prior, ix) % 3 == 0
    past = prior % 3 == 0
    for v in (side, past):
        np.testing.assert_array_equal(v[..., :2, :], v[..., 2:, :])
    return m.meta(
        9751,
        [9750],
        "0 selects A, 1 selects B. Tied posterior falls back to the historical source.",
    ), {
        "indices": ix,
        "prior": prior,
        "side": side.astype(np.uint8),
        "past": past.astype(np.uint8),
    }


if __name__ == "__main__":
    m.io.save(m.file(9751, "policy"), *report())
