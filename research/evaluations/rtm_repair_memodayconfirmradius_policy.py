"""R9718. Frozen evidence routing and order for the first partially shared twin."""

import rtm_repair_memodayconfirmradius_data as m
from rtm_repair_memodayhinge_policy import policy


def report():
    data = m.read(9717)
    return m.meta(
        9718,
        [9717],
        "Bank times three plus source. Pooled historical choice is stored separately. First partial history for all four timing phases.",
        seed=970101,
    ), policy(
        data["old"], *(data[k][..., 0, :] for k in ("site", "reply", "prob")), 970101
    )


if __name__ == "__main__":
    m.io.save(m.file(9718, "policy"), *report())
