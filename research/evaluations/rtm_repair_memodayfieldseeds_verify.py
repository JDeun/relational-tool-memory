"""R9297. Rebuild seed sets then trace every live selection and timing summary."""

import numpy as np
import rtm_repair_memodayfieldseeds_measure as m
from rtm_repair_memodayfieldrepeat_verify import check


def audit(raw):
    layout = np.asarray(
        [
            [9278000 + 400 * b + j + d for d in (0, 100, 200)]
            for b in range(4)
            for j in range(64)
        ],
        np.int64,
    )
    np.testing.assert_array_equal(raw["streams"], layout)

    def prior(start, count):
        return {9275000 + start + i + d for i in range(count) for d in (0, 100, 200)}

    older = set().union(*(prior(k, 64) for k in (0, 400, 800)))
    overlap = prior(1600, 256)
    seen = set(layout.flatten())
    if (
        len(overlap) != 456
        or len(seen) != 768
        or seen & (older | overlap | {929504, 929601})
    ):
        raise ValueError("Seed separation failed")
    return np.array([len(overlap), len(seen)], np.int64)


def report():
    raw = m.read(9295)
    unique = audit(raw)
    verified = check(
        m.base.prev.base.focus.read(9267),
        raw,
        m.read(9296),
        order=929504,
        resample=929601,
        offset=3000,
        gap=336,
    )
    return {
        "run": 9297,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9267, 9295, 9296)],
        "layout": "Unique seed counts for prior and new design. Independently rebuilt every trajectory, group statistic and replication decision.",
    }, {"unique": unique, **verified}


if __name__ == "__main__":
    m.io.save(m.file(9297, "verify"), *report())
