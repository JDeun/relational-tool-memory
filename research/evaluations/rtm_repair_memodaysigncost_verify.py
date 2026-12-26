"""R9054. Check medians from original counter endpoints and exact decision reuse."""

import numpy as np
import rtm_repair_memodaysigncost_measure as data


def audit(raw, expected):
    t = raw["ticks"]

    def median(i, j):
        return (
            np.array(
                [
                    [
                        sorted(
                            int(trace[a, c, j]) - int(trace[a, c, i]) for trace in t
                        )[4]
                        for c in range(2)
                    ]
                    for a in range(2)
                ]
            )
            / 1e6
        )

    total = median(0, 3)
    recent = median(1, 3)
    stages = np.stack([median(i, i + 1) for i in range(3)], axis=-1)
    for key, x in (("totalMs", total), ("recentMs", recent), ("stageMs", stages)):
        np.testing.assert_allclose(x, expected[key], rtol=1e-12, atol=1e-12)
    exact = all(0 <= v <= 1e-10 for v in raw["diff"].flat) and all(
        v == 0 for v in raw["flips"].flat
    )
    passed = exact and 5 * total[0, 0] <= 4 * total[1, 0] and total[0, 1] < total[1, 1]
    np.testing.assert_equal(exact, expected["replayed"].item())
    np.testing.assert_equal(passed, expected["passed"].item())
    return {"reproduced": np.asarray(True), "passed": np.asarray(passed)}


def report():
    return {
        "run": 9054,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9052, 9053)],
        "layout": "Independent median and acceptance check from original endpoints.",
    }, audit(data.read(9052), data.read(9053))


if __name__ == "__main__":
    data.io.save(data.file(9054, "verify"), *report())
