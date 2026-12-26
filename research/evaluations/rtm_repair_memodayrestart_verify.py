"""R9422. Verify the restart schedule, each response and paired time ratios."""

import numpy as np
import rtm_repair_memodayrestart_measure as m

eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def report():
    prev = m.source.read(9417)
    r = m.read(9420)
    s = m.read(9421)
    check_arm(prev, r, s, 942101)
    return {
        "run": 9422,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9417, 9420, 9421)],
        "layout": "Exact observation and sign match for every original decision, separate process counts and independent paired estimates.",
    }, {
        "reproduced": np.asarray(True),
        "same": np.asarray(True),
        "budget": s["budget"],
        "repeat": s["repeat"],
    }


def check_arm(prev, r, s, seed):
    rng = np.random.default_rng(942001)
    idx = rng.permutation(128).reshape(32, 4)
    first = rng.permutation(np.arange(32) % 2)
    eq(r["index"], idx)
    eq(r["start"], np.stack([first, 1 - first, first, 1 - first], axis=1))
    eq(len(np.unique(r["pid"])), 32)
    for k in ("packed", "group", "runOrder"):
        eq(r[k], prev[k][idx])
    for k in ("first", "sign"):
        eq(r[k], prev[k][idx][..., 0, :])
    for k in ("bit", "last", "code"):
        eq(r[k], prev[k][idx][..., 0])
    for k in ("wall", "cpu", "prep"):
        if np.min(r[k]) <= 0:
            raise ValueError("Invalid duration")
    draws = np.random.default_rng(seed).integers(32, size=(4096, 32))
    long = np.count_nonzero(r["prep"][:, 0, 2, 0] / 1e6 >= 10)
    eq([s["long"], s["repeat"]], [long, long >= 16])
    for j, indices in enumerate(([0], [1, 2, 3])):
        prep = r["prep"][:, indices]
        close(s["setup"][j], prep.mean((0, 1)) / 1000)
        close(s["p50"][j], np.percentile(prep, 50, axis=(0, 1)) / 1000)
        for c, key in enumerate(("wall", "cpu")):
            measured = r[key][:, indices]
            close(s["lookup"][j, :, c], measured.mean((0, 1, 2, 3)) / 1e3)
            work = measured.sum((1, 2, 3))
            work += prep[:, :, 0, c].sum(1)[:, None]
            work[:, 2:] += prep[:, :, 1:, c].sum(1)
            close(s["cost"][j, :, c], work.mean(0) / (30000 * len(indices)))
            if c == 0:
                close(
                    s["p95"][j], np.percentile(measured, 95, axis=(0, 1, 2, 3)) / 1000
                )
                means = work.sum(0)
                counts = work[draws].sum(axis=1)
                for arm in range(3):
                    close(s["ratio"][j, arm], means[3] / means[arm])
                    close(
                        s["interval"][j, arm],
                        np.percentile(counts[:, 3] / counts[:, arm], [2.5, 97.5]),
                    )
        eq(
            s["budget"][j],
            all(
                max(s["ratio"][j, a], s["interval"][j, a, 1]) <= limit
                for a, limit in ((0, 1.25), (2, 0.5))
            ),
        )


if __name__ == "__main__":
    m.io.save(m.file(9422, "verify"), *report())
