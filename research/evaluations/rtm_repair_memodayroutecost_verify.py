"""R9063. Check time order, array storage and observed vs projected work separately."""

import numpy as np
import rtm_repair_memodayroutecost_measure as data


def verify(raw, summary, pol):
    rng = np.random.default_rng(906101)
    eq = np.testing.assert_array_equal
    eq(raw["before"], [64 * 2 * 1024 * 4, 64 * 2 * 4, 2 * 1024 * 4])
    end = np.zeros(2)
    for row, ticks in zip(raw["order"], raw["ticks"], strict=True):
        eq(row, rng.permutation(40))
        for j in row:
            if (
                np.any(ticks[j, :, 0] < end)
                or not (ticks[j, :, 0] < ticks[j, :, 1]).all()
                or not (ticks[j, :, 1] < ticks[j, :, 2]).all()
            ):
                raise ValueError("Overlapping timer windows")
            end = ticks[j, :, 2]
    for phase, h, arm in np.ndindex(2, 4, 5):
        j = (phase * 4 + h) * 5 + arm
        k = 4 * (2**h)
        windows = raw["ticks"][:, j]
        for a, b, target in (
            (0, 1, summary["ms"][phase, h, arm, :, 0]),
            (1, 2, summary["ms"][phase, h, arm, :, 1]),
            (0, 2, summary["totalMs"][phase, h, arm]),
        ):
            eq(np.sort(windows[:, :, b] - windows[:, :, a], axis=0)[7] / 1e6, target)
        n = 64 * 4
        dots = 0
        if arm < 4:
            n = (64 + 2) * 1024 * 4 + 64 + (64 * 1024 * 4 if arm % 2 == 0 else 64 * 4)
            n += 8 * (64 * k if arm < 2 else 64 + 32 + 64)
            dots = (
                256 * k
                if arm >= 2
                else 256 + np.count_nonzero(pol["initial"][phase] == -1) * k
            )
        eq(summary["dots"][phase, h, arm], dots)
        eq(summary["bytes"][phase, h, arm], n)
        eq(raw["size"][:, j], np.full(15, n))
    valid = not np.any(raw["checks"][:, :, 0]) and np.all(
        raw["checks"][:, :, 1] <= 0.00002
    )
    eq(summary["matched"], valid)
    times = summary["ms"][1, 3, :, :, 1]
    base, new, late = times[[0, 2, 3]]
    ok = pol["pred"][1, 3] == data.source.labels()
    hits = ok.sum((-1, -2))
    eq(summary["faster"], valid and new[1] / base[1] <= 0.85 and new[0] < base[0])
    eq(
        summary["internal"],
        valid and new[1] / late[1] <= 0.9 and new[0] < late[0] and hits[1] >= hits[2],
    )
    return {
        "reduction": 1 - new / np.stack([base, late]),
        "hits": hits[[1, 2, 7]],
        "valid": np.asarray(valid),
    }


def report():
    return {
        "run": 9063,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9055, 9058, 9061, 9062)],
        "layout": "Time reduction vs gathered internal then packed direct late, wall and CPU. Full-width swapped reports.",
    }, verify(data.read(9061), data.read(9062), data.source.read(9058))


if __name__ == "__main__":
    data.io.save(data.file(9063, "verify"), *report())
