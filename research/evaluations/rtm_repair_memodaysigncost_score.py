"""R9053. Cost gate for exact replay of R9049 choices."""

import numpy as np
import rtm_repair_memodaysigncost_measure as data


def summarize(raw):
    ticks = raw["ticks"]
    if (
        ticks.shape != (9, 2, 2, 4)
        or ticks.dtype != np.int64
        or np.any(np.diff(ticks, axis=-1) <= 0)
    ):
        raise ValueError("Invalid time interval")
    expected = np.random.default_rng(905201).permuted(
        np.tile(np.arange(2), (9, 1)), axis=1
    )
    np.testing.assert_array_equal(raw["order"], expected)
    for j, (first, second) in enumerate(expected):
        if np.any(ticks[j, first, :, -1] > ticks[j, second, :, 0]):
            raise ValueError("Overlapping paths")
    np.testing.assert_array_equal(raw["bytes"], np.tile([16, 2240 * 8], (9, 1)))
    parts = np.diff(ticks, axis=-1) / 1e6
    total = np.median(parts.sum(-1), axis=0)
    replay = bool(np.max(raw["diff"]) <= 1e-10 and not np.any(raw["flips"]))
    return {
        "totalMs": total,
        "recentMs": np.median(parts[..., 1:].sum(-1), axis=0),
        "stageMs": np.median(parts, axis=0),
        "replayed": np.asarray(replay),
        "passed": np.asarray(
            replay and total[0, 0] <= 0.8 * total[1, 0] and total[0, 1] < total[1, 1]
        ),
    }


def report():
    return {
        "run": 9053,
        "registration": data.REG,
        "sources": [data.PINS[9052]],
        "layout": "Median ms by path and clock (process time, elapsed). Recent includes updating and deciding after writing past state. Stage medians are separate.",
    }, summarize(data.read(9052))


if __name__ == "__main__":
    data.io.save(data.file(9053, "score"), *report())
