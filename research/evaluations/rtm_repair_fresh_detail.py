"""R6231. Test selective updates, stability, isolation and matched comparisons."""

import numpy as np
import rtm_repair_fresh_correct as correct

path = correct.path
data = path.data
io = data.io
PINS = data.PINS
DEST = data.file(6231, "fresh-detail")
PERIODS = ((16, 24), (16, 48), (48, 56), (48, 64))


def summary(cost):
    # Eight schedules (two initial orientations, four phases) per case.
    stable = cost[:8]
    grouped = cost[8:].reshape(3, 8, *cost.shape[1:])
    changed = np.stack([grouped[j, :, :, j] for j in range(3)])
    other = np.stack(
        [
            np.max(
                np.abs(
                    np.take(
                        grouped[j] - stable, np.flatnonzero(np.arange(3) != j), axis=2
                    )
                ),
                axis=(0, 1, 2),
            )
            for j in range(3)
        ]
    )
    windows = np.stack([changed[:, :, l:r].mean((0, 1, 2)) for l, r in PERIODS])
    avg = np.stack([stable.mean((0, 1, 2)), grouped.mean((0, 1, 2, 3))])
    return avg, windows, other.max(0)


def judge(avg, windows, isolation):
    # Cohort, state mechanism, scenario or interval, seed, model, reader.
    local = avg[:, 0].mean(1)
    stable = avg[:, 0, 0, ..., 0] - avg[:, 1:, 0, ..., 0].min(1)
    moved = windows[:, 1:, 1, ..., 0].min(1) - windows[:, 0, 1, ..., 0]
    gain = local[..., 5:10].min(-1) - local[..., 0]
    rules = np.stack(
        [
            moved >= 0.03 - 1e-12,
            stable <= 0.03 + 1e-12,
            isolation[:, 0, ..., 0] < 1e-11,
            local[..., 4] - local[..., 0] >= 0.03 - 1e-12,
            local[..., 0] - local[..., 1] <= 0.005 + 1e-12,
        ],
        -1,
    )
    ok = rules.all(-1)
    return {
        "local": local,
        "stableLoss": stable,
        "changeGain": moved,
        "advantage": gain,
        "rules": rules,
        "passed": ok,
        "distinct": ok & (gain >= 0.005 - 1e-12),
    }


def report():
    z = io.load(path.DEST, PINS[6229])
    io.load(correct.DEST, PINS[6230])
    all_rows = [
        summary(z[pre + "_" + mode + "_cost"])
        for pre in data.COHORTS
        for mode in path.VARIANTS
    ]
    avg, windows, other = [
        np.stack(v).reshape(2, 3, *v[0].shape) for v in zip(*all_rows, strict=True)
    ]
    return {
        "run": 6231,
        "registration": data.REG,
        "sources": [PINS[6229], PINS[6230]],
        "periods": PERIODS,
        "readers": path.kernel.policy.READERS,
        "modes": path.VARIANTS,
        "layout": "Cohort, mode, optional scenario (stable/local change) or interval on affected tool, seed, model, reader. Other is max absolute cost change on unaffected tools. Gates rely on upstream correction and live controls and add five criteria: segment gain, stable loss, unaffected tools, off gain, hard margin.",
    }, {"avg": avg, "windows": windows, "other": other, **judge(avg, windows, other)}


if __name__ == "__main__":
    io.save(DEST, *report())
