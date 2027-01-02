"""R6238. Test the frozen retention choice against shared and original alternatives."""

import numpy as np
import rtm_repair_cap_correct as correct
import rtm_repair_cap_path as path

challenge = path.challenge
grid = challenge.grid
io = grid.io
PINS = grid.PINS
DEST = grid.data.file(6238, "cap-detail")


def segment(x, start, stop):
    per = np.stack([x[8 * (j + 1) : 8 * (j + 2), :, j] for j in range(3)])
    return np.stack(
        [
            per[:, :, l:r].mean((0, 1, 2))
            for l, r in (
                (start, stop),
                (stop, stop + 8),
                (stop, 64),
                (stop - 1, stop),
                (stop, stop + 1),
            )
        ]
    )


def judge(avg, win):
    # Timing, cohort, mechanism, scenario or window, seed, model, reader.
    stable = avg[:, :, 0, 0, ..., 0] - avg[:, :, 2:, 0, ..., 0].min(2)
    moved = win[:, :, 2:, 0, ..., 0].min(2) - win[:, :, 0, 0, ..., 0]
    recovery = win[:, :, 1, 1, ..., 0] - win[:, :, 0, 1, ..., 0]
    total = avg.mean(3)
    growth = total[:, :, 0, ..., 0] - total[:, :, 1, ..., 0]
    bare = total[:, :, 0, ..., 4] - total[:, :, 0, ..., 0]
    gain = total[:, :, 0, ..., 5:10].min(-1) - total[:, :, 0, ..., 0]
    stronger = total[:, :, :2, ..., 5:10].min((2, -1)) - total[:, :, 0, ..., 0]
    checks = np.stack(
        [
            stable <= 0.03 + 1e-12,
            moved >= 0.03 - 1e-12,
            recovery >= 0.03 - 1e-12,
            growth <= 0.005 + 1e-12,
            bare >= 0.03 - 1e-12,
        ],
        -1,
    )
    ok = checks.all(-1)
    return {
        "stableLoss": stable,
        "changeGain": moved,
        "recoveryGain": recovery,
        "growth": growth,
        "gain": gain,
        "strong": stronger,
        "checks": checks,
        "passed": ok,
        "distinct": ok & (gain >= 0.005 - 1e-12),
    }


def report():
    y = io.load(path.DEST, PINS[6236])
    io.load(correct.DEST, PINS[6237])
    avg = []
    intervals = []
    state = []
    for i, (l, r) in enumerate(challenge.WINDOWS):
        for pre in grid.data.COHORTS:
            for name in challenge.MODES:
                key = pre + "_" + name + "_"
                x = y[key + "cost"][i]
                avg.append(np.stack([x[:8].mean((0, 1, 2)), x[8:].mean((0, 1, 2))]))
                intervals.append(segment(x, l, r))
                state.append(segment(y[key + "state"][i], l, r))
    a, w, s = [
        np.stack(v).reshape(2, 2, 4, *v[0].shape) for v in (avg, intervals, state)
    ]
    return {
        "run": 6238,
        "registration": grid.REG,
        "selection": challenge.FROZEN,
        "sources": [PINS[6236], PINS[6237]],
        "layout": "Timing, cohort, mechanism then scenario or segment, seed, model, reader. Segments reversed, first eight after recovery, recovered region, final reversed and first recovered request. Flags stability, moved, immediate recovery, growth and gain over off. Isolation and correction checked upstream.",
    }, {"avg": a, "interval": w, "state": s, **judge(a, w)}


if __name__ == "__main__":
    io.save(DEST, *report())
