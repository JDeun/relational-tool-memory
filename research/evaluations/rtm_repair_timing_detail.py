"""R6248. Compare the preregistered selector and all readers within each schedule."""

import numpy as np
import rtm_repair_timing_check as independent
import rtm_repair_timing_replay as replay

path = replay.original
train = path.train
io = train.io
PINS = train.PINS
METHODS = path.kernel.plan.METHODS
DEST = train.data.file(6248, "timing-detail")
FREEZE = "784d848ba163400b2c2da1d32df8e4589ede43c9"


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)


def budget(k, r):
    # Already spent means zero further purchases until renewal. The only
    # route to "spent" from "available" is a purchase, except on renewal.
    close(r[:, :, :, 0], 0)
    close(r[:, :, 3, 1], 1)
    close(k[:, :, :3, 1, :, 0, :].sum(-1), r[:, :, :3, 1])
    close(k[:, :, :3, 0, :, 1, :], 0)
    close(k[:, :, 3, :, :, 0, :], 0)


def isolation(states, lo):
    for i in range(2, 8):
        close(states[i, : lo + 1], states[i % 2, : lo + 1])
        for j in range(3):
            if j != i // 2 - 1:
                close(states[i, :, j], states[i % 2, :, j])


def summary(x, lo, hi):
    affected = np.stack([x[2 * j + 2 : 2 * j + 4, :, j] for j in range(3)])
    for i in range(2, 8):
        for j in range(3):
            if j != i // 2 - 1:
                close(x[i, :, j], x[i % 2, :, j])
    return np.stack(
        [
            a.mean((0, 1, 2))
            for a in (
                x[:2],
                x[2:],
                affected[:, :, lo:hi],
                affected[:, :, hi : hi + 8],
                affected[:, :, lo : lo + 8],
                affected[:, :, hi:],
            )
        ]
    )


def scores(avg):
    overall = avg[:, :, :, :2].mean(3)
    saving = overall[:, :, 3, ..., 0] - overall[:, :, 0, ..., 0]
    delta = avg[:, :, 0, ..., 0] - avg[:, :, 3, ..., 0]
    criteria = np.stack(
        [saving >= 0.005 - 1e-12, *[delta[:, :, j] <= 0.01 + 1e-12 for j in (0, 2, 3)]],
        -1,
    )
    advantage = overall[:, :, 0, ..., 5:10].min(-1) - overall[:, :, 0, ..., 0]
    strong = overall[..., 5:10].min((2, -1)) - overall[:, :, 0, ..., 0]
    passed = criteria.all(-1)
    return {
        "avg": avg,
        "overall": overall,
        "saving": saving,
        "criteria": criteria,
        "advantage": advantage,
        "strong": strong,
        "passed": passed,
        "distinct": passed & (advantage >= 0.005 - 1e-12),
    }


def report():
    a = io.load(replay.source.DEST, PINS[6246])
    y = io.load(replay.DEST, PINS[6247])
    avg = np.empty((2, 2, 4, 6, 2, 2, len(path.fresh.policy.READERS)))
    positions = np.empty((2, 2, 4, 4))
    for h, pre in enumerate(train.data.COHORTS):
        for t, (lo, hi) in enumerate(path.WINDOWS):
            world = y["world"][t, ::4]
            for arm, name in enumerate(METHODS):
                key = pre + "_" + name + "_"
                if arm == 3:
                    positions[t, h, arm] = 0.25
                else:
                    k = a[pre + "_kernel"][arm]
                    budget(k, a[pre + "_rate"][arm])
                    before, after = independent.flow(k, world)
                    isolation(before, lo)
                    close(after, y[key + "last"][t])
                    close(before.sum(-2) @ train.G, y[key + "normal"][t])
                    purchases = y[key + "purchase"][t].reshape(8, 16, 4, 3)
                    close(purchases.sum(2), 1)
                    positions[t, h, arm] = purchases.mean((0, 1, 3))
                avg[t, h, arm] = summary(y[key + "cost"][t], lo, hi)
    return {
        "run": 6248,
        "registration": replay.REG,
        "freeze": FREEZE,
        "sources": [PINS[6246], PINS[6247]],
        "methods": METHODS,
        "readers": path.fresh.policy.READERS,
        "segments": ["stable", "changed", "reversed", "return8", "onset8", "return"],
        "layout": "Timing, history, method, segment, seed, model, reader. Overall weights stable and changed equally. Positive saving favors H12 vs fixed. Advantage compares to best external on H12, strong to best external across methods. Criteria order: saving, stable, reversed, return8. Positions average the eight schedules equally.",
    }, {"positions": positions, **scores(avg)}


if __name__ == "__main__":
    io.save(DEST, *report())
