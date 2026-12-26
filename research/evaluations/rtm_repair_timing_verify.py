"""R6249. Verify both the invalidated run and the corrected transition and scoring."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_fresh_check as fixed
import rtm_repair_timing_detail as detail
import rtm_repair_timing_diagnose as invalid

path = detail.path
kernel = path.kernel
plan = kernel.plan
correct = detail.replay.source.source
train = plan.train
PINS = train.PINS
io = train.io
close = detail.close


def check_fixed(world, z, r, y, t, pre):
    buy = z["inspect"]
    close(buy.reshape(32, 16, 4, 3).sum(2), 1)
    start, last = fixed.trace(r[pre + "_kernel"][0], world, buy, True)
    for i in range(8, 32):
        others = np.arange(3) != i // 8 - 1
        close(start[i, :, others], start[i % 8, :, others])
        close(last[i, others], last[i % 8, others])
    costs = np.empty((*world.shape, 44))
    for j, d, b in np.ndindex(3, 2, 2):
        mask = (world[:, :, j] == d) & (buy[:, :, j] == b)
        costs[:, :, j][mask] = start[:, :, j][mask] @ r[pre + "_cost"][j, d, b].reshape(
            129, -1
        )
    close(costs.reshape(8, 4, 64, 3, 2, 2, 11).mean(1), y[pre + "_fixed_cost"][t])


def check_causal(world, y, k, pre, t, arm, name, windows=path.WINDOWS):
    key = pre + "_" + name + "_"
    matrix = k[pre + "_kernel"][arm]
    values = k[pre + "_cost"][arm]
    rates = k[pre + "_rate"][arm]
    before, after = detail.independent.flow(matrix, world)
    close(after, y[key + "last"][t])
    close(after[:, :, 0], 0)
    close(before[:, ::4, :, 0], 0)
    for j, d, pos in np.ndindex(3, 2, 4):
        mask = (world[:, :, j] == d) & (np.arange(64) % 4 == pos)
        visits = before[:, :, j][mask].reshape(-1, 258)
        ref = visits @ values[j, d, pos].reshape(258, 44)
        close(ref, y[key + "cost"][t, :, :, j][mask].reshape(-1, 44))
        close(
            visits @ rates[j, d, pos].reshape(-1), y[key + "purchase"][t, :, :, j][mask]
        )
    # A change in a tool cannot affect which request is inspected at onset.
    lo = windows[t][0]
    buy = y[key + "purchase"][t]
    for i in range(2, 8):
        close(buy[i, : lo + 1], buy[i % 2, : lo + 1])
        other = np.arange(3) != i // 2 - 1
        close(after[i, other], after[i % 2, other])


def check_scores(y, d, t, h, pre):
    lo, hi = path.WINDOWS[t]
    overall = []
    intervals = []
    for name in detail.METHODS:
        x = y[pre + "_" + name + "_cost"][t]
        costs = [x[:2].mean((0, 1, 2)), x[2:].mean((0, 1, 2))]
        overall.append(np.mean(costs, axis=0))
        local = np.stack([x[i, :, i // 2 - 1] for i in range(2, 8)])
        intervals.append(
            [costs[0], local[:, lo:hi].mean((0, 1)), local[:, hi : hi + 8].mean((0, 1))]
        )
    overall = np.stack(overall)
    close(overall, d["overall"][t, h])
    loss = np.array(intervals)[..., 0]
    saving = overall[-1, ..., 0] - overall[0, ..., 0]
    tests = np.concatenate(
        [(saving >= 0.005 - 1e-12)[None], (loss[0] - loss[-1]) <= 0.01 + 1e-12]
    )
    np.testing.assert_array_equal(tests.all(0), d["passed"][t, h])
    delta = overall[0, ..., 5:10].min(-1) - overall[0, ..., 0]
    close(delta, d["advantage"][t, h])
    close(overall[..., 5:10].min((0, -1)) - overall[0, ..., 0], d["strong"][t, h])
    np.testing.assert_array_equal(
        tests.all(0) & (delta >= 0.005 - 1e-12), d["distinct"][t, h]
    )


def main():
    mods = (
        train,
        plan,
        kernel,
        path,
        invalid,
        correct,
        detail.replay.source,
        detail.replay,
        detail,
    )
    for n, m in enumerate(mods, 6240):
        replay.compare(m.DEST, PINS[n], m.report()[1])
    z = io.load(path.fresh.actions.DEST, PINS[6227])
    r = io.load(path.fresh.DEST, PINS[6228])
    k, y, d = [io.load(m.DEST, PINS[n]) for n, m in enumerate(mods[6:], 6246)]
    for h, pre in enumerate(train.data.COHORTS):
        for t, world in enumerate(y["world"]):
            close(world, np.repeat(world[::4], 4, axis=0))
            check_fixed(world, z, r, y, t, pre)
            for arm, name in enumerate(detail.METHODS[:-1]):
                check_causal(world[::4], y, k, pre, t, arm, name)
            check_scores(y, d, t, h, pre)
    print(
        "Cost reduction",
        d["saving"].mean(),
        "passes",
        d["passed"].sum(),
        "distinct",
        d["distinct"].sum(),
    )


if __name__ == "__main__":
    main()
