"""R6239. Verify the search, grid endpoints, isolation and held schedule costs."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_cap_check as independent
import rtm_repair_cap_detail as detail
import rtm_repair_fresh_check as secondary

grid = detail.grid
challenge = detail.challenge
io = detail.io
PINS = detail.PINS


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


def verify_path(a, x, z, r, y, c, pre):
    h, b = a["pick"]
    worst = []
    for j in range(3):
        rows = z[pre + "_tool"] == j
        k = independent.transition(x[pre + "_p"][rows], z[pre + "_w"][rows], h, b / 128)
        close(k, a[pre + "_kernel"][j])
        close(k[:, :, 0, 0], 1)
        close(k[:, :, -1, -1], 1)
    for name, (k, local) in zip(
        challenge.MODES, detail.path.variants(a, r, pre), strict=True
    ):
        for i, world in enumerate(a["world"]):
            p, _ = secondary.trace(k, world, a["inspect"], local)
            state = y[pre + "_" + name + "_state"][i]
            close(state[..., 2], np.where(world, p[..., -1], p[..., 0]))
            close(state[..., 1], p[..., 0] + p[..., -1])
            close(
                state[..., 0],
                np.where(world, p @ grid.kernel.GRID[::-1], p @ grid.kernel.GRID),
            )
            if local:
                for j, (t, _, _) in enumerate(z["params"]):
                    if t >= 0:
                        close(
                            p[j, :, np.arange(3) != t], p[j % 8, :, np.arange(3) != t]
                        )
            costs = y[pre + "_" + name + "_cost"][i]
            for tool, d, buy in np.ndindex(3, 2, 2):
                idx = (world[:, :, tool] == d) & (a["inspect"][:, :, tool] == buy)
                ref = p[:, :, tool][idx] @ r[pre + "_cost"][tool, d, buy].reshape(
                    129, -1
                )
                result = costs[:, :, tool][idx]
                close(ref.reshape(result.shape), result)
                worst.append(np.max(np.abs(ref.reshape(result.shape) - result)))
    np.testing.assert_array_equal(c[pre + "_state"], c[pre + "_restored"])
    for idx in range(64):
        tool = c[pre + "_edit"][idx] % 3
        other = np.arange(3) != tool
        np.testing.assert_array_equal(
            c[pre + "_broken"][idx, :, other], c[pre + "_state"][idx, :, other]
        )
    return max(worst)


def main():
    mods = (grid, challenge.select, challenge, detail.path, detail.correct, detail)
    for n, m in enumerate(mods, 6233):
        replay.compare(m.DEST, PINS[n], m.report()[1])
    dev, choice, a, y, c, d = [
        io.load(m.DEST, PINS[n]) for n, m in enumerate(mods, 6233)
    ]
    rank = sorted(
        range(len(dev["options"])),
        key=lambda j: (
            max(0, choice["excess"][j].max()),
            dev["values"][j, :, :2].mean(),
            dev["values"][j, :, 4].mean(),
            *dev["options"][j],
        ),
    )
    np.testing.assert_array_equal(rank, choice["rank"])
    np.testing.assert_array_equal(a["pick"], [0.0, 0.0])
    x, z, r = [
        io.load(m.DEST, PINS[n])
        for n, m in (
            (6226, grid.kernel.policy),
            (6227, grid.kernel.actions),
            (6228, grid.kernel),
        )
    ]
    errors = [verify_path(a, x, z, r, y, c, pre) for pre in grid.data.COHORTS]
    for t, h, j, i in np.ndindex(2, 2, 2, 2):
        cost = d["avg"][t, h, :, :, j, i]
        win = d["interval"][t, h, :, :, j, i]
        avg = cost.mean(1)
        tests = [
            cost[0, 0, 0] <= cost[2:, 0, 0].min() + 0.03,
            win[0, 0, 0] <= win[2:, 0, 0].min() - 0.03,
            win[0, 1, 0] <= win[1, 1, 0] - 0.03,
            avg[0, 0] <= avg[1, 0] + 0.005,
            avg[0, 0] <= avg[0, 4] - 0.03,
        ]
        np.testing.assert_array_equal(tests, d["checks"][t, h, j, i])
        assert d["passed"][t, h, j, i] == all(tests)
        assert d["distinct"][t, h, j, i] == (
            all(tests) and avg[0, 0] <= avg[0, 5:10].min() - 0.005
        )
    print(
        "Path gap",
        max(errors),
        "passes",
        d["passed"].sum(),
        "distinct",
        d["distinct"].sum(),
    )


if __name__ == "__main__":
    main()
