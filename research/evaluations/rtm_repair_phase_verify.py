"""R6253. Verify all block phases including matched-duration shifts."""

import numpy as np
import rtm_repair_phase_check as independent
import rtm_repair_phase_detail as detail
import rtm_repair_timing_verify as previous

path = detail.path
io = detail.io
PINS = detail.PINS
timing = path.timing
close = timing.close


def gates(raw, d, t, h):
    total = raw[:, :2].mean(1)
    for key, j in (("four", 1), ("twelve", 0)):
        gain = total[3, ..., 0] - total[j, ..., 0]
        delta = raw[j, ..., 0] - raw[3, ..., 0]
        checks = np.stack(
            [gain >= 0.005 - 1e-12, *[delta[i] <= 0.01 + 1e-12 for i in (0, 2, 3)]], -1
        )
        passed = checks.all(-1)
        external = total[j, ..., 5:10].min(-1) - total[j, ..., 0]
        close(gain, d[key + "_saving"][t, h])
        close(external, d[key + "_advantage"][t, h])
        close(
            total[..., 5:10].min((0, -1)) - total[j, ..., 0], d[key + "_strong"][t, h]
        )
        for suffix, test in (
            ("criteria", checks),
            ("passed", passed),
            ("protected", passed & (delta[4] <= 0.01 + 1e-12)),
            ("distinct", passed & (external >= 0.005 - 1e-12)),
        ):
            np.testing.assert_array_equal(test, d[key + "_" + suffix][t, h])


def main():
    mods = (path.design, path, detail)
    for n, m in enumerate(mods, 6250):
        previous.replay.compare(m.DEST, PINS[n], m.report()[1])
    a, y, d = [io.load(m.DEST, PINS[n]) for n, m in enumerate(mods, 6250)]
    z = io.load(timing.path.fresh.actions.DEST, PINS[6227])
    r = io.load(timing.path.fresh.DEST, PINS[6228])
    k = io.load(timing.replay.source.DEST, PINS[6246])
    for t, (lo, hi) in enumerate(a["windows"]):
        close([lo, hi], [16 + t // 4, 40 + t % 4])
        world = y["world"][t]
        for i, (tool, direction, _) in enumerate(z["params"]):
            expected = np.full((64, 3), direction)
            if tool >= 0:
                expected[lo:hi, tool] = 1 - direction
            close(world[i], expected)
        for h, pre in enumerate(timing.train.data.COHORTS):
            previous.check_fixed(world, z, r, y, t, pre)
            raw = []
            for j, name in enumerate(timing.METHODS):
                key = pre + "_" + name + "_"
                if j != 3:
                    previous.check_causal(
                        world[::4], y, k, pre, t, j, name, a["windows"]
                    )
                    before, _ = timing.independent.flow(
                        k[pre + "_kernel"][j], world[::4]
                    )
                    timing.isolation(before, lo)
                    close(before.sum(-2) @ timing.train.G, y[key + "normal"][t])
                    rate = y[key + "purchase"][t]
                else:
                    rate = z["inspect"].reshape(8, 4, 64, 3).mean(1)
                costs, rates = independent.assess(y[key + "cost"][t], rate, lo, hi)
                close(costs, d["avg"][t, h, j])
                close(rates, d["rate"][t, h, j])
                close(costs - 0.04 * rates[:, None, None, None], d["error"][t, h, j])
                raw.append(costs)
            gates(np.stack(raw), d, t, h)
    for key in ("four", "twelve"):
        win = d[key + "_passed"]
        print(
            key,
            "passed",
            win.sum(),
            "matched",
            win[a["matched"]].sum(),
            "protected",
            d[key + "_protected"].sum(),
            "distinct",
            d[key + "_distinct"].sum(),
        )


if __name__ == "__main__":
    main()
