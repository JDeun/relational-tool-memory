"""R6207. Audit measured margins, new schedule timing and each preregistered gate."""

from math import log

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_scale_detail as detail
import rtm_repair_switch_check as check
import rtm_repair_switch_detail as previous

active = detail.active
policy = detail.policy
plan = detail.plan
io = plan.io
PINS = plan.PINS
eq = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=2e-11)


def rates(a, x):
    w = a["grid"]
    fraction = (np.arctanh(0.90 * (2 * w - 1)) / np.arctanh(0.90) + 1) / 2
    idx = np.stack([np.round(32 * fraction), np.round(32 * w)]).astype(int)
    eq(a["index"], idx)
    for i in range(2):
        data, _ = policy.read(i)
        for pre in plan.COHORTS:
            logits = data[pre + "_logits"]
            margin = (
                (logits[..., 0] - logits[..., 1]) @ np.array([0.5, -0.5])
            ).swapaxes(-1, -2)
            close(margin, x[pre + "_scores"][:, i])
            for j, levels in enumerate(idx):
                z = margin[..., levels]
                response = np.where(np.abs(z) < log(0.86 / 0.14), 2, z >= 0)
                eq(response, x[pre + "_decisions"][:, i, j])


def verify_path(world, pre, z):
    k, r = active.online.flatten(z[pre + "_kernel"], z[pre + "_reward"])
    before, y, last = check.paths(k, r, world, 64)
    close(last, z[pre + "_last"])
    path = z[pre + "_metrics"].reshape(18, 128, -1, 4)
    close(path[..., :2], y)
    close(path[..., 2], y @ [1, 0.04])
    grid = np.linspace(0, 1, 129)
    close(
        path[..., 3], np.where(world[..., None] > 0, before @ (1 - grid), before @ grid)
    )
    for j, (a, b) in enumerate(((40, 88), (24, 77), (53, 104))):
        offset = j * 6
        for r in range(2):
            m = offset + r
            eq(np.flatnonzero(np.diff(world[m + 4])) + 1, [a, b])
            close(path[m, :a], path[m + 2, :a])
            close(path[m + 2, :b], path[m + 4, :b])
            close(before[m, a], before[m + 2, a])
            close(before[m + 2, b], before[m + 4, b])
    return np.max(np.abs(path[..., :2] - y))


def criteria(d, prev):
    close(d["avg"][0].take([8, 9], axis=-2), prev["avg"].take([0, 12], axis=-2))
    for s, h, j, i in np.ndindex(3, 2, 2, 2):
        vals = d["avg"][s, h, :, j, i, :, 2]
        main = vals[:, 0]
        delta = vals[:, -1] - main
        late = d["win"][s, h, 2, :, j, i, 0, 2]
        adv = min(vals[:, r].mean() for r in range(3, 8)) - main.mean()
        tests = [
            delta[0] >= -0.015,
            delta[1] >= 0.03,
            delta[2] >= 0.03,
            main[1] <= 0.135,
            main[2] <= 0.135,
            late[1] <= 0.13,
            late[3] <= 0.13,
            vals[2, 8] - main[2] >= 0.005,
        ]
        eq(tests, d["rules"][s, h, j, i])
        close(adv, d["gain"][s, h, j, i])
        assert d["passed"][s, h, j, i] == all(tests)
        assert d["distinct"][s, h, j, i] == (all(tests) and adv >= 0.005)


def main():
    mods = (
        (6200, plan),
        (6203, policy),
        (6204, active),
        (6205, detail.reference),
        (6206, detail),
    )
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, x, z, _, d = [io.load(m.DEST, PINS[n]) for n, m in mods]
    rates(a, x)
    errors = [verify_path(a["world"].reshape(-1, 128), pre, z) for pre in plan.COHORTS]
    criteria(d, io.load(previous.DEST, PINS[6198]))
    print(
        "Path error",
        max(errors),
        "improved",
        d["rules"][1:, ..., -1].sum(),
        "passed",
        d["passed"][1:].sum(),
        "unique",
        d["distinct"][1:].sum(),
    )


if __name__ == "__main__":
    main()
