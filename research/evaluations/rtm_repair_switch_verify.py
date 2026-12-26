"""R6199. Cross-check action timing, response-gated transitions and exact path costs."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_switch_check as check
import rtm_repair_switch_detail as detail
import rtm_repair_switch_filter as alt

online = detail.online
kernel = online.kernel
plan = online.plan
io = plan.io
PINS = plan.PINS
eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-11)


def conditional(actions, grid, base, w):
    # Independent law from fault and flip; never read conditional receipt arrays.
    obs_prob = np.stack([w[:, 0, 0] + w[:, 1, 1], w[:, 0, 1] + w[:, 1, 0]])
    inspect = actions == 2
    prob = w.sum((1, 2))
    target = np.stack([w[:, 1].sum(1), w[:, 0].sum(1), w[:, :, 1].sum(1)])
    loss = sum(target[i] @ (actions == i) for i in (0, 1, 2))
    buy = prob @ inspect
    out = np.zeros((len(grid), len(grid)))
    row = np.arange(len(grid))
    lo, hi, z = base
    for j in range(3):
        weights = (
            obs_prob[j - 1, :, None] * inspect if j else prob[:, None] * (~inspect)
        )
        for col, mul in ((lo[j], 1 - z[j]), (hi[j], z[j])):
            np.add.at(out, (row, col), weights * mul)
    return out, np.stack([loss, buy], -1)


def audit(a, s, pre, z, meta, dense):
    grid = a["fine" if dense else "grid"]
    k = meta[pre + "_kernel"]
    r = meta[pre + "_reward"]
    acts = a[pre + ("_dense" if dense else "_action")]
    p = a[pre + "_witness"]
    seen = np.array([-1, 0, 1])[:, None]
    update = alt.update(grid, p, seen, 0.02)
    no_decay = None if dense else alt.update(grid, p, seen, 0)
    for direction, j, i, h in np.ndindex(k.shape[:4]):
        w = s[pre + "_weight"] / 3
        if direction:
            w = w[:, ::-1]
        events = no_decay if h == 8 else update
        trans, reward = conditional(acts[j, i, h], grid, events, w)
        close(trans, k[direction, j, i, h])
        close(reward, r[direction, j, i, h])
    world = a["schedule"]
    q, y, last = check.paths(*online.flatten(k, r), world, len(grid) // 2)
    if not dense:
        close(q, z[pre + "_before"])
    close(last, z[pre + "_last"])
    expected = z[pre + "_metrics"].reshape(6, 128, -1, 4)
    close(expected[..., :2], y)
    close(expected[..., 2], y @ [1, 0.04])
    close(expected[..., 3], np.where(world[..., None] > 0, q @ (1 - grid), q @ grid))
    for arm in (0, 1):
        close(expected[arm, :40], expected[arm + 2, :40])
        close(expected[arm + 2, :88], expected[arm + 4, :88])
        close(q[arm, 40], q[arm + 2, 40])
        close(q[arm + 2, 88], q[arm + 4, 88])
    return np.abs(expected[..., :2] - y).max()


def gates(d):
    for h, j, i in np.ndindex(2, 2, 2):
        cost = d["avg"][h, :, j, i, :, 2]
        primary = cost[:, 0]
        gain = cost[:, -1] - primary
        win = d["win"][h, 2, :, j, i, 0, 2]
        rules = [
            gain[0] >= -0.015,
            gain[1] >= 0.03,
            gain[2] >= 0.03,
            primary[1] <= 0.135,
            primary[2] <= 0.135,
            win[3] <= 0.13,
            win[5] <= 0.13,
        ]
        eq(d["rules"][h, j, i], rules)
        best = min(cost[:, a].mean() for a in (*range(3, 8), 9, 10, 11))
        close(d["gain"][h, j, i], best - primary.mean())
        assert d["passed"][h, j, i] == all(rules)
        assert d["distinct"][h, j, i] == (all(rules) and best - primary.mean() >= 0.005)


def main():
    mods = (plan, kernel, online, detail.dense, detail.fixed, detail)
    for n, m in enumerate(mods, 6193):
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, s, _ = kernel.prepare()
    k, z, f, d = [
        io.load(m.DEST, PINS[n])
        for n, m in (
            (6194, kernel),
            (6195, online),
            (6196, detail.dense),
            (6198, detail),
        )
    ]
    gaps = []
    for pre in plan.COHORTS:
        gaps.extend([audit(a, s, pre, z, k, False), audit(a, s, pre, f, f, True)])
    gates(d)
    print(
        "Max metric error",
        max(gaps),
        "passes",
        d["passed"].sum(),
        "unique",
        d["distinct"].sum(),
    )


if __name__ == "__main__":
    main()
