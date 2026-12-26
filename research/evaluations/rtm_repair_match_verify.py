"""R6212. Verify field disagreements, costs and the inspection-path decomposition."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_match_check as secondary
import rtm_repair_match_detail as detail
import rtm_repair_switch_check as check

path = detail.path
risk = path.risk
plan = detail.plan
active = path.active
PINS = plan.PINS
io = plan.io


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-11, rtol=0)


def mismatches(buy, choice):
    answer = choice[:, :, 0]
    result = []
    for j in (1, 3, 4, 6, 7):
        diff = answer != choice[:, :, j]
        unassisted = (diff[:, :, None] & ~buy).sum(axis=(0, 1, 3, 4))
        result.append([diff.sum(), *unassisted])
    return np.asarray(result)


def confirm(pre, world, z, s, p, q, y):
    buy, choice = p[pre + "_buy"], p[pre + "_choice"]
    rows = mismatches(buy, choice)
    print(pre, "all and uncovered differences", rows.tolist())
    # This observed equality is not assumed by the simulator.
    assert (rows[:, 0] > 0).all() and not rows[:, 1:].any()
    w = s[pre + "_weight"] / 3
    measure = q[pre + "_risk"]
    for d, j, i in np.ndindex(2, 2, 2):
        direct = secondary.check(buy[j, i], choice[j, i], w[:, ::-1] if d else w)
        close(direct, measure[d, j, i])
    k = z[pre + "_kernel"].take(plan.SOURCES, axis=3)
    r = z[pre + "_reward"].take(plan.SOURCES, axis=3)
    state, _, last = check.paths(*active.online.flatten(k, r), world, 64)
    close(last, y[pre + "_last"].reshape(last.shape))
    before = state.reshape(*world.shape, 2, 2, 5, 129)
    out = y[pre + "_metrics"]
    errors = []
    for direction in (0, 1):
        test = world == direction
        result = np.einsum("pijmk,ijmrkc->pijmrc", before[test], measure[direction])
        close(result, out[test])
        errors.append(np.max(np.abs(result - out[test])))
    return max(errors)


def verify(d):
    cost = d["cost"]
    close(d["mean"][..., 0], d["mean"][..., 2] + 0.1 * d["mean"][..., 1])
    close(d["mean"][..., 2], (1 - d["unaided"]) * (1 - d["mean"][..., 1]))
    np.testing.assert_array_equal(cost[..., 0], cost[..., 4])
    for j, other in enumerate((1, 4)):
        k = plan.SOURCES.index(other)
        diff = cost[..., k, other] - cost[..., 0, 0]
        close(d["split"][..., j, :2].sum(-1), diff)
        close(d["split"][..., j, 0], 0)
    margin = cost[..., 8] - cost[..., 0]
    best = np.minimum.reduce([cost[..., j] for j in range(3, 8)])
    close(margin, d["memory"])
    close(best - cost[..., 0], d["advantage"])
    np.testing.assert_array_equal(d["useful"], margin >= 0.03)
    np.testing.assert_array_equal(d["distinct"], best - cost[..., 0] >= 0.005)


def main():
    steps = (plan, risk, path, detail)
    for n, m in enumerate(steps, 6208):
        replay.compare(m.DEST, PINS[n], m.report()[1])
    p, q, y, d = [io.load(m.DEST, PINS[n]) for n, m in enumerate(steps, 6208)]
    a = io.load(plan.plan.DEST, PINS[6200])
    z = io.load(active.DEST, PINS[6204])
    _, s, _ = active.kernel.prepare()
    errors = [
        confirm(pre, a["world"].reshape(-1, 128), z, s, p, q, y)
        for pre in plan.plan.COHORTS
    ]
    verify(d)
    print(
        "Independent error",
        max(errors),
        "vs bare",
        d["useful"][1:, 3].sum(),
        "distinct",
        d["distinct"][1:, 3].sum(),
    )


if __name__ == "__main__":
    main()
