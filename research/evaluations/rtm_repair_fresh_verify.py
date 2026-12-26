"""R6232. Reconstruct new-tool writes, conditional risk and the entire state process."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_fresh_check as secondary
import rtm_repair_fresh_detail as detail
import rtm_repair_write_signal as signals

correct = detail.correct
path = detail.path
kernel = path.kernel
policy = kernel.policy
actions = kernel.actions
io = detail.io
data = detail.data
PINS = detail.PINS
eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


def models(a, x, pre):
    for i in range(2):
        old, _ = policy.old.fitted(i)
        z, _ = policy.model(i)
        ends = signals.endpoints(a, pre, old)
        np.testing.assert_allclose(ends, z[pre + "_endpoints"], rtol=0, atol=2e-6)
        logits = z[pre + "_logits"]
        score = (logits[..., 0] - logits[..., 1]) @ np.array([0.5, -0.5])
        close(score, x[pre + "_score"][:, i])
        for arm, indices in enumerate(
            ([0, 1, 2], [3, 1, 4], [5, 1, 6], [7, 1, 8], [1, 1, 1])
        ):
            eq(x[pre + "_choice"][:, i, arm], score[:, indices] >= 0)


def verify_path(x, z, r, y, pre):
    eff = r[pre + "_cost"]
    grid = np.sign(np.arange(129) - 64) + 1
    for tool in range(3):
        ids = z[pre + "_tool"] == tool
        w = z[pre + "_w"][ids].sum(-1)
        chosen = x[pre + "_choice"][..., ids]
        for world in (0, 1):
            fail = np.where(chosen, w[:, world], w[:, 1 - world]).sum(-1)
            close(eff[tool, world, 0], np.moveaxis(fail[..., grid], -1, 0))
            close(eff[tool, world, 1], 0.14)
    errors = []
    for mode, (idx, local) in zip(
        path.VARIANTS, ((0, True), (0, False), (1, False)), strict=True
    ):
        before, last = secondary.trace(
            r[pre + "_kernel"][idx], z["world"], z["inspect"], local
        )
        key = pre + "_" + mode + "_"
        close(last, y[key + "last"])
        if local:
            close(before, y[key + "prior"])
        else:
            close(before @ kernel.GRID, y[key + "mean"])
        expected = y[key + "cost"]
        for tool, d, pay in np.ndindex(3, 2, 2):
            take = (z["world"][:, :, tool] == d) & (z["inspect"][:, :, tool] == pay)
            prob = before[:, :, tool][take]
            cost = (prob @ eff[tool, d, pay].reshape(129, -1)).reshape(-1, 2, 2, 11)
            close(cost, expected[:, :, tool][take])
            errors.append(np.abs(cost - expected[:, :, tool][take]).max(initial=0))
        for j in range(8):
            for t in range(3):
                new = j + (t + 1) * 8
                close(before[new, :16], before[j, :16])
                if local:
                    close(
                        before[new, :, np.arange(3) != t],
                        before[j, :, np.arange(3) != t],
                    )
    return max(errors)


def audit_logs(x, z, c, pre):
    def get(key):
        return c[pre + "_" + key]

    eq(get("before"), get("restored"))
    eq(get("seen") != -1, z["inspect"].reshape(32, 192))
    for i, tools in enumerate(get("tool")):
        item = get("target")[i]
        other = tools != tools[item]
        eq(get("row")[i].shape, (192,))
        eq(z[pre + "_tool"][get("row")[i]], tools)
        for state, score in (("before", "score"), ("damaged", "changed")):
            k = get(state)[i, np.arange(192), tools]
            mode = np.where(k == 64, 1, np.where(k > 64, 2, 0))
            eq(x[pre + "_score"][:, :, mode, get("row")[i]], get(score)[i])
        eq(get("score")[i][..., other], get("changed")[i][..., other])


def main():
    mods = (data, policy, actions, kernel, path, correct, detail)
    nums = (6223, 6226, 6227, 6228, 6229, 6230, 6231)
    for n, m in zip(nums, mods, strict=True):
        replay.compare(m.DEST, PINS[n], m.report()[1])
    a, x, z, r, y, c, d = [
        io.load(m.DEST, PINS[n]) for n, m in zip(nums, mods, strict=True)
    ]
    eq(z["inspect"].sum(1), 16)
    errors = []
    for h, pre in enumerate(data.COHORTS):
        models(a, x, pre)
        errors.append(verify_path(x, z, r, y, pre))
        audit_logs(x, z, c, pre)
        for j, i in np.ndindex(2, 2):
            stable = []
            affected = []
            for name in path.VARIANTS:
                cost = y[pre + "_" + name + "_cost"][:, :, :, j, i]
                stable.append(cost[:8, ..., 0].mean())
                affected.append(
                    np.mean(
                        [
                            cost[m, 16:48, int(t), 0]
                            for m, (t, _, _) in enumerate(z["params"])
                            if t >= 0
                        ]
                    )
                )
            local = y[pre + "_local_cost"][:, :, :, j, i]
            total = (local[:8].mean((0, 1, 2)) + local[8:].mean((0, 1, 2))) / 2
            protected = all(
                np.array_equal(local[m, :, t], local[m % 8, :, t])
                for m in range(8, 32)
                for t in range(3)
                if t != z["params"][m, 0]
            )
            tests = [
                min(affected[1:]) - affected[0] >= 0.03,
                stable[0] - min(stable[1:]) <= 0.03,
                protected,
                total[4] - total[0] >= 0.03,
                total[0] - total[1] <= 0.005,
            ]
            eq(tests, d["rules"][h, j, i])
            close(total, d["local"][h, j, i])
            assert d["distinct"][h, j, i] == (
                all(tests) and min(total[5:10]) - total[0] >= 0.005
            )
    print(
        "Path gap",
        max(errors),
        "passed",
        d["passed"].sum(),
        "distinct",
        d["distinct"].sum(),
    )


if __name__ == "__main__":
    main()
