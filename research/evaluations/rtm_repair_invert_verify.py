"""R6184. Rebuild diagnostic episodes and verify no passive or unpurchased leakage."""

import numpy as np
import rtm_identifier_verify as replay
import rtm_repair_invert_limits as limits

detail = limits.detail
score = detail.score
actions = score.actions
policy = score.policy
io = score.io
PINS = score.PINS


def main():
    mods = (
        (6179, policy),
        (6180, actions),
        (6181, score),
        (6182, detail),
        (6183, limits),
    )
    for n, m in mods:
        replay.compare(m.DEST, PINS[n], m.report()[1])
    p, b, s, d, l = [io.load(m.DEST, PINS[n]) for n, m in mods]
    eq = np.testing.assert_array_equal
    fault, flip = np.indices((2, 2))
    for pre in policy.base.COHORTS:
        q = b[pre + "_probe"]
        t = b[pre + "_text"]
        seen = b[pre + "_seen"]
        final = t[b[pre + "_final"]] == ""
        eq(q[:, :2], np.full_like(q[:, :2], -1))
        eq(seen[:, :2], np.zeros_like(seen[:, :2]))
        if (q[:, 2] < 0).any():
            raise ValueError("Missing paid inspection")
        truth = np.broadcast_to(fault, seen[:, 2].shape)
        eq(t[q[:, 2]] == "", truth == 1)
        eq(seen[:, 2], 2 * (truth ^ flip) - 1)
        for k in (0, 1, 2):
            eq(
                final[:, k],
                np.broadcast_to((flip == 0 if k == 2 else fault == k), truth.shape),
            )
        np.testing.assert_allclose(s[pre + "0match"] + s[pre + "1match"], 1, atol=1e-12)
        for n in policy.PREFIX:
            plan = p[pre + str(n)]
            eq(plan[..., n // 2], np.full_like(plan[..., n // 2], 2))
            for k in (0, 1):
                np.testing.assert_allclose(
                    s[pre + str(k) + "mass" + str(n)].sum(-1), 1, atol=1e-12
                )
    orientation = s["value"][0]
    for paths, seed, model in np.ndindex(2, 2, 2):
        x = orientation[paths, :, seed, model]
        whole = x.mean(0)
        gates = [whole[0, 2] <= 0.13, whole[0, 3] <= 0.05, x[:, 0, 2].max() <= 0.14]
        eq(gates, d["gates"][0, paths, seed, model])
        assert (all(gates) and whole[2:, 2].min() - whole[0, 2] >= 0.005) == d[
            "distinct"
        ][paths, seed, model]
    print(
        "Max independent error",
        l["gap"].max(),
        "success",
        d["success"].all(),
        "distinct",
        d["distinct"].any(),
    )


if __name__ == "__main__":
    main()
