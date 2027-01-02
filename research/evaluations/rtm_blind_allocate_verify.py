"""R6032. Audit routing decisions and their attainable value with direct scalar sums."""

import numpy as np
import rtm_blind_allocate_limit as bound
import rtm_identifier_verify as replay
import rtm_patch_weights as profile

score = bound.score
s = score.s
d = s.d


def audit(v, obs, v0, r, z, ref):
    np.testing.assert_allclose(
        v["ignoreRisk"], [0.36, 0.36, 0.515, 0.515], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        v["priority"], [0, 0, 5 / 12, 5 / 12], atol=1e-12, rtol=0
    )
    for row in range(48):
        prob = ((obs["past"][:, row] == obs["signal"][row]).sum(-1) + 1) / 18
        for item in range(4):
            idx = 4 * row + item
            q = prob if item // 2 else 1 - prob
            for pos, arm in enumerate((0, 2, 3)):
                x = v0["planned"][:, arm, :, :, idx]
                shared = (
                    x[:, 1] * q[:, None, None] + x[:, 0] * (1 - q[:, None, None])
                ) * 8 + 0.06
                local = v0["planned"][:, 5, 0, :, idx] * 7 + 0.12
                np.testing.assert_array_equal(
                    v["gate"][:, pos, :, idx], shared + 8e-12 < local
                )
    # For each possible memory quality, integrate both branches even when the gate
    # declines a check. Group by display; do not optimize after observing the bit.
    ans = np.zeros_like(z["conditional"])
    lower = np.zeros_like(ref["lower"])
    use = np.zeros_like(ref["use"])
    custom = np.array([0.0, 1.0, 2.0, 0.65])
    for condition, w in np.ndindex(2, 4):
        actual = profile.weights(*s.plan.feed.obs.WORLDS[w ^ condition])
        ids = np.argsort(s.plan.feed.obs.perm())[12 * w : 12 * w + 12]
        for ok, j in np.ndindex(2, 4):
            i = 4 * ids + 2 * (ok ^ (j // 2)) + 1 - (j % 2)
            g = np.take(v["gate"], i, axis=3)
            weights = actual[:, :, j, :]
            y = np.take(r["status"], i, axis=4)
            p = np.zeros((2, 10, 4, 12, 4, 4))
            for b, t in np.ndindex(2, 4):
                p += (
                    np.eye(4)[y[:, :, b, :, :, :, t]]
                    * weights[b, :, t][None, None, :, None, None, None]
                )
            local = (p[:, 5] * 7 + np.array([1, 0, 0, 0])) / 8
            shared = p[:, 2]
            best = shared @ custom < local @ custom - 1e-12
            lower[:, condition, w, :, ok] += (
                np.minimum(shared @ custom, local @ custom) + 0.0725
            ).sum((1, 3)) / 64
            use[:, condition, w, :, ok] += best.sum((1, 3)) / 64
            for a, source in enumerate((0, 2, 3, 0, 2, 0, 5, 6, 7, 7)):
                raw = p[:, source]
                if a < 4:
                    val = np.where(g[:, (0, 1, 2, 1)[a], ..., None], raw, local)
                else:
                    n = (0, 0, 12, 8, 20, np.array([0.0, 0.0, 40.0, 40.0])[:, None])[
                        a - 4
                    ]
                    val = ((96 - n) * raw + n * np.array([1, 0, 0, 0])) / 96
                ans[:, a, condition, w, :, ok] += val.sum((1, 3)) / 64
    gap = abs(ans - z["conditional"]).max()
    if gap > 1e-12:
        raise ValueError("Action assignment mismatch")
    np.testing.assert_allclose(lower, ref["lower"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(use, ref["use"], atol=1e-12, rtol=0)
    for i in range(2):
        averaged = ans[i].mean((2, 3))
        hist = averaged @ custom + 0.0725
        pairs = np.stack([hist[..., int(ok)] for ok in r["correct"][i]], axis=-1)
        np.testing.assert_allclose(pairs, z["pair"][i], atol=1e-12, rtol=0)
        for gate, indices, controls in (
            ("unique", (0, 3), (1, 2)),
            ("keep", (1,), (4, 6, 7, 9)),
        ):
            passed = True
            for a in indices:
                for c in controls:
                    main, swap = pairs[c] - pairs[a]
                    err = np.linalg.norm(main - main.mean()) / np.sqrt(48 * 47)
                    passed = (
                        passed
                        and main.mean() >= 0.005
                        and main.mean() > 2 * err
                        and swap.mean() >= -0.005 - 1e-12
                    )
                    passed = (
                        passed
                        and z["rates"][i, a, 0, 2] <= z["rates"][i, c, 0, 2] + 1e-12
                    )
            if z[gate][i] != passed:
                raise ValueError("Incorrect promotion decision")
    return gap


def main():
    for n, m in ((6029, score.plan), (6030, score), (6031, bound)):
        replay.compare(m.DEST, d.PINS[n], m.report()[1])
    arrays = [
        d.io.load(m.DEST, d.PINS[n])
        for n, m in (
            (6029, score.plan),
            (6022, s.plan.feed.obs),
            (6026, s.plan),
            (6027, s),
            (6030, score),
            (6031, bound),
        )
    ]
    print(
        "Verified",
        arrays[0]["gate"].size,
        "purchases and",
        arrays[4]["conditional"].size,
        "outcome rates. Maximum error",
        audit(*arrays),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
