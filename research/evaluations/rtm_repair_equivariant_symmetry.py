"""R6521. Pairwise sign reversal tests and factorial effects."""

import numpy as np
import rtm_repair_equivariant_score as score

io = score.io
PINS = score.PINS
policy = score.policy
DEST = score.data.file(6521, "symmetry")


def effects(x):
    both, base, mask, penalty = np.moveaxis(x, 2, 0)
    return np.stack(
        [both - base, mask - base, penalty - base, both - mask - penalty + base], 2
    )


def flip(m):
    if m.shape[-1] != 4 or not np.isfinite(m).all():
        raise ValueError("Expected finite signed blocks")
    even = np.abs((m + m[..., ::-1]) * 0.5)
    mismatch = np.sign(m) != -np.sign(m[..., ::-1])
    return even, mismatch


def report():
    y = io.load(score.DEST, PINS[6520])
    a = io.load(score.data.DEST, PINS[6513])
    x = io.load(policy.DEST, PINS[6519])
    z = io.load(score.sample.DEST, PINS[6516])
    v = io.load(score.sample.source.previous.score.channel.DEST, PINS[6412])
    xy = v["part"][z["eval"]].sum(-1)
    same = xy[..., 0] * xy[..., 1] < 0
    stats = []
    for j, name in enumerate(policy.MODELS):
        u = io.load(score.data.file(6517 + j, "apply-" + name), PINS[6517 + j])
        m = np.stack([u[t + "_margin"][:, :, 0] for t in policy.VERSIONS], 1)
        chosen = x["choice"][j][:, policy.INTERNAL]
        np.testing.assert_array_equal(np.sign(m), chosen)
        even, err = flip(m.reshape(2, 4, 48, 2, 512, 4))
        contradiction = chosen.reshape(even.shape) != np.sign(xy[..., 0])

        def avg(metric):
            return (metric * same).mean((2, 4, 5)) * 2

        stats.append(
            np.stack(
                [
                    even.mean((2, 4, 5)),
                    err.mean((2, 4, 5)),
                    avg(err),
                    avg(contradiction),
                ],
                -1,
            )
        )
    rate = y["rate"][:, :, policy.INTERNAL]
    split = y["split"][:, :, policy.INTERNAL]
    tickets = y["tickets"][:, :, policy.INTERNAL]
    leave = np.stack([tickets[:, :, :, a["family"] != i].mean(3) for i in range(6)], -1)
    np.testing.assert_allclose(leave.mean(-1), rate, atol=1e-12, rtol=0)
    return {
        "run": 6521,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6412, 6513, 6516, 6517, 6518, 6519, 6520)],
        "versions": policy.VERSIONS,
        "layout": "Model, seed, variant, group, then mean absolute even margin, reversal mismatch, mismatch on agreement, deviation from agreed sign. Effects on rate and splits: both minus base, mask minus base, penalty minus base, interaction.",
    }, {
        "stats": np.stack(stats),
        "effect": effects(rate),
        "splitEffect": effects(split),
        "leave": effects(leave),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
